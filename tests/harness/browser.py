"""Playwright's headless Chromium from ~/.cache/ms-playwright, driven over the DevTools protocol against a real
UiServer: the local browser tests (tests/integration/local/test_ui_browser.py) and the dashboard T2 share it, as they
share tests/harness/ui_client.py.

The DOM is read once the last page itself has loaded. Not with --dump-dom and --virtual-time-budget: a cross-site
navigation moves the tab to a new renderer, and the budget can run out in the old one at that hand-off, a millisecond
before the new page's document exists. The dump then prints nothing and exits 0, which is how a test failed under load
(test_the_browser_waits_for_a_cross_site_navigation_to_a_slow_server)."""

import fcntl
import json
import os
import select
import signal
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

CACHE = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", Path.home() / ".cache" / "ms-playwright"))


def _shell() -> Path | None:
    found = sorted(CACHE.glob("chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"))
    return found[-1] if found else None


SHELL = _shell()  # read before any fixture moves HOME
needs_chromium = pytest.mark.skipif(
    SHELL is None, reason="Playwright's headless Chromium isn't in ~/.cache/ms-playwright"
)


def _above_4(fd: int) -> int:
    """The same pipe end on a descriptor above 4, so the child's dup2s onto 3 and 4 can't overwrite each other."""
    high = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 5)
    os.close(fd)
    return high


class Chromium:
    """Headless Chromium driven over --remote-debugging-pipe: it reads commands on its fd 3 and writes replies and
    events on its fd 4, one JSON message per NUL. Everything waits in real time, up to one deadline for the visit."""

    def __init__(self, profile: Path, log: Path, timeout_s: float = 90):
        assert SHELL is not None
        self.deadline = time.monotonic() + timeout_s
        to_chromium, self.w = map(_above_4, os.pipe())
        self.r, from_chromium = map(_above_4, os.pipe())
        args = [str(SHELL), "--no-sandbox", "--disable-gpu", f"--user-data-dir={profile}", "--remote-debugging-pipe"]
        self.pid = os.posix_spawn(
            str(SHELL),
            args,
            os.environ,
            file_actions=[
                (os.POSIX_SPAWN_DUP2, to_chromium, 3),
                (os.POSIX_SPAWN_DUP2, from_chromium, 4),
                (os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0),
                (os.POSIX_SPAWN_OPEN, 1, os.devnull, os.O_WRONLY, 0),
                (os.POSIX_SPAWN_OPEN, 2, str(log), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600),
            ],
            setpgroup=0,  # its own process group, so close() ends its renderers with it
        )
        os.close(to_chromium)
        os.close(from_chromium)
        self.buf, self.n, self.queued = b"", 0, []

    def _next(self) -> dict:
        while b"\0" not in self.buf:
            left = self.deadline - time.monotonic()
            if left <= 0 or not select.select([self.r], [], [], left)[0]:
                raise TimeoutError("Chromium didn't get there in time")
            chunk = os.read(self.r, 1 << 20)
            if not chunk:
                raise EOFError("Chromium exited")
            self.buf += chunk
        raw, self.buf = self.buf.split(b"\0", 1)
        return json.loads(raw)

    def call(self, method: str, params: dict | None = None, session: str | None = None) -> dict:
        """One command's result. The events that come before its reply wait in order for events()."""
        self.n += 1
        msg = {"id": self.n, "method": method, "params": params or {}, **({"sessionId": session} if session else {})}
        data = json.dumps(msg).encode() + b"\0"
        assert os.write(self.w, data) == len(data)
        while True:
            m = self._next()
            if m.get("id") == self.n:
                assert "error" not in m, (method, m["error"])
                return m["result"]
            self.queued.append(m)

    def events(self) -> Iterator[dict]:
        while True:
            yield self.queued.pop(0) if self.queued else self._next()

    def close(self) -> None:
        os.killpg(self.pid, signal.SIGKILL)  # while it's unreaped, its group can't be anyone else's
        os.waitpid(self.pid, 0)
        os.close(self.w)
        os.close(self.r)


# Each CSP violation a page reports, as its directive: DevTools adds the listener to every document before the page's own
# script runs. visit, editor and test_ui_browser's _session fail on any (no_violations).
CSP_WATCH = 'addEventListener("securitypolicyviolation", e => (window.__csp ||= []).push(e.violatedDirective))'


def open_tab(browser: Chromium) -> str:
    """A new tab's DevTools session, with its page and lifecycle events on, whose every document records its CSP
    violations (CSP_WATCH)."""
    target = browser.call("Target.createTarget", {"url": "about:blank"})["targetId"]
    tab = browser.call("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
    browser.call("Page.enable", session=tab)
    browser.call("Page.addScriptToEvaluateOnNewDocument", {"source": CSP_WATCH}, session=tab)
    browser.call("Page.setLifecycleEventsEnabled", {"enabled": True}, session=tab)
    return tab


def no_violations(browser: Chromium, tab: str) -> None:
    """The tab's page has reported no CSP violation so far."""
    got = browser.call(
        "Runtime.evaluate", {"expression": "JSON.stringify(window.__csp || [])", "returnByValue": True}, session=tab
    )
    assert json.loads(got["result"]["value"]) == [], f"CSP violations: {got['result']['value']}"


def navigate(browser: Chromium, tab: str, url: str, until: str, urls: list[str] | None = None) -> None:
    """Navigate the tab to `url` and wait for the load of the first document it reaches from `until` (DevTools gives a
    frame's URL without its fragment), following the meta refreshes as a browser does; the main frame's URLs on the way
    go in `urls`."""
    frame, arrived = browser.call("Page.navigate", {"url": url}, session=tab)["frameId"], None
    for e in browser.events():
        p = e.get("params", {})
        if e.get("method") == "Page.frameNavigated" and p["frame"]["id"] == frame:
            if urls is not None:
                urls.append(p["frame"]["url"])
            if p["frame"]["url"] == until and arrived is None:
                arrived = p["frame"]["loaderId"]
        elif e.get("method") == "Page.lifecycleEvent" and p["name"] == "load" and p["loaderId"] == arrived:
            return


def visit(
    page: Path,
    until: str,
    tmp_path: Path,
    expression: str = "document.documentElement.outerHTML",
    then: str | None = None,
) -> tuple[str, list[str]]:
    """Open `page` and return the DOM of the first document the tab loads from `until` (or what `expression`, run
    there and awaited, returns), with the main frame's URLs on the way there. It follows the meta refreshes as a
    browser does; nothing is read before that page's load. `then`: once there, the tab opens this URL (the consent
    page, after the login lands on the home) and the DOM is read there instead. Each page it reads must report no CSP
    violation."""
    log = tmp_path / "chromium.log"
    browser, urls = Chromium(tmp_path / "profile", log), []
    try:
        tab = open_tab(browser)
        navigate(browser, tab, page.as_uri(), until, urls)
        if then is not None:
            no_violations(browser, tab)
            navigate(browser, tab, then, then.split("#")[0])
        found = browser.call(
            "Runtime.evaluate", {"expression": expression, "returnByValue": True, "awaitPromise": True}, session=tab
        )
        assert "exceptionDetails" not in found, found  # a rejected expression says why
        no_violations(browser, tab)
        return found["result"]["value"], urls
    except (TimeoutError, EOFError) as e:
        pytest.fail(f"{e}: wanted {until}, the tab went {urls}; Chromium's log ends {log.read_text()[-2000:]!r}")
    finally:
        browser.close()


# The deployment page's request editor once its load() has run: the Send button enables after the defaults arrive.
EDITOR = """new Promise((resolve, reject) => {
  const t0 = Date.now(), $ = id => document.getElementById(id);
  (function poll() {
    if (!$("send").disabled) {
      resolve(JSON.stringify({type: $("content-type").value, accept: $("accept").value,
                              attrs: $("custom-attributes").value, body: $("body").value, meta: $("meta").textContent,
                              pwned: document.body.dataset.pwned || null}));
    } else if (Date.now() - t0 > 20000) reject("the page never enabled Send");
    else setTimeout(poll, 50);
  })();
})"""


def editor(
    page: Path,
    home: str,
    deployment_page: str,
    tmp_path: Path,
    expression: str = EDITOR,
    after: Callable[[Chromium, str, dict], dict] | None = None,
    timeout_s: float = 90,
) -> dict:
    """Log in through the redirect file (it lands on `home`), open the playground, `deployment_page`, and read its
    request editor after load() (or what `expression`, a promise of a JSON string, reads there). `after` goes on in
    the same browser, with the page's tab and what was read, and returns what the test checks. The home and the
    playground must report no CSP violation. `timeout_s`: the deadline for all of it (a real job takes minutes)."""
    browser = Chromium(tmp_path / "profile", tmp_path / "chromium.log", timeout_s)
    try:
        tab = open_tab(browser)
        navigate(browser, tab, page.as_uri(), home)
        no_violations(browser, tab)
        navigate(browser, tab, deployment_page, deployment_page)
        got = browser.call(
            "Runtime.evaluate",
            {"expression": expression or EDITOR, "awaitPromise": True, "returnByValue": True},
            session=tab,
        )
        assert "exceptionDetails" not in got, got
        read = json.loads(got["result"]["value"])
        out = after(browser, tab, read) if after else read
        no_violations(browser, tab)
        return out
    finally:
        browser.close()
