"""T2: the dashboard on a real deployment (the dashboard plan's Task 5). gpubox ui's reads show the hero as gpubox ls,
status, events and logs do, and no response, a page included, names the account, an ARN or a gpubox-* resource (review
1's finding 4). In headless Chromium the home's row fills with its live state, the Overview shows its status, its cost
so far and its logs, and the playground's Send gets the hero's reply. After down, status is the receipt.
Cost: one ml.c6i.xlarge for about 20 minutes, about $0.07."""

import json
import re

import pytest

from gpubox import targets
from gpubox.ui.server import write_redirect
from tests.harness.browser import SHELL, editor, visit
from tests.integration.aws import t2 as harness

# The home once the row of __DEP__ has its live state (its Now cell filled): that row's cells.
HOME = """new Promise((resolve, reject) => {
  const t0 = Date.now();
  (function poll() {
    const row = [...document.querySelectorAll("tbody tr")].find(tr => tr.cells[0].textContent === __DEP__);
    if (row && row.cells[5].textContent) resolve(JSON.stringify([...row.cells].map(c => c.textContent)));
    else if (Date.now() - t0 > 60000) reject("the home never showed the live state: " + document.body.textContent);
    else setTimeout(poll, 200);
  })();
})"""
# The Overview once its status, cost and commands are in (the commands render with the list's row, as Load does): a
# click on Load, then, once the logs' note has its answer, the status lines, the cost line, the logs and the note.
# visit fails on any CSP violation of the page.
OVERVIEW = """new Promise((resolve, reject) => {
  const t0 = Date.now(), text = s => (document.querySelector(s) || {}).textContent || "";
  const cost = () => [...document.querySelectorAll("p")].map(p => p.textContent).find(x => x.startsWith("Cost")) || "";
  let clicked = false;
  (function poll() {
    if (!clicked && text("pre.status") && cost() && text("pre.commands")) {  // the row is in: Load is drawn
      [...document.querySelectorAll("button")].find(b => b.textContent === "Load the last 30 minutes").click();
      clicked = true;
    }
    const note = text('[role="status"]');
    if (clicked && !note.startsWith("Reading") && !note.startsWith("For more")) {
      resolve(JSON.stringify({status: text("pre.status"), cost: cost(), logs: text("pre.logs"), note}));
    } else if (Date.now() - t0 > 60000) reject("the Overview never showed its parts: " + document.body.textContent);
    else setTimeout(poll, 200);
  })();
})"""
# The playground, its editor filled from the app's [invoke] defaults: a click on Send, then the reply once Send is back.
SEND = """new Promise((resolve, reject) => {
  const $ = id => document.getElementById(id), t0 = Date.now();
  $("send").click();
  (function poll() {
    if ($("send").textContent === "Send") {
      resolve(JSON.stringify({line: $("status-line").textContent, reply: $("response").textContent}));
    } else if (Date.now() - t0 > 60000) reject("no reply to Send: " + $("status-line").textContent);
    else setTimeout(poll, 200);
  })();
})"""


def _sent(browser, tab: str, _read: dict) -> dict:
    got = browser.call("Runtime.evaluate", {"expression": SEND, "awaitPromise": True, "returnByValue": True}, tab)
    assert "exceptionDetails" not in got, got
    return json.loads(got["result"]["value"])


@pytest.mark.aws
def test_the_dashboard_shows_a_real_deployment(t2, approve_plan, tmp_path):
    assert SHELL is not None, "this T2 needs Playwright's headless Chromium in ~/.cache/ms-playwright"
    dep, app_dir = t2.init_hero("dash")
    sm = targets.get("sagemaker")

    def read(c, path: str):
        """GET `path`, refused (by its path alone: the account is never printed) when it names the account, an ARN or
        the deployment's own resources (review 1, finding 4). Every assert after it may print what it read."""
        r = c.get(path, timeout=120)
        named = harness.ACCOUNT in r.text or "arn:aws" in r.text or f"gpubox-{dep}" in r.text
        assert not named, f"{path} names the account, an ARN or a gpubox-{dep} resource"
        return r

    try:
        doc = harness.plan("deploy", app_dir)
        prefixes = harness.blob_prefixes(doc)
        sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        with harness.proxy() as srv:
            c = harness.page(srv)
            (row,) = [r for r in read(c, "/api/deployments").json()["deployments"] if r["id"] == dep]
            assert (row["state"], row["instance_type"], row["region"]) == ("serving", "ml.c6i.xlarge", harness.REGION)
            status = read(c, f"/api/d/{dep}/status").json()
            assert status["copies"]["current"] >= 1 and status["instances"]["current"] >= 1, status
            assert status["cost"]["usd"] > 0 and status["cost"]["final"] is False, status
            events = read(c, f"/api/d/{dep}/events").json()["lines"]
            assert any(re.search(r"\bready\s+succeeded\b", x) for x in events), events
            logs = read(c, f"/api/d/{dep}/logs")
            assert logs.status_code == 200 and logs.json()["lines"], logs.text[:2000]  # the container's start lines
            for path in ("/", "/approve", f"/d/{dep}", f"/d/{dep}/playground", f"/api/d/{dep}/playground"):
                assert read(c, path).status_code == 200, path

            # The browser: the home, the Overview, then the playground's Send.
            page, base = write_redirect(srv.launch.url(), srv.launch.port), f"http://127.0.0.1:{srv.launch.port}"
            for d in ("p1", "p2", "p3"):
                (tmp_path / d).mkdir()
            home, _ = visit(page, f"{base}/", tmp_path / "p1", expression=HOME.replace("__DEP__", json.dumps(dep)))
            cells = json.loads(home)
            assert cells[3].startswith("serving") and cells[5].startswith("$") and cells[5] != "$0/h", cells
            got, _ = visit(page, f"{base}/", tmp_path / "p2", expression=OVERVIEW, then=f"{base}/d/{dep}")
            got = json.loads(got)
            assert got["status"].startswith(f"{dep}: serving") and "at most $" in got["cost"], got
            assert got["logs"], got
            sent = editor(page, f"{base}/", f"{base}/d/{dep}/playground", tmp_path / "p3", after=_sent)
            assert "entities" in json.loads(sent["reply"]), sent

            down = harness.plan("down", app_dir)
            rec = sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
            assert rec["leftovers"] == [], rec
            assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
            gone = read(c, f"/api/d/{dep}/status").json()
            assert gone["state"] == "deleted", gone
            assert (gone["cost"]["usd"], gone["cost"]["final"]) == (rec["usd_upper_bound"], True), gone
    finally:
        assert t2.reap(dep) == []
