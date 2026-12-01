"""A gpubox ui client as the page is one: the login handshake and the page's POST headers. The local UI tests and the
T2s (t2.page, the end-to-end T2) share it, so editing the local tests runs no T2 (tests/harness/t2_select.py)."""

import contextlib

import httpx

from gpubox import consent
from gpubox.errors import GpuboxError
from gpubox.ui.server import CSRF_HEADER


def client(srv, login=True) -> httpx.Client:
    c = httpx.Client(base_url=f"http://127.0.0.1:{srv.launch.port}", timeout=10)
    if login:
        assert c.get(f"/?token={srv.launch.token}").status_code == 200
    return c


def post(c, srv, path, body, **headers):
    """A POST as the page sends it (a current browser says Sec-Fetch-Site: same-origin on its own fetch). A consent
    decision carries the pending record's nonce, as the page has it from GET /api/consent, unless the test's body
    says otherwise."""
    h = {
        "origin": f"http://127.0.0.1:{srv.launch.port}",
        CSRF_HEADER: srv.launch.csrf,
        "sec-fetch-site": "same-origin",
        **headers,
    }
    parts = path.strip("/").split("/")
    if parts[:2] == ["api", "consent"] and len(parts) == 4 and isinstance(body, dict) and "nonce" not in body:
        with contextlib.suppress(GpuboxError):  # no record: the test checks the 404
            body = {**body, "nonce": consent.PendingPlan(parts[2], parts[3]).load().get("nonce", "")}
    return c.post(path, json=body, headers=h)
