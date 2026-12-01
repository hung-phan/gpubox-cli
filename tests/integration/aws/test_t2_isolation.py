"""T2: network isolation (scope map C1; deployment spec 2.2, ruling R4): a blank v 3 app with no `network` key has no
egress and no DNS; the same app with network = "open" does, after a down. Cost: one ml.c6i.xlarge ($0.204/h) for two
short deployments, about $0.10. The probe is outbound only; nothing listens."""

import json

import pytest

from gpubox.card.view import ConsentView
from gpubox.config import APP_FILE, load_app
from tests.harness.helpers import BLANK_LOAD, write_function
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_endpoint_replace import check_replace

PROBE = """    import socket

    out = {}
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=3).close()
        out["egress"] = True
    except OSError:
        out["egress"] = False
    try:
        socket.getaddrinfo("pypi.org", 443)
        out["dns"] = True
    except OSError:
        out["dns"] = False
    return out"""


def _card(doc: dict) -> str:
    return "\n".join(ConsentView({"plan": doc}, None).summary_lines())


def _probe(t2, d) -> dict:
    r = t2.cli("invoke", "--dir", str(d), "--data", "{}", "--json")
    assert r.returncode == 0, r.stderr.decode()
    return json.loads(r.stdout)["body"]


@pytest.mark.aws
def test_a_v3_app_has_no_egress_until_it_asks_for_open(t2):
    dep, d = t2.init_blank("isolation")
    try:
        code = (d / "app" / "deployment.py").read_text()
        code = write_function(write_function(code, "load", BLANK_LOAD), "predict", PROBE)
        (d / "app" / "deployment.py").write_text(code)
        doc = harness.plan("deploy", d)
        assert "network isolated (no egress)" in _card(doc) and "network-open" not in {
            w["code"] for w in doc["warnings"]
        }
        assert harness.model_request(doc)["EnableNetworkIsolation"] is True
        rc, out = t2.pty("deploy", "--dir", str(d))
        assert rc == 0, out[-2000:]
        assert _probe(t2, d) == {"egress": False, "dns": False}
        # network = "open" changes the endpoint config: one plan replaces the endpoint (d1), its outage on the card.
        # Then down and a fresh deploy, so the open side is checked from a first deploy.
        cfg = load_app(d / APP_FILE)
        cfg.network = "open"
        harness.rewrite_app(d, cfg)
        check_replace(harness.plan("deploy", d))
        rc, out = t2.pty("down", "--dir", str(d))
        assert rc == 0, out[-2000:]
        opened = harness.plan("deploy", d)
        assert "network open (egress)" in _card(opened)
        assert "network-open" in {w["code"] for w in opened["warnings"]}
        assert "EnableNetworkIsolation" not in harness.model_request(opened)
        rc, out = t2.pty("deploy", "--dir", str(d))
        assert rc == 0, out[-2000:]
        assert _probe(t2, d)["egress"] is True
        rc, out = t2.pty("down", "--dir", str(d))
        assert rc == 0, out[-2000:]
    finally:
        assert t2.reap(dep) == []
