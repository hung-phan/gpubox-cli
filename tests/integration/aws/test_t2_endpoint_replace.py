"""T2: an endpoint replace (d1), library level. The hero deploys isolated on ml.c6i.xlarge and serves; the same app
with network = "open" is a new endpoint config (EnableNetworkIsolation is in its body), so one deploy plan deletes
the live scaling, the IC and the endpoint, then makes the new endpoint config, endpoint and IC, and its card prices
the same type and states the outage. The apply serves open, and `down` leaves nothing, both endpoint configs included.

Not an instance-type change: the allowlist has one CPU serving type (ml.c7i.xlarge was removed 2026-10-21, after this
test found SageMaker refuses it for inference-component endpoints), and a GPU type would cost far more.

One instance slot: the old endpoint is deleted before the new one is made.

Cost: one ml.c6i.xlarge at a time, about 25 min in all: about $0.10."""

import pytest

from gpubox import instances, state, targets
from gpubox.config import APP_FILE, load_app
from gpubox.events import parse_ts, read_events
from gpubox.ledger import Ledger
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_redeploy import _new_events, _serves

TYPE = "ml.c6i.xlarge"


def _on(app_dir, instance_type: str, network: str = "") -> None:
    cfg = load_app(app_dir / APP_FILE)
    cfg.instance_type, cfg.network = instance_type, network
    harness.rewrite_app(app_dir, cfg)


def check_replace(doc: dict) -> None:
    """A plan that replaces the endpoint (d1): its deletes end with the IC's and the endpoint's, before the new
    endpoint's create, and its update-downtime warning gives a CPU cold start (test_t2_isolation's check too)."""
    plain = [(r["kind"], r["action"]) for r in doc["requests"] if not r.get("step")]
    assert [k for k, a in plain if a == "delete"][-2:] == ["inference-component", "endpoint"], plain
    assert plain.index(("endpoint", "delete")) < plain.index(("endpoint", "create")), plain
    outage = next(w["message"] for w in doc["warnings"] if w["code"] == "update-downtime")
    assert "replaces the endpoint" in outage and "about 7 min" in outage, outage


@pytest.mark.aws
def test_a_network_change_replaces_the_endpoint_in_one_plan_then_down_leaves_nothing(t2, approve_plan):
    dep, app_dir = t2.init_hero("replace")
    name, sm = f"gpubox-{dep}", targets.get("sagemaker")
    try:
        # 1. An isolated deploy (a v 3 file's default) that serves.
        _on(app_dir, TYPE)
        harness.deploy(harness.plan("deploy", app_dir), approve_plan)
        _serves(dep)

        # 2. network = "open" is a new endpoint config: one plan replaces the endpoint, at the same type's rate.
        _on(app_dir, TYPE, "open")
        doc = harness.plan("deploy", app_dir)
        check_replace(doc)
        assert doc["instance_type"] == TYPE and doc["price_per_hour"] == instances.price(TYPE, harness.REGION), doc

        # 3. Applied: the old endpoint goes, the new one comes, and it serves.
        since = len(read_events(state.events_path(dep)))
        recs = len(Ledger(state.ledger_path(dep)).records())
        result = harness.deploy(doc, approve_plan)
        assert result["instance_type"] == TYPE, result
        new = _new_events(dep, since)
        done = {e["phase"]: e["detail"] for e in new if e["status"] == "succeeded"}
        assert done["create-endpoint"]["recreated"] is True and done["create-ic"]["recreated"] is True, done
        ledger = Ledger(state.ledger_path(dep)).records()[recs:]
        mine = [r for r in ledger if (r.get("resource_kind"), r.get("name")) == ("endpoint", name)]
        assert mine[0]["kind"] == "deleted" and mine[-1]["kind"] == "created", mine
        cfg_made = next(
            i for i, r in enumerate(ledger) if r.get("resource_kind") == "endpoint-config" and r["kind"] == "created"
        )
        assert cfg_made < ledger.index(mine[0]), "audit 15: the new endpoint config exists before the old endpoint goes"
        _serves(dep)
        # The first measure of the warning's words, so neither is asserted
        began = parse_ts(next(e for e in new if e["phase"] == "create-endpoint" and e["status"] == "started")["ts"])
        up = parse_ts(next(e for e in new if e["phase"] == "ic-in-service" and e["status"] == "succeeded")["ts"])
        harness.measured(
            "endpoint-replace",
            delete_s=round((parse_ts(mine[0]["ts"]) - began).total_seconds(), 1),
            outage_s=round((up - began).total_seconds(), 1),
        )

        # 4. down: both endpoint configs (the replace keeps the old one until then) and everything else go.
        down = harness.plan("down", app_dir)
        rec = sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [], rec
        assert len([d for d in rec["deleted"] if d["kind"] == "endpoint-config"]) == 2, rec["deleted"]
        assert t2.standing(dep, harness.gone_prefixes(harness.ledger_prefixes(dep), rec)) == []
    finally:
        assert t2.reap(dep) == []
