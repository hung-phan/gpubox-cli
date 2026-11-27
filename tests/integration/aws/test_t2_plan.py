"""T2: `gpubox plan` against the real test account is read-only. Cost: $0 (no resources)."""

import json

import pytest

from gpubox import instances, state
from gpubox.events import validate_doc
from gpubox.ship import leases
from gpubox.targets.sagemaker import allowlist
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from tests.harness import testenv
from tests.integration.aws import t2 as harness
from tests.spike import sm

KINDS = [  # the default wake = "start" (P6 design 3.6): no wake path, and the warm window's two actions
    "weights",
    "model-dir",
    "model",
    "log-group",  # the endpoint's and the IC's, with [logs] retention_days, before SageMaker makes them
    "log-group",
    "endpoint-config",
    "endpoint",
    "inference-component",
    "scalable-target",
    "scaling-policy",
    "scheduled-action",
    "scheduled-action",
    # then the hold through the idle tail (human, 2026-10-17): min copies 1, its release if the deploy fails, and
    # its end, the scheduled action that sets min copies 0 at done plus the tail
    "scalable-target",
    "scalable-target",
    "scheduled-action",
]


def blob_keys(doc: dict) -> tuple[str, ...]:
    """The bucket keys of a plan's content-addressed blobs (pure): the weights' weights/<org>--<name>/<sha>/ and the
    model prefix's bundles/models/<digest>/."""
    return tuple(x["name"].split("/", 3)[3] for x in doc["resources"] if x["kind"] in leases.BLOB_KINDS)


@pytest.mark.aws
@pytest.mark.aws_exclusive(
    reason=(
        "asserts the account's quota checks (free ml.c6i.xlarge quota against a live count of every endpoint), "
        "which other tests' endpoints change, and the bundle prefix shared with them"
    ),
)
def test_plan_is_read_only_and_prices_the_hero(t2):
    dep, app_dir = t2.init_hero()
    # the hero's weights and model prefix are content-addressed and shared (Task 15): another hero test's deploy may
    # have left them standing, leased, so "nothing uploaded" is that the plan changed none of it (rerun of 2026-10-17)
    keys = blob_keys(harness.plan("deploy", app_dir))
    there, before = t2.leftovers(dep, keys), t2.blobs(keys)
    r = t2.cli("plan", "--dir", str(app_dir), "--json")
    assert r.returncode == 0, r.stderr.decode()
    doc = json.loads(r.stdout)
    validate_doc("plan", doc)
    assert (doc["account"], doc["region"], doc["instance_type"]) == (harness.ACCOUNT, harness.REGION, "ml.c6i.xlarge")
    assert doc["price_per_hour"] == instances.price("ml.c6i.xlarge", harness.REGION)
    assert doc["idle_tail"] == IDLE_TAIL_CPU  # the hero's ml.c6i.xlarge is the measured CPU type: no `basis`
    assert [x["kind"] for x in doc["resources"]] == KINDS and "requests" not in doc
    # the candidates' checks, then the two account-wide ones (Task 17: instances across endpoints, per endpoint)
    account = set(allowlist.account_quotas().values())
    (c6i,) = [c for c in doc["quota_checks"] if c["quota_code"] not in account]  # the one CPU serving type (2026-10-21)
    assert {c["quota_code"] for c in doc["quota_checks"]} - {c6i["quota_code"]} == account
    assert (c6i["quota_code"], c6i["ok"]) == ("L-28FF72CA", True)  # 8 in the test account (working-rules)
    assert c6i["ok"] == sm.gpu_quota_ok(t2.admin, "ml.c6i.xlarge")  # as M0's live, read-only helper counts it
    assert not state.ledger_path(dep).exists()  # plan never writes the ledger
    assert blob_keys(doc) == keys and len(keys) == 2, keys  # the weights and the model prefix
    assert t2.leftovers(dep, keys) == there and t2.blobs(keys) == before  # nothing created, nothing uploaded


@pytest.mark.aws
@pytest.mark.aws_exclusive(
    reason=(
        "picks the CPU type with no free quota from a live count of every endpoint in the account, which other tests'"
        " endpoints change (and an endpoint deleted mid-count fails the count)"
    ),
)
def test_zero_quota_type_stops_with_the_quota_code(t2):
    cpu = [t for t in testenv.TEST_TYPES if not instances.load()[t].gpu]  # the test stack allows only these
    full = [t for t in cpu if not sm.gpu_quota_ok(t2.admin, t)]
    if not full:
        pytest.skip(
            "the CPU serving type has free endpoint quota in this account (the quota path is unit-tested; this runs "
            "only in an account where it is used up)"
        )
    code = instances.load()[full[0]].quota_code
    dep, app_dir = t2.init_hero()
    r = t2.cli("plan", "--dir", str(app_dir), "--instance-type", full[0], "--json")
    assert r.returncode == 10, r.stderr.decode()
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "quota" and code in err["cause"]
    assert f"servicequotas/home/services/sagemaker/quotas/{code}" in err["fix"] and "default to 0" in err["fix"]
    assert t2.leftovers(dep) == []
