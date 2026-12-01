"""The EKS down's pure parts (M4 plan Task 7): the requests from a ledger, the name lint, the stuck-finalizer error, the
receipt and its event detail, and the CLI's down line. The k3d tier deletes real objects: tests/integration/k3d."""

from datetime import datetime, timedelta, timezone

import pytest

from gpubox import state
from gpubox.cli.base import Globals
from gpubox.cli.lifecycle import _done
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, now_ts, read_events
from gpubox.ledger import Ledger, LedgerState
from gpubox.targets.eks import teardown, workload
from gpubox.targets.eks.view import EksView
from tests.unit.test_eks_rayservice import DEP, PLAN

RS, CODE = f"gpubox-{DEP}", f"gpubox-{DEP}-code"


def ledger(*lines: tuple[str, str, str]) -> Ledger:
    led = Ledger(state.ledger_path(DEP))
    workload.record(led, PLAN)
    for kind, resource, name in lines:
        if kind == "created" and (resource, name) not in led.replay().resources:
            led.append("intent", resource_kind=resource, name=name)  # write-ahead
        led.append(kind, resource_kind=resource, name=name)
    return led


def test_every_created_object_is_deleted_the_rayservice_first(gpubox_home):
    led = ledger(("created", "configmap", CODE), ("created", "rayservice", RS))
    reqs = teardown.down_requests(led.replay(), DEP)
    assert [(r["kind"], r["name"], r["action"], r["api"]) for r in reqs] == [
        ("rayservice", RS, "delete", "kubectl:delete"),
        ("configmap", CODE, "delete", "kubectl:delete"),
    ]
    teardown.lint(reqs, DEP)


def test_a_killed_deploys_intent_is_still_in_the_list_and_a_deleted_object_is_not(gpubox_home):
    led = ledger(("intent", "configmap", CODE), ("created", "configmap", CODE), ("intent", "rayservice", RS))
    assert [r["name"] for r in teardown.down_requests(led.replay(), DEP)] == [RS, CODE]
    led.append("deleted", resource_kind="rayservice", name=RS)
    assert [r["name"] for r in teardown.down_requests(led.replay(), DEP)] == [CODE]


@pytest.mark.parametrize(
    ("kind", "name"),
    [
        ("rayservice", "gpubox-other-a1b2c3"),  # another deployment's
        ("configmap", f"gpubox-{DEP}-x-d4e5f6-code"),  # a sibling whose ID starts with this one's
        ("configmap", RS),  # an own name under the wrong kind
        ("secret", CODE),  # a kind this build never makes
    ],
)
def test_a_planted_ledger_naming_another_object_is_refused(gpubox_home, kind, name):
    reqs = teardown.down_requests(ledger(("intent", kind, name)).replay(), DEP)
    with pytest.raises(GpuboxError) as e:
        teardown.lint(reqs, DEP)
    assert (e.value.cls, e.value.code) == ("preflight", "lint")


def test_a_request_that_is_not_the_delete_gpubox_renders_is_refused():
    own = {
        "kind": "rayservice",
        "name": RS,
        "action": "delete",
        "api": "kubectl:delete",
        "request": {"kind": "rayservice", "name": RS},
    }
    teardown.lint([own], DEP)
    for edit in ({"api": "kubectl:apply"}, {"request": {"kind": "rayservice", "name": "other"}}):
        with pytest.raises(GpuboxError):
            teardown.lint([{**own, **edit}], DEP)


def test_a_rayservice_past_the_deadline_is_finalizer_stuck_naming_its_finalizers():
    rs = {"kind": "RayService", "metadata": {"name": RS, "finalizers": ["ray.io/rayservice-finalizer"]}}
    e = teardown.stuck([rs, {"kind": "Pod", "metadata": {"name": "p"}}], DEP, 60.4)
    assert (e.cls, e.code) == ("teardown", "finalizer-stuck")
    assert "ray.io/rayservice-finalizer" in e.cause and "60 s" in e.cause
    assert "operator removes it" in e.fix and "never removes finalizers" in e.fix
    assert "none listed" in teardown.stuck([{"kind": "RayService", "metadata": {"name": RS}}], DEP, 1).cause


def test_pods_that_linger_after_the_rayservice_are_leftovers_not_a_finalizer():
    e = teardown.stuck([{"kind": "Pod", "metadata": {"name": "p1"}}, {"metadata": {"name": "x"}}], DEP, 5)
    assert (e.cls, e.code) == ("teardown", "leftovers") and "Pod/p1, object/x" in e.cause


def test_the_receipt_lists_the_deleted_the_leftovers_and_no_price(gpubox_home):
    led = ledger(
        ("created", "rayservice", RS),
        ("created", "configmap", CODE),
        ("deleted", "rayservice", RS),
        ("deleted", "configmap", CODE),
    )
    left = [{"kind": "configmap", "name": "gpubox-extra"}]
    rec = teardown.receipt(led.replay(), left)
    assert set(rec) == {"v", "deleted", "leftovers", "usd", "window"}
    assert (rec["v"], rec["usd"], rec["leftovers"]) == (1, "unknown", left)
    assert rec["deleted"] == [{"kind": "rayservice", "name": RS}, {"kind": "configmap", "name": CODE}]
    assert rec["window"]["from"] == led.records()[0]["ts"] and rec["window"]["to"] >= rec["window"]["from"]


def test_a_hyperpod_receipt_has_gpu_hours_and_no_usd():
    st = LedgerState(header={"ts": now_ts(datetime.now(timezone.utc) - timedelta(hours=2))})
    r = teardown.receipt(st, [], gpus=1, hyperpod=True)
    assert r["usd"] == "unknown" and 1.99 <= r["gpu_hours"] <= 2.01
    assert teardown.receipt(st, [], gpus=4, hyperpod=True)["gpu_hours"] >= 7.99
    assert "gpu_hours" not in teardown.receipt(st, [])
    assert "gpu_hours" not in teardown.receipt(st, [], gpus=0, hyperpod=True)  # a CPU worker
    assert "gpu_hours" not in teardown.receipt(st, [], gpus=1)  # plain EKS


def test_the_receipt_counts_the_last_plans_worker_gpus_on_hyperpod():
    rs = {
        "spec": {
            "rayClusterConfig": {
                "workerGroupSpecs": [
                    {"template": {"spec": {"containers": [{"resources": {"requests": {"nvidia.com/gpu": "2"}}}]}}}
                ]
            }
        }
    }
    deploy = {
        "requests": [
            {"kind": "configmap", "action": "none", "request": {}},
            {"kind": "rayservice", "action": "create", "request": rs},
        ]
    }
    down = {"requests": [{"kind": "rayservice", "action": "delete", "request": {"kind": "rayservice", "name": RS}}]}
    hp = LedgerState(header={"hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/x"})
    assert teardown.receipt_args(deploy, {}, hp) == {"gpus": 2, "hyperpod": True}
    assert teardown.receipt_args(deploy, {}, LedgerState(header={})) == {"gpus": 2, "hyperpod": False}
    assert teardown.receipt_args(None, {"hyperpod_arn": "a"}, LedgerState()) == {"gpus": 0, "hyperpod": True}
    # a second down after a down-incomplete: plan.json holds the first down's plan; the ledger kept the count
    again = LedgerState(header={}, settings={teardown.GPUS_KEY: 2})
    assert teardown.receipt_args(down, {}, again) == {"gpus": 2, "hyperpod": False}
    assert teardown.receipt_args(down, {}, LedgerState(header={}))["gpus"] == 0


def test_the_receipt_event_detail_has_counts_only_and_the_schema_takes_it(gpubox_home):
    rec = {
        "deleted": [{"kind": "rayservice", "name": RS}],
        "usd": "unknown",
        "leftovers": [{"kind": "configmap", "name": "a"}, {"kind": "raycluster", "name": "b"}],
    }
    got = teardown.detail(rec)
    assert got == {"deleted": 1, "leftovers": 2, "billable": 1}
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("receipt", "succeeded", got)  # the event schema validates it (usd would be refused)
    assert read_events(state.events_path(DEP))[-1]["detail"] == got


def test_the_down_line_says_what_was_removed_and_left_and_prices_nothing(capsys):
    rec = {
        "v": 1,
        "deleted": [{"kind": "rayservice", "name": RS}],
        "usd": "unknown",
        "window": {},
        "leftovers": [{"kind": "configmap", "name": "gpubox-extra"}],
        "warnings": [teardown.ALREADY_DOWN],
    }
    _done(Globals(), EksView(), {"command": "down", "deployment": DEP, "target": "eks", "receipt": rec})
    out = capsys.readouterr().out.splitlines()
    assert (
        out[0]
        == f"{DEP} is down: 1 removed, 1 left. Cost: unknown (its pods ran on the cluster's nodes, which bill with the cluster)."
    )
    assert out[1:] == ["left: configmap gpubox-extra", f"warning already-down: {teardown.ALREADY_DOWN['message']}"]


def obj(labelled: bool = True, uid: str = "u1") -> dict:
    return {"metadata": {"uid": uid, "labels": {"gpubox/deployment": DEP} if labelled else {}}}


def test_only_a_labelled_object_with_the_ledgers_uid_is_ours(gpubox_home):
    led = ledger(("intent", "configmap", CODE), ("created", "configmap", CODE))
    res = led.replay().resources["configmap", CODE]
    res.ref = {"uid": "u1"}
    assert teardown.ours(obj(), DEP, res) and teardown.ours(obj(), DEP, None)
    assert not teardown.ours(obj(uid="u2"), DEP, res)  # recreated by someone else
    assert not teardown.ours(obj(labelled=False), DEP, res) and not teardown.ours(obj(labelled=False), DEP, None)
    other = {"metadata": {"uid": "u1", "labels": {"gpubox/deployment": "other-a1b2c3"}}}
    assert not teardown.ours(other, DEP, None)


def test_a_down_with_nothing_to_do_keeps_the_old_receipt_only_if_it_left_nothing():
    old = {"v": 1, "deleted": [], "leftovers": []}
    fresh = {"leftovers": []}
    assert teardown.settle(fresh, old, True) == {**old, "warnings": [teardown.ALREADY_DOWN]}
    assert teardown.settle(fresh, old, False) is None  # it deleted something
    assert teardown.settle(fresh, None, True) is None
    assert teardown.settle({"leftovers": [{"kind": "configmap", "name": "x"}]}, old, True) is None
    assert teardown.settle(fresh, {**old, "leftovers": [{"kind": "configmap", "name": "x"}]}, True) is None


def test_a_stranger_the_sweep_also_finds_is_listed_once():
    a, b = {"kind": "configmap", "name": "a"}, {"kind": "rayservice", "name": "b"}
    assert teardown.unique([a, b, dict(a)]) == [a, b]


def _obj(name: str, *, owner: str | None = None, cluster: str | None = None) -> dict:
    meta: dict = {"name": name, "labels": {"ray.io/cluster": cluster} if cluster else {}}
    if owner:
        meta["ownerReferences"] = [{"kind": "RayService", "uid": owner}]
    return {"metadata": meta}


def test_a_stranger_rayservices_own_clusters_and_pods_are_not_waited_on():
    """Review M4: a same-named RayService that isn't the ledger's (UID u-theirs) owns a RayCluster carrying gpubox's
    originated-from name; down waits on neither it nor its pods, but still on a cluster of no such owner."""
    theirs, left = _obj("c-theirs", owner="u-theirs"), _obj("c-ours", owner="u-gone")
    pods = [_obj("p1", cluster="c-theirs"), _obj("p2", cluster="c-ours")]
    assert teardown.ours_left([theirs, left], pods, "u-theirs") == [left, pods[1]]
    assert teardown.ours_left([theirs, left], pods, None) == [theirs, left, *pods]  # the ledger's own: all of it


def test_a_killed_applys_intent_holds_notfound_until_its_apply_can_no_longer_land():
    """Review M3: the ledger's last record for the RayService is an `intent` (a SIGKILLed apply's), so its NotFound
    counts only once LANDS_S has passed since; a `created` or `deleted` after it, or no record, waits nothing."""
    now = datetime(2026, 10, 23, 12, 0, 0, tzinfo=timezone.utc)
    rec = {"kind": "intent", "resource_kind": "rayservice", "name": "r", "ts": "2026-10-23T11:59:40.000Z"}
    assert teardown.lands_in([rec], "rayservice", "r", now) == teardown.LANDS_S - 20
    assert teardown.lands_in([{**rec, "ts": "2026-10-23T11:00:00.000Z"}], "rayservice", "r", now) == 0
    assert teardown.lands_in([rec, {**rec, "kind": "created"}], "rayservice", "r", now) == 0
    assert teardown.lands_in([rec], "configmap", "r", now) == 0
