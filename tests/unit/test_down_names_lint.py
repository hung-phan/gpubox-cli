"""Test 10.1-10 (R-X1, R176, R374): `down` deletes exactly this deployment's names. A ledger record for another
deployment, or for one whose ID merely starts with this one's, refuses the plan. A prefix lint would let the second
through, and the test proves it. Every request is built by the real renderers from a real ledger file."""

from pathlib import Path

import boto3
import pytest

from gpubox import ids, state, targets
from gpubox.config import UserConfig
from gpubox.consent import Approval
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker import names_lint, render
from gpubox.targets.sagemaker.aws import OperatorAws, Stack
from gpubox.targets.sagemaker.target import SageMakerTarget
from gpubox.targets.sagemaker.teardown import (
    STOP_BILLING,
    down,
    down_requests,
    same_deployment,
    slot,
)
from tests.unit.test_smoke_arming import session

DEP = "chat-a1b2c3"
SIBLING = f"{DEP}-x-d4e5f6"  # a valid ID that starts with chat-a1b2c3- (ids.py:13)
BUCKET = "gpubox-123456789012-us-east-1"
W = f"weights/fastino--gliner2-base-v1/{'f' * 40}/"
B = f"bundles/{'a' * 64}.tar.gz"
W2, B2 = f"weights/fastino--gliner2-base-v1/{'e' * 40}/", f"bundles/{'b' * 64}.tar.gz"  # blobs the ledger lacks
OWN = [
    ("model", f"gpubox-{DEP}-0a1b2c3d"),
    ("endpoint-config", f"gpubox-{DEP}-1b2c3d4e"),
    ("endpoint", f"gpubox-{DEP}"),
    ("inference-component", f"gpubox-{DEP}"),
    ("scalable-target", f"inference-component/gpubox-{DEP}"),
    ("scaling-policy", f"gpubox-{DEP}-tt"),
    ("scaling-policy", f"gpubox-{DEP}-wake"),
    ("alarm", f"gpubox-{DEP}-wake-alarm"),
    ("scheduled-action", f"gpubox-{DEP}-warm-until"),
    ("scheduled-action", f"gpubox-{DEP}-warm-until-2"),
]


def ledger(extra: list[tuple[str, str]], blobs: tuple[tuple[str, str, str], ...] = (), own=OWN) -> Ledger:
    """A real ledger file, written the way apply writes it: the header, this deployment's blobs and resources, then
    `extra` resource records and `blobs` (role, bucket, prefix) records."""
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    led.append("blob", bucket=BUCKET, prefix=W, content_hash="f" * 40, role="weights")
    led.append("blob", bucket=BUCKET, prefix=B, content_hash="a" * 64, role="bundle")
    for role, bucket, prefix in blobs:
        led.append("blob", bucket=bucket, prefix=prefix, content_hash="c" * 40, role=role)
    for kind, name in [*own, *extra]:
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name)
    return led


def lint(reqs):
    names_lint.check(reqs, DEP, account="123456789012", region="us-east-1")


def refused(reqs) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        lint(reqs)
    assert (e.value.cls, e.value.code) == ("preflight", "foreign-resource")
    return e.value


def test_an_engine_deployments_code_free_weights_pass(gpubox_home):
    """A vLLM or TEI deploy stages its revision under a prefix of its own, without the files an image runs as code
    (render.weights_prefix(code=False), R53): its down plan passes, as a Ray app's does. The T2 run of 2026-10-16:
    every TEI deployment's down refused foreign-resource on it, so no TEI deployment could be taken down."""
    engine = render.weights_prefix("fastino/gliner2-base-v1", "c" * 40, code=False)
    assert engine.endswith(f"{'c' * 40}{render.CODE_FREE}/")
    reqs = down_requests(ledger([], blobs=(("weights", BUCKET, engine),)).replay(), DEP)
    lint(reqs)
    assert f"s3://{BUCKET}/{engine}" in [r["name"] for r in reqs if r["kind"] == "weights"]


def test_a_deployments_own_down_plan_passes(gpubox_home):
    """R374: the two warm-window actions are exact names too, and their deletes are valid DeleteScheduledAction
    requests on this deployment's scalable target."""
    redeployed = (("weights", BUCKET, W2), ("bundle", BUCKET, B2))  # a redeploy's second weights prefix and bundle
    reqs = down_requests(ledger([], blobs=redeployed).replay(), DEP)
    lint(reqs)
    render.validate(reqs)  # against botocore's own service model, offline
    assert [r["kind"] for r in reqs].count("weights") == 2 and [r["kind"] for r in reqs].count("bundle") == 2
    assert names_lint.exact(DEP) == {
        ("endpoint", f"gpubox-{DEP}"),
        ("inference-component", f"gpubox-{DEP}"),
        ("scalable-target", f"inference-component/gpubox-{DEP}"),
        ("scaling-policy", f"gpubox-{DEP}-tt"),
        ("scaling-policy", f"gpubox-{DEP}-guard"),
        ("scaling-policy", f"gpubox-{DEP}-wake"),
        ("alarm", f"gpubox-{DEP}-wake-alarm"),
        ("scaling-policy", f"gpubox-{DEP}-idle"),  # the all-at-once scale-in at k > 1 (2026-10-23)
        ("alarm", f"gpubox-{DEP}-idle-alarm"),
        ("scheduled-action", f"gpubox-{DEP}-warm-until"),
        ("scheduled-action", f"gpubox-{DEP}-warm-until-2"),
        ("scheduled-action", f"gpubox-{DEP}-idle-from"),  # the hold's end at the idle tail (2026-10-17)
        ("log-group", f"/aws/sagemaker/Endpoints/gpubox-{DEP}"),
        ("log-group", f"/aws/sagemaker/InferenceComponents/gpubox-{DEP}"),
    }
    window = [r for r in reqs if r["kind"] == "scheduled-action"]
    assert [(r["api"], r["action"], r["request"]) for r in window] == [
        (
            "application-autoscaling:DeleteScheduledAction",
            "delete",
            {
                "ServiceNamespace": "sagemaker",
                "ScheduledActionName": name,
                "ResourceId": f"inference-component/gpubox-{DEP}",
                "ScalableDimension": render.DIM,
            },
        )
        for name in (f"gpubox-{DEP}-warm-until", f"gpubox-{DEP}-warm-until-2")
    ]


@pytest.mark.parametrize(
    "foreign",
    [
        ("endpoint", "gpubox-other-abc123"),  # another deployment
        ("model", f"gpubox-{SIBLING}"),  # a valid ID that starts with chat-a1b2c3- (ids.py:13)
        ("model", f"gpubox-{SIBLING}-0a1b2c3d"),  # the sibling's own Model
        ("endpoint-config", f"gpubox-{DEP}-1b2c3d4e5"),  # 9 hex: not a hash8
        ("endpoint", f"gpubox-{SIBLING}"),
        ("inference-component", f"gpubox-{SIBLING}"),
        ("scalable-target", f"inference-component/gpubox-{SIBLING}"),
        ("scaling-policy", f"gpubox-{SIBLING}-tt"),
        ("scaling-policy", f"gpubox-{DEP}-wake-alarm"),  # this deployment's alarm name, as another kind
        ("alarm", f"gpubox-{SIBLING}-wake-alarm"),
        ("scheduled-action", f"gpubox-{SIBLING}-warm-until"),
        ("log-group", "/aws/sagemaker/Endpoints/gpubox-other-abc123"),
        ("log-group", f"/aws/sagemaker/InferenceComponents/gpubox-{SIBLING}"),
        ("training-job", f"gpubox-{DEP}"),  # a job's name without its hash8 (M1c Task 10)
        ("training-job", f"gpubox-{SIBLING}-0a1b2c3d"),  # the sibling's own job
        ("notebook-instance", f"gpubox-{DEP}"),  # a kind this build never makes: refused, not a KeyError
        ("scheduled-action", 7),  # a name that isn't a string: refused, not an AttributeError
        ("scaling-policy", 7),
        # A blob planted as a resource record (gpubox records blobs as `blob` lines): refused as foreign, with the
        # ledger's fix, never "plan again", which would refuse the same way forever.
        ("bundle", f"s3://{BUCKET}/{B2}"),
        ("weights", f"s3://{BUCKET}/{W}"),
    ],
)
def test_a_foreign_record_refuses_the_plan(gpubox_home, foreign):
    err = refused(down_requests(ledger([foreign]).replay(), DEP))
    assert f"'{foreign[1]}'" in err.fix and f"'{DEP}'" in err.fix  # the fix names both, in literal quotes
    assert f"'~/.gpubox/deployments/{DEP}/ledger.ndjson'" in err.fix  # where the record is (HOME as ~)


def test_the_fix_shows_a_symlinked_home_as_tilde(tmp_path, monkeypatch):
    """HOME is often a symlink (/home/<user> -> /local/home/<user>): the fix still shows ~, never the home
    directory, and names the ledger where state keeps it (main's layout: deployments/<id>/ledger.ndjson)."""
    real = tmp_path / "real-home"
    real.mkdir()
    (tmp_path / "home").symlink_to(real)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    err = refused(down_requests(ledger([("endpoint", "gpubox-other-abc123")]).replay(), DEP))
    assert f"'~/.gpubox/deployments/{DEP}/ledger.ndjson'" in err.fix and str(tmp_path) not in err.fix
    assert state.ledger_path(DEP).relative_to(Path.home()) == Path(".gpubox", "deployments", DEP, "ledger.ndjson")


def test_the_refusal_escapes_the_foreign_name(gpubox_home):
    """A name from the ledger is shown through escape.shown: a bidi control can't reorder the line the human reads."""
    err = refused(down_requests(ledger([("endpoint", "gpubox-other\u202eabc123")]).replay(), DEP))
    assert "'gpubox-other\\u{202E}abc123'" in err.fix and "\u202e" not in err.fix + err.cause


def test_a_prefix_lint_would_have_let_the_sibling_through(gpubox_home):
    """D2: the sibling's Model passes the prefix rule (teardown.same_deployment, which only the sweep's foreign report
    uses: gpubox-<id> or gpubox-<id>-*), so a prefix lint would plan its delete. The real lint refuses it."""
    sibling_model = f"gpubox-{SIBLING}-0a1b2c3d"
    assert ids.is_id(SIBLING) and SIBLING.startswith(f"{DEP}-")
    reqs = down_requests(ledger([("model", sibling_model)]).replay(), DEP)
    sagemaker_names = [
        r["name"] for r in reqs if r["kind"] not in {"weights", "bundle", "log-group", "scalable-target"}
    ]
    assert sibling_model in sagemaker_names and all(same_deployment(DEP, n) for n in sagemaker_names)
    err = refused(reqs)
    assert f"'{sibling_model}'" in err.fix


@pytest.mark.parametrize(
    "blob",
    [
        ("weights", BUCKET, "weights/"),  # every model's weights
        ("weights", BUCKET, "weights/fastino--gliner2-base-v1/"),  # every revision of one model
        ("weights", BUCKET, f"weights/fastino--gliner2-base-v1/{'f' * 40}"),  # no slash: f*40 and f*40-anything
        ("bundle", BUCKET, "bundles/"),
        ("bundle", BUCKET, f"{B2}.partial"),  # not a whole bundle key
        ("weights", BUCKET, f"{W2}sub/"),  # not a whole weights prefix
        ("weights", BUCKET, f"weights/fastino--gliner2-base-v1/{'f' * 40}-nocode"),  # no slash
        ("weights", BUCKET, f"weights/fastino--gliner2-base-v1/{'f' * 40}-other/"),  # a suffix gpubox never stages
        ("bundle", BUCKET, f"leases/{B}/other-abc123"),  # another deployment's lease
        ("bundle", BUCKET, W2),  # a weights prefix recorded as a bundle
        ("weights", BUCKET, B2),  # a bundle recorded as weights (a prefix delete of every key it starts)
        ("weights", "gpubox-123456789012-us-west-2", W),  # gpubox's bucket in another region
        ("weights", "someone-elses-bucket", W),
        ("lease", BUCKET, B2),  # a blob role this build doesn't know: refused, not a ValueError from the sort
    ],
)
def test_a_blob_outside_this_deployments_own_blobs_refuses(gpubox_home, blob):
    refused(down_requests(ledger([], blobs=(blob,)).replay(), DEP))


def test_a_blob_with_another_deployments_lease_refuses(gpubox_home):
    """`down` deletes the request's lease first, before the shared-blob check: it must be this deployment's own."""
    reqs = down_requests(ledger([]).replay(), DEP)
    blob = next(r for r in reqs if r["kind"] == "bundle")
    blob["request"]["Lease"] = blob["request"]["Lease"].replace(DEP, "other-abc123")
    refused(reqs)


def _set(path: tuple, value):
    def edit(reqs: list[dict]) -> None:
        r = next(r for r in reqs if (r["kind"], r["name"]) == path[:2])
        target = r
        for key in path[2:-1]:
            target = target[key]
        target[path[-1]] = value

    return edit


@pytest.mark.parametrize(
    "edit",
    [
        _set(("weights", f"s3://{BUCKET}/{W}", "request", "Prefix"), "weights/"),  # the name stays, the delete widens
        _set(("bundle", f"s3://{BUCKET}/{B}", "request", "Bucket"), "someone-elses-bucket"),
        _set(("model", f"gpubox-{DEP}-0a1b2c3d", "request", "ModelName"), f"gpubox-{SIBLING}-0a1b2c3d"),
        _set(("alarm", f"gpubox-{DEP}-wake-alarm", "request", "AlarmNames"), [f"gpubox-{SIBLING}-wake-alarm"]),
        _set(
            ("scheduled-action", f"gpubox-{DEP}-warm-until", "request", "ResourceId"), f"inference-component/{SIBLING}"
        ),
        # An own name whose call is another API: apply runs `api`, so this would delete a foreign alarm.
        _set(("endpoint", f"gpubox-{DEP}", "api"), "cloudwatch:DeleteAlarms"),
        _set(("endpoint", f"gpubox-{DEP}", "request"), {"AlarmNames": ["gpubox-other-abc123-wake-alarm"]}),
        _set(("log-group", f"/aws/sagemaker/Endpoints/gpubox-{DEP}", "request", "EndpointName"), "gpubox-other-abc123"),
        _set(("endpoint", f"gpubox-{DEP}", "name"), [f"gpubox-{DEP}"]),  # not a string: refused, not a TypeError
    ],
)
def test_a_request_must_be_the_exact_delete_for_its_name(gpubox_home, edit):
    """A plan whose entry keeps an own name but whose request acts on something else (a changed plan document, which
    SageMakerTarget.teardown lints before the role step) is refused too: apply runs `api` with `request`."""
    reqs = down_requests(ledger([]).replay(), DEP)
    edit(reqs)
    refused(reqs)


def test_down_stops_the_wake_path_first_and_the_window_goes_once_the_ic_is_gone(gpubox_home):
    """R374 and M-11: down's first phase deletes the wake path, so nothing scales the IC up again. The warm window
    goes only once the IC and the endpoint are gone, before the scalable target: a down that stops in between never
    leaves a copy with no scale-in (a copy that traffic keeps warm is never released by target tracking alone)."""
    assert STOP_BILLING == ("alarm", "wake-policy")
    reqs = down_requests(ledger([]).replay(), DEP)
    first = [r["name"] for r in reqs if slot(r) in STOP_BILLING]
    assert first == [f"gpubox-{DEP}-wake-alarm", f"gpubox-{DEP}-wake"]
    kinds = [r["kind"] for r in reqs]
    window = [i for i, k in enumerate(kinds) if k == "scheduled-action"]
    assert [reqs[i]["name"] for i in window] == [f"gpubox-{DEP}-warm-until", f"gpubox-{DEP}-warm-until-2"]
    assert max(kinds.index("inference-component"), kinds.index("endpoint")) < min(window)
    assert max(window) < min(i for i, r in enumerate(reqs) if slot(r) in {"tt-policy", "scalable-target"})


def test_down_deletes_a_packed_deployments_idle_release_alarm_first(gpubox_home):
    """Fill the node's all-at-once scale-in (2026-10-23): its alarm goes in down's first phase with the wake alarm, so
    nothing sets copies once down starts; its policy goes with target tracking, before the scalable target."""
    pair = [("scaling-policy", f"gpubox-{DEP}-idle"), ("alarm", f"gpubox-{DEP}-idle-alarm")]
    reqs = down_requests(ledger(pair).replay(), DEP)
    lint(reqs)
    render.validate(reqs)
    first = [r["name"] for r in reqs if slot(r) in STOP_BILLING]
    assert first == [f"gpubox-{DEP}-wake-alarm", f"gpubox-{DEP}-idle-alarm", f"gpubox-{DEP}-wake"]  # alarms first
    names = [r["name"] for r in reqs]
    assert (
        names.index(f"gpubox-{DEP}")
        < names.index(f"gpubox-{DEP}-idle")
        < names.index(f"inference-component/gpubox-{DEP}")
    )


def _emitter() -> Emitter:
    return Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)


def test_down_deletes_the_window_in_its_delete_phase(gpubox_home):
    """M-11, in `down` itself: a ledger whose only live resources are the two window actions. A real boto3 session
    with no credentials (no stub, no network), so the first delete's read fails, and it fails in down-delete, with
    the IC (down-stop-billing has only the wake path, none here). The down's plan record carries the digest of the
    session policy its session was assumed with (M-7)."""
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    reqs = down_requests(ledger([], own=OWN[-2:]).replay(), DEP)
    assert [r["kind"] for r in reqs] == ["scheduled-action", "scheduled-action", "bundle", "weights"]
    plan = {
        "command": "down",
        "deployment": DEP,
        "account": "123456789012",
        "region": "us-east-1",
        "requests": reqs,
        "plan_hash": "0" * 64,
        "price_per_hour": "unknown",
    }
    stack = Stack(
        "gpubox",
        "arn:aws:iam::123456789012:role/gpubox",
        "arn:aws:iam::123456789012:role/gpubox-runtime",
        BUCKET,
        "0.7-draft",
    )
    aws = OperatorAws(boto3.Session(region_name="us-east-1"), "123456789012", "us-east-1", stack, as_operator=True)
    aws.session_policy = "d" * 64
    # The scheduled-action Describe (Task 16) is a real read: with no credentials it stops at signing, classified.
    with pytest.raises(GpuboxError) as e:
        down(plan, _emitter(), aws=aws)
    assert (e.value.cls, e.value.code) == ("teardown", "aws-unreachable") and e.value.emitted
    evs = read_events(state.events_path(DEP))
    assert [(x["phase"], x["status"]) for x in evs if x["phase"].startswith("down-")] == [
        ("down-stop-billing", "started"),
        ("down-stop-billing", "succeeded"),
        ("down-delete", "started"),
        ("down-delete", "failed"),
    ]
    downs = [r for r in Ledger(state.ledger_path(DEP)).records() if r["kind"] == "plan"]
    assert [(r["command"], r.get("session_policy")) for r in downs] == [("down", "d" * 64)]


def test_plan_down_runs_the_lint(gpubox_home):
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    ledger([("endpoint", "gpubox-other-abc123")])
    with pytest.raises(GpuboxError) as e:
        targets.make_plan("down", targets.config_for("down", DEP), UserConfig.load(), region="us-east-1")
    assert e.value.code == "foreign-resource"


def test_teardown_lints_the_plan_before_the_role_step(gpubox_home):
    """A down plan whose request was changed after the render is refused before the approval checks and the operator
    role: no consent event, no ledger record, no plan.json."""
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    led = ledger([])
    doc = targets.make_plan("down", targets.config_for("down", DEP), UserConfig.load(), region="us-east-1")
    ep = next(r for r in doc["requests"] if r["kind"] == "endpoint")
    ep.update(api="cloudwatch:DeleteAlarms", request={"AlarmNames": ["gpubox-other-abc123-wake-alarm"]})
    before = led.records()
    approval = Approval(DEP, str(doc["plan_hash"]), "fixture", "2026-10-13T00:00:00.000Z")
    with pytest.raises(GpuboxError) as e:
        SageMakerTarget().teardown(doc, approval, _emitter())
    assert (e.value.cls, e.value.code) == ("preflight", "foreign-resource")
    assert led.records() == before and not state.events_path(DEP).exists() and state.last_plan(DEP) is None


def test_down_runs_the_lint_itself(gpubox_home):
    """Defence in depth: `down()` lints its plan as it checks it is a down plan, so a caller that skips
    SageMakerTarget.teardown still can't delete a foreign name. Refused before it touches AWS, the ledger, plan.json
    or the index."""
    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": ""})
    led = ledger([])
    doc = targets.make_plan("down", targets.config_for("down", DEP), UserConfig.load(), region="us-east-1")
    alarm = next(r for r in doc["requests"] if r["kind"] == "alarm")
    alarm["request"] = {"AlarmNames": ["gpubox-other-abc123-wake-alarm"]}
    before = led.records()
    with pytest.raises(GpuboxError) as e:
        down(doc, _emitter(), aws=session())
    assert (e.value.cls, e.value.code) == ("preflight", "foreign-resource")
    assert led.records() == before and not state.events_path(DEP).exists() and state.last_plan(DEP) is None
    assert (state.get_deployment(DEP) or {}).get("state") == "serving"


def test_down_may_delete_exactly_one_whole_dataset_prefix():
    where = {"account": "123456789012", "region": "us-east-1"}
    key = f"datasets/{'a' * 64}/"
    names_lint.check([names_lint._blob("dataset", BUCKET, key, DEP)], DEP, **where)
    for bad in ("datasets/", key.rstrip("/"), f"{key}x/"):
        with pytest.raises(GpuboxError) as e:
            names_lint.check([names_lint._blob("dataset", BUCKET, bad, DEP)], DEP, **where)
        assert e.value.code == "foreign-resource"
