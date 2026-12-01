"""M1c Task 11b: deploy --from-run, a training run's output as one more source of a v 3 Ray app's one prefix (R15,
R19), behind its eval gate (R7, R9). From a real local ledger (seed_training) and a real boto3 session with no
credentials: every check before the run's S3 reads runs here, and those reads stop at signing (no stub, no fake
service). The listing, the eval read and the copy against S3 are Task 13's T2."""

import base64
import json

import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from gpubox import gate, state, targets
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.ship import model_dir
from gpubox.ship.bundle import MAX_FILES
from gpubox.targets.sagemaker import train
from tests.harness.helpers import seed_training
from tests.unit.test_train_apply import _offline

DEP = "tune-0a1b2c"
JOB, JOB2 = "gpubox-tune-0a1b2c-00000001", "gpubox-tune-0a1b2c-00000002"
SHA = "f" * 40
IMAGE = "ray-cpu@sha256:1"
PREFIX = train.output_prefix(DEP, JOB)
SETTING = {"image_uri": IMAGE, "shipped": [], "test_sha256": "a" * 64, "model": "org/base", "revision": SHA}
LISTED = [("eval.json", '"e0"'), ("model.bin", '"e1"')]


def _eval(tuned: float = 0.6) -> bytes:
    scored = [{"id": f"u{i}", "base": 0.5, "tuned": tuned} for i in range(60)]
    return json.dumps(
        {
            "v": 1,
            "metric": "accuracy",
            "higher_is_better": True,
            "complete": True,
            "test_sha256": "a" * 64,
            "units": scored,
        }
    ).encode()


def _output(body: bytes | None, listed=LISTED) -> train.RunSource:
    return train.run_output(JOB, PREFIX, listed, body, SETTING, engine_uri=IMAGE, shipped=[])


def test_skew_warns_on_another_image_or_another_pin():
    s = {"image_uri": "ray-cuda@sha256:1", "shipped": ["peft==0.21.2", "acc==1.0"]}
    w = train.skew_warnings(s, engine_uri="ray-cpu@sha256:2", shipped=["peft==0.21.3", "acc==1.0"])
    assert [x["code"] for x in w] == ["train-serve-skew", "train-serve-skew"]
    assert "peft trained 0.21.2, served 0.21.3" in w[1]["message"]
    assert train.skew_warnings(s, engine_uri="ray-cuda@sha256:1", shipped=list(s["shipped"])) == []


def test_a_downed_run_is_still_found_with_its_recorded_status(gpubox_home):
    seed_training(DEP, jobs=["gpubox-tune-0a1b2c-00000001"])
    led = Ledger(state.ledger_path(DEP))
    led.append("setting", key="job:gpubox-tune-0a1b2c-00000001", value={"status": "Completed", "billable_s": 61})
    led.append("deleted", resource_kind="training-job", name="gpubox-tune-0a1b2c-00000001")
    assert train.last_run(led.replay()) == ("gpubox-tune-0a1b2c-00000001", "Completed")
    led.append("intent", resource_kind="training-job", name=JOB2)  # a newer run, not ended: no status recorded
    assert train.last_run(led.replay()) == (JOB2, None)
    assert train.last_run(Ledger(state.ledger_path("other-0a1b2c")).replay()) == (None, None)


def test_a_job_made_again_after_a_refusal_is_the_newest_run(gpubox_home):
    """Final review 1: run A's CreateTrainingJob is refused (LedgeredWriter.create's intent, then deleted), run B is made, then
    A's inputs come back and A is made: A is the newest job, so status, stop and from-run read A, never B."""
    led = seed_training(DEP, jobs=[])
    arn = "arn:aws:sagemaker:us-east-1:123456789012:training-job/"
    led.append("intent", resource_kind="training-job", name=JOB)
    led.append("deleted", resource_kind="training-job", name=JOB)  # refused, and Describe said "not found"
    for job in (JOB2, JOB):
        led.append("intent", resource_kind="training-job", name=job)
        led.append("created", resource_kind="training-job", name=job, arn=arn + job)
    st = led.replay()
    assert (train.last_job(st), train.last_run(st)) == (JOB, (JOB, None))


def _downed(status: str = "Completed", account: str = "123456789012") -> Ledger:
    """DEP after `gpubox down`: its one job deleted, its run setting and the status down recorded (R16)."""
    led = seed_training(DEP, jobs=[JOB], account=account)
    led.append("setting", key=f"run:{JOB}", value=SETTING)
    led.append("setting", key=f"job:{JOB}", value={"status": status, "billable_s": 61})
    led.append("deleted", resource_kind="training-job", name=JOB)
    return led


def _source(aws=None, *, model: str = "org/base", revision: str = SHA) -> train.RunSource:
    return train.run_source(DEP, aws or _offline(), engine_uri=IMAGE, shipped=[], model=model, revision=revision)


def test_a_downed_completed_run_on_the_same_base_is_read_from_its_own_output_prefix(gpubox_home):
    """A run down kept (R16) still serves: no DescribeTrainingJob (its job is gone; down recorded how it ended), and
    the first AWS call lists exactly runs/<id>/<job>/output/model/, where it stops offline."""
    _downed()
    aws = _offline()
    listed: list[dict] = []
    aws.session.events.register("provide-client-params.s3.ListObjectsV2", lambda params, **_: listed.append(params))
    aws.session.events.register("provide-client-params.sagemaker", lambda **_: listed.append({"sagemaker": 1}))
    with pytest.raises(NoCredentialsError):
        _source(aws)
    assert [(x.get("Bucket"), x.get("Prefix")) for x in listed] == [(aws.stack.bucket, PREFIX)]


@pytest.mark.parametrize(("status", "code"), [("Failed", "run-failed"), ("InProgress", "run-not-done")])
def test_a_run_that_did_not_end_with_its_output_is_refused_naming_its_job(gpubox_home, status, code):
    led = _downed()
    led.append("intent", resource_kind="training-job", name=JOB2)  # a newer run, gone since...
    led.append("setting", key=f"job:{JOB2}", value={"status": status})  # ...with the status down recorded
    led.append("deleted", resource_kind="training-job", name=JOB2)
    with pytest.raises(GpuboxError) as e:
        _source()
    assert e.value.code == code and JOB2 in e.value.cause, e.value.to_dict()  # never JOB's output in its place


def test_a_newer_run_aws_refused_leaves_the_last_made_run_to_serve(gpubox_home):
    """Final review 4: a newer run whose CreateTrainingJob was refused (LedgeredWriter.create's intent, then deleted, and no
    status recorded) never existed, so the last run is still JOB, read from its own output prefix."""
    led = _downed()
    led.append("intent", resource_kind="training-job", name=JOB2)
    led.append("deleted", resource_kind="training-job", name=JOB2)
    aws = _offline()
    listed: list[dict] = []
    aws.session.events.register("provide-client-params.s3.ListObjectsV2", lambda params, **_: listed.append(params))
    with pytest.raises(NoCredentialsError):
        _source(aws)
    assert [x.get("Prefix") for x in listed] == [PREFIX]


def test_a_run_of_another_base_or_another_place_or_none_is_refused(gpubox_home):
    with pytest.raises(GpuboxError) as e:
        _source()
    assert e.value.code == "run-not-found"  # no ledger: not a run on this machine
    seed_training(DEP, jobs=[])
    with pytest.raises(GpuboxError) as e:
        _source()
    assert e.value.code == "run-not-done" and "no training job" in e.value.cause
    state.ledger_path(DEP).unlink()
    _downed(account="222222222222")
    with pytest.raises(GpuboxError) as e:
        _source()
    assert e.value.code == "run-elsewhere"
    state.ledger_path(DEP).unlink()
    _downed()
    for model, revision in (("org/other", SHA), ("org/base", "e" * 40), ("", "")):
        with pytest.raises(GpuboxError) as e:
            _source(model=model, revision=revision)
        assert e.value.code == "from-run-base-mismatch" and JOB in e.value.cause, (model, revision)
        assert f"org/base@{SHA[:12]}" in e.value.cause and SHA in e.value.fix


def test_the_output_is_gated_always_and_fails_closed_without_an_eval():
    """Every from-run render has a gate: no eval.json in the output is `missing`, never None (gate.passed(None) is
    True), and the gate names the job whose output and eval it is. Each file keeps the ETag it was listed with."""
    missing = _output(None)
    assert (missing.gate["verdict"], missing.gate["job"]) == ("missing", JOB) and not gate.passed(missing.gate)
    assert missing.files == tuple(LISTED) and missing.prefix == PREFIX and missing.warnings == ()
    passed = _output(_eval())
    assert gate.passed(passed.gate) and gate.line(passed.gate).startswith(f"passed for {JOB}: accuracy base 0.5")
    assert gate.line(missing.gate) == f"missing for {JOB}: the run wrote no eval.json"


def test_an_empty_or_purged_output_or_one_too_large_is_refused():
    with pytest.raises(GpuboxError) as e:
        _output(None, listed=[])
    assert e.value.code == "run-empty" and JOB in e.value.cause and "--purge" in e.value.cause
    assert "from_run" in e.value.fix
    for listed in ([("x" * 2000, '"e"')], [(f"f{i}.bin", '"e"') for i in range(MAX_FILES + 1)]):
        with pytest.raises(GpuboxError) as e:
            _output(None, listed=listed)
        assert e.value.code == "run-too-large" and JOB in e.value.cause
        assert e.value.fix.startswith("write fewer, larger files from train.py") and "repo" not in e.value.fix


def test_a_run_output_name_that_could_leave_gpubox_run_is_refused():
    """Fix round 1: the names are S3 keys under the run's prefix, and each becomes <prefix>gpubox-run/<name> in the
    serving app's one prefix, so a name with an empty, `.` or `..` part, a leading `/` or a backslash is refused."""
    for bad in ("../deployment.py", "/abs", "", "./x/../../gpubox-manifest.json", "a\\b", "a//b", "x/./y", "x/"):
        with pytest.raises(GpuboxError) as e:
            _output(None, listed=[("model.bin", '"e1"'), (bad, '"e"')])
        assert e.value.code == "run-bad-name" and JOB in e.value.cause, bad
    assert _output(None, listed=[("ckpt/sub/model.bin", '"e1"')]).files == (("ckpt/sub/model.bin", '"e1"'),)


def test_s3_refusing_a_run_read_or_copy_at_its_pinned_etag_says_to_plan_again():
    """Fix round 1: a 412 (the object isn't the ETag gpubox listed) on the eval read or the copy is run-changed, and a
    403 or 404 on the copy's HeadObject (a purge between plan and apply) is run-gone; anything else is the caller's
    usual mapping (None). The errors are botocore's own ClientError values."""

    def err(code: str, op: str) -> ClientError:
        return ClientError({"Error": {"Code": code, "Message": "m"}}, op)

    for code, op in (
        ("412", "HeadObject"),
        ("PreconditionFailed", "CopyObject"),
        ("PreconditionFailed", "GetObject"),
        ("PreconditionFailed", "UploadPartCopy"),
    ):
        g = model_dir.run_error(err(code, op), "ship")
        assert g is not None and (g.cls, g.code, g.fix) == ("ship", "run-changed", model_dir.RUN_CHANGED_FIX), op
    assert model_dir.RUN_CHANGED_FIX == "the run's output changed while gpubox read it: plan again"
    for code in ("403", "404", "AccessDenied", "NoSuchKey", "NotFound"):
        g = model_dir.run_error(err(code, "HeadObject"), "preflight")
        assert g is not None and (g.cls, g.code) == ("preflight", "run-gone"), code
        assert g.fix == (
            "plan again (the run's output is gone if it was purged); if it fails again, check the "
            "gpubox role can read runs/<id>/ (gpubox bootstrap status)"
        )  # a real IAM 403 isn't a purge
    for code, op in (("404", "CopyObject"), ("AccessDenied", "GetObject"), ("SlowDown", "HeadObject")):
        assert model_dir.run_error(err(code, op), "ship") is None, (code, op)


def test_a_from_run_plan_carries_its_gate_through_finish(gpubox_home, tmp_path):
    """plan_deploy's step after its reads passes the run's gate on (finish(..., gate=)): the plan has it, hashed, and a
    missing one doesn't pass, so only "deploy anyway" typed in gpubox approve applies it."""
    from gpubox.config import UserConfig
    from gpubox.contracts.select import Selection
    from gpubox.engines.planners import engine_render
    from gpubox.plan import build_plan
    from gpubox.targets.base import PlanContext
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker import render
    from gpubox.targets.sagemaker.target import Picked, finish
    from tests.unit.test_plan_engine_lines import CAT, ENCODER, cfg, files
    from tests.unit.test_render_engines import engine_inputs

    sel = Selection("embeddings", "tei", "cpu", "why", "tag", pooling="cls")
    app, repo = cfg(), files(ENCODER)
    eng = engine_render(sel, app, repo, instance="ml.c6i.xlarge", weights_bytes=133_000_000)
    reqs = render.deploy_requests(
        engine_inputs("tei", "ml.c6i.xlarge", env=eng.env, ic=eng.ic, startup_s=eng.startup_s, target=eng.target)
    )
    smoke = {"body_base64": base64.b64encode(CAT.filled("embed.json")).decode(), "content_type": "application/json"}
    p = DeployPrepared(sel, repo, tmp_path, smoke, None, [("config.json", 1)], 1)
    ctx = PlanContext("deploy", app, UserConfig(), "us-east-1", None)
    tp = finish(ctx, p, eng, reqs, {"region": "us-east-1"}, Picked("ml.c6i.xlarge", gate=_output(None).gate))
    assert tp.gate == _output(None).gate
    assert finish(ctx, p, eng, reqs, {"region": "us-east-1"}, Picked("ml.c6i.xlarge")).gate is None
    doc = build_plan(command="deploy", app=app, revision_sha="r", tp=tp)
    assert doc["gate"]["verdict"] == "missing" and not gate.passed(doc["gate"])


def test_an_eval_json_changed_after_filing_is_plan_changed_at_the_approved_render(gpubox_home):
    """aws.approve_operator renders the approved plan once more (fresh_check) and its gate with it: the run's
    eval.json rewritten since the filing gives another verdict, so another hash, and nothing is applied."""
    from gpubox.consent import Approval
    from gpubox.targets.base import ApprovalCheck
    from gpubox.targets.sagemaker.aws import fresh_check
    from tests.harness.stand_in import PlannedTarget, file_plan

    (gpubox_home / ".gpubox").mkdir(exist_ok=True)
    t = PlannedTarget(gate=_output(_eval()).gate)
    targets.register(t)
    try:
        rec = file_plan()
        check = ApprovalCheck(
            rec["plan"], Approval(rec["plan"]["deployment"], rec["plan"]["plan_hash"], "fixture", "t")
        )
        assert fresh_check(check)["gate"]["verdict"] == "passed"  # the same eval: the same plan
        t.fields["gate"] = _output(_eval(tuned=0.4)).gate
        with pytest.raises(GpuboxError) as e:
            fresh_check(check)
    finally:
        targets.unregister("sagemaker")
    assert e.value.code == "plan-changed", e.value.to_dict()


def test_with_from_run_replaces_a_line_whatever_present_says():
    """Final review: the one-line replace comes first, so a `from_run = ""` line is replaced, never doubled."""
    from gpubox.cli.lifecycle import _with_from_run

    text = 'from_run = ""\n[invoke]\nx = 1\n'
    assert _with_from_run(text, DEP, False) == f'from_run = "{DEP}"\n[invoke]\nx = 1\n'
    assert _with_from_run("[invoke]\n", DEP, False) == f'from_run = "{DEP}"\n[invoke]\n'
    assert _with_from_run("from_run = 'x'\n", DEP, True) is None  # another form: the caller rewrites the file
