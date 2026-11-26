"""The train apply (M1c Task 8): the approved run's blobs, its data and its job. Offline: real local files, a real
ledger under a private HOME, and a real boto3 session with no credentials, so every AWS call stops at signing (no
stub, no fake service). The real CreateTrainingJob is Task 13's T2."""

import copy

import boto3
import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from gpubox import instances, state
from gpubox.config import TargetName
from gpubox.consent import Approval
from gpubox.errors import GpuboxError
from gpubox.events import WEIGHTS_SKIPPED, Emitter, read_events
from gpubox.ledger import Ledger
from gpubox.phases import Phases
from gpubox.plan import SHARED_BLOBS, build_plan, plan_hash
from gpubox.ship import dataset, weights
from gpubox.targets.base import TargetPlan
from gpubox.targets.sagemaker import train
from gpubox.targets.sagemaker.aws import OperatorAws
from gpubox.targets.sagemaker.writer import LedgeredWriter
from tests.harness.helpers import TRAIN_IMAGE, TRAIN_PLAN, echo_data
from tests.unit.test_train_render import CFG, STACK, app_dir, ctx, with_train

ACCOUNT = "123456789012"


def _offline() -> OperatorAws:
    return OperatorAws(boto3.Session(region_name="us-east-1"), ACCOUNT, "us-east-1", STACK, as_operator=True)


def _emitter(dep: str = CFG.deployment) -> Emitter:
    return Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)


def _plan(app, cfg=CFG) -> dict:
    """The train plan of the app dir `app`, from the real render (prepare, requests), as plan_train finishes it."""
    p = train.prepare(ctx(cfg))
    reqs = train.requests(cfg, p, bucket=STACK.bucket, role_arn=STACK.train_role_arn)
    tp = TargetPlan(
        target_fields={"account": ACCOUNT, "region": "us-east-1"},
        requests=reqs,
        instance_type=p.instance,
        price_per_hour=instances.price(p.instance, "us-east-1", training=True),
        idle_tail="unknown",
    )
    return build_plan(command="train", app=cfg, revision_sha="", tp=tp, app_dir=app)


def test_a_data_edit_after_approval_is_plan_changed_before_upload(tmp_path):
    echo_data(tmp_path / "data")
    ds, _ = dataset.scan(tmp_path / "data", "test.jsonl")
    q = train.dataset_entry(CFG, ds, bucket="b")["request"]
    assert train.check_dataset(q, tmp_path)[0].digest == ds.digest
    (tmp_path / "data" / "train.jsonl").write_text('{"id": "new"}\n')
    with pytest.raises(GpuboxError) as e:
        train.check_dataset(q, tmp_path)
    assert e.value.code == "plan-changed" and "data/" in e.value.cause
    assert e.value.fix == "plan again and approve the new plan"


def test_the_run_setting_records_what_parity_and_the_gate_read():
    s = train.run_setting(TRAIN_PLAN)  # test_card_view.py's canned plan, now in tests/harness/helpers.py
    assert set(s) == {"image_uri", "shipped", "test_sha256", "instance_type", "model", "revision"}
    assert s["test_sha256"] == "a" * 64
    assert (s["image_uri"], s["shipped"], s["instance_type"], s["model"], s["revision"]) == (
        TRAIN_IMAGE,
        [],
        "ml.c5.xlarge",
        "",
        "",
    )
    deps = {**TRAIN_PLAN, "deps": {"shipped": ["peft==0.21.2"]}}  # prepare.deps_doc's list, as from_run compares it
    assert train.run_setting(deps)["shipped"] == ["peft==0.21.2"]


def test_the_dataset_hashes_its_test_file_but_not_whether_it_was_staged(gpubox_home, tmp_path):
    """The dataset is a shared blob (plan.SHARED_BLOBS): a render that finds it staged (`none`) has the plan's hash.
    Which file is the held-out test and its sha256 are in the hashed request, so an edit of [train] test after the
    approval makes the approving process's fresh render another plan (plan-changed)."""
    app = app_dir(tmp_path)
    (app / "data" / "other.jsonl").write_text('{"id": "o1", "x": 1000}\n')
    doc = _plan(app)
    assert "dataset" in SHARED_BLOBS
    staged = copy.deepcopy(doc)
    next(r for r in staged["requests"] if r["kind"] == "dataset")["action"] = "none"
    assert plan_hash(staged) == doc["plan_hash"]
    for key, value in (("Test", "other.jsonl"), ("TestSha256", "0" * 64)):
        edited = copy.deepcopy(doc)
        next(r for r in edited["requests"] if r["kind"] == "dataset")["request"][key] = value
        assert plan_hash(edited) != doc["plan_hash"], key
    retest = _plan(app, with_train(test="other.jsonl"))
    before, after = (next(r for r in d["requests"] if r["kind"] == "dataset")["request"] for d in (doc, retest))
    assert before["Digest"] == after["Digest"]  # the same files: only which one is the test differs
    assert (after["Test"], after["TestSha256"]) != (before["Test"], before["TestSha256"])
    assert retest["plan_hash"] != doc["plan_hash"]


def test_a_train_failure_names_train_run_never_deploy(gpubox_home):
    """A train apply's ship and preflight failures (a refused S3 write, an AccessDenied in any of its phases) say to
    run gpubox train run again, never to deploy (phases.FIX's words): what train.run sets as on_failure."""
    ph = Phases(_emitter())
    ph.on_failure = train.train_fix  # what run() sets
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "CreateTrainingJob")
    slow = ClientError({"Error": {"Code": "SlowDown", "Message": "slow down"}}, "PutObject")
    for phase, e in (
        ("stage-dataset", slow),
        ("stage-dataset", denied),
        ("create-training-job", denied),
        ("stage-weights", slow),
        ("bundle", denied),
    ):
        with pytest.raises(GpuboxError) as raised, ph.run(phase):
            raise e
        assert "deploy" not in raised.value.fix and "gpubox train run again" in raised.value.fix, phase
    assert "deploy" not in read_events(state.events_path(CFG.deployment))[-1]["error"]["fix"]  # in the event too
    other = GpuboxError("preflight", "plan-changed", "x", "plan again and approve the new plan")
    assert train.train_fix(other).fix == "plan again and approve the new plan"  # its own words stay
    hub = train.train_fix(GpuboxError("ship", "hub-mismatch", "x", weights.MISMATCH_FIX)).fix  # stage-weights' own
    assert "deploy" not in hub and "gpubox train run" in hub and "gpubox down" in hub


def test_the_apply_writes_nothing_before_consent(gpubox_home, tmp_path):
    """TrainingTarget.apply checks the approval (aws.approve_operator) before any write: an approval of another
    plan is plan-changed with no ledger, no plan.json and nothing uploaded; a plan it can't run is refused first."""
    app = app_dir(tmp_path)
    doc = _plan(app)
    other = Approval(doc["deployment"], "0" * 64, "fixture", "2026-10-19T00:00:00Z")
    with pytest.raises(GpuboxError) as e:
        train.TrainingTarget().apply(doc, other, _emitter())
    assert e.value.code == "plan-changed"
    assert not state.ledger_path(doc["deployment"]).exists() and not state.plan_path(doc["deployment"]).exists()
    assert [(ev["phase"], ev["status"]) for ev in read_events(state.events_path(doc["deployment"]))] == [
        ("consent", "failed")
    ]
    with pytest.raises(GpuboxError) as e:
        train.TrainingTarget().apply({**doc, "command": "start"}, other, _emitter())
    assert e.value.code == "not-for-training"
    with pytest.raises(GpuboxError) as e:  # a stop (Task 9) is the target's too: its approval is checked first
        train.TrainingTarget().apply({**doc, "command": "stop"}, other, _emitter())
    assert e.value.code == "plan-changed" and not state.ledger_path(doc["deployment"]).exists()


def test_the_job_is_recorded_as_an_intent_before_its_create_and_created_with_its_arn(gpubox_home, tmp_path):
    """The ledger contract: `intent` before CreateTrainingJob (a create that never got out leaves it, so status and
    down look for the job), then `created` with the TrainingJobArn (writer.ARN_KEYS) once AWS answers."""
    doc = _plan(app_dir(tmp_path))
    job = next(r for r in doc["requests"] if r["kind"] == "training-job")
    led = Ledger(state.ledger_path(doc["deployment"]))
    led.append(
        "header",
        deployment=doc["deployment"],
        target=TargetName.SAGEMAKER_TRAINING,
        account=ACCOUNT,
        region="us-east-1",
        plan_hash=doc["plan_hash"],
        command="train",
    )
    with pytest.raises(NoCredentialsError):
        LedgeredWriter(_offline(), led).create(job)
    assert led.replay().resources["training-job", job["name"]].status == "intent"
    arn = f"arn:aws:sagemaker:us-east-1:{ACCOUNT}:training-job/{job['name']}"
    # DescribeTrainingJob's answer
    LedgeredWriter(None, led).adopt(job, {"TrainingJobName": job["name"], "TrainingJobArn": arn})
    res = led.replay().resources["training-job", job["name"]]
    assert (res.status, res.ref) == ("created", {"arn": arn})


def test_the_run_records_its_plan_then_stages_in_the_flow_s_order(gpubox_home, tmp_path):
    """train.run up to the first AWS call: the ledger's header (target sagemaker-training), plan.json and the index
    state, then stage-weights (no model: skipped) and the code prefix, whose lease write is the first call. Nothing
    reaches the data or the job: no dataset blob, no run setting, no job in the ledger."""
    app = app_dir(tmp_path)
    doc = _plan(app)
    dep = doc["deployment"]
    with pytest.raises(GpuboxError) as e:
        train.run(doc, _emitter(), aws=_offline(), app_dir=app)
    assert e.value.cls == "ship"
    st = Ledger(state.ledger_path(dep)).replay()
    assert st.header is not None and (st.header["target"], st.header["plan_hash"]) == (
        TargetName.SAGEMAKER_TRAINING,
        doc["plan_hash"],
    )
    assert [b["role"] for b in st.blobs] == ["model-dir"] and st.resources == {}
    assert not [k for k in st.settings if str(k).startswith("run:")]
    assert state.last_plan(dep) == doc and (state.get_deployment(dep) or {})["state"] == "training"
    evs = read_events(state.events_path(dep))
    assert [(ev["phase"], ev["status"]) for ev in evs] == [
        ("stage-weights", "started"),
        ("stage-weights", "succeeded"),
        ("bundle", "started"),
        ("bundle", "failed"),
    ]
    assert evs[1]["detail"] == {"skipped": WEIGHTS_SKIPPED}
