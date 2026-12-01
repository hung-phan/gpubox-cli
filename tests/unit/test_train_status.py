"""M1c Task 9: a training run's status, logs and stop, from a real local index and ledger (seed_training). Every AWS
read (DescribeTrainingJob, the eval's GetObject, StopTrainingJob) is Task 13's T2: here status answers from the
describe it was given (train.answer), and the stop runs up to its first call."""

import json

import pytest

from gpubox import consent, state, targets
from gpubox.card.view import ConsentView
from gpubox.cli.base import Globals
from gpubox.cli.lifecycle import _done
from gpubox.cli.observe import _print_status
from gpubox.config import TargetName, UserConfig
from gpubox.errors import GpuboxError
from gpubox.events import read_events, validate_doc
from gpubox.ledger import Ledger
from gpubox.plan import build_plan
from gpubox.targets.base import PlanContext
from gpubox.targets.sagemaker import receipt, train
from gpubox.targets.sagemaker.view import SageMakerView
from tests.harness.helpers import PRICE, TRAIN_PLAN, seed_training
from tests.unit.test_train_apply import _emitter, _offline

DEP = "tune-0a1b2c"
JOB = "gpubox-tune-0a1b2c-00000001"
ARN = f"arn:aws:sagemaker:us-east-1:123456789012:training-job/{JOB}"


@pytest.mark.parametrize(
    ("status", "state"),
    [
        ("InProgress", "training"),
        ("Stopping", "training"),
        ("Completed", "trained"),
        ("Stopped", "stopped"),
        ("Failed", "failed"),
        ("Deleting", "updating"),
    ],
)
def test_job_states(status, state):
    got, fix = train.job_state({"TrainingJobStatus": status, "FailureReason": "AlgorithmError: oops arn:aws:x"})
    assert got == state and (fix is None) == (status != "Failed")
    if fix:
        assert "arn:aws" not in fix and "gpubox logs" in fix  # scrubbed, and where to look


def test_the_last_job_is_the_newest_live_one(gpubox_home):
    seed_training(DEP, jobs=["gpubox-tune-0a1b2c-00000001", "gpubox-tune-0a1b2c-00000002"])
    led = Ledger(state.ledger_path(DEP))
    assert train.last_job(led.replay()) == "gpubox-tune-0a1b2c-00000002"
    led.append("deleted", resource_kind="training-job", name="gpubox-tune-0a1b2c-00000002")
    assert train.last_job(led.replay()) == "gpubox-tune-0a1b2c-00000001"


def _stop_ctx() -> PlanContext:
    return PlanContext(
        command="stop",
        app=train.TrainingTarget().config_for("stop", DEP),
        user=UserConfig(),
        region="us-east-1",
        detection=None,
    )


def test_a_stop_plan_names_the_running_job_from_the_ledger_alone(gpubox_home):
    seed_training(DEP, jobs=["gpubox-tune-0a1b2c-00000001"])
    ctx = PlanContext(
        command="stop",
        app=train.TrainingTarget().config_for("stop", DEP),
        user=UserConfig(),
        region="us-east-1",
        detection=None,
    )
    tp = train.plan_stop(ctx)  # no AWS call: the ledger alone, like plan_down
    assert [(r["kind"], r["name"], r["action"], r["api"]) for r in tp.requests] == [
        ("training-job", "gpubox-tune-0a1b2c-00000001", "update", "sagemaker:StopTrainingJob")
    ]
    assert tp.target_fields == {"account": "123456789012", "region": "us-east-1"}
    assert train.TrainingTarget().plan(ctx) == tp  # the sagemaker-training target routes stop to it (R11: a plan)


@pytest.mark.parametrize(("jobs", "indexed"), [([], "training"), (["gpubox-tune-0a1b2c-00000001"], "trained")])
def test_no_live_or_a_finished_job_is_not_running(gpubox_home, jobs, indexed):
    seed_training(DEP, jobs=jobs, state=indexed)
    with pytest.raises(GpuboxError) as e:
        train.plan_stop(
            PlanContext(
                command="stop",
                app=train.TrainingTarget().config_for("stop", DEP),
                user=UserConfig(),
                region="us-east-1",
                detection=None,
            )
        )
    assert e.value.code == "not-running"


def test_a_refused_create_is_failed_and_a_down_incomplete_run_stays_down_incomplete(gpubox_home):
    seed_training(DEP, jobs=["gpubox-tune-0a1b2c-00000001"])
    Ledger(state.ledger_path(DEP)).append("deleted", resource_kind="training-job", name="gpubox-tune-0a1b2c-00000001")
    doc = train.status(DEP)  # no live job: no AWS call
    assert doc["state"] == "failed" and "gpubox events" in doc["fix"]
    state.update_deployment(DEP, state="down-incomplete")
    assert train.status(DEP)["state"] == "down-incomplete" == (state.get_deployment(DEP) or {})["state"]
    assert "fix" not in train.status(DEP)  # the no-job fix isn't the way out: gpubox down again is
    # the CLI's route: the index names the target
    validate_doc("status", targets.get(TargetName.SAGEMAKER_TRAINING).status(DEP))


def test_a_training_status_doc_validates():
    validate_doc(
        "status",
        {
            "v": 1,
            "deployment": "tune-0a1b2c",
            "target": "sagemaker-training",
            "state": "trained",
            "job": {"status": "Completed", "billable_s": 61, "usd": 0.0035},
            "gate": {"verdict": "passed"},
        },
    )


def test_a_job_whose_create_reply_was_lost_is_adopted_as_the_run(gpubox_home):
    """CreateTrainingJob made the job but its reply never came (the apply recorded only the intent): the job that
    DescribeTrainingJob finds is the run, recorded `created` with its ARN (LedgeredWriter.adopt), so status, stop and down
    treat it as made."""
    led = seed_training(DEP, jobs=[])
    led.append("intent", resource_kind="training-job", name=JOB)
    d = {
        "TrainingJobName": JOB,
        "TrainingJobArn": ARN,
        "TrainingJobStatus": "InProgress",
        "SecondaryStatus": "Training",
        "EnableManagedSpotTraining": True,
    }
    doc = train.answer(DEP, d)
    assert doc["state"] == "training" == (state.get_deployment(DEP) or {})["state"]
    assert doc["job"] == {
        "name": JOB,
        "status": "InProgress",
        "secondary_status": "Training",
        "training_s": None,
        "billable_s": None,
        "usd": None,
        "spot": True,
    }
    res = led.replay().resources["training-job", JOB]
    assert (res.status, res.ref) == ("created", {"arn": ARN})
    validate_doc("status", doc)


def test_status_answers_a_new_a_deleted_and_a_busy_run_with_no_write(gpubox_home):
    """No ledger: initialized; a run `down` removed: its receipt; while an apply holds the lock (here a train run's
    create in flight): busy_state, and neither the intent nor the index is touched (the apply records them)."""
    state.put_deployment(DEP, {"target": TargetName.SAGEMAKER_TRAINING, "state": "initialized", "app_dir": ""})
    assert train.status(DEP) == {
        "v": 1,
        "deployment": DEP,
        "target": TargetName.SAGEMAKER_TRAINING,
        "state": "initialized",
    }
    led = seed_training(DEP, jobs=[], state="training")
    led.append("intent", resource_kind="training-job", name=JOB)
    with consent.ApplyLock(DEP):
        doc = train.answer(DEP, {"TrainingJobName": JOB, "TrainingJobArn": ARN, "TrainingJobStatus": "InProgress"})
    assert doc["state"] == "updating" and led.replay().resources["training-job", JOB].status == "intent"
    state.atomic_write_json(state.receipt_path(DEP), {"v": 1, "deleted": []})
    state.update_deployment(DEP, state="deleted")
    assert train.status(DEP)["receipt"] == {"v": 1, "deleted": []}  # no AWS call: the job is still live here


def _eval(units: int = 60) -> bytes:
    scored = [{"id": f"u{i}", "base": 0.5, "tuned": 0.6} for i in range(units)]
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


def test_a_finished_run_reports_its_billed_seconds_its_cost_and_its_eval_gate(gpubox_home, capsys):
    """Completed: the seconds SageMaker billed at the approved rate (the train plan's, in plan.json) and the gate on
    the run's eval.json against the test file the run was planned with (its run:<job> setting). The status line
    gives counts and means, never a unit."""
    led = seed_training(DEP, jobs=[JOB])
    led.append("setting", key=f"run:{JOB}", value={"test_sha256": "a" * 64})
    state.atomic_write_json(state.plan_path(DEP), TRAIN_PLAN)
    d = {
        "TrainingJobName": JOB,
        "TrainingJobStatus": "Completed",
        "SecondaryStatus": "Completed",
        "TrainingTimeInSeconds": 61,
        "BillableTimeInSeconds": 61,
        "EnableManagedSpotTraining": False,
    }
    doc = train.answer(DEP, d, _eval())
    assert (doc["state"], doc["instance_type"], doc["price_per_hour"]) == ("trained", "ml.c5.xlarge", PRICE)
    assert doc["job"]["usd"] == receipt.job_usd(61, PRICE["usd"], 30, 61) == 0.0036  # trial 19: the volume too
    assert doc["gate"]["verdict"] == "passed" and "units" not in doc["gate"] and "fix" not in doc
    validate_doc("status", doc)
    assert (state.get_deployment(DEP) or {})["state"] == "trained"
    assert train.answer(DEP, d, None)["gate"]["verdict"] == "missing"  # the run wrote no eval.json
    _print_status(Globals(), doc)
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [f"{DEP}: trained", f"job {JOB}: Completed (Completed), 61 s trained, 61 s billed ($0.0036)"]
    assert lines[2].startswith("eval gate: passed: accuracy base 0.5 -> tuned 0.6 (n=60 units") and len(lines) == 3
    running = {**doc, "state": "training", "job": {"status": "InProgress", "secondary_status": "Training"}}
    _print_status(Globals(), {k: v for k, v in running.items() if k != "gate"})
    assert capsys.readouterr().out.splitlines()[1:] == ["job: InProgress (Training)"]  # nothing billed yet to show


def test_a_stop_card_shows_no_new_job(gpubox_home):
    """The stop's one request names the job it stops: the card shows no training job, image or network of its own
    (those are a train plan's), and its cost line is the approved rate."""
    seed_training(DEP, jobs=[JOB])
    state.atomic_write_json(state.plan_path(DEP), TRAIN_PLAN)
    ctx = _stop_ctx()
    doc = build_plan(command="stop", app=ctx.app, revision_sha="", tp=train.plan_stop(ctx))
    v = ConsentView({"plan": doc}, TRAIN_PLAN)
    assert v.view["first"]["train"] is None and v.view["runs"]["network"] is None and not v.view["runs"]["image"]
    assert (doc["instance_type"], doc["price_per_hour"]) == ("ml.c5.xlarge", PRICE)  # carried forward for status


def test_the_stop_records_its_plan_then_stops_in_its_one_phase(gpubox_home):
    """train.stop up to its first AWS call (Task 13's T2 runs the rest): the ledger's plan record and plan.json, then
    the stop phase, whose DescribeTrainingJob is the first call."""
    seed_training(DEP, jobs=[JOB])
    ctx = _stop_ctx()
    doc = build_plan(command="stop", app=ctx.app, revision_sha="", tp=train.plan_stop(ctx))
    with pytest.raises(GpuboxError) as e:
        train.stop(doc, _emitter(DEP), aws=_offline())
    assert e.value.code == "aws-unreachable"
    assert Ledger(state.ledger_path(DEP)).replay().plans[-1]["command"] == "stop" and state.last_plan(DEP) == doc
    assert [(ev["phase"], ev["status"]) for ev in read_events(state.events_path(DEP))] == [
        ("stop", "started"),
        ("stop", "failed"),
    ]


def test_a_finished_stop_says_how_its_job_ended(capsys):
    _done(Globals(), SageMakerView(), {"command": "stop", "deployment": DEP, "job": JOB, "status": "Stopped"})
    assert capsys.readouterr().out.splitlines() == [f"{DEP}: stop done; its training job is Stopped and bills no more."]


def test_a_job_with_no_training_time_prints_only_what_it_billed(capsys):
    """DescribeTrainingJob may answer BillableTimeInSeconds without TrainingTimeInSeconds: the line says no "None"."""
    job = {"status": "Stopped", "secondary_status": "Stopped", "training_s": None, "billable_s": 0}
    _print_status(Globals(), {"deployment": DEP, "state": "stopped", "job": job})
    assert capsys.readouterr().out.splitlines()[1] == "job: Stopped (Stopped), 0 s billed"
    eks = {"status": "SUCCEEDED", "secondary_status": None}  # an EKS RayJob has no secondary status
    _print_status(Globals(), {"deployment": DEP, "state": "trained", "job": {**eks, "name": "rj"}})
    assert capsys.readouterr().out.splitlines()[1] == "job rj: SUCCEEDED"


def test_a_failed_stop_says_to_run_gpubox_stop_again():
    """The stop phase's failures name the stop, never a deploy's retry or another instance type (phases.FIX)."""
    from gpubox.phases import FIX

    for fix in (FIX["capacity"], FIX["preflight"]):
        assert "gpubox stop again" in train.train_fix(GpuboxError("capacity", "x", "c", fix), train.STOP_FIX).fix
