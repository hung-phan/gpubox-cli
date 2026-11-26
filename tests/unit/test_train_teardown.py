"""M1c Task 10: `gpubox down` of a training run (R16). The same teardown as an endpoint's, with three more kinds: each
job, its trial component and its log streams, and with --purge the run's outputs (runs/<id>/), which a plain down
keeps. Every request is built by the real renderers from a real ledger file; nothing here calls AWS."""

import pytest

from gpubox import instances, state
from gpubox.cli.base import Globals
from gpubox.cli.lifecycle import _done
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker import names_lint, receipt, render, teardown, train
from gpubox.targets.sagemaker.view import SageMakerView
from gpubox.targets.sagemaker.writer import sends_delete
from tests.harness.helpers import seed_training

DEP, BUCKET = "tune-0a1b2c", "gpubox-123456789012-us-east-1"
JOB, JOB2, JOB3 = (f"gpubox-{DEP}-0000000{i}" for i in (1, 2, 3))
C5 = instances.price("ml.c5.xlarge", "us-east-1", training=True)  # the table's rate and date


def test_down_deletes_every_job_its_trial_component_streams_and_blobs_and_keeps_runs(gpubox_home):
    seed_training(
        DEP,
        jobs=["gpubox-tune-0a1b2c-00000001"],
        blobs=[("dataset", "datasets/" + "d" * 64 + "/"), ("model-dir", "bundles/models/" + "c" * 64 + "/")],
    )
    st = Ledger(state.ledger_path(DEP)).replay()
    reqs = teardown.down_requests(st, DEP)
    assert [(r["kind"], r["action"]) for r in reqs][:3] == [
        ("training-job", "delete"),
        ("trial-component", "delete"),
        ("log-streams", "delete"),
    ]
    assert {r["kind"] for r in reqs} >= {"dataset", "model-dir"} and "runs" not in {r["kind"] for r in reqs}
    names_lint.check(reqs, DEP, account="123456789012", region="us-east-1")
    purged = teardown.down_requests(st, DEP, purge=True)
    assert purged[-1]["name"] == f"s3://{BUCKET}/runs/{DEP}/"
    names_lint.check(purged, DEP, account="123456789012", region="us-east-1")
    Ledger(state.ledger_path(DEP)).append("deleted", resource_kind="training-job", name="gpubox-tune-0a1b2c-00000001")
    again = teardown.down_requests(Ledger(state.ledger_path(DEP)).replay(), DEP)
    assert {r["kind"] for r in again} >= {"trial-component", "log-streams"}  # a resumed down finishes them


def test_names_lint_refuses_a_sibling_runs_jobs_and_wider_prefixes(gpubox_home):
    for kind, name in [
        ("training-job", f"gpubox-{DEP}-x-d4e5f6-00000001"),
        ("runs", f"s3://{BUCKET}/runs/"),
        ("trial-component", f"gpubox-{DEP}-00000001"),
        ("log-streams", f"gpubox-{DEP}"),
    ]:
        with pytest.raises(GpuboxError) as e:
            names_lint.check([render.delete_request(kind, name)], DEP, account="123456789012", region="us-east-1")
        assert e.value.code == "foreign-resource", (kind, name)


def test_a_training_receipt_is_billed_seconds_at_the_rate_and_the_volume():
    """Final review 5: each job's ML storage volume bills with it ($0.14 per GB-month), so the bound counts it, over
    the seconds the volume existed (its training time), which spot doesn't discount."""
    rec = receipt.training([("j", 61, C5, 30, 61), ("k", 273, C5, 30, 273)])
    assert [j["usd"] for j in rec["training_jobs"]] == [0.0036, 0.016]  # 61 s and 273 s at $0.204/h + 30 GB's $0.0058/h
    assert rec["usd_upper_bound"] == 0.0196 and [j["billable_s"] for j in rec["training_jobs"]] == [61, 273]
    assert rec["basis"] == receipt.TRAIN_BASIS and rec["jobs_not_priced"] == 0 and "usd_priced" not in rec
    assert "$0.14 per GB-month" in receipt.TRAIN_BASIS
    assert receipt.training([("j", 61, "unknown", 30, 61)])["usd_upper_bound"] is None  # no rate: nothing priced
    # spot billed 61 s of an hour's training: $0.0035 of instance, and the volume's whole hour, $0.0058
    assert receipt.training([("j", 61, C5, 30, 3600)])["usd_upper_bound"] == 0.0093


def test_down_records_each_job_at_its_own_type_and_its_training_seconds_when_billing_is_missing(gpubox_home):
    """Fix round 1, items 1-2: a g6 run then a c5 run, each priced at its own type's training rate (never the last
    plan's one rate). With no BillableTimeInSeconds yet, its training seconds stand in: billed time is never more."""
    g6 = train.job_record(
        {
            "TrainingJobStatus": "Completed",
            "BillableTimeInSeconds": 600,
            "TrainingTimeInSeconds": 600,
            "ResourceConfig": {"InstanceType": "ml.g6.xlarge", "VolumeSizeInGB": 44},
        },
        "us-east-1",
    )
    c5 = train.job_record(
        {
            "TrainingJobStatus": "Stopped",
            "TrainingTimeInSeconds": 90,
            "ResourceConfig": {"InstanceType": "ml.c5.xlarge"},
        },
        "us-east-1",
    )
    assert (g6["status"], g6["billable_s"], g6["price"]) == (
        "Completed",
        600,
        instances.price("ml.g6.xlarge", "us-east-1", training=True),
    )
    assert (c5["status"], c5["billable_s"], c5["price"], g6["volume_gb"]) == ("Stopped", 90, C5, 44)
    assert (g6["training_s"], c5["training_s"]) == (600, 90)
    failed = {
        "TrainingJobStatus": "Failed",
        "BillableTimeInSeconds": 0,
        "TrainingTimeInSeconds": 9,
        "ResourceConfig": {"InstanceType": "ml.c5.xlarge"},
    }
    assert train.job_record(failed, "us-east-1")["billable_s"] == 0
    gone_type = train.job_record(
        {"TrainingJobStatus": "Failed", "ResourceConfig": {"InstanceType": "ml.p9.huge"}}, "us-east-1"
    )
    assert (gone_type["billable_s"], gone_type["price"]) == (None, "unknown")  # a type this build doesn't list
    led = seed_training(DEP, jobs=[JOB, JOB2])
    led.append("setting", key=f"job:{JOB}", value=g6)
    led.append("setting", key=f"job:{JOB2}", value=c5)
    # no volume recorded: job_entry's least
    assert [(gb, v) for *_, gb, v in teardown.job_bills(led.replay())] == [(44, 600), (30, 90)]
    rec = receipt.training(teardown.job_bills(led.replay()))
    # 600 s at $1.127/h with 44 GB, 90 s at $0.204/h with 30 GB
    assert [j["usd"] for j in rec["training_jobs"]] == [0.1893, 0.0053]
    assert rec["usd_upper_bound"] == 0.1946


def test_a_job_down_found_gone_is_counted_not_priced_never_dropped(gpubox_home):
    """Fix round 1, items 5-6: job_bills reads each of the ledger's jobs with its job:<name> record; one with none
    (gone before down ran) or a record gpubox never writes is unpriced, and the receipt counts it."""
    led = seed_training(DEP, jobs=[JOB, JOB2, JOB3])
    led.append("setting", key=f"job:{JOB}", value={"status": "Completed", "billable_s": 61, "price": C5})
    led.append("setting", key=f"job:{JOB3}", value={"status": "Completed", "billable_s": 61, "price": {"usd": "x"}})
    led.append(
        "setting", key="job:gpubox-other-abc123-00000001", value={"billable_s": 9, "price": C5}
    )  # not this run's
    bills = teardown.job_bills(led.replay())
    # its seconds stay known; no training_s recorded: the volume over the billed seconds
    assert bills == [(JOB, 61, C5, 30, 61), (JOB2, None, "unknown", 30, None), (JOB3, 61, "unknown", 30, 61)]
    rec = receipt.training(bills)
    # Fix round 2: a sum that leaves jobs out is no upper bound: none is claimed, and the priced jobs' sum is its own
    assert (rec["jobs_not_priced"], rec["usd_upper_bound"], rec["usd_priced"]) == (2, None, 0.0036)
    assert "priced jobs only" in receipt.TRAIN_BASIS
    assert [j["job"] for j in rec["training_jobs"]] == [JOB, JOB2, JOB3]  # each one named, priced or not
    assert receipt.training([(JOB2, None, "unknown", 30, None)])["usd_upper_bound"] is None  # nothing priced
    led.append("setting", key=f"job:{JOB2}", value={"status": "Stopped", "billable_s": "61", "price": C5})
    assert teardown.job_bills(led.replay())[1] == (JOB2, None, C5, 30, None)  # seconds that aren't a count: unpriced


def test_a_refused_job_after_a_good_run_bills_nothing_and_is_no_run(gpubox_home):
    """Final review 4: run 1 trains; run 2's CreateTrainingJob is refused (LedgeredWriter.create's intent, then deleted, with no
    ARN); down records run 1 and deletes it. Job 2 never existed: the receipt keeps its upper bound, and run 1 is
    still the last run deploy --from-run serves."""
    led = seed_training(DEP, jobs=[JOB])
    led.append("intent", resource_kind="training-job", name=JOB2)
    led.append("deleted", resource_kind="training-job", name=JOB2)
    assert train.last_run(led.replay()) == (JOB, None)
    d = {
        "TrainingJobStatus": "Completed",
        "BillableTimeInSeconds": 61,
        "ResourceConfig": {"InstanceType": "ml.c5.xlarge", "VolumeSizeInGB": 30},
    }
    # down-stop-billing: only the live job
    led.append("setting", key=f"job:{JOB}", value=train.job_record(d, "us-east-1"))
    led.append("deleted", resource_kind="training-job", name=JOB)
    st = led.replay()
    assert teardown.made_jobs(st) == [JOB] and train.last_run(st) == (JOB, "Completed")
    rec = receipt.training(teardown.job_bills(st))
    assert (rec["jobs_not_priced"], rec["usd_upper_bound"]) == (0, 0.0036)


def test_a_down_that_stops_with_a_job_unrecorded_says_it_may_still_bill(gpubox_home):
    """Fix round 1, item 3: down-stop-billing records each job once it has ended, so a live job with no record may
    still be running: the failure's cause says so, by count (causes carry no names, spec 6)."""
    led = seed_training(DEP, jobs=[JOB])
    note = teardown.left_billing(led.replay(), C5)
    # no rate (fix round 2): the last plan's may be another type's than the job's
    assert note == ". 1 training job(s) may still be running and billing: run gpubox down again to stop it"
    led.append("setting", key=f"job:{JOB}", value={"status": "Stopped", "billable_s": 61, "price": C5})
    assert teardown.left_billing(led.replay(), C5) == ""


def test_purge_adds_nothing_to_an_endpoint_ledger(gpubox_home):
    """Fix round 1, item 7: only a training ledger has outputs to purge."""
    led = Ledger(state.ledger_path("chat-a1b2c3"))
    led.append(
        "header",
        deployment="chat-a1b2c3",
        target="sagemaker",
        account="123456789012",
        region="us-east-1",
        plan_hash="0" * 64,
    )
    for kind in ("endpoint", "inference-component"):
        led.append("intent", resource_kind=kind, name="gpubox-chat-a1b2c3")
        led.append("created", resource_kind=kind, name="gpubox-chat-a1b2c3")
    st = led.replay()
    assert teardown.down_requests(st, "chat-a1b2c3", purge=True) == teardown.down_requests(st, "chat-a1b2c3")


def test_the_deletes_are_the_calls_down_runs():
    """A job's and its trial component's deletes are SageMaker's own calls; its streams are found under `<job>/` in
    the shared training group; the run's outputs are one prefix delete in the gpubox bucket."""
    assert render.delete_request("training-job", JOB)["request"] == {"TrainingJobName": JOB}
    tc = render.delete_request("trial-component", f"{JOB}-aws-training-job")
    assert (tc["api"], tc["request"]) == (
        "sagemaker:DeleteTrialComponent",
        {"TrialComponentName": f"{JOB}-aws-training-job"},
    )
    streams = render.delete_request("log-streams", JOB)
    assert (streams["api"], streams["request"]) == (
        "logs:DeleteLogStream",
        {"logGroupName": "/aws/sagemaker/TrainingJobs", "logStreamNamePrefix": f"{JOB}/"},
    )
    runs = render.delete_request("runs", f"s3://{BUCKET}/runs/{DEP}/")
    assert (runs["api"], runs["request"]) == ("s3:DeleteObjects", {"Bucket": BUCKET, "Prefix": f"runs/{DEP}/"})
    render.validate([render.delete_request("training-job", JOB), tc])  # against botocore's own model, offline


@pytest.mark.parametrize(
    "planted",
    [("trial-component", f"{JOB}-aws-training-job"), ("log-streams", JOB), ("runs", f"s3://{BUCKET}/runs/{DEP}/")],
)
def test_a_planted_record_of_a_kind_down_derives_refuses_the_plan(gpubox_home, planted):
    """gpubox derives these from the ledger's jobs and never records them: a record of one (a runs delete without
    --purge) refuses the plan, with the ledger's fix."""
    led = seed_training(DEP, jobs=[])
    led.append("intent", resource_kind=planted[0], name=planted[1])
    with pytest.raises(GpuboxError) as e:
        names_lint.check(teardown.down_requests(led.replay(), DEP), DEP, account="123456789012", region="us-east-1")
    assert e.value.code == "foreign-resource" and "ledger" in e.value.fix


def test_a_deleting_job_is_not_sent_its_delete_again():
    assert not sends_delete({"TrainingJobStatus": "Deleting"}, rechecking=False)
    assert sends_delete({"TrainingJobStatus": "Completed"}, rechecking=False)


def test_the_sweep_knows_a_jobs_and_its_trial_components_arns():
    """GetResources lags a delete: a deleted job's or trial component's ARN is this down's own, never foreign."""
    sm = "arn:aws:sagemaker:us-east-1:123456789012"
    arns = [
        {"ResourceARN": f"{sm}:training-job/{JOB}"},
        {"ResourceARN": f"{sm}:experiment-trial-component/{JOB}-aws-training-job"},
    ]
    known = {("training-job", JOB), ("trial-component", f"{JOB}-aws-training-job")}
    assert teardown.unaccounted(arns, known, set()) == []
    assert [k for k, _, _ in teardown.unaccounted(arns, set(), set())] == ["training-job", "trial-component"]


def test_a_training_down_says_what_its_jobs_billed_and_that_the_outputs_stay(capsys):
    rec = receipt.compute(
        DEP,
        [],
        {"usd": 0.204, "source": "s", "as_of": "d"},
        instance_type="ml.c5.xlarge",
        deleted=[{"kind": "training-job", "name": JOB}],
        kept=[{"kind": "runs", "name": f"s3://{BUCKET}/runs/{DEP}/", "reason": teardown.RUNS_KEPT}],
    )
    rec |= receipt.training([(JOB, 61, C5, 30, 61), (JOB2, 273, C5, 30, 273)])
    _done(Globals(), SageMakerView(), {"command": "down", "deployment": DEP, "receipt": rec})
    assert capsys.readouterr().out.splitlines() == [
        f"{DEP} is down: 1 removed, 1 kept, 0 left. Cost: $0.0196 (upper bound, 334 s billed by 2 training job(s)).",
        f"kept: {teardown.RUNS_KEPT}",
    ]
    rec |= receipt.training([(JOB, 61, C5, 30, 61), (JOB2, None, "unknown", 30, None)])
    _done(Globals(), SageMakerView(), {"command": "down", "deployment": DEP, "receipt": rec})
    assert (
        capsys.readouterr()
        .out.splitlines()[0]
        .endswith(  # fix round 2: never "upper bound" with a job left out
            "Cost: at least $0.0036 (61 s billed by 2 training job(s)); 1 training job(s) not priced, so this is not an "
            "upper bound."
        )
    )


def test_status_and_the_receipt_price_a_job_alike():
    """Trial 19: status said $0.0052 and the receipt $0.0056 for the same 91 billable s: the receipt adds the ML
    storage volume. Both go through receipt.job_usd now, so one job has one cost."""
    d = {
        "TrainingJobName": "j",
        "TrainingJobStatus": "Completed",
        "BillableTimeInSeconds": 91,
        "TrainingTimeInSeconds": 269,
        "ResourceConfig": {"InstanceType": "ml.c5.xlarge", "InstanceCount": 1, "VolumeSizeInGB": 30},
    }
    got = train.job_doc(d, C5)["usd"]
    assert got == receipt.training([("j", 91, C5, 30, 269)])["training_jobs"][0]["usd"] == 0.0056
    rec = train.job_record(d, "us-east-1")
    assert (
        got
        == receipt.training([("j", rec["billable_s"], rec["price"], rec["volume_gb"], rec["training_s"])])[
            "usd_upper_bound"
        ]
    )
    assert train.job_doc({**d, "BillableTimeInSeconds": None}, C5)["usd"] is None  # still running: no cost yet
    bare = {k: v for k, v in d.items() if k != "ResourceConfig"}
    assert train.job_doc(bare, C5)["usd"] == receipt.job_usd(91, C5["usd"], 30, 269)  # the least volume, as down's
