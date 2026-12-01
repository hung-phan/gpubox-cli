"""T2: `gpubox train` end to end through the CLI, the cheap one, run first with -x: it decides R3 (the Ray CPU DLC as
the training image). The echo run (tests/harness/helpers.py echo_train, echo_data) on ml.c5.xlarge spot: `train plan`, `train
run` filed and approved on a pty, trained, billed and gated through `gpubox status`, its lines through `gpubox logs`
past one GetLogEvents page, the same run again refused run-exists, `deploy --from-run` of it planned from a blank app,
a second run stopped mid-fit, and `down --purge` of both. Then a dataset's upload, reuse and delete, S3 only.
Cost: two ml.c5.xlarge spot jobs at well under a cent each (about $0.02 with S3 and the log lines)."""

import json
import math
import re
import secrets
import time
from pathlib import Path

import pytest

from gpubox import consent, instances, state
from gpubox.card.view import ConsentView
from gpubox.config import APP_FILE, load_app
from gpubox.events import read_events
from gpubox.ship import dataset
from gpubox.targets.blobs import delete_blob
from gpubox.targets.sagemaker import train
from gpubox.targets.sagemaker.resources import describe
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, echo_data, echo_train, write_function
from tests.integration.aws import t2 as harness

pytestmark = pytest.mark.aws
STEPS = 12_000  # more lines than one GetLogEvents page holds (10,000 events): `gpubox logs` reads past it
STOP_S = 120  # how long SageMaker keeps a stopped job Stopping (the plan's 2 min)


def _flat(out: str) -> str:
    return " ".join(out.split())


def _env(app_dir: Path, **env: str) -> None:
    """The run's [env] (the echo fit reads ECHO_STEPS and ECHO_SLEEP_S), edited as a user edits gpubox.toml."""
    cfg = load_app(app_dir / APP_FILE)
    cfg.env = env
    harness.rewrite_app(app_dir, cfg)


def _first_pages(admin, job: str) -> list[str]:
    """The lines of the first GetLogEvents page of each of a job's streams in the shared training group, read as
    admin (a page holds at most 10,000); none before its first stream."""
    logs = admin.client("logs")
    try:
        streams = logs.describe_log_streams(logGroupName=train.LOG_GROUP, logStreamNamePrefix=f"{job}/")
    except logs.exceptions.ResourceNotFoundException:  # no training job ever logged in the account
        return []
    pages = [
        logs.get_log_events(logGroupName=train.LOG_GROUP, logStreamName=s["logStreamName"], startFromHead=True)
        for s in streams["logStreams"]
    ]
    return [e["message"] for page in pages for e in page["events"]]


def test_an_echo_run_trains_a_stopped_one_ends_incomplete_and_down_purge_takes_both(t2):
    findings: list[str] = []
    dep, d = t2.init_train("cli", max_runtime_s=1800)  # spot MaxWait twice that
    others: list[str] = []
    try:
        script = d / "train" / "train.py"
        script.write_text(echo_train(script.read_text(encoding="utf-8")), encoding="utf-8")
        echo_data(d / "data")
        _env(d, ECHO_STEPS=str(STEPS))
        r = t2.cli("train", "plan", "--dir", str(d), "--json", timeout=600)
        assert r.returncode == 0, r.stderr.decode()[-2000:]
        doc = json.loads(r.stdout)
        rate = instances.price("ml.c5.xlarge", harness.REGION, training=True)  # its region's source and date
        # the plan's source says spot bills less (trial 19); the receipt's jobs keep the table's rate
        assert doc["price_per_hour"] == train.run_price(rate, 1, spot=True), doc["price_per_hour"]
        assert "spot-restarts" in {w["code"] for w in doc["warnings"]}, doc["warnings"]
        assert doc["quota_checks"] and all(q["ok"] for q in doc["quota_checks"]), doc["quota_checks"]
        assert t2.cli("train", "run", "--dir", str(d), timeout=600).returncode == 3  # filed for approval
        rc, out = t2.on_pty("approve", "-d", dep, "--command", "train")
        assert rc == 0 and "training job started on ml.c5.xlarge (spot)" in _flat(out), out[-2000:]
        last = read_events(state.events_path(dep))[-1]
        assert (last["phase"], last["status"]) == ("create-training-job", "succeeded"), last
        # the approved plan's bound (train plan --json is the public view, without the requests it is priced from)
        max_usd = ConsentView({"plan": state.last_plan(dep)}, None).view["first"]["cost"]["max_usd"]
        assert max_usd is not None, state.last_plan(dep)
        # 1. trained, billed and gated: DescribeTrainingJob's fields status reads, eval_body's GetObject of eval.json
        st = t2.wait_run(dep)
        job, gated = st.get("job") or {}, st.get("gate") or {}
        assert st["state"] == "trained", st
        assert (job["status"], job["secondary_status"], job["spot"]) == ("Completed", "Completed", True), job
        assert job["training_s"] > 0 and job["billable_s"] > 0 and 0 < job["usd"] <= max_usd, (job, max_usd)
        assert (gated["verdict"], gated["n"]) == ("passed", 60), gated
        first = job["name"]
        harness.measured("train-cli-run", **t2.job_times(first))  # Downloading, billable and training seconds (R3)
        # 2. every line through gpubox logs, past the first GetLogEvents page
        r = t2.cli("logs", "-d", dep, "--since", "3h", timeout=900)
        assert r.returncode == 0, r.stderr.decode()[-2000:]
        steps = {int(n) for n in re.findall(rb"step=(\d+) loss=", r.stdout)}
        assert steps == set(range(STEPS)), (len(steps), STEPS)
        page = len(_first_pages(t2.admin, first))
        harness.measured("train-cli-logs", lines=len(steps), first_page=page)
        if page >= STEPS:  # one event held several lines: the read never needed a second page
            harness.finding(findings, "train-logs-one-page", lines=len(steps), first_page=page)
        # 3. the same run again: refused before anything
        r = t2.cli("train", "run", "--dir", str(d), "--json", timeout=600)
        err = json.loads(r.stdout.decode().strip().splitlines()[-1])["error"]
        assert r.returncode not in {0, 3} and err["code"] == "run-exists", err
        # 4. deploy --from-run from a blank app, plan only: the run's gate, of the job it read
        blank, b = t2.init_blank("serve")
        others.append(blank)
        code = (b / "app" / "deployment.py").read_text(encoding="utf-8")  # plan refuses an unwritten skeleton
        (b / "app" / "deployment.py").write_text(
            write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT), encoding="utf-8"
        )
        r = t2.cli("deploy", "--from-run", dep, "--dir", str(b), timeout=900)
        assert r.returncode == 3, r.stderr.decode()[-2000:]
        filed = next(x["plan"] for x in consent.list_pending() if x["deployment"] == blank)
        assert (filed["gate"]["verdict"], filed["gate"]["job"]) == ("passed", first), filed["gate"]
        # 5. a second run, stopped once fit() sleeps: SIGTERM reaches train.py, the stop waits through Stopping
        _env(d, ECHO_STEPS=str(STEPS), ECHO_SLEEP_S="600")
        rc, out = t2.pty("train", "run", "--dir", str(d))
        assert rc == 0, out[-2000:]
        second = json.loads(t2.cli("status", "-d", dep, "--json").stdout)["job"]["name"]
        assert second != first, second
        deadline = time.monotonic() + 2400
        while not any("step=0 " in m for m in _first_pages(t2.admin, second)):
            assert time.monotonic() < deadline, f"{second} printed no step=0 within 40 min"
            time.sleep(15)
        t0 = time.monotonic()
        rc, out = t2.pty("stop", "--dir", str(d))
        stop_s = round(time.monotonic() - t0, 1)  # the two gpubox processes' wall time: recorded, not bounded
        assert rc == 0 and "its training job is Stopped and bills no more" in _flat(out), out[-2000:]
        st = t2.wait_run(dep)
        assert (st["state"], st["job"]["status"], st["gate"]["verdict"]) == ("stopped", "Stopped", "incomplete"), st
        times = t2.job_times(second)  # SageMaker's own Stopping, from SecondaryStatusTransitions
        if times.get("stopping_s") is None or times["stopping_s"] > STOP_S:
            harness.finding(findings, "train-stop-slow", stopping_s=times.get("stopping_s"), bound=STOP_S)
        # whether a Stopped job fills BillableTimeInSeconds (Task 10)
        harness.measured("train-cli-stopped", stop_s=stop_s, status_billable_s=st["job"]["billable_s"], **times)
        # 6. down --purge: both jobs on the receipt, each priced (so its total is the bound), the outputs gone
        rc, out = t2.pty("down", "--purge", "--dir", str(d))
        assert rc == 0, out[-2000:]
        rec = json.loads(state.receipt_path(dep).read_text(encoding="utf-8"))
        jobs = rec["training_jobs"]
        assert [j["job"] for j in jobs] == [first, second] and all(j["usd"] is not None for j in jobs), rec
        assert all(j["price_per_hour"] == rate for j in jobs), jobs
        assert rec["jobs_not_priced"] == 0 and "usd_priced" not in rec, rec
        assert math.isclose(rec["usd_upper_bound"], sum(j["usd"] for j in jobs), abs_tol=1e-4), rec
        assert rec["leftovers"] == [] and "runs" in {x["kind"] for x in rec["deleted"]}, rec
        harness.measured("train-cli-down", **harness.down_record(dep, rec))
        assert t2.standing(dep, harness.gone_prefixes((*harness.ledger_prefixes(dep), f"runs/{dep}/"), rec)) == []
    finally:
        left = [t2.reap(dep, (f"runs/{dep}/",)), *(t2.reap(x) for x in others)]  # each reaped before any assert
        assert left == [[] for _ in left], left
    assert findings == [], "the run's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)


def test_a_dataset_uploads_once_then_is_reused_then_deleted(t2, tmp_path):
    """Task 4's S3 paths: dataset.upload of one test Dataset twice (the second finds the manifest: reused), then
    resources.describe("dataset") sees it, teardown's delete_blob removes it, and describe and a listing see nothing.
    As the operator; the data is this run's own (a random token), so no other test holds it. Cost: $0."""
    dep = harness.run_id("dataset")
    root = tmp_path / "data"
    root.mkdir()
    (root / "train.jsonl").write_text(json.dumps({"id": "t0", "token": secrets.token_hex(8)}) + "\n")
    (root / "test.jsonl").write_text(json.dumps({"id": "u0", "token": secrets.token_hex(8)}) + "\n")
    ds, files = dataset.scan(root, "test.jsonl")
    op = harness.operator(dep)
    s3, bucket = op.client("s3"), op.stack.bucket
    blob = {"kind": "dataset", "request": {"Bucket": bucket, "Prefix": ds.prefix}}
    name = f"s3://{bucket}/{ds.prefix}"
    try:
        assert describe(op, "dataset", name) is None
        assert dataset.upload(s3, bucket, ds, files) == {"files": 2, "bytes": ds.size}
        assert dataset.upload(s3, bucket, ds, files) == {"reused": True}
        assert describe(op, "dataset", name) is not None
        assert delete_blob(s3, blob) == "deleted"
        assert describe(op, "dataset", name) is None
        assert s3.list_objects_v2(Bucket=bucket, Prefix=ds.prefix).get("KeyCount") == 0
    finally:
        delete_blob(s3, blob)  # the backstop: no sweep takes one run's datasets/<digest>/
        assert t2.leftovers(dep, (ds.prefix,)) == []
