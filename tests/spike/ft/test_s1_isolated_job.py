"""S1: an isolated script-mode training job runs code and vendored deps from channels; what it leaves behind.

Three spot jobs as the draft operator role, passing the draft `gpubox-ft-spike-train` role:
- `a`: probes (no credentials, no network, PutObject fails), vendored wheels via `pip --no-index`, metric lines,
  checkpoint sync with the training role lacking s3:DeleteObject, and the `CompressionType=NONE` output layout;
- `c` and `d` (in parallel with `a`): StopTrainingJob, then does the script's SIGTERM handler save within the 120 s
  window? `c` runs under the DLC's default entrypoint (bash, then the toolkit), `d` as PID 1 via ContainerEntrypoint;
- `b`: as `a`, after the stack grants s3:DeleteObject on the checkpoint prefix.
Then DeleteTrainingJob (as the operator), the log streams, lineage, and the reaper's verify.
"""

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from tests.spike import sm
from tests.spike.ft import ft

OUT = Path("docs/spikes/ft/s1.json")
JOB_DIR = Path(__file__).with_name("jobs") / "s1"
WHEELS = ["xxhash==3.6.0", "orjson==3.11.4"]
METRICS = [
    {"Name": "train:loss", "Regex": r"step=\S+ loss=([0-9.]+)"},
    {"Name": "val:f1", "Regex": r"val_f1=([0-9.]+)"},
]
ROLE_ERRORS = ("assume", "AssumeRole", "role")


def _artifacts(s, run, suffix: str) -> dict[str, Any]:
    k = ft.keys(run)
    return {
        "output": ft.list_keys(s, f"{k['runs']}{suffix}/output/"),
        "checkpoints": sorted(o["key"] for o in ft.list_keys(s, f"{k['runs']}{suffix}/checkpoints/")),
    }


def _report(s, run, suffix: str, outputs: list[dict]) -> dict | None:
    hit = next((o["key"] for o in outputs if o["key"].endswith("s1-report.json")), None)
    if not hit:
        return None
    return json.loads(ft.get_object(s, f"{ft.keys(run)['runs']}{suffix}/output/{hit}"))


def _wait_training(op, name: str, deadline_s: int = 1800) -> dict:
    smc, t0 = op.client("sagemaker"), time.time()
    while time.time() - t0 < deadline_s:
        d = smc.describe_training_job(TrainingJobName=name)
        if d.get("SecondaryStatus") == "Training" or d["TrainingJobStatus"] != "InProgress":
            return d
        time.sleep(10)
    raise TimeoutError(f"{name} never reached Training")


def _wait_log(op, name: str, needle: str, deadline_s: int = 600) -> float:
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        if any(needle in line for line in ft.log_lines(op, name)):
            return round(time.time() - t0, 1)
        time.sleep(10)
    raise TimeoutError(f"{needle!r} not in {name}'s logs")


def _collect(op, run, suffix: str, d: dict, result: dict) -> dict:
    """One terminal job's evidence: Describe fields, the bucket layout, the in-job report, logs and lineage."""
    name = d["TrainingJobName"]
    res = ft.summary(d)
    res.update(_artifacts(run.session, run, suffix))
    res["report"] = _report(run.session, run, suffix, res["output"])
    res["log_streams"] = ft.log_streams(op, name)
    lines = ft.log_lines(op, name)
    res["log_lines"] = len(lines)
    res["log_tail"] = [ln for ln in lines if "S1-REPORT" not in ln][-25:]
    res["lineage"] = ft.lineage(run.session, run, d["TrainingJobArn"])
    result["jobs"][suffix] = res
    return res


def _stop_when_ready(op, run, suffixes: tuple[str, ...], result: dict) -> dict[str, dict]:
    """Jobs `c` and `d`: StopTrainingJob (as the operator) on each as soon as its script says it's waiting, polling
    them together, then read what SIGTERM saved. A job that fails before training (e.g. on the role) isn't stopped."""
    smc, k = op.client("sagemaker"), ft.keys(run)
    pending, stopped_at, t0 = set(suffixes), {}, time.time()
    while pending and time.time() - t0 < 2400:
        for s in sorted(pending):
            name = run.name(s)
            d = smc.describe_training_job(TrainingJobName=name)
            if d["TrainingJobStatus"] != "InProgress":
                pending.discard(s)
            elif (
                s not in stopped_at
                and d.get("SecondaryStatus") == "Training"
                and any("ready: waiting for StopTrainingJob" in ln for ln in ft.log_lines(op, name))
            ):
                smc.stop_training_job(TrainingJobName=name)
                stopped_at[s] = time.time()
        time.sleep(10)
    out = {}
    for s in suffixes:
        d = ft.wait_job(op, run.name(s), deadline_s=900)
        res = _collect(op, run, s, d, result)
        if s in stopped_at and d.get("TrainingEndTime"):
            res["stop_to_end_s"] = round(d["TrainingEndTime"].timestamp() - stopped_at[s], 1)
        sig = next((o["key"] for o in res["output"] if o["key"].endswith("sigterm.json")), None)
        res["sigterm"] = json.loads(ft.get_object(run.session, f"{k['runs']}{s}/output/{sig}")) if sig else None
        out[s] = res
    return out


def _role_failure(res: dict) -> bool:
    return res["status"] == "Failed" and any(e in (res.get("failure_reason") or "") for e in ROLE_ERRORS)


@pytest.mark.aws
def test_s1_isolated_script_mode_job(spike_stack):
    admin = sm.session()
    run = ft.new_run("s1")
    b, k = ft.bucket(admin), ft.keys(run)
    result: dict[str, Any] = {"passed": False, "run_id": run.run_id, "jobs": {}, "attempts": []}
    ft.record_prefixes(run)
    try:
        result["image"] = ft.resolve_train_image(sm.session(read_only=True))
        outputs = spike_stack.ensure(CheckpointDelete="false", TrustSourceArn="true")
        result["trust_source_arn"] = True
        with tempfile.TemporaryDirectory(prefix="ftspike-s1-") as tmp:
            result["wheels"] = ft.pip_download(Path(tmp) / "deps", WHEELS)
            code = ft.upload_dir(admin, JOB_DIR, k["bundles"] + "code/")
            deps = ft.upload_dir(admin, Path(tmp) / "deps", k["bundles"] + "deps/")
        rows = "\n".join(json.dumps({"text": f"row {i}"}) for i in range(5)) + "\n"
        admin.client("s3").put_object(Bucket=b, Key=k["datasets"] + "train/train.jsonl", Body=rows.encode())
        op = ft.operator(admin, outputs, f"gpubox-ft-{run.run_id}")
        result["operator_identity"] = op.client("sts").get_caller_identity()["Arn"]
        common: dict[str, Any] = {
            "image": result["image"]["uri"],
            "role_arn": outputs["TrainRoleArn"],
            "channels": {"code": code, "deps": deps, "train": f"s3://{b}/{k['datasets']}train/"},
            "program": "s1_job.py",
            "metrics": METRICS,
            "env": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        }

        def probe(suffix: str) -> dict:
            hps = {"mode": "probe", "bucket": b, "probe_key": f"{k['runs']}probe-{suffix}.txt"}
            return ft.job_request(run, suffix, hyperparameters=hps, **common)

        # a (probe), c and d (SIGTERM) run side by side; c and d are stopped while a works. c uses the DLC's default
        # entrypoint (bash -> toolkit -> script); d runs the script as PID 1 through ContainerEntrypoint. If the
        # aws:SourceArn trust condition doesn't match for training jobs, they fail on the role: record it and retry
        # once without the condition.
        entry = ["python", "/opt/ml/input/data/code/s1_job.py"]
        for attempt, (sa, sc, sd) in enumerate((("a", "c", "d"), ("a2", "c2", "d2"))):
            t0 = time.time()
            sig = {"hyperparameters": {"mode": "sigterm"}, "checkpoints": False}
            ft.create_job(op, run, ft.job_request(run, sc, **sig, **common))
            ft.create_job(op, run, ft.job_request(run, sd, **sig, entrypoint=entry, **common))
            ft.create_job(op, run, probe(sa))
            result["create_s"] = round(time.time() - t0, 1)
            stopped = _stop_when_ready(op, run, (sc, sd), result)
            res_c, res_d = stopped[sc], stopped[sd]
            res_a = _collect(op, run, sa, ft.wait_job(op, run.name(sa), deadline_s=2400), result)
            if attempt == 0 and any(_role_failure(r) for r in (res_a, res_c, res_d)):
                result["attempts"].append(
                    {
                        "trust_source_arn": True,
                        **{s: r["failure_reason"] for s, r in (("a", res_a), ("c", res_c), ("d", res_d))},
                    }
                )
                outputs = spike_stack.ensure(CheckpointDelete="false", TrustSourceArn="false")
                result["trust_source_arn"] = False
                continue
            break

        # b: the same probe job once the training role may delete under its checkpoint prefix.
        outputs = spike_stack.ensure(CheckpointDelete="true", TrustSourceArn=str(result["trust_source_arn"]).lower())
        ft.create_job(op, run, probe("b"))
        _collect(op, run, "b", ft.wait_job(op, run.name("b"), deadline_s=2400), result)

        # The in-container PutObject must not have landed (no credentials under isolation).
        probes = [
            o["key"] for o in ft.list_keys(admin, k["runs"]) if "/probe-" in o["key"] or o["key"].startswith("probe-")
        ]
        result["probe_objects_in_s3"] = probes

        # DeleteTrainingJob as the operator, then Describe until "not found".
        smc, deleted = op.client("sagemaker"), {}
        for suffix in result["jobs"]:
            name = run.name(suffix)
            t0 = time.time()
            deleted[suffix] = {"delete": ft.code_of(lambda n=name: smc.delete_training_job(TrainingJobName=n))}
            while time.time() - t0 < 600:
                try:
                    st = smc.describe_training_job(TrainingJobName=name)["TrainingJobStatus"]
                    deleted[suffix].setdefault("statuses", []).append(st)
                    time.sleep(5)
                except ClientError as e:
                    deleted[suffix]["gone_after_s"] = round(time.time() - t0, 1)
                    deleted[suffix]["describe_error"] = e.response["Error"]["Message"]
                    break
            deleted[suffix]["lineage_after_delete"] = ft.lineage(admin, run, result["jobs"][suffix]["arn"])
        result["delete_training_job"] = deleted
        # Log streams outlive the job; the operator's teardown permission removes them.
        logs = op.client("logs")
        result["delete_log_streams"] = {
            st: ft.code_of(lambda st=st: logs.delete_log_stream(logGroupName=ft.TRAIN_LOG_GROUP, logStreamName=st))
            for j in result["jobs"].values()
            for st in j["log_streams"]
        }

        a = result["jobs"].get("a2") or result["jobs"]["a"]
        jb, jc = result["jobs"]["b"], result["jobs"].get("c2") or result["jobs"]["c"]
        jd = result["jobs"].get("d2") or result["jobs"]["d"]
        assert a["status"] == "Completed", a
        assert jb["status"] == "Completed", jb
        rep = a["report"]
        assert rep and rep["vendored"]["pip_rc"] == 0, rep
        assert rep["vendored"]["xxhash"]["version"] == "3.6.0"
        p = rep["probes"]
        assert p["boto3_credentials"] == "ok: none" and not p["container_credentials_uri_set"], p
        assert not p["s3_put_object"].startswith("ok"), p
        assert not p["dns_pypi"].startswith("ok") and p["pip_from_pypi"]["rc"] != 0, p
        assert probes == [], probes
        assert jc["status"] == "Stopped", jc  # whether c's script saw SIGTERM is the finding, not a pass criterion
        assert jd["status"] == "Stopped" and jd["sigterm"], jd
        assert all(d["delete"] == "allowed" and "gone_after_s" in d for d in deleted.values()), deleted
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        result["leftovers"] = ft.teardown(run)
        result["cost_usd"] = round(sum(j.get("cost_usd") or 0 for j in result["jobs"].values()), 5)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []
