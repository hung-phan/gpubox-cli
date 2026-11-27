"""S3: GLiNER2 LoRA end to end: train, val, test, gate, promote, deploy (two channels on one IC), golden replay.

A plumbing check (ML review finding 3: synthetic test data can't show skill). The recipe and its review are in the
job script (jobs/s3/gliner2_train.py) and the spike report. Training runs as the draft operator role on CPU spot
ml.c5.xlarge, network-isolated, as PID 1 (S1: the DLC's default entrypoint never forwards SIGTERM). A 32-sample smoke
job runs first; the full job's MaxRuntime is 1.5x the estimate from the smoke's measured times. The deploy runs as
admin with `gpubox-runtime`, like M0 (d): the Ray CPU DLC, the base and the promoted adapter as two
AdditionalModelDataSources channels, vendored cp313 wheels for the serve lock.
"""

import io
import json
import math
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from tests.spike import sm
from tests.spike.ft import ft, s3_data

OUT = Path("docs/spikes/ft/s3.json")
S1_JSON = Path("docs/spikes/ft/s1.json")
JOB_DIR = Path(__file__).with_name("jobs") / "s3"
APP_DIR = Path(__file__).with_name("apps") / "gliner2_lora"
BASE = ("fastino/gliner2-base-v1", "f9634218e53580c56edf0de97ca1a7d3f1c2354e")  # the M1a hero's pinned base
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
SHARED = {  # the serve lock's versions (apps/gliner2_lora/code/requirements.txt), pinned in train too (finding 8)
    "gliner2": "2.1.0",
    "peft": "0.21.2",
    "accelerate": "1.15.0",
    "transformers": "5.19.0",
    "tokenizers": "0.23.2",
    "safetensors": "0.8.0",
    "huggingface_hub": "1.33.0",
    "numpy": "2.5.3",
}
TRAIN_LOCK = [
    "gliner2[train]==2.1.0",
    *(f"{m}=={v}" for m, v in SHARED.items() if m != "gliner2"),
    "psutil==7.2.2",
    "torch==2.10.0+cpu",  # the Ray serve image has torch 2.10.0 (+cu128 build, run on CPU)
    "protobuf==7.36.2",
    "PyYAML==6.0.3",
    "sentencepiece==0.2.2",
]
SERVE_WHEELS = ["gliner2==2.1.0", "peft==0.21.2", "accelerate==1.15.0", "psutil==7.2.2"]  # not in the Ray image
METRICS = [
    {"Name": "train:loss", "Regex": r"step=\S+ loss=([0-9.]+)"},
    {"Name": "val:micro_f1", "Regex": r"val_micro_f1=([0-9.]+)"},
    {"Name": "val:eval_loss", "Regex": r"eval_loss=([0-9.]+)"},
]
ENV = {
    "TQDM_DISABLE": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TRANSFORMERS_VERBOSITY": "warning",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}
INSTANCE = "ml.c5.xlarge"
IAM_CAP_S = 21600  # the spike stack's TrainMaxRuntimeSeconds for S3: the design's default (section 4.9)
SMOKE = {"train": 32, "val": 16, "test": 24}
BUDGET_USD = 1.0  # stop before the full job if its worst case (MaxRuntime at the on-demand rate) is above this


def _hp(values: dict) -> dict[str, str]:
    return {k: v if isinstance(v, str) else json.dumps(v) for k, v in values.items()}


def _upload_dataset(s, local: Path, prefix: str) -> str:
    """Every file, then manifest.json last (a reader that sees the manifest sees a complete dataset)."""
    b, s3 = ft.bucket(s), s.client("s3")
    for p in sorted(local.iterdir()):
        if p.name != "manifest.json":
            s3.upload_file(str(p), b, prefix + p.name)
    s3.upload_file(str(local / "manifest.json"), b, prefix + "manifest.json")
    return f"s3://{b}/{prefix}"


def _job_files(s, run, suffix: str, job: str) -> dict[str, Any]:
    """The job's /opt/ml/model files under CompressionType=NONE (S1: <output>/<job>/output/model/...)."""
    prefix = f"{ft.keys(run)['runs']}{suffix}/output/{job}/output/model/"
    files = {o["key"]: o["bytes"] for o in ft.list_keys(s, prefix)}
    out: dict[str, Any] = {"prefix": prefix, "files": files}
    for name in ("eval.json", "gpubox-run.json"):
        if name in files:
            out[name] = json.loads(ft.get_object(s, prefix + name))
    if "golden.jsonl" in files:
        out["golden"] = [json.loads(line) for line in ft.get_object(s, prefix + "golden.jsonl").decode().splitlines()]
    return out


def _summary_line(lines: list[str]) -> dict | None:
    hit = next((ln for ln in lines if ln.startswith("S3-SUMMARY ")), None)
    return json.loads(hit[len("S3-SUMMARY ") :]) if hit else None


def _estimate(smoke: dict, rows: dict[str, int], epochs: int, batch: int) -> dict:
    """The full run's seconds from the smoke's measured phases, scaled by rows (val and test passes) and steps."""
    t, tr = smoke["timing"], smoke["train"]
    val_scale, test_scale = rows["val"] / SMOKE["val"], rows["test"] / SMOKE["test"]
    steps = math.ceil(rows["train"] / batch) * epochs
    eval_per_epoch = (sum(tr["eval_s"]) / max(len(tr["eval_s"]), 1)) * val_scale
    parts = {
        "install": t["install"],
        "verify": t["verify-inputs"],
        "baseline": t["baseline"] * val_scale,
        "train_steps": steps * tr["step_s"],
        "train_evals": epochs * eval_per_epoch,
        "select": t["select"] * val_scale,
        "test": t["test"] * test_scale,
        "overhead": 300,  # container start, channel download, upload
    }
    return {
        "steps": steps,
        "parts": {k: round(v, 1) for k, v in parts.items()},
        "seconds": round(sum(parts.values()), 1),
    }


def _bundle(app: Path, wheels: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(app.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                tar.add(p, arcname=p.relative_to(app).as_posix())
        for w in sorted(wheels.glob("*.whl")):
            tar.add(w, arcname=f"code/wheels/{w.name}")
    return buf.getvalue()


def _promote(s, src_prefix: str, files: dict[str, int], run_id: str) -> tuple[str, dict]:
    """Copy the run's outputs into content-addressed weights/gpubox-run--<id>/<sha>/ (H-11), the manifest last."""
    b, s3 = ft.bucket(s), s.client("s3")
    adapter = {k: v for k, v in files.items() if k.startswith("adapter/")}
    run_json = json.loads(ft.get_object(s, src_prefix + "gpubox-run.json"))
    sha = run_json["adapter"]["files"]["adapter_model.safetensors"]
    dest = f"weights/gpubox-run--{run_id}/{sha}/"
    keep = [*sorted(adapter), "gpubox-run.json", "eval.json", "golden.jsonl"]
    for key in keep:
        s3.copy_object(Bucket=b, Key=dest + key, CopySource={"Bucket": b, "Key": src_prefix + key})
    manifest = {"run": run_id, "adapter_sha256": sha, "files": keep, "base": run_json["base"]}
    s3.put_object(Bucket=b, Key=dest + "gpubox-manifest.json", Body=json.dumps(manifest).encode())
    return f"s3://{b}/{dest}", manifest


def _install_log(s, ic: str) -> list[str]:
    """What the Ray image's start script pip-installed from the bundle (the IC's own log group)."""
    logs = s.client("logs")
    group = f"/aws/sagemaker/InferenceComponents/{ic}"
    try:
        events = logs.filter_log_events(logGroupName=group, filterPattern='"Successfully installed"')["events"]
    except logs.exceptions.ResourceNotFoundException:
        return []
    return sorted({e["message"].strip()[:300] for e in events})


def _ready(run, ep: str, ic: str, deadline_s: int = 1200) -> tuple[dict, list]:
    """Until both handles are loaded (the app answers 503 "loading" before, seen as 424 ModelError)."""
    t0, seen = time.time(), []
    while time.time() - t0 < deadline_s:
        code, body, _ = sm.invoke(run, ep, ic, {"probe": "info"})
        if code == 200:
            info = json.loads(body)
            if info.get("loaded") == ["none", "tuned"] or info.get("error"):
                return {**info, "after_s": round(time.time() - t0, 1)}, seen
        elif not seen:
            seen.append({"status": code, "body": body[:200].decode(errors="replace")})
        time.sleep(10)
    raise TimeoutError("the app never loaded both handles")


@pytest.mark.aws
def test_s3_gliner2_lora_end_to_end(spike_stack):
    admin = sm.session()
    run = ft.new_run("s3")
    k, b = ft.keys(run), ft.bucket(admin)
    result: dict[str, Any] = {"passed": False, "run_id": run.run_id, "jobs": {}, "instance": INSTANCE}
    ft.record_prefixes(run)
    run.record("s3-prefix", f"s3://{b}/weights/gpubox-run--{run.run_id}/")
    trust = "true"
    if S1_JSON.exists():
        trust = str(json.loads(S1_JSON.read_text(encoding="utf-8")).get("trust_source_arn", True)).lower()
    tmp = Path(tempfile.mkdtemp(prefix="ftspike-s3-"))  # outside the repo; wheels and data
    try:
        result["image"] = ft.resolve_train_image(sm.session(read_only=True))
        outputs = spike_stack.ensure(
            CheckpointDelete="false", TrustSourceArn=trust, TrainMaxRuntimeSeconds=str(IAM_CAP_S)
        )
        t0 = time.time()
        weights = ft.stage_base(
            run, *BASE
        )  # a run-scoped copy under weights/ (attempt 2: the shared cache was emptied)
        result["stage_weights_s"] = round(time.time() - t0, 1)
        manifest = s3_data.build(tmp / "data")
        result["dataset"] = {key: manifest[key] for key in ("dataset_sha256", "seed", "dedup", "splits", "overlap")}
        data = _upload_dataset(admin, tmp / "data", k["datasets"])
        result["train_wheels"] = ft.pip_download(tmp / "deps", TRAIN_LOCK, "3.12", CPU_INDEX)
        deps = ft.upload_dir(admin, tmp / "deps", k["bundles"] + "deps/")
        code = ft.upload_dir(admin, JOB_DIR, k["bundles"] + "code/")
        rows = {s: manifest["splits"][s]["rows"] for s in ("train", "val", "test")}
        hp = {
            "base_repo": BASE[0],
            "base_sha": BASE[1],
            "dataset_sha256": manifest["dataset_sha256"],
            "epochs": 10,
            "lora_r": 4,
            "lora_alpha": 8.0,
            "task_lr": 5e-4,
            "batch_size": 8,
            "thresholds": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            "golden_n": 20,
            "bootstrap_n": 1000,
            "seed": 42,
            "min_delta": 0.0,
            "precision_floor": 0.5,
            "lock_versions": {**SHARED, "torch": "2.10.0+cpu"},
            "image": result["image"]["digest"],
        }

        def request(suffix: str, max_runtime: int, smoke: bool) -> dict:
            return ft.job_request(
                run,
                suffix,
                image=result["image"]["uri"],
                role_arn=outputs["TrainRoleArn"],
                channels={"code": code, "deps": deps, "model": weights, "data": data},
                program="gliner2_train.py",
                instance_type=INSTANCE,
                max_runtime=max_runtime,
                hyperparameters=_hp({**hp, "smoke": int(smoke)}),
                env=ENV,
                metrics=METRICS,
                entrypoint=["python", "/opt/ml/input/data/code/gliner2_train.py"],
            )

        def train(suffix: str, req: dict) -> dict:
            # Created as the draft operator (a fresh session: they last an hour); waited on and read as admin,
            # since the full job outlives an operator session (S1 already showed the operator's reads work).
            ft.create_job(ft.operator(admin, outputs, f"gpubox-ft-{run.run_id}"), run, req)
            deadline = req["StoppingCondition"]["MaxWaitTimeInSeconds"] + 900
            d = ft.wait_job(admin, req["TrainingJobName"], deadline_s=deadline)
            lines = ft.log_lines(admin, req["TrainingJobName"])
            res = {
                **ft.summary(d),
                "max_runtime_s": req["StoppingCondition"]["MaxRuntimeInSeconds"],
                "summary": _summary_line(lines),
                "step_lines": sum(ln.startswith("step=") for ln in lines),
                "val_lines": [ln for ln in lines if "val_micro_f1=" in ln],
                "progress_bar_lines": sum("it/s]" in ln or "s/it]" in ln for ln in lines),
                "log_streams": ft.log_streams(admin, req["TrainingJobName"]),
                "log_tail": [ln for ln in lines if not ln.startswith("S3-SUMMARY")][-30:],
                "checkpoints": ft.list_keys(admin, f"{k['runs']}{suffix}/checkpoints/"),
                "outputs": _job_files(admin, run, suffix, req["TrainingJobName"]),
            }
            result["jobs"][suffix] = res
            assert res["status"] == "Completed", (res["failure_reason"], res["log_tail"])
            return res

        # 1. The smoke job (32 samples, 1 epoch, the whole pipeline on small slices), which times a step.
        smoke = train("smoke", request("smoke", 1800, smoke=True))
        est = _estimate(smoke["summary"], rows, epochs=10, batch=8)
        max_runtime = math.ceil(1.5 * est["seconds"])
        worst = max_runtime / 3600 * ft.TRAIN_RATE[INSTANCE]
        result["estimate"] = {**est, "max_runtime_s": max_runtime, "worst_case_usd": round(worst, 3)}
        assert max_runtime <= IAM_CAP_S, f"full run would need {max_runtime}s > the {IAM_CAP_S}s cap: {est}"
        assert worst <= BUDGET_USD, f"full run's worst case ${worst:.2f} > ${BUDGET_USD}: {est}"

        # 2. The full job with the measured MaxRuntime.
        full = train("full", request("full", max_runtime, smoke=False))
        files = full["outputs"]
        ev, run_json = files["eval.json"], files["gpubox-run.json"]
        result["eval"] = {
            key: ev[key]
            for key in ("base_zero_shot_val", "base_setup", "tuned_val", "test", "bootstrap", "gate", "train")
        }
        result["adapter"] = run_json["adapter"]
        result["versions_train"] = run_json["versions"]

        # 3. Promote the run's outputs into the content-addressed weights/ prefix.
        adapter_uri, promoted = _promote(admin, files["prefix"], files["files"], run.run_id)
        result["promoted"] = {"uri": adapter_uri, **promoted}

        # 4. Deploy: the hero's Ray CPU DLC with two channels (base and adapter) and the vendored serve lock.
        # Only the four packages the Ray image lacks (attempt 1 resolved their whole tree: 3 GB of torch/CUDA wheels).
        result["serve_wheels"] = ft.pip_download(tmp / "serve-wheels", SERVE_WHEELS, "3.13", no_deps=True)
        bundle_key = k["bundles"] + "serve/bundle.tar.gz"
        t_b = time.time()
        body = _bundle(APP_DIR, tmp / "serve-wheels")
        admin.client("s3").put_object(Bucket=b, Key=bundle_key, Body=body)
        result["bundle"] = {"bytes": len(body), "build_and_upload_s": round(time.time() - t_b, 1)}
        model = sm.create_model(
            run,
            "model",
            sm.image("ray-cpu"),
            env={
                "GPUBOX_WEIGHTS": "/opt/ml/additional-model-data-sources/weights",
                "GPUBOX_ADAPTER": "/opt/ml/additional-model-data-sources/adapter",
            },
            data={"S3Uri": f"s3://{b}/{bundle_key}", "S3DataType": "S3Object", "CompressionType": "Gzip"},
            extra=[
                {
                    "ChannelName": "weights",
                    "S3DataSource": {"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
                },
                {
                    "ChannelName": "adapter",
                    "S3DataSource": {"S3Uri": adapter_uri, "S3DataType": "S3Prefix", "CompressionType": "None"},
                },
            ],
        )
        t_ep = time.time()
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        t_ic = time.time()
        # Two fp32 handles + Ray used 3.2 GiB in a 4 GiB local container: reserve 5 GiB for headroom.
        ic = sm.create_ic(run, ep, model, cpus=2, memory_mb=5120, startup_s=1800)
        result["ic_s"] = sm.wait_ic(run, ic, deadline_s=2400)["seconds"]
        info, loading = _ready(run, ep, ic)
        result["serve_info"], result["loading_seen"] = info, loading
        result["serve_install_log"] = _install_log(admin, ic)
        result["ic_to_both_handles_s"] = round(time.time() - t_ic, 1)
        assert not info.get("error"), info

        # 5. Replay golden.jsonl through the IC: same spans, scores within 1e-3 (borderline spans reported).
        def call(body: dict) -> dict:
            code_, out, _ = sm.invoke(run, ep, ic, body)
            assert code_ == 200, (code_, out[:300])
            return json.loads(out)

        t_r = time.time()
        result["golden_replay"] = ft.compare_golden(files["golden"], call)
        result["golden_replay"]["seconds"] = round(time.time() - t_r, 1)
        result["endpoint_live_s"] = round(time.time() - t_ep, 1)

        g = result["eval"]["gate"]
        assert full["step_lines"] > 0 and full["val_lines"], full["log_tail"]
        assert full["progress_bar_lines"] == 0, full["log_tail"]
        assert g["decision"] in {"pass", "fail", "insufficient-evidence"} and g["evidence_of_skill"] is False, g
        assert result["versions_train"]["gliner2"] == info["info"]["versions"]["gliner2"]
        assert {m: v for m, v in info["info"]["versions"].items() if m != "torch"} == {
            m: v for m, v in result["versions_train"].items() if m not in {"torch", "python"}
        }, (info["info"]["versions"], result["versions_train"])
        assert result["golden_replay"]["passed"], result["golden_replay"]
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        t_down = time.time()
        result["leftovers"] = ft.teardown(run)
        result["teardown_s"] = round(time.time() - t_down, 1)
        jobs = sum(j.get("cost_usd") or 0 for j in result["jobs"].values())
        live = result.get("endpoint_live_s", 0) + result["teardown_s"]
        result["cost_usd"] = {
            "training": round(jobs, 4),
            "endpoint_upper_bound": round(live / 3600 * ft.ENDPOINT_RATE[sm.CPU_INSTANCE], 4),
        }
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []
