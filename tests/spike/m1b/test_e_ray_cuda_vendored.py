"""Spike E (M1b, about $0.60-1.20): does a CUDA deps tree, vendored against the Ray CUDA image's freeze, serve on
ml.g6.xlarge with the gpu-3-1 AMI under network isolation, with no pip at start?

What it decides: whether the text-to-image and image-to-image refusals may point at own code on a GPU (Task 9 Step
7). It records, and doesn't calibrate, the IC start, the deps' bytes and files and their import time: GPU_DEPS are two
pure-Python wheels, tens of MB, far under deps.WARN_BYTES and vendor.MAX_TREE_FILES, which stay spec 4.4's opinions
(the synthetic-tree tests hold them). A compiled CUDA extension loaded from the deps channel against the image's torch
is not tested: no such package has been resolved against the CUDA freeze in any spike, so no pin can be chosen from
evidence (spike B already loaded a vendored .so from the channel, docs/spikes/ds/b.json).

Setup, all with gpubox's own code where gpubox has it:
- the app: render_app's blank skeleton and its app/gpubox_serve/ runtime copy, with apps/sd15_runtime's two files over
  the skeleton's; the bundle and its contract.json from prepare.ray_bundle(blank_selection(cfg), ...), as plan builds
  a blank app's;
- the weights: SD 1.5 at a pinned sha, model_files globs (M0 E's) through detect(..., patterns=) and
  weights.select(..., patterns=), staged by ship.weights.stage under render.weights_prefix(..., files=) in the kept
  weights/ cache (model_files' first real-AWS use; no default-selection prefix is made);
- the deps: vendor.vendor of GPU_DEPS (the T1's pins) against images.engine("ray-cuda"), uploaded with ds.put;
- the env: what render writes for a Ray GPU copy (render.py's Ray branch), from render.default_ic.
Every local gpubox step runs under a private HOME, so the real ~/.gpubox is never touched.

The Model (EnableNetworkIsolation), endpoint config (InferenceAmiVersion) and IC are created as the draft 0.7 spike
stack's operator (gpubox-ds-spike, made here and deleted at the end) through the ds helpers, tagged
gpubox:app=test-<run>. Instances: ml.g6.xlarge first (its live quota checked read-only before the attempt); on
InsufficientInstanceCapacity, deleted and retried once on ml.g5.xlarge as admin (ruling R7: g5 is on no allowlist).
Never p4d. When neither has a free quota slot, e.json says "blocked" and nothing is created. Teardown runs in
`finally`, and the run stops at an upper bound of STOP_USD of endpoint time (cap CAP_USD).

Evidence: docs/spikes/m1b/e.json, redacted (no account IDs, ARNs or profile names), status passed, failed or blocked.
Run once, by hand: GPUBOX_SPIKE=1 uv run --group dev --group spike --group models pytest
tests/spike/m1b/test_e_ray_cuda_vendored.py -q -x, then python -m tests.reaper.reap --verify.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import boto3
import pytest
from botocore.exceptions import ClientError

from gpubox.config import TargetName
from tests.harness import testenv
from tests.integration.containers.vendor_child import GPU_DEPS
from tests.spike import sm
from tests.spike.ds import ds
from tests.spike.ds.conftest import aws_stack  # noqa: F401  the ds spikes' stack fixture: never creates or updates it
from tests.spike.perf.common import redact

APP = Path(__file__).with_name("apps") / "sd15_runtime"
OUT = ds.REPO / "docs" / "spikes" / "m1b" / "e.json"
# The sha tests/integration/hub/test_detect_hub.py pins, and M0 E's globs (tests/spike/test_e_sd15_cuda.py)
SD15 = ("stable-diffusion-v1-5/stable-diffusion-v1-5", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14")
SD15_FILES = (
    "model_index.json",
    "*/config.json",
    "*/*.fp16.safetensors",
    "tokenizer/*",
    "scheduler/*",
    "feature_extractor/*",
)
G6, G5 = "ml.g6.xlarge", "ml.g5.xlarge"
# $/h, us-east-1 on-demand: g6's is the allowlist's (instances.json, tests/spike/perf/common.RATES); g5's is AWS's
# public SageMaker rate, an estimate here (g5 is on no allowlist, so gpubox records none)
RATES = {G6: 1.1267, G5: 1.408}
CAP_USD, STOP_USD = 3.0, 2.5  # the brief's cap, and where the run stops to leave room for the teardown
M0_E_IC_S = 198.4  # docs/spikes/m0/e.json: same model, image, AMI and instance, with pip at start, not isolated
B_IC_S = 225.6  # docs/spikes/ds/b.json v1: CPU, another model (a secondary reference only)
STARTUP_S = 900  # the IC's startup timeouts: about 4.5 x M0 E's start; a hang bills less than render's 1800 s
ENDPOINT_S = 2700  # a capacity failure took 37-39 min (docs/spikes/2026-10-12-perf-spikes-results.md)
BODY = {"inputs": "a lighthouse at dusk, watercolor", "steps": 15}
PNG = b"\x89PNG\r\n\x1a\n"
CAPACITY = re.compile(
    r"InsufficientInstanceCapacity|InsufficientCapacity|Unable to provision requested ML compute", re.I
)
ARN = re.compile(r"arn:aws[\w:/.\-*]*")
DEPS_LINE = '{"spike": "deps-imported"'
DEPS_MOUNT = "/opt/ml/additional-model-data-sources/deps"  # the deps channel when spike E ran (Task 15: one prefix)
# pip's own log lines, and any naming a requirements file (the DLC's install at start): never a word holding "pip"
PIP_LINE = re.compile(
    r"\bpip install\b|Collecting |Successfully installed|Installing collected packages|"
    r"Requirement already satisfied|requirements\.txt"
)


class CostCapError(RuntimeError):
    pass


class Budget:
    """Endpoint time per instance type, as an upper bound of what the run bills (an endpoint that never got an
    instance bills nothing, but counts here)."""

    def __init__(self) -> None:
        self.spans: list[list[Any]] = []

    def start(self, instance: str) -> None:
        self.spans.append([instance, time.time(), None])

    def stop(self) -> None:
        if self.spans and self.spans[-1][2] is None:
            self.spans[-1][2] = time.time()

    def seconds(self) -> float:
        now = time.time()
        return round(sum((t1 or now) - t0 for _, t0, t1 in self.spans), 1)

    def spent(self) -> float:
        now = time.time()
        return round(sum(((t1 or now) - t0) / 3600 * RATES[i] for i, t0, t1 in self.spans), 4)

    def left_s(self, instance: str, want: float) -> float:
        """`want` seconds, or fewer if STOP_USD would be passed first; CostCapError when nothing is left."""
        left = (STOP_USD - self.spent()) / RATES[instance] * 3600
        if left <= 60:
            raise CostCapError(f"cost guard: upper bound ${self.spent():.2f} near ${STOP_USD:.2f} (cap ${CAP_USD:.2f})")
        return min(want, left)


def scrub(obj: Any) -> Any:
    """e.json's redaction: account IDs, this machine's names (perf.common.redact), every ARN, and every .env value
    (but the region and the allowlisted types, which are public)."""
    from gpubox import instances

    public = {sm.REGION, *instances.load()}
    found = {v.strip() for k, raw in os.environ.items() if k.startswith("GPUBOX_") for v in raw.split(",")}
    values = sorted((v for v in found if len(v) >= 4 and v not in public), key=len, reverse=True)
    text = ARN.sub("<arn>", json.dumps(redact(obj), default=str))
    for v in values:
        text = text.replace(v, "<env>")
    return json.loads(text)


def write(result: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(scrub(result), indent=2) + "\n", encoding="utf-8")


@contextlib.contextmanager
def private_home(home: Path):
    """HOME for gpubox's local steps (detect, vendor, staging): its ~/.gpubox is this run's, never the real one."""
    home.mkdir(parents=True, exist_ok=True)
    old = os.environ.get("HOME")
    os.environ["HOME"] = str(home)
    try:
        yield home
    finally:
        if old is None:
            os.environ.pop("HOME", None)
        else:
            os.environ["HOME"] = old


def frozen(s: boto3.Session) -> boto3.Session:
    """The session's current credentials, frozen: what runs under private_home never calls the credential process
    (it reads the real home)."""
    c = s.get_credentials()
    if c is None:
        raise RuntimeError("the admin session has no credentials")
    f = c.get_frozen_credentials()
    return boto3.Session(
        aws_access_key_id=f.access_key,
        aws_secret_access_key=f.secret_key,
        aws_session_token=f.token,
        region_name=s.region_name,
    )


def env_for(ic: dict) -> dict[str, str]:
    """What render writes for an isolated Ray GPU copy of a model app with vendored deps (render.py's Ray branch)."""
    from gpubox.targets.sagemaker import render

    return {
        "GPUBOX_MODEL_ID": SD15[0],
        "GPUBOX_REVISION": SD15[1],
        "GPUBOX_WEIGHTS": render.WEIGHTS_MOUNT,
        # without it the replica asks Ray for no GPU, Ray hides the device, and .to("cuda") fails
        "GPUBOX_GPUS": str(ic["NumberOfAcceleratorDevicesRequired"]),
        "GPUBOX_CPUS": str(ic["NumberOfCpuCoresRequired"]),
        **render.RAY_ENV,
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": DEPS_MOUNT,
    }


def build(work: Path) -> dict:
    """The app's bundle, the vendored deps and the weights selection, by gpubox's own code under a private HOME (no
    AWS call: the Hub only). The $0 part of the spike, which a local preflight can run alone."""
    from gpubox import config
    from gpubox.config import AppConfig, CodeConfig
    from gpubox.detect import detect
    from gpubox.detect.configs import RepoFiles
    from gpubox.engines import images
    from gpubox.ship import vendor, weights
    from gpubox.targets.prepare import blank_selection, ray_bundle
    from gpubox.templates.render import render_app

    out: dict[str, Any] = {"home": work / "home"}
    app_dir = work / "app-dir"
    with private_home(out["home"]):
        render_app(app_dir)
        for name in ("deployment.py", "config.yaml"):  # the spike's two files over the skeleton's
            shutil.copyfile(APP / name, app_dir / "app" / name)
        (app_dir / "requirements.txt").write_text("\n".join(GPU_DEPS) + "\n", encoding="utf-8")
        t0 = time.monotonic()
        v = vendor.vendor(app_dir, CodeConfig(), images.engine("ray-cuda"))
        assert v is not None
        out["deps"] = {
            "requirements": list(GPU_DEPS),
            "shipped": [f"{p.name}=={p.version}" for p in v.lock.vendored],
            "provided_count": len(v.lock.provided),
            "torch_provided": "torch==2.10.0" in v.lock.provided,
            "bytes": v.packed.size,
            "files": v.packed.files,
            "sha256": v.packed.sha256,
            "vendor_s": round(time.monotonic() - t0, 1),
        }
        out["deps_path"] = v.packed.path
        cfg = AppConfig(
            deployment="spikee-0a1b2c",
            app="spikee",
            model="",
            revision="",
            template="",
            target=TargetName.SAGEMAKER,
            instance_type=G6,
            v=config.VERSION,
        )
        smoke = {"content_type": "application/json", "custom_attributes": "route=/predict", "body_base64": ""}
        contract, bundle, warned = ray_bundle(blank_selection(cfg), cfg, RepoFiles.EMPTY, app_dir, smoke)
        out["bundle"] = {
            "bytes": len(bundle.data),
            "files": len(bundle.files),
            "sha256": bundle.sha256,
            "contract_task": contract.task,
            "warnings": [w.get("code") for w in warned],
        }
        out["bundle_data"] = bundle.data
        d = detect(*SD15, patterns=SD15_FILES)
        assert d.meta.sha == SD15[1], d.meta.sha
        chosen = weights.select(d.meta.files, patterns=SD15_FILES)
        assert weights.has_weights(chosen), chosen
        names = [n for n, _ in chosen]
        out["selection"] = {
            "files": names,
            "oids": {n: o for n, o in d.meta.oids if n in set(names)},
            "sizes": dict(chosen),
        }
        out["weights"] = {
            "repo": SD15[0],
            "sha": SD15[1],
            "patterns": list(SD15_FILES),
            "files": len(names),
            "bytes": sum(sz for _, sz in chosen),
            "default_selection_bytes": sum(sz for _, sz in weights.select(d.meta.files)),
        }
    return out


def stage(art: dict, s3, bucket: str) -> str:
    """ship.weights.stage of the selection under render.weights_prefix(..., files=), in build's private HOME (its
    staging directory); `s3` must not need the credential process (frozen). The weights' S3 URI."""
    from gpubox.ship import weights
    from gpubox.targets.sagemaker import render

    sel, prefix = art["selection"], render.weights_prefix(*SD15, files=SD15_FILES)
    with private_home(art["home"]):
        t0 = time.monotonic()
        staged = weights.stage(
            s3,
            bucket=bucket,
            prefix=prefix,
            repo=SD15[0],
            sha=SD15[1],
            files=sel["files"],
            oids=sel["oids"],
            sizes=sel["sizes"],
        )
    art["weights"].update(prefix=prefix, reused=staged.get("reused"), stage_s=round(time.monotonic() - t0, 1))
    return f"s3://{bucket}/{prefix}"


def endpoint_exists(smc, name: str) -> bool:
    try:
        smc.describe_endpoint(EndpointName=name)
        return True
    except ClientError as e:
        if sm.describe_gone(e.response.get("Error", {})):
            return False
        raise


def invoke_png(op, ep: str, ic: str, deadline_s: float) -> dict:
    """InvokeEndpoint (SigV4) until a 200, or the runtime's load-failed answer (its load gave up: no retry helps)."""
    t0, first, code, body = time.time(), None, 0, b""
    while time.time() - t0 < deadline_s:
        code, body, err = ds.invoke(op, ep, ic, BODY, attrs="route=/predict")
        if code == 200:
            break
        text = body.decode(errors="replace")
        first = first or {"status": code, "error": err.get("Code"), "body": text[:500]}
        if "load-failed" in text:
            break
        time.sleep(10)
    return {"status": code, "body": body, "seconds": round(time.time() - t0, 1), "first_error": first}


def pip_log_lines(lines: list[str]) -> list[str]:
    """The log lines pip (or the image's install at start) wrote, cut to 300 characters."""
    return [x[:300] for x in lines if PIP_LINE.search(x)]


def deps_line(s, ic: str, wait_s: float = 120) -> tuple[dict | None, list[str]]:
    """The app's deps-imported JSON line from the IC's log (Ray prefixes a replica's lines), and the log's lines."""
    t0, lines = time.time(), []
    while True:
        lines = ds.log_events(s, [f"/aws/sagemaker/InferenceComponents/{ic}"])
        for line in lines:
            at = line.find(DEPS_LINE)
            if at >= 0:
                with contextlib.suppress(json.JSONDecodeError):
                    return json.loads(line[at:]), lines
        if time.time() - t0 > wait_s:
            return None, lines
        time.sleep(15)


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="a GPU endpoint: one at a time anywhere (gpu.lock)")
def test_e_ray_cuda_vendored_deps_serve_isolated_on_a_gpu(tmp_path):
    from gpubox.engines import images
    from gpubox.targets.sagemaker import render

    ami = images.engine("ray-cuda").ami
    ic_req = render.default_ic(G6)  # g5.xlarge has g6.xlarge's 4 vCPU, 16 GiB and one GPU: the same reservation
    result: dict[str, Any] = {
        "status": "failed",
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decides": "whether the image-task refusals may point at own code on a GPU",
        "ami_requested": ami,
        "m0_e_ic_s": M0_E_IC_S,
        "b_ic_s": B_IC_S,
        "rates": RATES,
        "ic_request": {**ic_req, "startup_s": STARTUP_S},
        "attempts": [],
    }
    ro = sm.session(read_only=True)
    free = {t: sm.gpu_quota_ok(ro, t) for t in (G6, G5)}
    if not any(free.values()):
        write({"status": "blocked", "reason": f"{G6} and {G5} endpoint quota in use", "at": result["at"]})
        pytest.skip(f"blocked: {G6} and {G5} endpoint quota in use")
    run = ds.new_run("e")
    s = ds.admin(run)
    result["run_id"] = run.run_id
    budget, made_stack = Budget(), False
    try:
        if ds._stack(s.client("cloudformation")) is not None:  # another session's, or in use: never changed here
            raise RuntimeError(f"{ds.SPIKE_STACK} already exists; another session may be using it")
        art = build(tmp_path / "work")
        result.update({k: art[k] for k in ("deps", "bundle", "weights")})
        weights_uri = stage(art, frozen(s).client("s3"), ds.bucket(s))
        uris = {
            "bundle": ds.put(s, run, "bundle.tar.gz", art["bundle_data"]),
            "deps": ds.put(s, run, f"deps/{art['deps']['sha256']}.tar.gz", art["deps_path"].read_bytes()),
        }
        t0 = time.monotonic()
        made_stack = True
        out = ds.ensure_spike_stack(s, **ds.SESSION_PARAMS)
        result["spike_stack"] = {"ensure_s": round(time.monotonic() - t0, 1)}
        op = ds.operator(s, out, run.run_id)
        role, image = out["RuntimeRoleArn"], images.engine("ray-cuda").uri
        gz = {"S3DataType": "S3Object", "CompressionType": "Gzip"}
        env = env_for(ic_req)
        result["env"] = env
        model = ds.create_model(
            op,
            run,
            "model",
            image,
            role,
            env=env,
            data={"S3Uri": uris["bundle"], **gz},
            extra=[
                {
                    "ChannelName": "weights",
                    "S3DataSource": {"S3Uri": weights_uri, "S3DataType": "S3Prefix", "CompressionType": "None"},
                },
                {"ChannelName": "deps", "S3DataSource": {"S3Uri": uris["deps"], **gz}},
            ],
        )
        smc = s.client("sagemaker")
        result["model_isolation"] = smc.describe_model(ModelName=model).get("EnableNetworkIsolation")
        ep, used = "", ""
        for instance, who in ((G6, "operator"), (G5, "admin")):
            attempt: dict[str, Any] = {"instance": instance, "principal": who}
            result["attempts"].append(attempt)
            if instance == G5 and result["attempts"][0].get("outcome") not in {"capacity", "quota"}:
                break
            attempt["quota_free"] = sm.gpu_quota_ok(ro, instance)  # live, read-only, before each attempt
            if not attempt["quota_free"]:
                attempt["outcome"] = "quota"
                continue
            p = op if who == "operator" else s
            cfg = ds.create_endpoint_config(
                p,
                run,
                role,
                instance_types=(instance,),
                isolated=True,
                ami=ami,
                suffix="cfg" if instance == G6 else "cfg-g5",
            )
            pv = smc.describe_endpoint_config(EndpointConfigName=cfg)
            attempt["ami_readback"] = pv["ProductionVariants"][0].get("InferenceAmiVersion")
            attempt["config_isolation"] = pv.get("EnableNetworkIsolation")
            budget.start(instance)
            ep = ds.create_endpoint(p, run, cfg)
            try:
                attempt["endpoint_s"] = sm.wait_endpoint(run, ep, deadline_s=int(budget.left_s(instance, ENDPOINT_S)))
            except RuntimeError as e:
                if isinstance(e, CostCapError) or not CAPACITY.search(str(e)):
                    raise
                attempt.update(outcome="capacity", failure=str(e)[:500])
                smc.delete_endpoint(EndpointName=ep)
                attempt["delete_s"] = sm.wait_gone(lambda name=ep: endpoint_exists(smc, name), ep, deadline_s=900)
                budget.stop()
                ep = ""
                continue
            attempt["outcome"] = "in-service"
            used = instance
            break
        if not used:
            reasons = [f"{a['instance']}: {a.get('outcome', 'not tried')}" for a in result["attempts"]]
            result.update(status="blocked", reason="no GPU instance: " + "; ".join(reasons))
            pytest.skip(result["reason"])
        result["instance"] = used
        result["ami_readback"] = next(a["ami_readback"] for a in result["attempts"] if a["instance"] == used)
        op = ds.operator(s, out, run.run_id)  # fresh: the operator's session lasts an hour
        ic = ds.create_ic(
            op,
            run,
            ep,
            model,
            "ic",
            cpus=ic_req["NumberOfCpuCoresRequired"],
            memory_mb=ic_req["MinMemoryRequiredInMb"],
            gpus=ic_req["NumberOfAcceleratorDevicesRequired"],
            startup_s=STARTUP_S,
        )
        waited = ds.wait_ic(s, ic, deadline_s=int(budget.left_s(used, STARTUP_S * 2 + 300)))
        result.update(ic_status=waited["status"], ic_s=waited["seconds"], ic_failure=waited["failure_reason"])
        if waited["status"] == "InService":
            inv = invoke_png(op, ep, ic, budget.left_s(used, 600))
            body = inv["body"]
            result.update(
                predict_status=inv["status"],
                first_200_s=inv["seconds"],
                loading=inv["first_error"],
                png=body[:8] == PNG,
                png_bytes=len(body) if body[:8] == PNG else 0,
            )
            if inv["status"] != 200:
                result["predict_body"] = body.decode(errors="replace")[:1500]
        line, lines = deps_line(s, ic)
        result["deps_imported"] = line
        result["import_s"] = (line or {}).get("import_s")
        result["log_lines"] = len(lines)
        result["pypi_lines"] = ds.pypi_lines(lines)
        result["pip_lines"] = pip_log_lines(lines)[:20]
        result["log_tail"] = [x[:300] for x in lines[-30:]] if result.get("predict_status") != 200 else []
        if waited["status"] in {"InService", "Failed"}:
            result["ic_delete_s"] = ds.delete_ic(op, ic)
        got = line or {}
        vendored = [str(got.get(k, "")) for k in ("diffusers_file", "accelerate_file")]
        checks = {
            "png_200": result.get("predict_status") == 200 and result.get("png", False),
            "no_pypi_lines": result["pypi_lines"] == [],
            "ami_read_back": result["ami_readback"] == ami,
            "isolated": result["model_isolation"] is True,
            "vendored_from_channel": bool(got) and all(f.startswith(DEPS_MOUNT) for f in vendored),
            "torch_from_image": bool(got) and not str(got.get("torch_file", "")).startswith(DEPS_MOUNT),
        }
        result["checks"] = checks
        assert all(checks.values()), checks
        result["status"] = "passed"
    except Exception as e:  # a skip (blocked) is no Exception: it keeps its status and reason
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        try:
            result["stuck"] = ds.drop_stuck_endpoints(s, run)
            result["leftovers"] = sm.teardown(run)
            budget.stop()
            result["endpoint_billed_s"] = budget.seconds()
            result["cost_usd_upper_bound"] = budget.spent()
            if made_stack:
                t0 = time.monotonic()
                result.setdefault("spike_stack", {})["delete"] = ds.delete_spike_stack(s)
                result["spike_stack"]["delete_s"] = round(time.monotonic() - t0, 1)
        finally:
            result["max_instances"] = testenv.max_instances()  # the harness's instance slots (one held)
            write(result)
    assert result["leftovers"] == []


def test_only_pips_own_log_lines_count_as_pip_lines():
    """Offline (the tooling suite): spike E's pip filter matches pip's own lines, never a word that holds "pip" (the
    first run's filter took diffusers' tqdm "Loading pipeline components" lines; e.json keeps them as pip_word_lines)."""
    tqdm = "#033[36m(ServeReplica:app:App pid=398)#033[0m #015Loading pipeline components...:  29%|##   | 2/7"
    pip = [
        "Collecting diffusers==0.41.0",
        "(ServeReplica pid=1) Successfully installed diffusers-0.41.0",
        "Installing collected packages: zipp",
        "Requirement already satisfied: torch in /usr/local/lib",
        "+ pip install -r /opt/ml/model/code/requirements.txt",
        "Installing packages from requirements.txt",
    ]
    assert pip_log_lines([tqdm, "Ray Serve started", *pip]) == pip
