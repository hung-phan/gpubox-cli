"""T2 GPU: SGLang diffusion on SageMaker, for real (plan Task 6; the human, 2026-10-23: "Yes, run it when the code
passes review (up to about $44)"). Two legs on ml.p4d.24xlarge (8 x A100 40 GB) in us-east-1, both required (ruling
I12), in order: the image leg runs only when the video leg passed in the same run (VIDEO_PASSED), so a failure costs one
leg's worst case, not two.

Leg 1, video (Wan-AI/Wan2.2-TI2V-5B-Diffusers at its pin): one replica over the 8 GPUs, SGLang's own split.
1. Offline, before any AWS call: plan's pure half on the Hub's small files (prepare, fit_error, engine_render): engine
   sglang, WanPipeline, no fit error on the type (C1), the layout (8 GPUs, 1 replica, no split, no FSDP), the argv.
2. Read-only pre-checks: us-east-1; the region's live p4d plus this run's 2 under P4D_CAP, and 1 free in the endpoint
   quota (L-09F79647; the plan's surge instance is used only by an update, which this run never makes); the standing
   check finds nothing of the deployment; the staging directory on a disk with room (scratch_refusal).
3. The plan (gpubox init at the pin, no app/; startup_timeout 30m; init's wake and warm window): check_plan, hard.
4. Deploy, to one copy serving; the ping names the pipeline and the GPUs (I8); SGLang's split, placement and first
   error lines from gpubox logs.
5. Jobs through `gpubox invoke --job`: J1 text to video, J2 image to video (--image), J3 the model's full shape (121
   frames, 50 steps) run as the real hangup: SIGTERM once "job <id> submitted" is on stderr, then fetch and delete
   while it runs are not-done, the exit is job-interrupted naming the job, and its printed resume line fetches it;
   J4 three raw submits at once (two accepted, the third busy); J5 a path in `extra` (bad-request) and an unknown id
   (job-gone). Every output is checked, then deleted (no media in the repo).
6. Down: the receipt leaves nothing; Describe finds no endpoint, IC or endpoint config; the standing check finds none of
   the plan's blobs down didn't keep; then the reaper. On any exception the finally takes the deployment down first.

Leg 2, images (Tongyi-MAI/Z-Image-Turbo at its pin), layout A only: 8 replicas of 1 GPU (--dp-size 8, and
--use-fsdp-inference false beside it, the Task 4 ruling); the ping says 8 replicas; one job alone, then 8 at once (the
cap is 16), each a PNG Pillow opens; the wall time of the 8 against the one.

What gpubox controls fails at once (the plan, the protocol's codes by name: busy, job-gone, not-done, bad-request,
job-interrupted). What SGLang, the model or SageMaker does otherwise is a FINDING, asserted empty only after down and
the reaper: a start that fails, a job that fails, an MP4 without ftyp, J3 slower than 1800 s, other than one instance,
a queue that didn't answer two accepted and one busy. job-incomplete and job-timeout aren't reachable on a real copy
(the parts always add up; the deadline is 4 h): tests/unit/test_invoke_job.py holds them.

Evidence: docs/spikes/te/sglang.json with GPUBOX_SPIKE_RECORD=1, else .integration/evidence/sglang.json (git-ignored);
no account information. Cost (ml.p4d.24xlarge $25.2513/h, billed whole; staging the 34 and 33 GB comes before each
endpoint, unbilled): about 54 endpoint min, about $23; at worst about 104 min, about $44 (leg 1 passes, leg 2's start
fails and is held until its IC leaves Creating). Wall time about 1 h 15 min plus staging. Run it with TMPDIR on a disk
path: /tmp here is a RAM tmpfs, and the test's HOME (the staging directory) is under pytest's basetemp."""

import contextlib
import io
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image

from gpubox import instances, state, targets
from gpubox.card.lines import EngineCard
from gpubox.config import AppConfig, TargetName, UserConfig
from gpubox.contracts import catalog
from gpubox.detect import detect
from gpubox.engines import images
from gpubox.engines.planners import engine_render
from gpubox.errors import GpuboxError
from gpubox.ship import weights
from gpubox.ship.bundle import adapter_bundle
from gpubox.targets.aws_session import scrub
from gpubox.targets.base import PlanContext
from gpubox.targets.prepare import prepare
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.preflight import quota_value
from gpubox.targets.sagemaker.target import fit_error
from tests.harness import testenv
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_fill_node import (
    P4D_CAP,
    finding,
    ic_state,
    live_of,
    running_instances,
    said,
    wait_for,
)
from tests.integration.aws.test_t2_vllm_layout import gone, minutes, up_since
from tests.integration.aws.test_t2_vllm_tp import FIXTURES, evidence_path, scratch_refusal

TYPE, GPUS = "ml.p4d.24xlarge", 8
RUN_PEAK = 2  # the slots it holds: one instance, and the plan's ceiling allows a surge one (MaxInstanceCount 2)
OFFLINE_DEP = "sglang-offline-0a1b2c"  # step 1's deployment, in the test HOME's index only


@dataclass(frozen=True)
class Leg:
    model: str  # a test fixture, never product code (the model-name guard scans src/)
    task: str
    pipeline: str
    gpus: int  # a replica's
    replicas: int
    flags: tuple[str, ...]  # the render's flags after --num-gpus
    layout: str  # how the card's layout line starts


LEGS = {
    "video": Leg(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "text-to-video",
        "WanPipeline",
        8,
        1,
        (),
        "layout:   1 copy x 8 GPUs (NVLink): video: each job over every GPU of its replica",
    ),
    # replicas > 1: the render says no FSDP, so SGLang's auto mode can't turn it on beside --dp-size (Task 4, I1)
    "image": Leg(
        "Tongyi-MAI/Z-Image-Turbo",
        "text-to-image",
        "ZImagePipeline",
        1,
        8,
        ("--dp-size", "8", "--use-fsdp-inference", "false"),
        "layout:   1 copy x 8 GPUs (NVLink): 8 replicas x 1 GPU: images: a replica on the fewest GPUs",
    ),
}
PLACEMENT = "placement: SGLang's auto mode keeps the DiT on the GPUs"
JOBS = "jobs:     calls are jobs (gpubox invoke --job)"
PROMPT = "A red fox runs through fresh snow at dawn"
J1 = {"prompt": PROMPT, "size": "1280x704", "num_frames": 25, "num_inference_steps": 8, "seed": 1}
J3 = {"prompt": PROMPT, "size": "1280x704", "num_frames": 121, "num_inference_steps": 50, "seed": 2}  # 96 by default
# M14's 4k+1 frames; enough work that none ends while the three CLI processes start (review I2), inside J4_S
QUEUE = {"prompt": PROMPT, "size": "1280x704", "num_frames": 25, "num_inference_steps": 20}
IMAGE = {"prompt": "A lighthouse on a cliff at sunset, oil painting", "size": "1024x1024", "num_inference_steps": 8}
PNG = b"\x89PNG\r\n\x1a\n"
MP4_MIN = 10_000  # bytes: an MP4 of frames, not a header
J3_SLOW_S = 1800
JOB_S, SUBMIT_S, J4_S = 2700, 600, 300  # a --job call's bound, the submitted line's, each J4 job's wait
# The brief's cost table: the worst case is about 104 endpoint min (about $44), with a failed leg-2 start at about 73
LEG2_WORST_MIN, CAP_MIN = 73, 104
SUBMITTED = re.compile(r"job (\S+) submitted; ")
RESUME = re.compile(r"--data '(\{[^']*\})'")
SPLIT = re.compile(r"Automatically enabled CFG parallel|Automatically set ulysses_degree")
PLACED = re.compile(r"performance[ _]mode|offload|fsdp", re.IGNORECASE)
ERROR = re.compile(r"\bERROR\b|Traceback")
EVIDENCE = harness.REPO / "docs/spikes/te/sglang.json"  # the tracked evidence: written only with GPUBOX_SPIKE_RECORD=1
RUN: dict = {"video_passed": False, "video": None, "image": None, "minutes": 0.0}  # one run's legs, in order


def want_argv(kind: str, dep: str) -> list[str]:
    return ["--num-gpus", str(GPUS), *LEGS[kind].flags, "--performance-mode", "auto", "--served-model-name", dep]


def offline(kind: str, where: Path, dep: str = OFFLINE_DEP) -> dict:
    """Step 1, no AWS call: plan_deploy's pure half for the leg's fixture at its pin on TYPE, from the Hub's small files
    (prepare's refusals and staged files, fit_error, engine_render)."""
    leg = LEGS[kind]
    sha = FIXTURES[leg.model]["sha"]
    state.put_deployment(dep, {"target": "sagemaker", "state": "initialized", "app_dir": str(where)})
    found = detect(leg.model, sha)
    cfg = AppConfig(
        deployment=dep,
        app="t2",
        model=leg.model,
        revision=sha,
        template="",
        target=TargetName.SAGEMAKER,
        instance_type=TYPE,
    )
    p = prepare(PlanContext("deploy", cfg, UserConfig(), harness.REGION, found, app_dir=where))
    eng = engine_render(p.sel, cfg, p.files, instance=TYPE, weights_bytes=p.size, staged=p.selected)
    return {
        "sel": p.sel,
        "eng": eng,
        "pipeline": found.files.model_index.get("_class_name"),
        "dep": dep,
        "fit": fit_error(cfg, p, found.meta, TYPE, cpu_size=p.size, accept=False),
        "largest": max(n for _, n in p.selected),
    }


def check_offline(kind: str, got: dict) -> None:
    leg, eng = LEGS[kind], got["eng"]
    assert (got["sel"].engine, got["sel"].task, got["pipeline"]) == ("sglang", leg.task, leg.pipeline), got["sel"]
    assert got["fit"] is None, got["fit"]
    lay = eng.sglang
    assert (lay.gpus, lay.replicas, lay.split, lay.fsdp, lay.fits) == (leg.gpus, leg.replicas, None, False, True), lay
    argv = json.loads(eng.env["GPUBOX_SGLANG_ARGV"])
    assert argv == want_argv(kind, got["dep"]), argv
    if lay.replicas > 1:  # the deploy-time check: no FSDP beside replicas
        assert argv[argv.index("--use-fsdp-inference") + 1] == "false", argv


def one(doc: dict, kind: str) -> dict:
    return next(r for r in doc["requests"] if r["kind"] == kind and not r.get("step"))["request"]


def check_plan(doc: dict, kind: str, dep: str, bundle_sha: str, region: str = harness.REGION) -> None:
    """Step 3, what gpubox controls of the leg's deploy plan (pure): the pinned image in the region, the GPU 4.1 AMI,
    network isolation, the adapter bundle with the code-free weights on their channel, the env, one copy of 8 GPUs on
    at most RUN_PEAK instances, and the card's layout, placement and jobs lines."""
    model, config = harness.model_request(doc), one(doc, "endpoint-config")
    c, variant = model["PrimaryContainer"], config["ProductionVariants"][0]
    assert c["Image"] == images.in_region(images.engine("sglang"), region).uri, said(c["Image"])
    assert (variant["InstanceType"], variant["InferenceAmiVersion"]) == (TYPE, images.GPU_4_1), said(variant)
    # one copy at most: a job lives in its copy's memory, so a second copy would answer a status with job-gone
    assert one(doc, "scalable-target")["MaxCapacity"] == 1, said(one(doc, "scalable-target"))
    assert (model["EnableNetworkIsolation"], config["EnableNetworkIsolation"]) == (True, True)
    src = c["ModelDataSource"]["S3DataSource"]
    assert src["S3Uri"].endswith(f"/bundles/{bundle_sha}.tar.gz") and src["S3DataType"] == "S3Object", said(src)
    [extra] = c["AdditionalModelDataSources"]
    assert extra["ChannelName"] == "weights" and extra["S3DataSource"]["S3Uri"].endswith("-nocode/"), said(extra)
    env = c["Environment"]
    assert json.loads(env["GPUBOX_SGLANG_ARGV"]) == want_argv(kind, dep), said(env["GPUBOX_SGLANG_ARGV"])
    assert (env["PYTHONPATH"], env["SGLANG_PLUGINS"]) == ("/opt/ml/model", "gpubox"), said(env)
    asked = one(doc, "inference-component")["Specification"]["ComputeResourceRequirements"]
    assert asked["NumberOfAcceleratorDevicesRequired"] == GPUS, said(asked)
    assert render.per_instance(TYPE, asked) == doc.get("per_instance", 1) == 1, said(asked)
    assert 1 <= variant["ManagedInstanceScaling"]["MaxInstanceCount"] <= RUN_PEAK, said(variant)
    lines = {x.partition(":")[0]: x for x in EngineCard.of(doc).lines()}
    assert lines["layout"].startswith(LEGS[kind].layout), said(lines["layout"])
    assert lines["placement"].startswith(PLACEMENT) and lines["jobs"].startswith(JOBS), said(lines)


def mp4_ok(data: bytes) -> bool:
    return len(data) > MP4_MIN and data[4:8] == b"ftyp"


def png_ok(data: bytes) -> bool:
    """The PNG signature, and Pillow opens it (I7)."""
    if not data.startswith(PNG):
        return False
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return False
    return True


def evidence(at: str, video: dict | None, image: dict | None, endpoint_minutes: float) -> dict:
    """The run's evidence document: the pinned SGLang image by digest, each leg's numbers, and the cost at TYPE's rate.
    No account information (the image URI's registry is left out)."""
    lock = images.lock()["sagemaker"]["sglang"]
    rate = float(instances.price(TYPE, harness.REGION)["usd"])
    return {
        "at": at,
        "region": harness.REGION,
        "instance_type": TYPE,
        "sglang": lock["version"],
        "image_digest": lock["uri"].split("@", 1)[1],
        "video": video,
        "image": image,
        "cost": {
            "rate_usd_h": rate,
            "endpoint_minutes": round(endpoint_minutes, 1),
            "usd": round(endpoint_minutes * rate / 60, 2),
        },
    }


def record(findings: list[str]) -> None:
    doc = evidence(
        RUN.setdefault("at", datetime.now(timezone.utc).isoformat(timespec="seconds")),
        RUN["video"],
        RUN["image"],
        RUN["minutes"],
    )
    path = evidence_path(os.environ, EVIDENCE, testenv.local_dir() / "evidence" / EVIDENCE.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**doc, "findings": findings}, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parsed(r: subprocess.CompletedProcess) -> dict:
    try:
        return json.loads(r.stdout)
    except ValueError:
        raise AssertionError(
            said(f"exit {r.returncode}, no JSON: {r.stderr.decode(errors='replace')[-1500:]}")
        ) from None


def call(t2, dep: str, op: dict) -> tuple[dict | None, str | None]:
    """One raw `gpubox invoke --data` of an adapter op: its reply's body, or gpubox's error code."""
    doc = parsed(t2.cli("invoke", "-d", dep, "--data", json.dumps(op), "--json", timeout=240))
    return (doc["body"], None) if "body" in doc else (None, doc["error"]["code"])


def job(t2, dep: str, body: dict, out: Path, *, image: Path | None = None) -> tuple[dict, float]:
    """One `gpubox invoke --job`: its document's job (or its error, as {"error": ...}) and the call's seconds."""
    extra = ("--image", str(image)) if image else ()
    t0 = time.monotonic()
    r = t2.cli(
        "invoke", "-d", dep, "--job", "--data", json.dumps(body), "--output", str(out), "--json", *extra, timeout=JOB_S
    )
    doc = parsed(r)
    return (doc.get("job") or {"error": doc["error"]}), round(time.monotonic() - t0, 1)


def wait_done(t2, dep: str, jid: str, bound_s: float) -> dict | None:
    """A job's raw status, long-polled until it isn't running; None when it still runs after `bound_s` (the caller's
    FINDING: never carry on as if it ended)."""
    deadline = time.monotonic() + bound_s
    while (left := deadline - time.monotonic()) > 0:
        st, code = call(t2, dep, {"op": "status", "id": jid, "wait": max(1, min(45, int(left)))})
        assert st is not None, code
        if st["status"] != "running":
            return st
    return None


def output_of(findings: list[str], name: str, got: dict, out: Path, ok) -> int:
    """A job's file checked (`ok`), then deleted: its bytes, 0 when the job failed (a FINDING)."""
    if "error" in got:
        finding(findings, f"{name}-failed", code=got["error"]["code"], cause=said(got["error"]["cause"]))
        return 0
    data = out.read_bytes()
    out.unlink()
    if not ok(data):
        finding(findings, f"{name}-not-media", bytes=len(data), head=data[:16].hex())
    return len(data)


def log_facts(t2, dep: str, t_start: float) -> dict:
    """SGLang's split line, its placement lines and the first error line since the leg began (gpubox logs, filtered,
    scrubbed)."""
    since = f"{int((time.monotonic() - t_start) // 60) + 2}m"
    text = t2.cli("logs", "-d", dep, "--since", since, timeout=300).stdout.decode(errors="replace").splitlines()
    first = next((x for x in text if SPLIT.search(x)), None)
    return {
        "split_line": scrub(first)[:300] if first else None,
        "placement_lines": [scrub(x)[:300] for x in text if PLACED.search(x)][:6],
        "first_error": next((scrub(x)[:300] for x in text if ERROR.search(x)), None),
    }


def hangup_and_resume(t2, dep: str, body: dict, out: Path, findings: list[str]) -> dict:
    """J3 as the real hangup: a child `gpubox invoke --job`; once stderr says "job <id> submitted", fetch and delete
    while it runs are refused not-done, then SIGTERM: job-interrupted naming the job, no file. The job's raw status until
    done (its inference_time_s), then the printed resume line fetches it."""
    argv = ["invoke", "-d", dep, "--job", "--data", json.dumps(body), "--output", str(out), "--json"]
    t0 = time.monotonic()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", *argv],
        cwd=harness.REPO,
        env=t2.env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p.stderr is not None
    lines: queue.Queue[str] = (
        queue.Queue()
    )  # every stderr line, from a reader thread (review M2: no buffered line lost)
    seen: list[str] = []

    def read(pipe) -> None:
        for x in pipe:
            lines.put(x)
        lines.put("")  # the child closed stderr

    threading.Thread(target=read, args=(p.stderr,), daemon=True).start()
    try:
        jid = None
        while jid is None:
            line = lines.get(timeout=max(1.0, SUBMIT_S - (time.monotonic() - t0)))  # queue.Empty: no line in time
            assert line, said(f"the child ended (exit {p.wait()}) before its submitted line")
            seen.append(line)
            jid = (m := SUBMITTED.match(line)) and m[1]
        early = [
            call(t2, dep, {"op": op, "id": jid, **extra}) for op, extra in (("fetch", {"part": 0}), ("delete", {}))
        ]
        assert early == [(None, "not-done")] * 2, early  # never t2 in an assert: its repr names the account
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=180)  # its one stdout document is small: no pipe fills before the exit
        stdout = p.stdout.read() if p.stdout else ""
        rest = "".join(seen)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    err = json.loads(stdout)["error"]
    assert (p.returncode, err["code"]) == (15, "job-interrupted") and f"job {jid}" in err["cause"], said(stdout + rest)
    resume = RESUME.search(err["fix"])
    assert resume and json.loads(resume[1]) == {"id": jid} and not out.exists(), said(err)
    # review B1: the whole of J3 within J3_SLOW_S; past it, no resume fetch (down ends the job)
    st = wait_done(t2, dep, jid, J3_SLOW_S - (time.monotonic() - t0))
    done_s = round(time.monotonic() - t0, 1)
    entry = {"name": "j3", "params": body, "job_s": done_s, "inference_time_s": None, "bytes": 0}
    if st is None:
        finding(findings, "j3-slow", job_s=done_s, bound_s=J3_SLOW_S)
        return entry
    entry["inference_time_s"] = took = st.get("inference_time_s")
    if (took or 0) > J3_SLOW_S:
        finding(findings, "j3-slow", job_s=done_s, inference_time_s=took, bound_s=J3_SLOW_S)
    if st["status"] != "done":
        finding(findings, "j3-failed", status=st["status"], error=said(st.get("error", "")))
        return entry
    got, _ = job(t2, dep, json.loads(resume[1]), out)
    return entry | {"bytes": output_of(findings, "j3", got, out, mp4_ok)}


def video_jobs(t2, dep: str, scratch: Path, findings: list[str]) -> dict:
    """Step 5 of the video leg: J1-J5 (the module's docstring)."""
    out, jobs = scratch / "video.mp4", []
    png = scratch / "image.png"
    png.write_bytes(catalog.load().example("image.png"))
    for name, body, image in (("j1", J1, None), ("j2", J1, png)):
        got, took = job(t2, dep, body, out, image=image)
        jobs.append(
            {
                "name": name,
                "params": body,
                "job_s": took,
                "inference_time_s": None,
                "bytes": output_of(findings, name, got, out, mp4_ok),
            }
        )
    jobs.append(hangup_and_resume(t2, dep, J3, out, findings))
    # J4, the queue: three raw submits at once; anything refused is busy, by name
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(lambda _: call(t2, dep, {"op": "submit", **QUEUE}), range(3)))
    ids, codes = [b["id"] for b, code in got if b is not None], sorted(code for _, code in got if code)
    assert set(codes) <= {"busy"}, codes
    if (len(ids), codes) != (2, ["busy"]):
        finding(findings, "j4-queue", accepted=len(ids), refused=codes)
    for jid in ids:
        if (st := wait_done(t2, dep, jid, J4_S)) is None or st["status"] != "done":
            finding(findings, "j4-not-done", status=st and st["status"], error=said((st or {}).get("error", "")))
            continue
        deleted = call(t2, dep, {"op": "delete", "id": jid})
        assert deleted == ({"id": jid, "deleted": True}, None), deleted
    # J5, through SageMaker: a path in extra is refused (bad-request), an unknown id is job-gone; no file either way
    for body, code in (
        ({**QUEUE, "extra": {"image_path": "/etc/passwd"}}, "bad-request"),
        ({"id": "nope_0"}, "job-gone"),
    ):
        got, _ = job(t2, dep, body, out)
        assert got.get("error", {}).get("code") == code and not out.exists(), said(got)
    return {"jobs": jobs, "queue": {"accepted": len(ids), "busy": codes.count("busy")}}


def image_jobs(t2, dep: str, scratch: Path, findings: list[str]) -> dict:
    """Step 3 of the image leg: one job alone, timed, then 8 at once (the replicas fill the node)."""
    got, one_s = job(t2, dep, {**IMAGE, "seed": 0}, scratch / "one.png")
    jobs = [
        {
            "name": "one",
            "params": IMAGE,
            "job_s": one_s,
            "inference_time_s": None,
            "bytes": output_of(findings, "one", got, scratch / "one.png", png_ok),
        }
    ]
    t0 = time.monotonic()
    with ThreadPoolExecutor(8) as pool:
        eight = list(pool.map(lambda i: job(t2, dep, {**IMAGE, "seed": i}, scratch / f"{i}.png"), range(1, 9)))
    eight_s = round(time.monotonic() - t0, 1)
    for i, (got, took) in enumerate(eight, 1):
        jobs.append(
            {
                "name": f"eight-{i}",
                "params": {**IMAGE, "seed": i},
                "job_s": took,
                "inference_time_s": None,
                "bytes": output_of(findings, f"eight-{i}", got, scratch / f"{i}.png", png_ok),
            }
        )
    harness.measured("sglang images", one_s=one_s, eight_s=eight_s)
    return {"one_s": one_s, "eight_s": eight_s, "jobs": jobs}


def run_leg(t2, approve_plan, kind: str, jobs_of) -> dict:
    """One leg, steps 1-6 (the module's docstring); `jobs_of(t2, dep, scratch, findings)` is its jobs step. Returns
    its evidence; its findings are asserted after the cleanup."""
    leg, admin = LEGS[kind], t2.admin  # never t2 in an assert: its repr names the account
    sha = FIXTURES[leg.model]["sha"]
    findings: list[str] = []
    fx: dict = {"fixture": {"model": leg.model, "sha": sha}}
    # 1. Offline, before any AWS call
    (t2.tmp / "offline").mkdir()
    pre = offline(kind, t2.tmp / "offline")
    check_offline(kind, pre)
    dep, d = t2.init_model(kind, leg.model, instance_type=TYPE, revision=sha, startup_timeout_s=1800)
    assert not (d / "app").exists()  # I4: an engine deployment has no app of its own
    # 2. Read-only pre-checks
    assert harness.REGION == "us-east-1" == admin.region_name, "this run is us-east-1 only"
    real = os.path.realpath(state.staging_dir())
    refused = scratch_refusal(
        Path("/proc/self/mountinfo").read_text(encoding="utf-8"),
        real,
        Path(real).stat().st_dev,
        shutil.disk_usage(real).free,
        weights.room_needed(pre["largest"]),
    )
    assert refused is None, refused
    up = live_of(admin, TYPE)
    free = int(quota_value(admin.client("service-quotas"), instances.load()[TYPE].quota_code)) - up
    if up + RUN_PEAK > P4D_CAP or free < 1:
        pytest.skip(
            f"{up} {TYPE} up in the region, {free} free in its endpoint quota: this run needs 1 free and "
            f"{RUN_PEAK} under {P4D_CAP}"
        )
    standing = [said(f"{i['kind']} {i['name']}") for i in t2.standing(dep)]
    assert standing == [], standing
    scratch = t2.tmp / "out"
    scratch.mkdir()
    doc, downed, since, t_start = None, False, datetime.now(timezone.utc), time.monotonic()
    try:
        # 3. The plan
        doc = harness.plan("deploy", d)
        check_plan(doc, kind, dep, adapter_bundle().sha256)
        # 4. Deploy, to one copy serving
        try:
            harness.deploy(doc, approve_plan)
        except GpuboxError as e:  # apply's start watch, the adapter's fatal line
            finding(findings, f"{kind}-start-failed", code=e.code, cause=said(e.cause), **log_facts(t2, dep, t_start))
        else:
            harness.wait_in_service(admin, dep)
            wait_for(lambda: ic_state(admin, dep)[0], lambda c: c == 1, 15 * 60, "one copy serving")
            # review M4: SageMaker's start from the endpoint's create; the wall time with staging apart
            fx["start_s"] = round(minutes(up_since(dep, since)) * 60, 1)
            fx["deploy_wall_s"] = round(time.monotonic() - t_start, 1)
            if (held := running_instances(admin, dep)) != 1:
                finding(findings, f"{kind}-instances", instances=held)
            ping, code = call(t2, dep, {"op": "ping"})
            assert ping is not None, code
            assert ping["pipeline"] == leg.pipeline and ping["replicas"] == leg.replicas, said(ping)
            if kind == "video":
                assert ping["num_gpus"] == GPUS, said(ping)
            fx |= log_facts(t2, dep, t_start)
            fx |= jobs_of(t2, dep, scratch, findings)
        # 6. Down and verify
        fx["down"] = down(t2, dep, d, doc, approve_plan)
        downed = True
    finally:
        if dep and doc is not None and not downed:  # the deployment down first, whatever failed
            with contextlib.suppress(Exception):
                down(t2, dep, d, doc, approve_plan)
        try:
            left = [said(f"{i['kind']} {i['name']}") for i in t2.reap(dep)]
        finally:
            RUN["minutes"] += minutes(up_since(dep, since))
            RUN[kind] = fx
            record(findings)
        shutil.rmtree(scratch, ignore_errors=True)  # no media kept
    assert left == [], left
    assert findings == [], "the leg's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)
    return fx


def down(t2, dep: str, d: Path, doc: dict, approve_plan) -> dict:
    """`gpubox down`'s plan applied: the receipt leaves nothing, Describe finds no endpoint, IC or endpoint config, and
    the standing check none of the plan's blobs down didn't keep (their leases released). None to take when nothing
    was recorded (not-deployed)."""
    try:
        plan = harness.plan("down", d)
    except GpuboxError as e:
        if e.code != "not-deployed":
            raise
        return {}
    rec = targets.get("sagemaker").teardown(plan, approve_plan(plan), harness.emitter(dep))["receipt"]
    assert rec["leftovers"] == [], said(rec["leftovers"])
    left = gone(t2.admin, dep, one(doc, "endpoint-config")["EndpointConfigName"])
    assert left == [], left
    standing = [
        said(f"{i['kind']} {i['name']}")
        for i in t2.standing(dep, harness.gone_prefixes(harness.blob_prefixes(doc), rec))
    ]
    assert standing == [], standing
    return {k: rec.get(k) for k in ("instances", "endpoint_hours", "usd_upper_bound")}


# ---- offline: the tooling suite (no AWS, no Hub), and step 1 on the Hub by path (-k offline)


def offline_doc(kind: str, **cfg) -> dict:
    """A deploy plan's requests and card docs for the leg, built from the Hub-copied fixtures (tests/harness/helpers.py) the
    way Task 4's render test builds them: no Hub, no AWS."""
    from gpubox.contracts.select import Selection
    from gpubox.detect.configs import parse
    from gpubox.targets.sagemaker.target import engine_doc, selection_doc
    from tests.harness.helpers import (
        SGLANG_DEP,
        WAN22,
        WAN22_STAGED,
        ZIMAGE,
        ZIMAGE_STAGED,
        pipeline_files,
        sglang_render,
    )

    leg = LEGS[kind]
    fixture, staged = (WAN22, WAN22_STAGED) if kind == "video" else (ZIMAGE, ZIMAGE_STAGED)
    eng = sglang_render(leg.task, leg.model, parse({n for n, _ in staged}, pipeline_files(fixture)), staged, **cfg)
    sel = Selection(leg.task, "sglang", "gpu", f"SGLang serves the repo's {leg.pipeline} natively", "")
    inp = render.Inputs(
        deployment=SGLANG_DEP,
        app="test-wan",
        model=leg.model,
        revision="0" * 40,
        instance_type=TYPE,
        engine=eng.engine,
        bucket="gpubox-123456789012-us-east-1",
        runtime_role_arn="arn:aws:iam::123456789012:role/gpubox-runtime",
        bundle_sha256=adapter_bundle().sha256,
        weights_files=tuple(n for n, _ in staged),
        env=eng.env,
        isolated=True,
        ic=eng.ic,
        startup_s=eng.startup_s,
        target=eng.target,
        surge=render.SURGE,
    )
    return {
        "deployment": inp.deployment,
        "instance_type": TYPE,
        "selection": selection_doc(sel, "balanced"),
        "engine": engine_doc(eng, sel, instance=TYPE),
        "requests": render.deploy_requests(inp),
    }


@pytest.mark.parametrize("kind", LEGS)
def test_the_plan_check_passes_each_legs_plan_and_refuses_a_changed_one(kind):
    from tests.harness.helpers import SGLANG_DEP

    doc = offline_doc(kind)
    check_plan(doc, kind, SGLANG_DEP, adapter_bundle().sha256, region="us-east-1")
    with pytest.raises(AssertionError):  # a replica on 4 GPUs is another layout, another argv
        check_plan(offline_doc(kind, gpus=4), kind, SGLANG_DEP, adapter_bundle().sha256, region="us-east-1")
    with pytest.raises(AssertionError):  # another adapter
        check_plan(doc, kind, SGLANG_DEP, "0" * 64, region="us-east-1")
    two = json.loads(json.dumps(doc))
    one(two, "scalable-target")["MaxCapacity"] = 2
    with pytest.raises(AssertionError):  # a second copy wouldn't know the first's jobs
        check_plan(two, kind, SGLANG_DEP, adapter_bundle().sha256, region="us-east-1")


def test_the_media_checks_take_an_mp4_and_a_png_pillow_opens():
    mp4 = b"\x00\x00\x00\x20ftypisom" + bytes(MP4_MIN)
    assert mp4_ok(mp4) and not mp4_ok(mp4[:MP4_MIN]) and not mp4_ok(b"\x00" * 4 + b"moov" + bytes(MP4_MIN))
    png = catalog.load().example("image.png")
    assert png_ok(png) and not png_ok(png[:40]) and not png_ok(b"\xff\xd8\xff" + png[3:])


def test_the_evidence_has_the_briefs_shape_and_no_account():
    video = {
        "fixture": {"model": "m", "sha": "s"},
        "start_s": 1.0,
        "split_line": None,
        "placement_lines": [],
        "jobs": [],
        "queue": {"accepted": 2, "busy": 1},
    }
    doc = evidence("2026-10-24T00:00:00+00:00", video, None, 60.0)
    assert set(doc) == {"at", "region", "instance_type", "sglang", "image_digest", "video", "image", "cost"}
    assert doc["cost"] == {"rate_usd_h": 25.2513, "endpoint_minutes": 60.0, "usd": 25.25}
    assert doc["sglang"] == "0.5.22" and doc["image_digest"].startswith("sha256:")
    assert not re.search(r"\d{12}|arn:", json.dumps(doc))


@pytest.mark.network  # the Hub's small files at the pins; never the weights
@pytest.mark.parametrize("kind", LEGS)
def test_each_legs_offline_step_plans_what_the_t2_asserts(kind, gpubox_home, tmp_path):
    check_offline(kind, offline(kind, tmp_path))


# ---- the T2: both legs, the image leg only after the video leg passed in this run


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one ml.p4d.24xlarge SGLang endpoint at a time (gpu.lock)")
@pytest.mark.aws_instances(RUN_PEAK)  # one instance, and the plan's ceiling's surge one
def test_sglang_video_jobs_on_every_gpu_then_down_leaves_nothing(t2, approve_plan):
    run_leg(t2, approve_plan, "video", video_jobs)
    RUN["video_passed"] = True


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one ml.p4d.24xlarge SGLang endpoint at a time (gpu.lock)")
@pytest.mark.aws_instances(RUN_PEAK)
def test_sglang_image_replicas_fill_the_node_then_down_leaves_nothing(t2, approve_plan):
    if not RUN["video_passed"]:  # ruling I12's order: a failed video leg costs one leg's worst case, not two
        pytest.skip("the image leg runs only after the video leg passed in the same run")
    if RUN["minutes"] + LEG2_WORST_MIN > CAP_MIN:  # the main session's ruling (review I1): the human's ~$44 holds
        findings: list[str] = []
        finding(
            findings,
            "image-leg-skipped-over-budget",
            leg1_min=round(RUN["minutes"], 1),
            leg2_worst_min=LEG2_WORST_MIN,
            cap_min=CAP_MIN,
        )
        record(findings)
        pytest.fail("FINDING (not a pass): " + findings[0])
    run_leg(t2, approve_plan, "image", image_jobs)
