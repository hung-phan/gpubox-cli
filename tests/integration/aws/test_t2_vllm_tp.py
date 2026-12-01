"""T2 GPU: vLLM tensor parallel on a multi-GPU type, for real (the human, 2026-10-16: "sure, why not"). A copy pinned
to some of the instance's GPUs (`gpus = 2`) reserves only those: vLLM's tensor_parallel_size equals the GPUs
reserved (SM_VLLM_TENSOR_PARALLEL_SIZE), and the IC's CPU cores and memory follow in proportion (render.gpu_ic). Unit
tests (tests/unit/test_multi_gpu.py) pin all of that on made-up configs; this runs it on SageMaker once.

The fixture is MODEL at its pinned sha (tests/fixtures/models.json): 14.77 B bfloat16 parameters, 29.54 GB of weights
(the Hub's per-dtype count), 40 attention heads and 8 KV heads, Apache-2.0, not gated. On the A100 type (40 GB a GPU):
instances.fit needs the weights plus vLLM's own overhead: 32.5 GB, within one GPU's 38.7 (90 %) but leaving little KV
cache, and within two's 77; 40 and 8 heads split over 2 (sizing.tp_skip_reason). The app sets `gpus = 2`, so this tests
tensor parallel 2 whatever layout the measured rule would pick on the 8-GPU type. `choice` runs that selection offline
(the Hub's small files only); test_the_plan_reserves_two_gpus_at_tensor_parallel_two asserts it (a network test: run it
by path, make test-hub doesn't collect this directory), and the T2 runs it again before its first AWS call.

The T2 deploys it on GPUBOX_AWS_LLM_INSTANCE (harness.llm_instance; skipped unless that type has TP or more GPUs), checks
the plan (engine line, env, IC request, the billed-whole warning) and the live IC's ComputeResourceRequirements, then
serves through gpubox ui's /r/ proxy with the OpenAI SDK (one chat completion, one stream) and once through `gpubox
invoke` (boto3's InvokeEndpoint), records the measured times in EVIDENCE (docs/spikes/te/vllm-tp.json only with
GPUBOX_SPIKE_RECORD=1, else .integration/evidence/: the model, the instance type and the numbers; no account
information), then runs down and checks nothing is left (its receipt, the
standing check, the reaper). What gpubox controls fails at once; what vLLM or the model does otherwise is a FINDING,
asserted empty only after the cleanup (harness.finding).

Staging (since 2026-10-16): the weights (about 30 GB) go through this machine one file at a time, under the gpubox
home's staging directory (ship/weights.stage, ~/.gpubox/staging), so the disk holds the largest file (a few GB), not
the model, and gpubox refuses a file that can't fit before its download. The test's HOME is the private one under
pytest's basetemp, which follows TMPDIR: where /tmp is a RAM tmpfs, run with TMPDIR (or --basetemp) on a disk path.
The harness check stays (scratch_refusal): before any AWS call it refuses a staging directory on a memory filesystem,
or one without room for the largest file with gpubox's own margin (weights.room_needed).

Cost: one ml.p4d.24xlarge ($25.2513/h, billed whole) for about 25-40 min (staging comes before the endpoint, so it isn't
billed; then the instance start, the image and the 30 GB load, a few calls, down): about $11-17, up to about $30 with a
slow GPU start. Wall time about 35-60 min with the download and upload of the weights. The weights prefix is
content-addressed, but it is reused only after an earlier run failed before down (the reaper keeps weights/): a passing
run's down deletes it, so every run after a passing one stages the 30 GB again."""

import json
import os
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import openai
import pytest
from openai.types.chat import ChatCompletionMessageParam

from gpubox import instances, state, targets
from gpubox.card.lines import EngineCard
from gpubox.config import APP_FILE, AppConfig, TargetName, load_app
from gpubox.contracts import sizing
from gpubox.contracts.select import Selection
from gpubox.detect import detect
from gpubox.engines.planners import EngineRender, engine_render
from gpubox.events import parse_ts, read_events
from gpubox.ship import weights
from gpubox.targets.prepare import select_engine
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.instance_walk import check_fit, gpu_float32
from gpubox.targets.sagemaker.plan_warnings import billed_whole_warning
from gpubox.targets.sagemaker.target import engine_doc, selection_doc
from gpubox.ui.proxy_key import ProxyKey
from tests.harness import testenv
from tests.integration.aws import t2 as harness

FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text(encoding="utf-8"))
# Test fixture, never product code (gpubox has no model-specific code; the model-name guard scans src/)
MODEL = "Qwen/Qwen3-14B"
SHA = FIXTURES[MODEL]["sha"]
TP = 2  # the app's gpus pin, and so vLLM's tensor parallel size (one A100 would hold the weights too)
A100 = "ml.p4d.24xlarge"
EVIDENCE = harness.REPO / "docs/spikes/te/vllm-tp.json"  # the tracked evidence: written only with RECORD_SWITCH=1
RECORD_SWITCH = "GPUBOX_SPIKE_RECORD"  # the same switch as test_t2_p6_session_policy.py
CHAT_ROUTE = "/v1/chat/completions"
HI: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Say hi in one word."}]
COUNT: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Count from 1 to 200, one number per line."}]
# The model's chat template has a thinking switch (select's reasoning-max-len): off for these calls, so a small
# max_tokens is all answer. vLLM passes chat_template_kwargs to the template.
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
CHAT_TOKENS = 32
STREAM_TOKENS = 256  # enough decode steps for a rate (ignore_eos: the stream runs all of them)
SCRATCH_FS = {"tmpfs", "ramfs"}  # filesystems held in memory: never where 30 GB of weights go

finding = harness.finding


@dataclass(frozen=True)
class Choice:
    """What plan selects and renders for MODEL on an instance type, from the Hub's small files (no AWS call)."""

    sel: Selection
    eng: EngineRender
    lines: list[str]  # consent's engine lines
    staged: int  # the bytes plan stages
    stored: int  # one copy of the weights (sizing.stored_bytes), what the TP search fits
    config: dict  # config.json
    largest: int = 0  # the largest file plan stages: the most the staging directory holds at once


def choice(
    instance: str,
    model: str = MODEL,
    sha: str = SHA,
    *,
    gpus: int | None = TP,
    goal: str = "balanced",
    ep: bool | None = None,
) -> Choice:
    """plan_deploy's pure half for `model` at `sha` on `instance` (the app's gpus, goal and [engine_args]
    enable_expert_parallel: test_t2_vllm_layout's layouts): the staged size as prepare sums it, the selection with
    the [engine_args] init proposes (its reasoning parser), check_fit, and engine_render with the Hub's per-dtype
    counts, then the engine doc and consent's engine lines from them."""
    found = detect(model, sha)
    meta, files = found.meta, found.files
    staged = sum(n for _, n in weights.select(meta.files))
    base = AppConfig(
        deployment="tp-choice-0a1b2c",
        app="a",
        model=model,
        revision=sha,
        template="",
        target=TargetName.SAGEMAKER,
        instance_type=instance,
        gpus=gpus,
        goal=goal,
    )
    proposed = dict(select_engine(base, meta, files, staged, False).proposed_args)  # init's
    cfg = replace(base, engine_args=proposed | ({} if ep is None else {"enable_expert_parallel": ep}))
    sel = select_engine(cfg, meta, files, staged, False)
    cpu = sizing.cpu_bytes(dict(meta.dtypes), files.config, staged)
    check_fit(model, staged, instance, cpu_size=cpu, gpu_float32=gpu_float32(sel, files), family=sel.engine)
    eng = engine_render(
        sel, cfg, files, instance=instance, weights_bytes=staged, cpu_size=cpu, params=dict(meta.dtypes)
    )
    lines = EngineCard.of({"selection": selection_doc(sel, cfg.goal), "engine": engine_doc(eng, sel)}).lines()
    largest = max(n for _, n in weights.select(meta.files))
    stored = sizing.stored_bytes(dict(meta.dtypes), staged)
    return Choice(sel, eng, lines, staged, stored, dict(files.config), largest)


def per_gpu_times(instance: str, n: int) -> dict:
    """One GPU's ComputeResourceRequirements on `instance` (render.gpu_ic), each count times `n`."""
    return {k: v * n for k, v in render.gpu_ic(instance, 1).items()}


def engine_line(lines: list[str]) -> str:
    return next(x for x in lines if x.startswith("engine:"))


def scratch_refusal(mountinfo: str, path: str, dev: int, free: int, need: int) -> str | None:
    """Why the staging directory at `path` can't take the weights staging (`need` bytes free: the largest file and
    gpubox's margin, weights.room_needed), or None. `mountinfo` is
    /proc/self/mountinfo and `dev` is os.stat(path).st_dev. The filesystem is the one of the mount in use at `path`:
    of the mounts that hold `path`, those whose device is `dev` (all of them when none is, as on btrfs), the longest
    mount point, and of two mounts on the same point the later one (the kernel lists them in mount order, and the last
    mount on a point hides the ones under it)."""
    held: list[tuple[str, str, int]] = []  # (mount point, fstype, device) in mountinfo's order
    for line in mountinfo.splitlines():
        head, sep, tail = line.partition(" - ")
        parts, rest = head.split(), tail.split()
        if not sep or len(parts) < 5 or not rest or ":" not in parts[2]:
            continue
        major, minor = parts[2].split(":", 1)
        point = parts[4].replace("\\040", " ")
        if path == point or path.startswith(point.rstrip("/") + "/"):
            held.append((point, rest[0], os.makedev(int(major), int(minor))))
    pool = [m for m in held if m[2] == dev] or held
    best, fstype = "", ""
    for point, fs, _ in pool:
        if len(point) >= len(best):
            best, fstype = point, fs
    if fstype in SCRATCH_FS:
        return (
            f"the staging directory {path} is on {fstype} (memory): staging writes up to {need / 1e9:.1f} GB "
            "there at once; set TMPDIR (pytest's basetemp, which holds the test's HOME) to a disk path"
        )
    if free < need:
        return f"the staging directory {path} has {free / 1e9:.1f} GB free, under the {need / 1e9:.1f} GB it needs"
    return None


def llm_gpus() -> int:
    """GPUBOX_AWS_LLM_INSTANCE's GPU count (0 for a type that isn't allowlisted: harness.llm_instance refuses it in
    the test). Read at import for the skip, before any fixture runs."""
    t = testenv.get("GPUBOX_AWS_LLM_INSTANCE", harness.LLM_INSTANCE_DEFAULT)
    return instances.gpu_count(t) if t in instances.load() else 0


def client(srv, dep) -> openai.OpenAI:
    return openai.OpenAI(
        base_url=f"http://127.0.0.1:{srv.launch.port}/r/{dep}/v1",
        api_key=ProxyKey.home().get(),
        max_retries=0,
        timeout=300,
    )


def phase_s(evs: list[dict], start: str, end: str) -> float | None:
    """Seconds from `start`'s first event to `end`'s succeeded event in a deploy's events, or None without both."""
    t0 = next((parse_ts(e["ts"]) for e in evs if e["phase"] == start), None)
    t1 = next((parse_ts(e["ts"]) for e in evs if e["phase"] == end and e["status"] == "succeeded"), None)
    return None if t0 is None or t1 is None else round((t1 - t0).total_seconds(), 1)


def check_chat(c: openai.OpenAI, dep: str, findings: list[str]) -> None:
    """One chat completion through /r/: the answer, without the thinking (init's reasoning parser, and thinking off)."""
    r = c.chat.completions.create(model=dep, messages=HI, max_tokens=CHAT_TOKENS, extra_body=NO_THINK)
    assert r.choices, r
    content = r.choices[0].message.content
    assert content and content.strip(), r
    assert "<think>" not in content and "</think>" not in content, r
    if r.choices[0].finish_reason == "length":  # a one-word answer that ran CHAT_TOKENS: the model's, not gpubox's
        finding(findings, "chat-ran-to-the-cap", max_tokens=CHAT_TOKENS, content=content[:200])


def check_stream(c: openai.OpenAI, dep: str, findings: list[str]) -> dict:
    """One streamed chat completion through /r/: chunks arrive and the stream ends (a finish_reason, then the SDK's
    end). The first token's time and the decode rate after it, from the chunks' arrival."""
    t0 = time.monotonic()
    stream = c.chat.completions.create(
        model=dep,
        messages=COUNT,
        max_tokens=STREAM_TOKENS,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={**NO_THINK, "ignore_eos": True},
    )
    first, last, parts, finish, usage = None, None, 0, None, None
    for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage.completion_tokens
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta.content or getattr(delta, "reasoning_content", None):
            last = time.monotonic()
            first = first or last
            parts += 1
        finish = chunk.choices[0].finish_reason or finish
    assert first is not None and last is not None and parts >= 2, parts
    assert finish is not None, "the stream ended with no finish_reason"
    tokens = usage if usage else parts
    if usage is None:
        finding(findings, "stream-usage-missing", parts=parts)
    rate = (tokens - 1) / (last - first) if last > first else 0.0
    return {
        "first_token_s": round(first - t0, 3),
        "decode_tokens": tokens,
        "decode_tokens_per_s": round(rate, 1),
        "stream_parts": parts,
        "finish_reason": finish,
    }


def check_invoke(t2, dep: str) -> float:
    """One InvokeEndpoint through `gpubox invoke` (boto3): a chat reply with an answer. Its seconds."""
    body = {"messages": HI, "max_tokens": CHAT_TOKENS, **NO_THINK}
    t0 = time.monotonic()
    r = t2.cli("invoke", "-d", dep, "--route", CHAT_ROUTE, "--data", json.dumps(body), "--json", timeout=300)
    took = time.monotonic() - t0
    assert r.returncode == 0, r.stderr.decode()
    reply = json.loads(r.stdout)["body"]
    content = reply["choices"][0]["message"]["content"]
    assert content and "<think>" not in content, reply
    return round(took, 1)


def check_live_ic(admin, ic_name: str, want: dict) -> dict:
    """The IC as SageMaker holds it: InService, with the ComputeResourceRequirements the plan sent."""
    ic = admin.client("sagemaker").describe_inference_component(InferenceComponentName=ic_name)
    assert ic["InferenceComponentStatus"] == "InService", ic.get("FailureReason")
    got = ic["Specification"]["ComputeResourceRequirements"]
    assert {k: got.get(k) for k in want} == want, got
    return ic


def evidence_path(env: Mapping[str, str], tracked: Path, local: Path) -> Path:
    """Where this run's evidence goes (pure): the tracked file only with GPUBOX_SPIKE_RECORD=1, else the ignored one."""
    return tracked if env.get(RECORD_SWITCH) == "1" else local


def record(doc: dict, instance: str, measured: dict, findings: list[str]) -> None:
    """The run's numbers into EVIDENCE (with GPUBOX_SPIKE_RECORD=1; else .integration/evidence/, git-ignored, so a run
    leaves the tree clean): the model, its pin, the instance type, the GPUs and IC reserved, the times.
    No account information (no ARN, no name with the account in it)."""
    eng = doc["engine"]
    data = {
        "model": MODEL,
        "revision": SHA,
        "instance_type": instance,
        "gpus": eng["gpus"],
        "max_model_len": eng["max_model_len"],
        "kv_tokens": eng["kv_tokens"],
        "max_new_tokens": eng.get("max_new_tokens"),
        "engine": f"{eng['family']} {eng['version']} ({eng['image_tag']})",
        "where": f"{instance} IC through gpubox ui's /r/ (the chat and the stream) and gpubox invoke",
        "measured": time.strftime("%Y-%m-%d"),
        **measured,
        "findings": findings,
    }
    path = evidence_path(os.environ, EVIDENCE, testenv.local_dir() / "evidence" / EVIDENCE.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_a_run_keeps_its_evidence_out_of_the_tree_unless_asked(tmp_path):
    tracked, local = tmp_path / "docs" / "vllm-tp.json", tmp_path / ".integration" / "evidence" / "vllm-tp.json"
    assert evidence_path({}, tracked, local) == local
    assert evidence_path({"GPUBOX_SPIKE_RECORD": "0"}, tracked, local) == local
    assert evidence_path({"GPUBOX_SPIKE_RECORD": "1"}, tracked, local) == tracked


def test_the_scratch_check_refuses_a_memory_filesystem_and_too_little_room():
    """Offline (the tooling suite): the temp directory check the T2 runs before any AWS call."""
    ram, disk, root, ram2 = os.makedev(0, 40), os.makedev(259, 1), os.makedev(259, 2), os.makedev(0, 41)
    mounts = (
        "30 1 0:40 / /ram rw - tmpfs tmpfs rw\n31 1 259:1 / /workplace rw shared:1 - xfs /dev/x rw\n"
        "1 0 259:2 / / rw - ext4 /dev/y rw\n"
    )
    assert "tmpfs" in (scratch_refusal(mounts, "/ram/abc", ram, 10**12, 3 * 10**10) or "")
    assert scratch_refusal(mounts, "/workplace/t", disk, 10**12, 3 * 10**10) is None
    assert "GB free" in (scratch_refusal(mounts, "/workplace/t", disk, 10**9, 3 * 10**10) or "")
    assert scratch_refusal(mounts, "/ramx", root, 10**12, 1) is None  # /ramx is on /, not /ram
    # A tmpfs mounted over a disk temp directory: the mount in use (the path's st_dev; else the later entry) is the tmpfs
    over = mounts + "40 1 259:1 / /scratch rw - xfs /dev/x rw\n41 40 0:41 / /scratch rw - tmpfs tmpfs rw\n"
    assert "tmpfs" in (scratch_refusal(over, "/scratch/abc", ram2, 10**12, 1) or "")
    assert "tmpfs" in (scratch_refusal(over, "/scratch/abc", os.makedev(0, 99), 10**12, 1) or "")  # no st_dev match
    # The other way round (disk over tmpfs): the disk is in use, so it passes
    under = mounts + "40 1 0:41 / /scratch rw - tmpfs tmpfs rw\n41 40 259:1 / /scratch rw - xfs /dev/x rw\n"
    assert scratch_refusal(under, "/scratch/abc", disk, 10**12, 1) is None
    # A mount point with a space (\040) and optional fields before the separator
    spaced = "50 1 0:42 / /my\\040ram rw shared:7 master:2 - tmpfs tmpfs rw\n" + mounts
    assert "tmpfs" in (scratch_refusal(spaced, "/my ram/x", os.makedev(0, 42), 10**12, 1) or "")


@pytest.mark.network  # the Hub's small files at the pinned sha; never the weights
def test_the_plan_reserves_two_gpus_at_tensor_parallel_two():
    """The real select and engine_render on MODEL's real config.json and safetensors counts pick TP of the A100
    type's 8 GPUs: the app pins `gpus = 2`, the two GPUs hold the weights with vLLM's overhead, and the heads split
    over two. The layout picker's own choice is the unit tests'."""
    got = choice(A100)
    assert (got.sel.task, got.sel.engine, got.sel.accelerator) == ("chat", "vllm", "gpu"), got.sel
    heads = sizing.attention_heads(got.config)
    assert heads == (40, 8) and sizing.tp_ok(got.config, TP), heads
    assert instances.fit(got.stored, A100, gpus=TP, family="vllm")["ok"]
    assert got.eng.ic == render.gpu_ic(A100, TP) == per_gpu_times(A100, TP), got.eng.ic
    assert got.eng.env["SM_VLLM_TENSOR_PARALLEL_SIZE"] == str(TP), got.eng.env
    assert got.eng.size is not None and (got.eng.size.kv_tokens or 0) >= got.eng.size.max_model_len, got.eng.size
    assert f"{TP} of the instance's 8 GPUs, tensor parallel {TP}" in engine_line(got.lines), got.lines
    assert billed_whole_warning(A100, got.eng, harness.REGION) is None  # 8 // TP copies fill the 8 GPUs, none idle


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one GPUBOX_AWS_LLM_INSTANCE endpoint with TP of its GPUs; the GPU endpoint quota is 1")
@pytest.mark.skipif(llm_gpus() < TP, reason=f"GPUBOX_AWS_LLM_INSTANCE has fewer than {TP} GPUs: no tensor parallel")
def test_vllm_tensor_parallel_serves_through_the_proxy_and_invoke_then_down_leaves_nothing(t2, approve_plan):
    llm = harness.llm_instance()
    count = instances.gpu_count(llm)
    prefixes: tuple[str, ...] = ()
    findings: list[str] = []
    dep = ""
    # Before any AWS call: the selection still picks TP (Hub small files), and the staging directory (the test HOME's
    # ~/.gpubox/staging, where this process's apply stages) takes the largest file
    offline = choice(llm)
    assert offline.eng.ic == render.gpu_ic(llm, TP), offline.eng.ic
    real = os.path.realpath(state.staging_dir())
    refused = scratch_refusal(
        Path("/proc/self/mountinfo").read_text(encoding="utf-8"),
        real,
        Path(real).stat().st_dev,
        shutil.disk_usage(real).free,
        weights.room_needed(offline.largest),
    )
    assert refused is None, refused
    try:
        dep, app_dir = t2.init_model("tp", MODEL, instance_type=llm)
        cfg = load_app(app_dir / APP_FILE)
        cfg.revision = SHA  # init pins the Hub's main at init time; the fixture's pin is the one checked offline
        cfg.gpus = TP  # this T2 tests TP 2; the measured rule would take 4 at goal balanced on NVLink
        harness.rewrite_app(app_dir, cfg)
        assert cfg.engine_args.get("reasoning_parser"), cfg.engine_args  # init proposed it
        doc = harness.plan("deploy", app_dir)
        assert (doc["engine"]["family"], doc["instance_type"]) == ("vllm", llm), doc["engine"]
        assert doc["engine"]["gpus"] == {"reserved": TP, "instance": count}, doc["engine"]
        line = engine_line(EngineCard.of(doc).lines())
        assert f"{TP} of the instance's {count} GPUs, tensor parallel {TP}" in line, line
        env = harness.model_request(doc)["PrimaryContainer"]["Environment"]
        assert env["SM_VLLM_TENSOR_PARALLEL_SIZE"] == str(TP), env
        ic_req = next(r for r in doc["requests"] if r["kind"] == "inference-component")
        want = per_gpu_times(llm, TP)
        assert want["NumberOfAcceleratorDevicesRequired"] == TP
        assert ic_req["request"]["Specification"]["ComputeResourceRequirements"] == want, ic_req["request"]
        assert not any(w["code"] == "instance-billed-whole" for w in doc["warnings"]), doc["warnings"]  # no GPU idle
        scale = next(x for x in EngineCard.of(doc).lines() if x.startswith("scale:"))
        assert f"up to {count // TP} copies on one instance" in scale, scale
        prefixes = harness.blob_prefixes(doc)
        since = datetime.now(timezone.utc)
        t0 = time.monotonic()
        harness.deploy(doc, approve_plan)
        measured: dict = {"deploy_wall_s": round(time.monotonic() - t0, 1)}
        evs = read_events(state.events_path(dep), since)
        measured |= {
            "stage_weights_s": phase_s(evs, "stage-weights", "stage-weights"),
            "ic_create_to_in_service_s": phase_s(evs, "create-ic", "ic-in-service"),
            "deploy_to_in_service_s": phase_s(evs, "stage-weights", "ic-in-service"),
        }
        live = check_live_ic(t2.admin, ic_req["name"], want)
        measured["ic_compute"] = {k: live["Specification"]["ComputeResourceRequirements"].get(k) for k in want}
        with harness.proxy() as srv:
            c = client(srv, dep)
            check_chat(c, dep, findings)
            measured |= check_stream(c, dep, findings)
        measured["invoke_s"] = check_invoke(t2, dep)
        cap = doc["engine"].get("max_new_tokens")
        if cap and measured["decode_tokens_per_s"] and cap / measured["decode_tokens_per_s"] > sizing.NON_STREAM_S:
            # the default output cap outlasts SageMaker's 60 s even for one stream at a time: sizing's estimate is
            # too high for TP on this GPU (sizing.TP_EFFICIENCY, DECODE_SHARE)
            finding(
                findings,
                "default-cap-outlasts-a-reply",
                max_new_tokens=cap,
                decode_tokens_per_s=measured["decode_tokens_per_s"],
                non_stream_s=sizing.NON_STREAM_S,
            )
        print(f"\nMEASURED vllm tp{TP} on {llm}: {json.dumps(measured)}")
        record(doc, llm, measured, findings)
        down = harness.plan("down", app_dir)
        rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [], rec
        assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
    finally:
        if dep:
            assert t2.reap(dep) == []
    # after down, its receipt, the standing check and the reaper: the cleanup always ran first
    assert findings == [], "the run's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)
