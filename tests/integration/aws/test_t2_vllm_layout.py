"""T2 GPU (the vLLM layout picker, plan Task 4): the benchmark that sets the default layout rule from data. Two
ml.p4d.24xlarge (8 x A100 on NVLink) at once, one per fixture, each serving its fixture in its splits of LAYOUTS
(tests/harness/helpers.py): a dense 8.19 B bf16 model (TP 1, 8, 4, 2) and a 128-expert block-FP8 MoE (TP 1, TP 2, EP 8, EP 2).
The fixtures run side by side (the human, 2026-10-23: "you can run up to 8 p4d"); each runs its own layouts serially,
by recreate, since every step changes the copies an instance holds (RUN_ORDER: gpus-changed, never a surge instance).
Each fixture is its own app and deployment, its thread here plans and benches, and its deploys and downs run in their
own processes (deploy_child: gpubox's applies aren't tested in one process's threads); in-process plans and the
budget take one lock, t2.admin's reap and standing checks another.

The app per fixture: `gpubox init` pinned at the fixture's sha, on the type, goal balanced, [scale] preset "fixed" with
max 1 (one instance, k copies, so target tracking moves nothing under load); per layout `gpus` and, for the MoE,
[engine_args] enable_expert_parallel.

1. Offline, before any AWS call: each fixture's selection on the Hub's small files (test_t2_vllm_tp's choice): its
   fewest GPUs per goal, the rule's pick (LAYOUT_RULE), and every layout rendered as the matrix says.
2. Read-only pre-checks: the type has 8 GPUs on NVLink (else skip), the region is us-east-1, the region's live p4d
   (any test's, any worktree's, a leftover's) plus this run's peak of 4 fit P4D_CAP and the endpoint quota has 4 free
   (else skip), and staging (both fixtures at once) is on a disk path with room.
3. Each layout's plan, checked before its approval: tensor and expert parallel in the env, the IC's request and
   copies, BINPACK at k > 1, MaxInstanceCount at most 2, the card's layout line, and on a live IC a recreate
   (gpus-changed): a rolling update would add a surge p4d. A refusal, or a check that fails, is the layout's FINDING:
   it is never approved, and its fixture goes down, so the next layout deploys fresh. The same checks run on every
   layout's plan offline first (offline_plans, in the tooling suite).
4. Deploy to k copies serving, then vLLM's own KV size from `gpubox logs`. A layout that doesn't get there (any error
   from the deploy: vLLM can't start, a hang to the IC deadline, a failed health check; or fewer than k copies) is a
   FINDING with its code and first error line, and its fixture goes down at once (endpoint first, so an IC stuck
   Creating stops billing; teardown takes it so); its next layout deploys fresh, a first deploy again.
5. Load through InvokeEndpoint: a steady closed loop (each worker sends its next call when one returns), warm-up 16
   calls, low 8 in flight (one a GPU) for 240 answers or 150 s, high 64 (the node's scaling target) for 90 s. Every
   call's prompt has its own first line from one counter for the whole run (prefix caching).
6. FINDINGs, asserted only after cleanup: a layout that didn't serve (step 4; expert parallel on the A100 is the
   risk), over 1 % failed calls at a load, the plan's KV over vLLM's by more than 10 %, more than one instance on a
   fixture's endpoint, a high-load p50 over 55 s.
7. After each fixture: down, its receipt, no endpoint, IC or endpoint config left, the weights prefix gone (standing);
   at the end the reaper for each. A fixture that fails stops the other at its next layout (it goes down as usual)
   and is reaped at once.
8. Evidence: docs/spikes/te/vllm-layout.json with GPUBOX_SPIKE_RECORD=1 once every fixture is down, else
   .integration/evidence/; no account information. tests/unit/test_layout.py's derive turns it into target.py's
   LAYOUT_RULE, EP_FIRST and LAYOUT_MEASURED, and its pin test holds them to it.

The budget: GPUBOX_AWS_LAYOUT_BUDGET_USD (default 65) keeps the layouts layouts_within gives, and before each layout a
live check, over both fixtures against the one cap, projects the endpoint minutes so far, what the other fixture's
running layout has left, then this layout and every higher-priority layout still to run at its fixture's last served
layout's minutes (else 16), and the downs left; a layout past the budget is skipped as "budget". The cap is soft: an
admitted layout runs to its end. Cost: about 134 endpoint minutes at $25.2513/h, about $56.4, as serially; a layout
that hangs with no fatal line bills to render.ic_deadline (about 45 min), which the check then counts. Wall time about
75-80 min: the longer fixture's 4 layouts and down (about 67 min) after staging its weights (the MoE's 31 GB, about 6
min, unbilled; again after a failed layout's down)."""

import base64
import contextlib
import dataclasses
import itertools
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from botocore.config import Config
from botocore.exceptions import ClientError

from gpubox import bench, instances, state
from gpubox.card.lines import EngineCard
from gpubox.config import APP_FILE, GOALS, AppConfig, TargetName, UserConfig, bounds, load_app
from gpubox.contracts import catalog
from gpubox.contracts.select import Selection
from gpubox.detect import Detection
from gpubox.detect.configs import parse
from gpubox.detect.hub import HubMeta
from gpubox.engines import images
from gpubox.engines.planners import VllmPlanner, engine_render
from gpubox.errors import GpuboxError
from gpubox.events import parse_ts, read_events
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import RUNTIME, Endpoint, call
from gpubox.plan import build_plan
from gpubox.ship import weights
from gpubox.targets.aws_session import scrub
from gpubox.targets.base import PlanContext
from gpubox.targets.prepare import DeployPrepared
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.aws import TEMPLATE_VERSION
from gpubox.targets.sagemaker.preflight import quota_check, quota_value
from gpubox.targets.sagemaker.target import Picked, finish
from gpubox.targets.sagemaker.update import live_per_of, surge_checks, update_facts, update_mode
from tests.harness import testenv
from tests.harness.helpers import (
    DENSE_8B,
    DENSE_8B_PARAMS,
    DOWN_MIN,
    LAYOUT_MIN,
    LAYOUTS,
    MOE_FP8,
    MOE_FP8_PARAMS,
    RUN_ORDER,
    fixture,
    layouts_within,
    live_of as serving,
    prompt,
)
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_fill_node import (
    COPIES_S,
    P4D_CAP,
    finding,
    ic_state,
    live_of,
    running_instances,
    said,
    wait_for,
)
from tests.integration.aws.test_t2_rolling import Watch
from tests.integration.aws.test_t2_vllm_tp import FIXTURES, choice, phase_s, scratch_refusal

# Test fixtures, never product code (gpubox has no model-specific code; the model-name guard scans src/)
MODELS = {"dense": "Qwen/Qwen3-8B", "moe": "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"}
TYPE, GPUS = "ml.p4d.24xlarge", 8  # the type the matrix is for (the offline test's), and its GPUs: k = GPUS // gpus
ENDPOINT_PEAK = 2  # one endpoint's ceiling: one instance and the plan's surge instance, which a recreate never uses
RUN_PEAK = 2 * ENDPOINT_PEAK  # the slots it holds and the pre-check's room: the two endpoints' ceilings
CHILD_S = 3 * 3600  # a deploy_child's bound: staging, then the endpoint's and the IC's own deadlines
BUDGET, BUDGET_DEFAULT = "GPUBOX_AWS_LAYOUT_BUDGET_USD", "65"
TP_ENV, EP_ENV, EP_ARG = "SM_VLLM_TENSOR_PARALLEL_SIZE", "SM_VLLM_ENABLE_EXPERT_PARALLEL", "enable_expert_parallel"
CHAT_ROUTE, MAX_TOKENS = "/v1/chat/completions", 256
WARMUP, LOW, LOW_CALLS, LOW_S, HIGH, HIGH_S = 16, 8, 240, 150, 64, 90  # calls, in flight, answers, seconds
WARMUP_S = 150  # the warm-up's bound when calls fail
FAILED_SHARE, KV_OVER, SLOW_P50_MS = 0.01, 1.10, 55_000  # the FINDINGs' thresholds
KV_LINE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")  # vLLM's startup line, once a copy
ERROR_LINE = re.compile(r"\bERROR\b|Traceback")
EVIDENCE = harness.REPO / "docs/spikes/te/vllm-layout.json"  # the tracked evidence: written only with RECORD_SWITCH=1
RECORD_SWITCH = "GPUBOX_SPIKE_RECORD"  # the same switch as test_t2_vllm_tp.py


def picked(c, instance: str) -> tuple[int, bool, int]:
    """(GPUs a copy, expert parallel, copies an instance) of a choice's render on `instance`."""
    lay = c.eng.layout
    assert lay is not None, c.eng
    return lay.gpus, lay.ep, render.per_instance(instance, c.eng.ic)


def offline(instance: str) -> dict:
    """Step 1, no AWS call: per fixture its model and sha, the fewest GPUs per goal and the rule's pick at
    goal balanced (no gpus pin), the largest file staging holds, and every LAYOUTS layout of it rendered as the matrix
    says (hard: a refusal here would only fail later, on a paid endpoint)."""
    out = {}
    for kind, model in MODELS.items():
        sha = FIXTURES[model]["sha"]
        by_goal = {g: choice(instance, model, sha, gpus=None, goal=g) for g in GOALS}
        sel = by_goal["balanced"].sel
        assert (sel.task, sel.engine, sel.accelerator) == ("chat", "vllm", "gpu"), sel
        n, ep, _ = picked(by_goal["balanced"], instance)
        out[kind] = {
            "model": model,
            "sha": sha,
            "default_pick": {"gpus": n, "ep": ep},
            "fewest": {g: (c.eng.layout.fewest if c.eng.layout else 0) for g, c in by_goal.items()},
            "largest": by_goal["balanced"].largest,
        }
        for of, gpus, set_ep in LAYOUTS:
            if of == kind:
                got = picked(choice(instance, model, sha, gpus=gpus, ep=set_ep), instance)
                assert got == (gpus, set_ep is True, GPUS // gpus), (kind, gpus, set_ep, got)
    return out


def check_plan(doc: dict, instance: str, gpus: int, ep: bool, recreate: bool) -> dict:
    """Step 3, read-only: what gpubox controls of one layout; `recreate` on a live IC. The layout's evidence row so
    far (the plan's KV and the IC's cores: 3 vCPU a 1-GPU copy against 24 at TP 8 is a confound the evidence names)."""
    env = harness.model_request(doc)["PrimaryContainer"]["Environment"]
    got = (env.get(TP_ENV), env.get(EP_ENV))
    assert got == (str(gpus) if gpus > 1 else None, "true" if ep else None), said(got)
    entry = next(r for r in doc["requests"] if r["kind"] == "inference-component" and r["action"] == "create")
    spec, k = entry["request"]["Specification"], GPUS // gpus
    asked = spec["ComputeResourceRequirements"]
    assert asked == render.gpu_ic(instance, gpus), said(spec)
    per = doc.get("per_instance", 1)  # build_plan writes it only above 1
    assert render.per_instance(instance, asked) == per == k, said(per)
    assert spec.get("SchedulingConfig") == (render.PACKED if k > 1 else None), said(spec)
    variant = next(r for r in doc["requests"] if r["kind"] == "endpoint-config")["request"]["ProductionVariants"][0]
    ceiling = variant["ManagedInstanceScaling"]["MaxInstanceCount"]
    assert 1 <= ceiling <= ENDPOINT_PEAK, said(variant["ManagedInstanceScaling"])  # one, plus the plan's surge (N2)
    line = next(x for x in EngineCard.of(doc).lines() if x.startswith("layout:"))
    want = f"layout:   {k} {'copy' if k == 1 else 'copies'} x {gpus} GPU{'' if gpus == 1 else 's'}"
    assert line.startswith(want), said(line)
    a = doc["engine"]["availability"]
    if recreate:  # a rolling update would add a surge p4d: stop before approval
        assert (a.get("update"), a.get("update_reason")) == ("recreate", "gpus-changed"), said(a)
    eng = doc["engine"]
    return {
        "gpus": gpus,
        "ep": ep,
        "copies": k,
        "cores": asked.get("NumberOfCpuCoresRequired"),
        "kv_tokens_plan": eng.get("kv_tokens"),
        "concurrency_plan": eng.get("concurrency"),
    }


def up_since(dep: str, since: datetime) -> datetime | None:
    """When the deployment's endpoint create began, since `since` (its first create-endpoint event then; None for a
    recreate on the live endpoint): staging before it isn't billed."""
    evs = read_events(state.events_path(dep), since)
    return next((parse_ts(e["ts"]) for e in evs if e["phase"] == "create-endpoint"), None)


def minutes(since: datetime | None, until: datetime | None = None) -> float:
    return ((until or datetime.now(timezone.utc)) - since).total_seconds() / 60 if since else 0.0


def vllm_kv(t2, dep: str, t_start: float) -> tuple[int | None, str | None]:
    """vLLM's own KV size a copy since the layout's deploy began (`gpubox logs`, filtered: the least of the copies'
    startup lines, None when absent) and the first error line, scrubbed."""
    since = f"{math.ceil((time.monotonic() - t_start) / 60) + 1}m"
    text = t2.cli("logs", "-d", dep, "--since", since, timeout=300).stdout.decode(errors="replace")
    kv = [int(m.replace(",", "")) for m in KV_LINE.findall(text)]
    error = next((scrub(line)[:300] for line in text.splitlines() if ERROR_LINE.search(line)), None)
    return min(kv) if kv else None, error


def caller(dep: str, counter):
    """One benchmark call through gpubox's own InvokeEndpoint (invoke.sagemaker.call: one attempt, its 70 s read and
    its error codes), as the operator role by name, each with the next prompt of the run's one counter: (gpubox code
    or "ok", ms, completion tokens, prompt tokens)."""
    n = render.ResourceNames.of(dep)
    rt = harness.reader(dep).client("sagemaker-runtime", config=RUNTIME.merge(Config(max_pool_connections=HIGH)))
    ep = Endpoint(n.endpoint, n.ic, engine="vllm")

    def send() -> tuple[str, int | None, int, int]:
        body = {
            "messages": [{"role": "user", "content": prompt(next(counter))}],
            "max_tokens": MAX_TOKENS,
            "ignore_eos": True,
            "temperature": 0,
        }
        try:
            r = call(rt, ep, InvokeRequest(json.dumps(body).encode(), route=CHAT_ROUTE))
        except GpuboxError as e:
            return e.code, None, 0, 0
        usage = json.loads(r.body).get("usage") or {}
        return bench.OK, r.ms, usage.get("completion_tokens", 0), usage.get("prompt_tokens", 0)

    return send


def steady(send, workers: int, seconds: float, answered: int = 10**9) -> tuple[list[tuple], float]:
    """A steady closed loop: `workers` calls in flight, each worker sending its next as its last returns, until
    `seconds` pass or `answered` calls answered (bench.load's rounds would sync every call to the slowest). Every
    call's result, and the seconds it all took."""
    out: list[tuple] = []
    start = time.monotonic()

    def worker() -> None:
        while time.monotonic() - start < seconds and sum(r[0] == bench.OK for r in out) < answered:
            out.append(send())

    with ThreadPoolExecutor(workers) as pool:
        for f in [pool.submit(worker) for _ in range(workers)]:
            f.result()
    return out, time.monotonic() - start


def load(send, workers: int, seconds: float, answered: int = 10**9) -> tuple[dict, list[int]]:
    """One phase: bench.summary of its (code, ms) pairs, with tokens/s by Little's law on the closed loop (`workers`
    in flight over the answered calls' mean time, times their mean tokens: the workers' drain at the end, out of step,
    would bias a total over the wall time by layout); and the answered calls' prompt tokens."""
    results, took = steady(send, workers, seconds, answered)
    ok = [r for r in results if r[0] == bench.OK]
    s = bench.summary(workers, [(code, ms) for code, ms, *_ in results], took)
    rate = workers * statistics.mean(r[2] for r in ok) / statistics.mean(r[1] for r in ok) * 1000 if ok else 0.0
    return s | {"tok_s": round(rate, 1)}, [r[3] for r in ok]


def gone(admin, dep: str, config_name: str) -> list[str]:
    """Which of the deployment's endpoint, IC and endpoint config a Describe still finds (read-only)."""
    sm, n, left = admin.client("sagemaker"), render.ResourceNames.of(dep), []
    reads = {
        "endpoint": lambda: sm.describe_endpoint(EndpointName=n.endpoint),
        "inference-component": lambda: sm.describe_inference_component(InferenceComponentName=n.ic),
        "endpoint-config": lambda: sm.describe_endpoint_config(EndpointConfigName=config_name),
    }
    for kind, read in reads.items():
        try:
            read()
            left.append(kind)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") != "ValidationException":
                raise
    return left


def child(t2, app_dir: Path, doc: dict, label: str) -> dict:
    """The plan `doc` (a deploy, or a down) approved and applied in its own process (deploy_child), its output in a
    file under the test's tmp (a pipe nobody reads could fill): its result line, {"ok": true} or a GpuboxError's code
    and cause. Anything else it ends with fails here, scrubbed."""
    plan_file, log = t2.tmp / f"{label}.plan.json", t2.tmp / f"{label}.log"
    plan_file.write_text(json.dumps(doc), encoding="utf-8")
    with log.open("wb") as out:
        code = subprocess.run(
            [sys.executable, "-m", "tests.integration.aws.deploy_child", str(app_dir), str(plan_file)],
            cwd=harness.REPO,
            env=t2.env,
            stdout=out,
            stderr=subprocess.STDOUT,
            timeout=CHILD_S,
        ).returncode
    text = log.read_text(encoding="utf-8", errors="replace")
    try:
        result = json.loads((text.strip().splitlines() or [""])[-1])
    except ValueError:
        result = None
    assert isinstance(result, dict), said(f"{label}: deploy_child exited {code} with no result: {text[-1500:]}")
    return result


# The fixtures' config.json copies and parameter counts (tests/fixtures/configs: the Hub's at the shas), and stored
# bytes
COPIED = {"dense": (DENSE_8B, DENSE_8B_PARAMS, 16_381_470_720), "moe": (MOE_FP8, MOE_FP8_PARAMS, 31_170_000_000)}
CHAT_SEL = Selection("chat", "vllm", "gpu", "vLLM on GPU: chat", "the Hub tag text-generation")
OFFLINE_ACCOUNT = "123456789012"  # AWS's documented example account: the bucket's and role's placeholder


def offline_plans(kind: str, instance: str = TYPE) -> list[tuple[tuple[int, bool | None], dict]]:
    """Every layout of `kind`, in RUN_ORDER, as the full deploy plan document the T2 checks, built offline the way
    plan_deploy builds one after its AWS reads: engine_render on the fixture's copied config.json, the requests, the
    update mode over the layout before (a recreate of its k copies serving), reconcile, finish and build_plan. What
    those reads find stands in: the bucket and role on the example account, quotas with room (the run's pre-check),
    and the live endpoint's ceiling, the previous layout's. Pure: no Hub, no AWS. Not covered: plan_deploy's AWS reads
    themselves (live state, quotas, the stack), which only the T2 makes."""
    name, params, stored = COPIED[kind]
    config = fixture(name)
    files = parse({"config.json"}, {"config.json": json.dumps(config).encode()})
    meta = HubMeta(
        MODELS[kind],
        "0" * 40,
        "transformers",
        "text-generation",
        tuple(config.get("architectures", ())),
        (),
        False,
        files=(("model.safetensors", stored),),
        dtypes=tuple(params.items()),
    )
    smoke = {
        "body_base64": base64.b64encode(catalog.load().filled("chat.json")).decode(),
        "content_type": "application/json",
        "custom_attributes": f"route={CHAT_ROUTE}",
    }
    region, out, before = "us-east-1", [], None
    for p in RUN_ORDER[kind]:
        _, n, ep = LAYOUTS[p - 1]
        cfg = AppConfig(
            deployment=f"{kind}-0a1b2c",
            app=f"test-{kind}",
            model=MODELS[kind],
            revision="0" * 40,
            template="",
            target=TargetName.SAGEMAKER,
            instance_type=instance,
            task="chat",
            gpus=n,
            engine_args={} if ep is None else {EP_ARG: ep},
            preset="fixed",
            scale_max=1,
            idle="off",
            warm_s=None,
        )  # (load_app's fixed preset: idle off, no window)
        # plan_deploy's one pure refusal keyed on what the layouts change (gpus, enable_expert_parallel), before the
        # walk
        assert VllmPlanner.pin_refusal(config, n, ep, max(map(instances.gpu_count, instances.load()))) is None, (
            kind,
            n,
            ep,
        )
        eng = engine_render(CHAT_SEL, cfg, files, instance=instance, weights_bytes=stored, params=dict(params))
        k, (lo, hi) = render.per_instance(instance, eng.ic), bounds(cfg)
        live, ceiling = render.Live(), None
        if before is not None:  # the layout before serves its k copies on the live endpoint
            fresh_before, k_before = before
            ic_before = next(r for r in fresh_before if r["kind"] == "inference-component")["request"]
            live = dataclasses.replace(
                serving(fresh_before, copies=(k_before, k_before), bounds=(k_before, k_before)),
                ic_spec=ic_before["Specification"],
            )
            ceiling = next(r for r in fresh_before if r["kind"] == "endpoint-config")["request"]
            ceiling = ceiling["ProductionVariants"][0]["ManagedInstanceScaling"]["MaxInstanceCount"]
        inp = render.Inputs(
            deployment=cfg.deployment,
            app=cfg.app,
            model=cfg.model,
            revision=cfg.revision,
            instance_type=instance,
            engine=eng.engine,
            bucket=f"gpubox-{OFFLINE_ACCOUNT}-{region}",
            runtime_role_arn=f"arn:aws:iam::{OFFLINE_ACCOUNT}:role/gpubox-runtime",
            bundle_sha256=None,
            weights_files=("model.safetensors",),
            weights_sizes=(("model.safetensors", stored),),
            wake=cfg.wake,
            warm_s=cfg.warm_s,
            min_copies=lo * k,
            max_copies=hi * k,
            instance_ceiling=ceiling,
            surge=render.SURGE,
            routing=cfg.routing,
            env=eng.env,
            isolated=eng.isolated,
            ic=eng.ic,
            startup_s=eng.startup_s,
            target=eng.target,
        )
        fresh = render.deploy_requests(inp)
        quotas = [quota_check(instance, region, RUN_PEAK, 0, needed=hi)]
        config_req = next(r for r in fresh if r["kind"] == "endpoint-config")
        mode = update_mode(
            live,
            stack_version=TEMPLATE_VERSION,
            region=region,
            surge=surge_checks(quotas, live_max=render.instances_for(live.target_max or 0, k)),
            max_instances=config_req["request"]["ProductionVariants"][0]["ManagedInstanceScaling"]["MaxInstanceCount"],
            max_copies=inp.max_copies,
            per_instance=k,
            live_per=live_per_of(live, config_req),
        )
        reqs = render.reconcile(fresh, live, wake=inp.wake, can_roll=mode["mode"] == "rolling")
        ic_req = next(r for r in fresh if r["kind"] == "inference-component")
        update = update_facts(
            mode,
            instance=instance,
            region=region,
            ic_req=ic_req,
            max_copies=inp.max_copies,
            live_max=live.target_max or 0,
            per_instance=k,
        )
        ctx = PlanContext("deploy", cfg, UserConfig(), region, Detection(meta, "text-generation", "gpu", files))
        prepared = DeployPrepared(CHAT_SEL, files, Path(), smoke, None, [("model.safetensors", stored)], stored)
        tp = finish(
            ctx,
            prepared,
            eng,
            reqs,
            {"region": region, "account": OFFLINE_ACCOUNT},
            Picked(instance, quotas, 0, update=update),
        )
        out.append(((n, ep), build_plan(command="deploy", app=cfg, revision_sha=cfg.revision, tp=tp)))
        before = (fresh, k)
    return out


def test_every_layouts_plan_passes_the_t2s_checks_offline(gpubox_home):
    """Run 1 (2025c79) died on a p4d at check_plan, after about $21 (2 ml.p4d.24xlarge for about 25 min at $25.25/h),
    on a key the plan writes only above k = 1: every layout
    of both fixtures now goes through check_plan and the T2's other plan reads first, on real plan documents built
    offline (offline_plans), so a plan-side assumption fails here, in the tooling suite, not on a p4d."""
    for kind in MODELS:
        for i, ((n, ep), doc) in enumerate(offline_plans(kind)):
            row = check_plan(doc, TYPE, n, ep is True, recreate=i > 0)
            assert row["copies"] == GPUS // n and row["kv_tokens_plan"], row
            # the T2's other reads: the evidence's vLLM version, down_now's endpoint config, deploy_child's keys
            assert doc["engine"]["version"] and json.loads(json.dumps(doc))["command"] == "deploy"
            assert doc["deployment"] and doc["plan_hash"]
            assert next(r for r in doc["requests"] if r["kind"] == "endpoint-config")["request"]["EndpointConfigName"]


def record(evidence: dict, findings: list[str], complete: bool) -> None:
    """EVIDENCE with RECORD_SWITCH=1 once every fixture is down, else .integration/evidence/ (git-ignored, so a run
    leaves the tree clean). No account information: no name, ARN or account ID; every number rounded."""
    tracked = os.environ.get(RECORD_SWITCH) == "1" and complete
    path = EVIDENCE if tracked else testenv.local_dir() / "evidence" / EVIDENCE.name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**evidence, "findings": findings}, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.mark.network  # the Hub's small files at the pinned shas; never the weights
def test_the_offline_selection_has_the_fewest_and_the_default_pick_the_matrix_assumes():
    """Step 1 on its own (run it by path): the dense fixture fits one A100 at every goal; the MoE too, but holds only
    5.4 sequences there, under throughput's 8 (its fewest is 2). The measured rule at balanced (LAYOUT_RULE) takes TP 4
    for the dense fixture and TP 2 for the MoE, tensor parallel alone: its EP 2 measured no faster (EP_FIRST)."""
    got = offline(TYPE)
    assert got["dense"]["fewest"] == dict.fromkeys(GOALS, 1), got["dense"]
    assert got["moe"]["fewest"] == {**dict.fromkeys(GOALS, 1), "throughput": 2}, got["moe"]
    assert (got["dense"]["default_pick"], got["moe"]["default_pick"]) == (
        {"gpus": 4, "ep": False},
        {"gpus": 2, "ep": False},
    )


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="two ml.p4d.24xlarge at once, which it counts against the account's cap itself")
@pytest.mark.aws_gpu_shared  # gpu.lock shared: its live-p4d count is the guard, before any create
@pytest.mark.aws_instances(RUN_PEAK)  # 2 endpoints, each ceiling with a surge instance a recreate never uses
def test_the_layout_benchmark_measures_every_split_then_down_leaves_nothing(t2):
    llm = harness.llm_instance()
    if instances.gpu_count(llm) != GPUS or not images.nvlink(llm):
        pytest.skip(f"GPUBOX_AWS_LLM_INSTANCE={llm}: the benchmark needs {GPUS} GPUs on NVLink (ml.p4d.24xlarge)")
    assert harness.REGION == "us-east-1", f"real-AWS runs go to us-east-1 only, not {harness.REGION}"
    rate, budget = float(instances.price(llm, harness.REGION)["usd"]), float(testenv.get(BUDGET, BUDGET_DEFAULT))
    kept = layouts_within(budget, rate)
    used = [kind for kind in MODELS if any(LAYOUTS[p - 1][0] == kind for p in kept)]
    # 1. Offline, before any AWS call; and the staging directory takes both fixtures' largest files at once
    picks = offline(llm)
    real = os.path.realpath(state.staging_dir())
    refused = scratch_refusal(
        Path("/proc/self/mountinfo").read_text(encoding="utf-8"),
        real,
        Path(real).stat().st_dev,
        shutil.disk_usage(real).free,
        sum(weights.room_needed(picks[kind]["largest"]) for kind in used),
    )
    assert refused is None, refused
    # 2. Read-only: what is up already (any test's, a leftover too), plus this run's peak fits the account's p4d cap
    admin = t2.admin  # never t2 in an assert: its repr names the account
    up = live_of(admin, llm)
    free = int(quota_value(admin.client("service-quotas"), instances.load()[llm].quota_code)) - up
    if up + RUN_PEAK > P4D_CAP or free < RUN_PEAK:  # room for both ceilings, so no plan's surge flips under the other
        pytest.skip(
            f"{up} {llm} instances are up in the region and its endpoint quota has {free} free: this run "
            f"needs {RUN_PEAK} free and under {P4D_CAP}"
        )
    counter, findings, prompts, deps = itertools.count(), [], [], []
    evidence: dict = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "region": harness.REGION,
        "instance_type": llm,
        "goal": "balanced",
        "budget_usd": budget,
        "load": {"max_tokens": MAX_TOKENS, "low": LOW, "high": HIGH},
        "fixtures": {},
    }
    # shared by the fixtures' threads, under `lock`: the endpoint minutes of downed endpoints, each fixture's live
    # endpoint's start, its last served layout's minutes, its running layout's (start, estimate), the kept priorities
    # not yet run or skipped, and the fixtures done
    lock, stop = threading.Lock(), threading.Event()
    admin_lock = threading.Lock()  # t2.admin's users (a failed fixture's reap, the standing check), apart from `lock`
    spent, done, pending = 0.0, set(), set(kept)
    live: dict[str, datetime | None] = dict.fromkeys(MODELS)
    last_min: dict[str, float | None] = dict.fromkeys(MODELS)
    running: dict[str, tuple[float, float]] = {}

    def each(kind: str) -> float:
        return last_min[kind] or LAYOUT_MIN

    def admitted(kind: str, p: int) -> bool:
        """The live check (N4), over both fixtures against the one cap: the minutes so far, what the other fixture's
        running layout has left at its estimate, this layout and every higher priority still to run at their
        fixture's last served layout's minutes (so the priority order holds when layouts run long), and the downs
        left. Admitted, it runs; never once the other fixture has stopped the run."""
        with lock:
            if stop.is_set():
                return False
            pending.discard(p)
            now, others = time.monotonic(), [f for f in used if f != kind and f not in done]
            projected = (
                spent
                + sum(minutes(v) for v in live.values())
                + sum(max(0.0, est - (now - t) / 60) for f, (t, est) in running.items() if f != kind)
                + each(kind)
                + sum(each(LAYOUTS[q - 1][0]) for q in pending if q < p)
                + DOWN_MIN * len({kind, *others})
            )
            if projected * rate / 60 > budget:
                print(f"\nSKIPPED {kind} {LAYOUTS[p - 1]}: {projected:.0f} min projected, over ${budget:g}", flush=True)
                return False
            running[kind] = (now, each(kind))
            return True

    def down_now(kind: str, dep: str, d: Path, doc: dict, fx: dict, own) -> None:
        """The fixture's endpoint down now, in its own process, with its hard checks: the receipt leaves nothing, a
        Describe finds no endpoint, IC or endpoint config, and the standing check nothing of the ledger's prefixes (the
        weights too). None to take when nothing was recorded, or when a fresh deploy failed before it recorded
        anything (the down plan's not-deployed). Its minutes join the spent ones."""
        nonlocal spent
        down = None
        if state.ledger_path(dep).exists():
            try:
                with lock:
                    down = harness.plan("down", d)
            except GpuboxError as e:
                if e.code != "not-deployed":
                    raise
        if down is not None:
            result = child(t2, d, down, f"{kind}-down-{len(fx['downs'])}")
            assert result.get("ok"), said(result)
            rec = json.loads(state.receipt_path(dep).read_text(encoding="utf-8"))
            leftovers = [said(i) for i in rec["leftovers"]]
            assert leftovers == [], leftovers
            config = next(r for r in doc["requests"] if r["kind"] == "endpoint-config")["request"]
            left = gone(own, dep, config["EndpointConfigName"])
            assert left == [], left
            with admin_lock:  # t2.standing reads as the shared admin session
                prefixes = harness.gone_prefixes(harness.ledger_prefixes(dep), rec)
                standing = [said(f"{i['kind']} {i['name']}") for i in t2.standing(dep, prefixes)]
            assert standing == [], standing
            fx["downs"].append({key: rec[key] for key in ("instances", "endpoint_hours", "usd_upper_bound")})
        with lock:
            took = minutes(live[kind])
            spent, live[kind] = spent + took, None
            running.pop(kind, None)  # its minutes are spent now
        fx["endpoint_minutes"] = round(fx["endpoint_minutes"] + took, 1)

    def run(kind: str, dep: str, d: Path) -> None:
        """One fixture on its own endpoint: its kept layouts in RUN_ORDER, each planned, deployed, benched; then
        down."""
        own = harness.admin_session(t2.config)  # this thread's own: a boto3 Session isn't thread safe
        fx, doc, fresh = evidence["fixtures"][kind], {}, True  # fresh: nothing up, so the next deploy is a first one
        watch = Watch(own, dep)  # every 5 s: the most instances the endpoint held
        watch.start()
        try:
            for p in [q for q in RUN_ORDER[kind] if q in kept]:
                _, n, set_ep = LAYOUTS[p - 1]
                name = f"{kind}-gpus-{n}{'-ep' if set_ep else ''}"
                if stop.is_set() or not admitted(kind, p):
                    fx["skipped"].append(
                        {"gpus": n, "ep": set_ep is True, "why": "stopped" if stop.is_set() else "budget"}
                    )
                    continue
                cfg = load_app(d / APP_FILE)
                cfg.gpus = n
                cfg.engine_args = {k: v for k, v in cfg.engine_args.items() if k != EP_ARG} | (
                    {} if set_ep is None else {EP_ARG: set_ep}
                )
                harness.rewrite_app(d, cfg)
                # 3. The plan (read-only; in-process plans one at a time). A refusal, or a plan check_plan refuses, is
                # this layout's FINDING (asserted at the end, so the run still fails on it): nothing of it is approved,
                # and its fixture goes down, so its next layout deploys fresh rather than over the one before
                try:
                    with lock:
                        planned = harness.plan("deploy", d)
                        evidence.setdefault("vllm", planned["engine"]["version"])
                    row = check_plan(planned, llm, n, set_ep is True, recreate=not fresh)
                except Exception as e:
                    cause = said(f"{type(e).__name__}: {e}")
                    # a bug's (not a refusal's) location survives the run: its traceback, scrubbed, in the FINDING
                    trace = {} if isinstance(e, GpuboxError) else {"traceback": said(traceback.format_exc())}
                    finding(findings, f"{name}-plan-refused", cause=cause, **trace)
                    fx["layouts"].append(
                        {
                            "gpus": n,
                            "ep": set_ep is True,
                            "copies": GPUS // n,
                            "failed": {"code": "plan-refused", "cause": cause},
                        }
                    )
                    if not fresh:
                        down_now(kind, dep, d, doc, fx, own)
                        fresh = True
                    with lock:
                        running.pop(kind, None)  # it never ran
                    continue
                doc = planned
                fx["layouts"].append(row)
                k = row["copies"]
                # 4. Deploy to k copies serving, in its own process
                t_layout, since = time.monotonic(), datetime.now(timezone.utc)
                failure: dict[str, Any] | None = None
                result = child(t2, d, doc, f"{kind}-{p}")
                if not result.get("ok"):  # any start failure (engine-start-failed, timeout, health-check, ...)
                    failure = {"code": result.get("code"), "cause": said(str(result.get("cause")))}
                with lock:
                    live[kind] = live[kind] or up_since(dep, since)
                if failure is None:
                    try:
                        wait_for(
                            lambda: ic_state(own, dep)[:2], lambda c, k=k: c == (k, k), COPIES_S, f"{k} copies serving"
                        )
                    except AssertionError:  # a copy that never served: no bench on fewer than k
                        failure = {"code": "fewer-copies", "copies": ic_state(own, dep)[:2]}
                if failure is not None:
                    # down at once, endpoint first: an IC stuck Creating stops billing, and the next deploys fresh
                    failure["first_error"] = vllm_kv(t2, dep, t_layout)[1]
                    finding(findings, f"{name}-did-not-serve", **failure)
                    row |= {"failed": failure, "failed_min": round((time.monotonic() - t_layout) / 60, 1)}
                    down_now(kind, dep, d, doc, fx, own)
                    fresh = True
                    continue
                fresh = False
                row["start_s"] = round(time.monotonic() - t_layout, 1)
                row["stage_s"] = phase_s(read_events(state.events_path(dep), since), "stage-weights", "stage-weights")
                if (held := running_instances(own, dep)) != 1:
                    finding(findings, f"{name}-instances", instances=held)
                row["kv_tokens_vllm"], row["log_error"] = vllm_kv(t2, dep, t_layout)
                planned, got = row["kv_tokens_plan"], row["kv_tokens_vllm"]
                if planned and got and planned > KV_OVER * got:  # the estimate promised more than vLLM gave
                    finding(findings, f"{name}-kv-over-vllms", plan=planned, vllm=got)
                # 5. Load
                with lock:  # the reader's session, made one at a time
                    send = caller(dep, counter)
                steady(send, LOW, WARMUP_S, WARMUP)  # the warm-up, not counted
                (row["low"], low), (row["high"], high) = load(send, LOW, LOW_S, LOW_CALLS), load(send, HIGH, HIGH_S)
                prompts.extend(low + high)
                for phase in ("low", "high"):
                    s = row[phase]
                    if s["calls"] - s["ok"] > FAILED_SHARE * s["calls"]:
                        finding(findings, f"{name}-{phase}-failed", calls=s["calls"], failed=s["failed"])
                if (row["high"]["p50_ms"] or 0) > SLOW_P50_MS:
                    finding(findings, f"{name}-high-p50", p50_ms=row["high"]["p50_ms"])
                row["minutes"] = round((time.monotonic() - t_layout) / 60, 1)
                with lock:
                    last_min[kind] = row["minutes"]
                    running.pop(kind, None)
                print(f"\nMEASURED {kind} {json.dumps(row, default=str)}", flush=True)
            # 7. down, unless a failed layout's down was the last (or no layout ran)
            if not fresh:
                down_now(kind, dep, d, doc, fx, own)
            with lock:
                done.add(kind)
        except Exception:
            stop.set()  # the other fixture stops at its next layout and goes down as usual
            with contextlib.suppress(Exception), admin_lock:  # this one now, not after the other's last step
                t2.reap(dep)
            raise
        finally:
            watch.stop()
            if watch.most > 1:
                finding(findings, f"{kind}-more-than-one-instance", most=watch.most)

    try:
        apps = {}
        for kind in MODELS:
            fx: dict[str, Any] = {
                **{k: v for k, v in picks[kind].items() if k != "largest"},
                "layouts": [],
                "skipped": [],
                "downs": [],
                "endpoint_minutes": 0.0,
            }
            fx["skipped"] += [
                {"gpus": n, "ep": ep is True, "why": "budget"}
                for p, (f, n, ep) in enumerate(LAYOUTS, 1)
                if f == kind and p not in kept
            ]
            evidence["fixtures"][kind] = fx
            if kind in used:
                apps[kind] = t2.init_model(
                    kind,
                    picks[kind]["model"],
                    instance_type=llm,
                    revision=picks[kind]["sha"],
                    preset="fixed",
                    scale_max=1,
                )
                deps.append(apps[kind][0])
        with ThreadPoolExecutor(
            max(1, len(apps))
        ) as pool:  # one thread a fixture; leaving waits for both, downs included
            futures = [pool.submit(run, kind, *apps[kind]) for kind in apps]
            try:
                errors = [f.exception() for f in futures]
            except BaseException:  # a Ctrl-C or timeout's INT: both stop at their next layout and go down
                stop.set()
                raise
        if error := next((e for e in errors if e is not None), None):
            raise error
    finally:
        left: list[str] = []
        try:
            left = [said(f"{i['kind']} {i['name']}") for dep in deps for i in t2.reap(dep)]
        finally:  # the record even when a reap raises (a throttle, the identity pin)
            total = spent + sum(minutes(v) for v in live.values())
            evidence["load"]["prompt_tokens"] = round(statistics.mean(prompts), 1) if prompts else None
            evidence["cost"] = {
                "rate_usd_h": rate,
                "endpoint_minutes": round(total, 1),
                "usd": round(total * rate / 60, 2),
            }
            record(evidence, findings, complete=done == set(used))
        assert left == [], left
    # after each down, its receipt, the standing check and the reaper: the cleanup always ran first
    assert findings == [], "the run's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)
