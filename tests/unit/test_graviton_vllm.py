"""vLLM on Graviton CPU (decision C, Task 12): when plan serves a model on AWS's arm64 vLLM image (a named Graviton type,
or goal cost for a small chat model; never because a GPU quota is short), how its copy is sized (half the row's vCPUs
and memory, the KV cache in what the half leaves, one OpenMP thread a reserved core) and what the plan says. Pure, on
the shipped catalog's Graviton rows: the arm64 image can't run on the x86 dev host, so none of it has run (untested)."""

import base64
from dataclasses import replace
from pathlib import Path

import pytest

from gpubox import engines, instances, state
from gpubox.config import UserConfig
from gpubox.contracts import catalog, engine_args as knobs, sizing
from gpubox.contracts.select import (
    CPU_LLM_MAX_BYTES,
    CPU_WARNING,
    GRAVITON_FIX,
    Selection,
    cpu_llm_type,
    is_llm,
    select,
)
from gpubox.detect.rules import TaskChoice
from gpubox.engines.planners import engine_render
from gpubox.errors import GpuboxError
from gpubox.targets.base import PlanContext
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.prepare import DeployPrepared, select_engine
from gpubox.targets.sagemaker import engine_env, preflight, render
from gpubox.targets.sagemaker.instance_walk import (
    InstanceWalk,
    admin_step,
    engine_error,
    graviton_fix,
    graviton_off,
    graviton_types,
)
from gpubox.targets.sagemaker.plan_warnings import not_enabled_warning, not_run_warnings
from gpubox.targets.sagemaker.status import serving_doc
from gpubox.targets.sagemaker.target import Picked, finish, fit_error, gpu_fix
from gpubox.targets.sagemaker.update import UPDATE_DOWN_MIN
from tests.harness.testenv import TEST_TYPES
from tests.unit.test_instance_walk import golden
from tests.unit.test_plan_engine_lines import cfg
from tests.unit.test_render_engines import engine_inputs
from tests.unit.test_sagemaker_preflight import stack
from tests.unit.test_select import LLM, meta as hub_meta, repo

CPU = engines.VllmCaps.load("vllm-cpu")
BF16 = {**LLM, "torch_dtype": "bfloat16"}
CHAT = repo(BF16, chat_template_dot_jinja=b"{{ m }}")
ONE_B, SEVEN_B = 10**9, 7 * 10**9  # parameters, bfloat16: 2 and 14 GB served
C8G, C7G = "ml.c8g.2xlarge", "ml.c7g.2xlarge"  # 8 vCPU, 16 GiB; c7g.2xlarge is the cheapest Graviton row a 1B holds
APP = cfg(task="chat")
NARROW = stack(AllowedInstanceTypes=",".join(TEST_TYPES))  # the test stack's list: no Graviton type
FP16 = repo({**LLM, "torch_dtype": "float16"}, chat_template_dot_jinja=b"x")


def meta(params: int, dtype: str = "BF16"):
    return replace(hub_meta("text-generation"), dtypes=((dtype, params),))


def chat(params: int = ONE_B, files=CHAT, *, task: str = "chat", **kw) -> Selection:
    return select(meta(params), files, choice=TaskChoice(task, "test"), weights_bytes=2 * params, **kw)


def refused(params: int = ONE_B, files=CHAT, **kw) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        chat(params, files, **kw)
    return e.value


def test_goal_cost_serves_a_small_chat_model_on_the_cheapest_graviton_type_that_holds_it():
    small = chat(goal="cost")
    assert (small.engine, small.accelerator) == ("vllm", "cpu")
    assert small.reason == f"vLLM {CPU.version} on Graviton CPU: chat; goal cost"
    assert {"code": "served-on-cpu", "message": CPU_WARNING} in small.warnings
    # the walk over every CPU type: x86 ones refused by select, Graviton ones by the fit; quotas all free
    assert golden("cpu", small, CHAT, meta(ONE_B), 2 * ONE_B, cfg(task="chat", goal="cost")) == C7G
    rates = instances.rates("us-east-1")
    cheaper = [t for t, i in instances.load().items() if i.arch == "arm64" and rates.get(t, 1e9) < rates[C7G]]
    assert cheaper and not any(instances.fit(2 * ONE_B, t, family="vllm")["ok"] for t in cheaper)  # 8 GiB rows
    # approve's re-render names the planned type: the same selection, read from no quota
    assert chat(goal="cost", instance_type=C7G) == small
    assert chat(SEVEN_B, goal="cost").accelerator == "gpu"  # 14 GB served, over CPU_LLM_MAX_BYTES
    assert 2 * SEVEN_B > CPU_LLM_MAX_BYTES >= 2 * ONE_B
    for goal in ("balanced", "latency", "throughput"):  # vLLM stays on the GPU, as before
        assert chat(goal=goal).accelerator == "gpu"


def test_goal_cost_says_why_a_small_model_stays_on_the_gpu_when_the_graviton_image_refuses_it():
    sel = chat(files=FP16, goal="cost")
    assert sel.accelerator == "gpu" and sel.notes[0].startswith(
        f"goal cost, yet a GPU: vLLM's Graviton CPU image doesn't serve it on {C7G} (the checkpoint is float16"
    )
    assert cpu_llm_type("embeddings", meta(ONE_B), CHAT, {}, 2 * ONE_B, "us-east-1") == ""  # text generation only


def test_a_named_graviton_type_serves_a_bf16_or_float32_chat_model_and_refuses_the_rest():
    named = chat(instance_type=C8G)
    assert named.accelerator == "cpu" and {"code": "served-on-cpu", "message": CPU_WARNING} in named.warnings
    fp32 = repo({**LLM, "torch_dtype": "float32"}, chat_template_dot_jinja=b"x")
    assert chat(files=fp32, instance_type=C8G, task="completion").accelerator == "cpu"  # served as float32
    e = refused(files=FP16, instance_type=C8G)
    assert e.code == "engine-args-required" and "float16" in e.cause and 'dtype = "bfloat16"' in e.fix
    opted = chat(files=FP16, instance_type=C8G, engine_args={"dtype": "bfloat16"}, accept_quality_risk=True)
    assert opted.accelerator == "cpu"  # the change is the user's, under --accept-quality-risk
    awq = repo({**BF16, "quantization_config": {"quant_method": "awq"}}, chat_template_dot_jinja=b"x")
    e = refused(files=awq, instance_type=C8G)
    assert e.code == "quantization-unsupported" and e.fix.startswith("pick a GPU type")
    vlm = repo({**BF16, "architectures": [sorted(CPU.multimodal)[0]]}, chat_template_dot_jinja=b"x")
    assert refused(files=vlm, instance_type=C8G).code == "engine-needs-gpu"  # multimodal stays on the GPU
    e = refused(files=repo(BF16), instance_type=C8G, task="embeddings", engine="vllm")
    assert e.code == "engine-needs-gpu" and "text generation only" in e.cause  # pooling stays on the GPU


def test_an_x86_cpu_type_refuses_vllm_and_names_a_graviton_type_only_for_a_small_chat_model():
    e = refused(instance_type="ml.c6i.xlarge")
    assert e.code == "engine-needs-gpu" and e.fix.endswith(f"; {GRAVITON_FIX.format(C7G)}")
    assert "Graviton" not in refused(SEVEN_B, instance_type="ml.c6i.xlarge").fix


def test_a_gpu_quota_refusal_names_a_graviton_type_the_stack_allows_only_under_the_cap():
    """The fix the walk's quota refusal gets in plan_deploy: a hint, never a switch (no quota read moves the pick)."""

    def fix(params: int, files=CHAT, sel: Selection | None = None, on=None) -> str:
        sel = sel or chat(params, files)
        p = DeployPrepared(sel, files, Path(), {}, None, [], 2 * params)
        m = meta(params)
        check = lambda t: engine_error(APP, sel, m, files, 2 * params, False, "us-east-1", t)  # noqa: E731
        return graviton_fix(sel, graviton_types(APP, sel, m, p, "us-east-1", on or stack(), check)[1])

    assert fix(ONE_B) == f"; {GRAVITON_FIX.format(C7G)}"
    assert fix(SEVEN_B) == ""  # over the cap
    assert fix(ONE_B, FP16) == ""  # refused there
    assert fix(ONE_B, sel=chat(goal="cost")) == ""  # already on Graviton: its own quota
    assert fix(ONE_B, on=NARROW) == ""  # the stack leaves every Graviton type out
    assert fix(ONE_B, on=stack(AllowedInstanceTypes=",".join([*TEST_TYPES, C8G]))) == f"; {GRAVITON_FIX.format(C8G)}"


def test_a_graviton_quota_refusal_under_goal_cost_also_names_the_gpu_route():
    """Final review I4: goal cost put a small chat model on Graviton, whose quotas a new account has at 0. The fix also
    names the cheapest GPU type the stack allows that holds it, or goal balanced: a hint, never a switch."""
    app, m, size = cfg(task="chat", goal="cost"), meta(ONE_B), 2 * ONE_B
    small = chat(goal="cost")
    p = DeployPrepared(small, CHAT, Path(), {}, None, [], size)

    def fix(sel: Selection = small, on=None, named: str | None = None) -> str:
        return gpu_fix(
            replace(app, instance_type=named),
            sel,
            m,
            replace(p, sel=sel),
            "us-east-1",
            on or stack(),
            accept=False,
            cpu_size=4 * size,
        )

    route = 'in gpubox.toml (or goal = "balanced") to serve on a GPU'
    assert fix() == f'; or set instance_type = "ml.g6.xlarge" {route}'  # the cheapest GPU type
    assert fix(on=NARROW) == f'; or set instance_type = "ml.p4d.24xlarge" {route}'  # the test stack's only GPU type
    assert fix(on=stack(AllowedInstanceTypes=C7G)) == f"; or set instance_type to a GPU type {route}"  # none allowed
    assert fix(chat()) == fix(named=C7G) == ""  # on a GPU already; a named Graviton type is the person's


def test_goal_cost_on_a_stack_that_leaves_graviton_out_takes_the_gpu_and_shows_graviton_not_enabled():
    """Review I1: plan_deploy reads the stack, then selects again with graviton=False and walks the GPU types; the
    cheapest Graviton type that would serve it is a "recommended, not enabled" row with the admin step. The stack's
    list alone decides (no quota read), and approve, which names the GPU type, selects the same."""
    app, m, size = cfg(task="chat", goal="cost"), meta(ONE_B), 2 * ONE_B
    small = chat(goal="cost")
    p = DeployPrepared(small, CHAT, Path(), {}, None, [], size)
    assert not graviton_off(app, small, m, p, "us-east-1", stack())  # a stack that allows Graviton keeps its pick
    assert not graviton_off(replace(app, instance_type=C7G), small, m, p, "us-east-1", NARROW)  # named: refused
    assert graviton_off(app, small, m, p, "us-east-1", NARROW)
    gpu = select_engine(app, m, CHAT, size, False, "us-east-1", graviton=False)
    assert gpu.accelerator == "gpu" and gpu == select_engine(
        replace(app, instance_type="ml.g6.xlarge"), m, CHAT, size, False, "us-east-1"
    )
    on_gpu = replace(p, sel=gpu)

    def check(t: str) -> GpuboxError | None:
        return engine_error(app, gpu, m, CHAT, size, False, "us-east-1", t)

    w = InstanceWalk(
        instances.of_accelerator("gpu"),
        region="us-east-1",
        engine_check=check,
        fit_check=lambda t: fit_error(app, on_gpu, m, t, cpu_size=4 * size, accept=False),
    ).pick(stack=NARROW, quota_of=lambda t: preflight.quota_check(t, "us-east-1", 4.0, 0))
    assert w.instance == "ml.p4d.24xlarge"  # the test stack's only GPU type
    assert graviton_types(app, gpu, m, on_gpu, "us-east-1", NARROW, check) == (C7G, "")
    row = not_enabled_warning(C7G, w.instance, "us-east-1")
    assert row["code"] == "instance-not-enabled" and admin_step([C7G]) in row["message"]
    assert graviton_types(app, gpu, m, on_gpu, "us-east-1", stack(), check) == (C7G, C7G)  # allowed: no such row
    # select refuses the cheapest (final review minor): the next Graviton type that holds it, not none
    nxt = cpu_llm_type("chat", m, CHAT, {}, size, "us-east-1", allowed=lambda t: t != C7G)
    no_c7g = lambda t: GpuboxError("preflight", "x", "no", "") if t == C7G else check(t)  # noqa: E731
    assert nxt and graviton_types(app, gpu, m, on_gpu, "us-east-1", stack(), no_c7g) == (nxt, nxt)


def test_a_deployment_on_a_gpu_type_keeps_it_under_goal_cost_and_a_fresh_one_goes_to_graviton(gpubox_home):
    """Round 2 ruling: an existing deployment keeps its deployed type's accelerator. The deployed type is the one the
    walk's `choose` reads (DeployedRecord.facts: the last approved plan), never a quota; approve names the GPU type."""
    dep = "chat-0a1b2c"
    app, m, size = cfg(deployment=dep, task="chat", goal="cost"), meta(ONE_B), 2 * ONE_B
    small = chat(goal="cost")
    p = DeployPrepared(small, CHAT, Path(), {}, None, [], size)
    # fresh: Graviton, as the goal-cost test's walk picks
    assert DeployedRecord(dep).facts().get("instance_type") is None
    assert not graviton_off(app, small, m, p, "us-east-1", stack(), DeployedRecord(dep).facts().get("instance_type"))
    state.atomic_write_json(state.plan_path(dep), {"command": "deploy", "instance_type": "ml.g6.xlarge"})
    deployed = DeployedRecord(dep).facts()["instance_type"]
    assert graviton_off(app, small, m, p, "us-east-1", stack(), deployed)
    assert not graviton_off(app, small, m, p, "us-east-1", stack(), C7G)  # deployed on Graviton: it stays there
    gpu = select_engine(app, m, CHAT, size, False, "us-east-1", graviton=False)
    on_gpu = replace(p, sel=gpu)

    def check(t: str) -> GpuboxError | None:
        return engine_error(app, gpu, m, CHAT, size, False, "us-east-1", t)

    w = InstanceWalk(
        instances.of_accelerator("gpu"),
        region="us-east-1",
        engine_check=check,
        fit_check=lambda t: fit_error(app, on_gpu, m, t, cpu_size=4 * size, accept=False),
    ).pick(stack=stack(), deployed=deployed, quota_of=lambda t: preflight.quota_check(t, "us-east-1", 4.0, 0))
    assert w.instance == "ml.g6.xlarge"


def test_the_graviton_copy_reserves_half_the_row_and_its_kv_cache_takes_what_the_half_leaves():
    row = instances.load()[C8G]
    eng = engine_render(
        chat(instance_type=C8G), APP, CHAT, instance=C8G, weights_bytes=2 * ONE_B, params={"BF16": ONE_B}
    )
    assert eng.engine.key == "vllm-cpu" and (row.vcpu, row.memory_gib) == (8, 16)
    assert eng.ic == render.cpu_ic(C8G) == {"NumberOfCpuCoresRequired": 4, "MinMemoryRequiredInMb": 8192}
    # 8 GiB less the weights and their runtime (2 GB + 1.5 GB: instances.cpu_llm_held), in whole GiB
    assert instances.cpu_llm_held(2 * ONE_B) == 3.5e9 and instances.cpu_kv_bytes(C8G, 2 * ONE_B) == 4 * 2**30
    assert eng.env[engine_env.CPU_KVCACHE] == "4" and eng.env["OMP_NUM_THREADS"] == "4"
    assert eng.size is not None and eng.size.kv_tokens == 4 * 2**30 // (sizing.kv_per_token(BF16) or 1)
    assert not [k for k in eng.env if "GPU" in k or k == engine_env.TENSOR_PARALLEL]
    assert eng.max_new_tokens and eng.max_new_tokens < 1000  # decode at sizing.CPU_DECODE_GBS, an estimate
    reqs = render.deploy_requests(
        engine_inputs("vllm", C8G, env=eng.env, ic=eng.ic, startup_s=eng.startup_s, target=eng.target)
    )
    render.lint(reqs, engine=eng.engine)  # every env name allowlisted, network isolated
    variant = next(r for r in reqs if r["kind"] == "endpoint-config")["request"]["ProductionVariants"][0]
    assert "InferenceAmiVersion" not in variant
    # weights that leave the half less than the KV cache's 2 GiB floor
    with pytest.raises(GpuboxError) as big:
        engine_render(chat(instance_type="ml.c8g.xlarge"), APP, CHAT, instance="ml.c8g.xlarge", weights_bytes=2 * ONE_B)
    assert big.value.code == "model-too-large" and "the copy's half" in big.value.cause
    assert big.value.fix.endswith(f"to a type it fits: {C7G}, {C8G}, ml.r8g.xlarge")  # Graviton first, cheapest
    # a float32 checkpoint serves and sizes at 4 bytes: 4 GB, 6 GB held, 2 GiB of KV left in the 8 GiB half
    fp32 = repo({**LLM, "torch_dtype": "float32"}, chat_template_dot_jinja=b"x")
    f32 = engine_render(
        chat(files=fp32, instance_type=C8G), APP, fp32, instance=C8G, weights_bytes=4 * ONE_B, params={"F32": ONE_B}
    )
    assert f32.size is not None and f32.size.gpu_weights_bytes == 4 * ONE_B and f32.env[engine_env.CPU_KVCACHE] == "2"
    # Ray CPU and TEI CPU keep CPU_IC
    tei = engine_render(
        Selection("embeddings", "tei", "cpu", "r", "t", pooling="cls"),
        cfg(),
        repo(BF16),
        instance="ml.c6i.xlarge",
        weights_bytes=133_000_000,
    )
    assert tei.ic is None and render.default_ic("ml.c6i.xlarge") == render.CPU_IC


def test_plan_labels_the_graviton_path_untested(gpubox_home, tmp_path):
    """Its CPU warning, the engine-not-run line (vllm-cpu is in no row's `tested`) and the update's downtime as an
    estimate: plan and approve's card show them."""
    sel = chat(instance_type=C8G)
    eng = engine_render(sel, APP, CHAT, instance=C8G, weights_bytes=2 * ONE_B)
    reqs = render.deploy_requests(
        engine_inputs("vllm", C8G, env=eng.env, ic=eng.ic, startup_s=eng.startup_s, target=eng.target)
    )
    smoke = {
        "body_base64": base64.b64encode(catalog.load().filled("chat.json")).decode(),
        "content_type": "application/json",
        "custom_attributes": "route=/v1/chat/completions",
    }
    p = DeployPrepared(sel, CHAT, tmp_path, smoke, None, [("model.safetensors", 2 * ONE_B)], 2 * ONE_B)
    ctx = PlanContext("deploy", APP, UserConfig(), "us-east-1", None)
    plan = finish(
        ctx, p, eng, reqs, {"region": "us-east-1"}, Picked(C8G, extra_warnings=not_run_warnings(eng.engine, C8G))
    )
    codes = [w["code"] for w in plan.warnings]
    assert {"served-on-cpu", "engine-not-run"} <= set(codes)
    doc = plan.engine or {}
    assert doc["accelerator"] == "cpu" and doc["availability"]["update_down_estimate"] is True
    assert doc["availability"]["cold_start_min"] >= doc["availability"]["update_down_min"]  # one IC start
    assert doc["availability"]["update_down_min"] == UPDATE_DOWN_MIN["vllm", "cpu"]


def test_the_callers_that_know_the_image_read_its_own_contract():
    """Task 11 review: vllm-cpu.json is vLLM 0.30.0's, with fewer parsers and architectures than vllm.json."""
    gpu = engines.VllmCaps.load()
    parser = sorted(gpu.reasoning_parsers - CPU.reasoning_parsers)[0]
    assert knobs.check("vllm", {"reasoning_parser": parser}) == {"reasoning_parser": parser}
    with pytest.raises(GpuboxError) as bad:
        knobs.check("vllm", {"reasoning_parser": parser}, image="vllm-cpu")
    assert bad.value.code == "engine-arg-bad-value"
    only_gpu = sorted(a for a in gpu.generate - CPU.generate - CPU.library_backend if a.endswith("ForCausalLM"))[0]
    llm = repo({**LLM, "architectures": [only_gpu.removesuffix("ForCausalLM") + "ForSequenceClassification"]})
    assert is_llm(llm) and not is_llm(llm, "vllm-cpu")
    with pytest.raises(GpuboxError, match=f"vLLM {CPU.version} always serves"):
        serving_doc("", "vllm-cpu")
    with pytest.raises(GpuboxError, match=f"vLLM {gpu.version} always serves"):
        serving_doc("")
