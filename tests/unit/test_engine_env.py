"""The engine containers' env (deployment spec 2.3; performance study 4.1-4.2): pure. Every key is one gpubox renders
(preflight R58: allowlist-only, no passthrough), never a security setting (R53, R55), and the keys gpubox derives
from [engine_args] are written once, by engine_args.merge (Task 9's carry)."""

import json
from pathlib import Path
from typing import Any

import pytest

from gpubox import engines
from gpubox.contracts import engine_args
from gpubox.contracts.select import Selection
from gpubox.contracts.sizing import Sizing
from gpubox.targets.sagemaker.engine_env import (
    EMPTY_MODEL_PATH,
    ENGINE_ENV_NAMES,
    QUEUE_S,
    REF_BYTES,
    REF_IPS,
    TEI_DEFAULTS,
    forbidden,
    tei_dtype,
    tei_env,
    tei_sizes,
    vllm_env,
)

V = Path(__file__).resolve().parents[2] / "docs/spikes/te/v.json"
THROUGHPUT = Path(__file__).resolve().parents[2] / "docs/spikes/te/tei-throughput.json"
LOCAL_SHARE = 0.9  # Task 13 Step 5: a workstation's core is usually faster than the IC's, which T2 measures
SIZE = Sizing(8192, 40960, 114688, 160000, 19.5, 1_500_000_000)


def sel(**kw: Any) -> Selection:
    fields: dict[str, Any] = {"task": "chat", "engine": "vllm", "accelerator": "gpu", "reason": "r", "task_reason": "t"}
    return Selection(**{**fields, **kw})


def vllm(selection=None, *, goal="balanced", args=None, dtype="", cap=1500):
    return vllm_env(
        selection or sel(),
        SIZE,
        deployment="dep-1a2b3c",
        model="org/m",
        goal=goal,
        args=args or {},
        dtype=dtype,
        max_new_tokens=cap,
    )


def test_vllm_env_has_the_weights_names_length_cap_and_quiet_settings():
    env = vllm()
    assert env["SM_VLLM_MODEL"] == "/opt/ml/model"
    assert json.loads(env["SM_VLLM_SERVED_MODEL_NAME"]) == ["dep-1a2b3c", "org/m"]
    assert (env["SM_VLLM_MAX_MODEL_LEN"], env["SM_VLLM_GPU_MEMORY_UTILIZATION"]) == ("8192", "0.90")
    assert json.loads(env["SM_VLLM_OVERRIDE_GENERATION_CONFIG"]) == {"max_new_tokens": 1500}  # inside 60 s
    assert env["VLLM_NO_USAGE_STATS"] == env["DO_NOT_TRACK"] == env["HF_HUB_OFFLINE"] == "1"
    assert env[engines.VllmCaps.load().telemetry_opt_out] == "true"
    assert "SM_VLLM_RUNNER" not in env and "SM_VLLM_PERFORMANCE_MODE" not in env and forbidden(env) == []
    assert "SM_VLLM_DTYPE" not in env and vllm(dtype="float32")["SM_VLLM_DTYPE"] == "float32"  # fp32 stays fp32


def test_r53_the_model_dir_runs_no_code_and_installs_nothing():
    """R53 final: SAGEMAKER_MODEL_PATH at an empty directory stopped a planted model.py and the copy still served;
    STANDARD_AUTO_INSTALL_REQ=false stopped the requirements.txt install (spike V, v.json r53.verdict)."""
    env = vllm()
    assert env["SAGEMAKER_MODEL_PATH"] == EMPTY_MODEL_PATH and env["STANDARD_AUTO_INSTALL_REQ"] == "false"
    verdict = json.loads(V.read_text(encoding="utf-8"))["r53"]["verdict"]
    assert verdict["empty_model_path"] == {
        "dir": EMPTY_MODEL_PATH,
        "dir_exists_and_empty": True,
        "nothing_ran": True,
        "serves": True,
    }
    assert verdict["requirements_blocked_by_STANDARD_AUTO_INSTALL_REQ_false"] is True
    assert forbidden({**env, "SAGEMAKER_MODEL_PATH": "/opt/ml/model"}) == ["SAGEMAKER_MODEL_PATH"]
    assert forbidden({**env, "STANDARD_AUTO_INSTALL_REQ": "true"}) == ["STANDARD_AUTO_INSTALL_REQ"]


def test_goal_runner_and_engine_args():
    args = engine_args.check(
        "vllm", {"max_num_seqs": 64, "max_model_len": 4096, "override_generation_config": {"temperature": 0.2}}
    )
    env = vllm(sel(runner="pooling", task="embeddings"), goal="throughput", args=args)
    assert env["SM_VLLM_RUNNER"] == "pooling" and env["SM_VLLM_MAX_NUM_SEQS"] == "64"
    assert env["SM_VLLM_MAX_MODEL_LEN"] == "8192"  # sizing's value: plan sized with the user's cap already
    assert "SM_VLLM_OVERRIDE_GENERATION_CONFIG" not in env  # a pooling model generates nothing
    assert "performance-mode" in engines.VllmCaps.load().flags and env["SM_VLLM_PERFORMANCE_MODE"] == "throughput"
    assert vllm(goal="latency")["SM_VLLM_PERFORMANCE_MODE"] == "interactivity"
    assert "SM_VLLM_PERFORMANCE_MODE" not in vllm(goal="cost")
    own = engine_args.check("vllm", {"override_generation_config": {"temperature": 0.2, "max_new_tokens": 99}})
    chat = vllm(args=own)
    assert json.loads(chat["SM_VLLM_OVERRIDE_GENERATION_CONFIG"]) == {"temperature": 0.2, "max_new_tokens": 99}


def test_the_dtype_has_one_writer():
    """SM_VLLM_DTYPE is sizing.vllm_dtype's, through engine_args.merge: an empty derived value leaves it unset even
    when the user wrote dtype = "auto"; a derived float32 wins over the user's "auto"."""
    auto = engine_args.check("vllm", {"dtype": "auto"})
    assert "SM_VLLM_DTYPE" not in vllm(args=auto, dtype="")
    assert vllm(args=auto, dtype="float32")["SM_VLLM_DTYPE"] == "float32"


def test_tei_env_on_cpu_and_gpu():
    cpu = tei_env(
        sel(task="embeddings", engine="tei", accelerator="cpu", pooling="cls"),
        args={},
        weights_bytes=133_000_000,
        dtype="float32",
    )
    assert cpu == {
        "HF_MODEL_ID": "/opt/ml/model",
        "HF_HUB_OFFLINE": "1",
        "MAX_BATCH_TOKENS": "16384",
        "MAX_CLIENT_BATCH_SIZE": "32",
        "MAX_CONCURRENT_REQUESTS": str(tei_sizes(133_000_000, "cpu")[1]),
        "AUTO_TRUNCATE": "true",
        "RAYON_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "POOLING": "cls",
    }
    gpu = tei_env(
        sel(task="sentence-similarity", engine="tei", accelerator="gpu", pooling="mean"),
        args={"max_batch_tokens": "32768"},
        weights_bytes=90_000_000,
        dtype="bfloat16",
    )
    assert not {"RAYON_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"} & set(gpu)
    assert gpu["TASK"] == "sentence-similarity" and gpu["MAX_BATCH_TOKENS"] == "32768"
    assert gpu["DTYPE"] == "float32"  # TEI's CUDA default is float16: a bf16 checkpoint keeps its range at float32
    fp16 = tei_env(
        sel(task="embeddings", engine="tei", accelerator="gpu", pooling="cls"),
        args={},
        weights_bytes=90_000_000,
        dtype="float16",
    )
    assert fp16["DTYPE"] == "float16" and forbidden(fp16) == []


def test_the_cpu_image_runs_as_many_compute_threads_as_the_ic_reserves():
    """Task 13 review I2: the pinned CPU image bakes in RAYON_NUM_THREADS=8 and no MKL or OpenMP count, so MKL (its
    GEMM) sizes its OpenMP team to the CPUs the container sees, never the IC's CFS quota (T1's first run: 40 threads
    on a 2-CPU quota, throttled in 5146 of 5153 periods). Every compute pool gets the IC's 2 vCPU, on R58's
    allowlist, and render.lint takes them."""
    from gpubox.engines import images
    from gpubox.targets.sagemaker import render
    from gpubox.targets.sagemaker.engine_env import CPU_THREADS
    from tests.unit.test_render_engines import engine_inputs

    env = tei_env(
        sel(task="embeddings", engine="tei", accelerator="cpu", pooling="cls"),
        args={},
        weights_bytes=133_000_000,
        dtype="float32",
    )
    pools = {"RAYON_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"}
    assert {k: env[k] for k in pools} == dict.fromkeys(pools, CPU_THREADS) and pools <= ENGINE_ENV_NAMES
    assert str(render.CPU_IC["NumberOfCpuCoresRequired"]) == CPU_THREADS
    render.lint(
        render.deploy_requests(engine_inputs("tei", "ml.c6i.xlarge", env=env)),
        engine=images.for_instance("ml.c6i.xlarge", "tei"),
    )


@pytest.mark.parametrize(
    ("dtype", "accelerator", "model_type", "want"),
    [
        ("float16", "gpu", "bert", "float16"),
        ("bfloat16", "gpu", "bert", "float32"),
        ("float32", "gpu", "bert", "float32"),
        ("", "gpu", "bert", "float32"),
        ("float16", "cpu", "bert", ""),  # TEI's CPU default is float32 already
    ],
)
def test_r39_teis_dtype_is_the_checkpoints_mapping(dtype, accelerator, model_type, want):
    """R39: float16 -> float16, else float32, or absent on CPU. TEI takes float16 and float32 only (lib.rs)."""
    assert tei_dtype(dtype, accelerator, model_type) == want


def test_a_float32_only_tei_type_runs_at_float32_on_cuda():
    """Task 9's carry: TEI refuses any dtype but float32 for its fp32-only model types (tei.json fp32_types, read
    from lib.rs), and defaults to float16 on CUDA, so gpubox renders float32 there, whatever the checkpoint."""
    only = sorted(engines.TeiCaps.load().fp32_only("gpu"))
    assert only, "tei.json has no fp32_types"
    assert tei_dtype("float16", "gpu", only[0]) == "float32" and tei_dtype("float16", "cpu", only[0]) == ""


def test_a_cuda_only_tei_type_runs_at_float16():
    """R57 (Task 10 review M11): TEI runs its CUDA-only model types only in fp16 with flash attention, so their DTYPE
    is float16 whatever the checkpoint (select allows a bf16 one only as an accepted cast)."""
    caps = engines.TeiCaps.load()
    cuda_only = sorted(caps.model_types("gpu") - caps.model_types("cpu"))
    if not cuda_only:
        pytest.skip("tei.json lists no CUDA-only model type")
    assert tei_dtype("bfloat16", "gpu", cuda_only[0]) == tei_dtype("float16", "gpu", cuda_only[0]) == "float16"


def test_tei_queue_is_never_below_one_full_batch():
    """A user's max_client_batch_size raises the queue with it: TEI takes a permit per input, so a queue under one
    batch answers 429 to every full batch."""
    env = tei_env(
        sel(task="embeddings", engine="tei", accelerator="cpu", pooling="cls"),
        args={"max_client_batch_size": "500"},
        weights_bytes=1_300_000_000,
        dtype="float32",
    )
    assert env["MAX_CLIENT_BATCH_SIZE"] == "500" and int(env["MAX_CONCURRENT_REQUESTS"]) >= 500


def test_tei_sizes_keep_a_full_batch_and_the_queue_inside_the_reply_cap():
    """(MAX_CLIENT_BATCH_SIZE, MAX_CONCURRENT_REQUESTS) from the estimated rate: a bigger model gets a smaller batch
    and queue; the batch is at most TEI's 32, the queue at least one batch (TEI takes a permit per input) and at most
    TEI's 512, and neither holds more than about QUEUE_S of maximum-length work."""
    small, big, huge = (tei_sizes(b, "cpu") for b in (90_000_000, 1_300_000_000, 10**12))
    assert small[0] == int(TEI_DEFAULTS["MAX_CLIENT_BATCH_SIZE"]) == 32 and 32 <= small[1] <= 512
    assert big[0] <= small[0] and big[0] <= big[1] < small[1]
    assert huge == (1, 1)
    rate = REF_IPS["cpu"] * REF_BYTES / 1_300_000_000
    assert big[1] / rate <= QUEUE_S + 1
    assert tei_sizes(90_000_000, "gpu")[1] == 512  # the GPU rate fills TEI's own cap


def test_tei_sizes_scale_the_rate_by_the_input_length_tei_runs():
    """Final review F3: REF_IPS was measured at 512-token inputs (REF_TOKENS), so the rate scales by REF_TOKENS / the
    length TEI runs: the sentence-encoder config's max_seq_length, else config.json's max_position_embeddings, never
    past MAX_BATCH_TOKENS (TEI's default, or the user's). An 8192-token encoder gets 16 times less work per batch and
    queue than a 512-token one of the same size; an unknown length is sized as MAX_BATCH_TOKENS, the worst case."""
    from gpubox.targets.sagemaker.engine_env import REF_TOKENS, tei_input_tokens

    assert REF_TOKENS == 512 and tei_sizes(500_000_000, "cpu", input_tokens=REF_TOKENS) == tei_sizes(500_000_000, "cpu")
    work = int(REF_IPS["cpu"] * REF_BYTES / 500_000_000 * REF_TOKENS / 8192 * QUEUE_S)
    batch = max(1, min(32, work))
    long = tei_sizes(500_000_000, "cpu", input_tokens=8192)
    assert long == (batch, max(batch, work)) != tei_sizes(500_000_000, "cpu")
    assert tei_sizes(1_300_000_000, "gpu", input_tokens=8192)[1] < tei_sizes(1_300_000_000, "gpu")[1] == 512
    assert tei_input_tokens({"max_position_embeddings": 8192}, {}, {}) == 8192
    assert tei_input_tokens({"text_config": {"max_position_embeddings": 4096}}, {}, {}) == 4096
    assert tei_input_tokens({"max_position_embeddings": 8192}, {"max_seq_length": 512}, {}) == 512
    assert tei_input_tokens({"max_position_embeddings": 40960}, {}, {}) == int(TEI_DEFAULTS["MAX_BATCH_TOKENS"])
    assert tei_input_tokens({"max_position_embeddings": 8192}, {}, {"max_batch_tokens": "2048"}) == 2048
    assert tei_input_tokens({}, {}, {}) == int(TEI_DEFAULTS["MAX_BATCH_TOKENS"])
    env = tei_env(
        sel(task="embeddings", engine="tei", accelerator="cpu", pooling="cls"),
        args={},
        weights_bytes=500_000_000,
        dtype="float32",
        input_tokens=8192,
    )
    assert int(env["MAX_CLIENT_BATCH_SIZE"]) == batch


def test_one_inputs_seconds_and_the_longest_input_inside_the_queue_are_tei_sizes_own_estimate():
    """Final re-review SEL-RR-1: a 2.27 GB float32 encoder that runs 8192 tokens takes about 144 s for one maximum-
    length input on a CPU copy (at the IC's measured rate), so tei_sizes' floor gives it a batch and a queue of 1, and
    no plan may claim "about 50 s" for it; inputs of up to about 2,800 tokens fit inside QUEUE_S. On a GPU the same
    model is inside it."""
    from gpubox.targets.sagemaker.engine_env import REF_TOKENS, tei_fit_tokens, tei_input_s

    assert tei_input_s(REF_BYTES, "cpu", REF_TOKENS) == pytest.approx(1 / REF_IPS["cpu"])
    slow = tei_input_s(2_270_000_000, "cpu", 8192)
    assert slow > QUEUE_S  # at any measured rate this input is past the queue: the floor below is what matters
    assert tei_sizes(2_270_000_000, "cpu", input_tokens=8192) == (1, 1)  # the floor: one input, still past QUEUE_S
    fit = tei_fit_tokens(2_270_000_000, "cpu")
    # the longest input that fits, whatever the rate: one more token is past QUEUE_S
    assert fit >= 1 and tei_input_s(2_270_000_000, "cpu", fit) <= QUEUE_S
    assert tei_input_s(2_270_000_000, "cpu", fit + 1) > QUEUE_S
    assert tei_input_s(2_270_000_000, "gpu", 8192) < QUEUE_S


def test_the_cpu_rate_placeholder_errs_toward_an_early_429():
    """Task 10 review M4 (a heuristic bound, which Task 13's measured rate keeps too): an encoder of REF_BYTES
    (float32, so REF_BYTES / 4 parameters) costs about 2 x parameters x 512 FLOPs per maximum-length input, and 2 vCPU
    are one physical core, whose AVX-512 FMA peak is about 192 GFLOP/s (2 units x 16 float32 lanes x 2 x 3 GHz). The
    rate never claims more than that peak, so the queue it sizes is never minutes of work."""
    flops_per_input = 2 * (REF_BYTES / 4) * 512
    assert REF_IPS["cpu"] * flops_per_input <= 192e9


def test_the_tei_rates_are_task_13s_measurements():
    """REF_IPS is what Task 13 measured (docs/spikes/te/tei-throughput.json), scaled to REF_BYTES: T2's rate on the IC
    ("cpu") and on ml.g6.xlarge ("gpu") once Task 19's run has measured them, never more than 10% above it (an
    overestimate queues past the 60 s reply cap) nor 25% below. Until then the CPU rate is provisional, T1's local one
    ("cpu_local", TEI's CPU image on a workstation's 2-CPU quota, unpinned: an IC reserves CPU by quota, not cpuset,
    Task 13 fix round 2) x 0.9, and the GPU rate stays the estimate. Once T2 has run (its "cpu" rate is there), a lock
    with TEI's CUDA image needs its "gpu" rate too (review M10)."""
    assert rate_problems(json.loads(THROUGHPUT.read_text(encoding="utf-8"))) == []


def rate_problems(data: dict) -> list[str]:
    """What test_the_tei_rates_are_task_13s_measurements finds wrong in tei-throughput.json's records. The "gpu" pin
    reads only the L4's own record ("gpu", which the GPU T2 writes on ml.g6.xlarge): a record under "gpu <type>" (the
    GPU T2 on another GPUBOX_AWS_LLM_INSTANCE, fix round 1 stack-t2-2) never breaks a pin, and neither does its
    absence. Once T2 has run (its "cpu" rate is there), a lock with TEI's CUDA image needs a GPU run, on the L4 or
    another GPU (review M10)."""
    from gpubox.engines import images

    out = []
    for acc in ("cpu", "gpu"):
        if acc in data:
            m, share, what = data[acc], 1.0, f"T2's {acc} rate"
        elif acc == "cpu":
            m, share, what = data["cpu_local"], LOCAL_SHARE, f"provisional, T1 local: cpu_local x {LOCAL_SHARE}"
            if not ("--cpus" in m["where"] and "cpuset" not in m["where"]):  # measured as an IC runs: quota only
                out.append(f"cpu_local wasn't measured as an IC runs: {m['where']}")
        else:
            ran = any(k.startswith("gpu ") for k in data)  # the GPU T2 ran on another GPU
            if "cpu" in data and "gpu" in images.FAMILIES["tei"] and not ran:
                out.append("run Task 13's GPU T2: no gpu rate")
            continue
        want = share * m["inputs_per_s"] * m["weights_bytes"] / REF_BYTES
        if REF_IPS[acc] > 1.1 * want:  # only an overestimate is unsafe (it queues past the 60 s reply cap)
            out.append(f"{what}: engine_env.REF_IPS[{acc!r}] claims more than measured; set it to {want:.2f}")
    return out


def test_a_gpu_rate_from_another_gpu_never_breaks_the_l4_pin():
    """Fix round 1, stack-t2-2: after a run with GPUBOX_AWS_LLM_INSTANCE=ml.p4d.24xlarge the file holds "cpu" and
    "gpu ml.p4d.24xlarge" (no "gpu"): no problem, whatever that rate is. A "gpu" record still pins REF_IPS["gpu"]."""
    local = json.loads(THROUGHPUT.read_text(encoding="utf-8"))["cpu_local"]
    cpu_want = REF_IPS["cpu"] * REF_BYTES / local["weights_bytes"]  # a "cpu" record that pins exactly
    cpu = {**local, "inputs_per_s": cpu_want, "where": "ml.c6i.xlarge IC"}
    # far below the L4's pin, so REF_IPS["gpu"] would be claiming more than measured: unsafe where it is compared
    far = {**local, "inputs_per_s": 1e-6, "where": "ml.p4d.24xlarge IC"}
    assert rate_problems({"cpu_local": local, "cpu": cpu, "gpu ml.p4d.24xlarge": far}) == []
    assert rate_problems({"cpu_local": local, "cpu": cpu}) == ["run Task 13's GPU T2: no gpu rate"]
    assert rate_problems({"cpu_local": local, "cpu": cpu, "gpu": far})[0].startswith("T2's gpu rate: engine_env")


def test_forbidden_names_every_security_setting():
    bad = {
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
        "VLLM_TORCH_PROFILER_DIR": "/t",
        "SM_VLLM_TRUST_REMOTE_CODE": "true",
        "SM_VLLM_API_KEY": "x",
        "SM_VLLM_ALLOWED_MEDIA_DOMAINS": "[]",
        "SM_VLLM_ALLOWED_LOCAL_MEDIA_PATH": "/",
        "SM_VLLM_MIDDLEWARE": "x",
        "SM_VLLM_PORT": "1",
        "SM_VLLM_HOST": "x",
        "SM_VLLM_ENABLE_LORA": "true",
        "API_KEY": "x",
        "HF_TOKEN": "x",
        # R53 and R55: what changes the code the image runs, and the Cohere and scale-out routes
        "CUSTOM_SCRIPT_FILENAME": "model.py",
        "CUSTOM_FASTAPI_PING_HANDLER": "x",
        "PROCESS_AUTO_RECOVERY": "true",
        "SUPERVISOR_CONFIG_PATH": "/srv/s",
        "STANDARD_PIP_ARGS": "-e .",
        "SAGEMAKER_SESSIONS": "x",
        "VLLM_PLUGINS": "x",
        "VLLM_ENABLE_COHERE_API": "1",
        "SM_VLLM_ENABLE_SCALE_OUT": "true",
        "SM_VLLM_TOKENS_ONLY": "true",
    }
    assert forbidden(bad) == sorted(bad)


def test_r58_every_name_gpubox_renders_is_on_the_allowlist():
    """R58: the engine env is exactly the keys gpubox renders, every [engine_args] key the engine's allowlist takes
    included; render.lint refuses any other (no passthrough from gpubox.toml)."""
    vllm_args = {
        "tool_call_parser": sorted(engines.VllmCaps.load().tool_parsers)[0],
        "enable_auto_tool_choice": True,
        "reasoning_parser": sorted(engines.VllmCaps.load().reasoning_parsers)[0],
        "hf_overrides": {"a": 1},
        "chat_template_content_format": "auto",
        "max_model_len": 4096,
        "max_num_seqs": 8,
        "max_num_batched_tokens": 8192,
        "kv_cache_dtype": "fp8",
        "dtype": "float16",
        "limit_mm_per_prompt": {"image": 1},
        "mm_processor_kwargs": {"a": 1},
        "pooler_config": {"a": 1},
        "override_generation_config": {"temperature": 0.1},
        "enable_expert_parallel": True,
    }
    assert set(vllm_args) == set(engine_args.VLLM)
    checked = engine_args.check("vllm", vllm_args, accept_quality_risk=True)
    for selection in (sel(), sel(runner="pooling", task="embeddings")):
        env = vllm(selection, goal="throughput", args=checked, dtype="float16")
        assert set(env) <= ENGINE_ENV_NAMES and forbidden(env) == []
    tei_args = {
        "pooling": "mean",
        "max_batch_tokens": 1024,
        "max_client_batch_size": 8,
        "auto_truncate": False,
        "default_prompt_name": "query",
    }
    assert set(tei_args) == set(engine_args.TEI)
    tei = tei_env(
        sel(task="sentence-similarity", engine="tei", accelerator="gpu", pooling="mean"),
        args=engine_args.check("tei", tei_args),
        weights_bytes=1,
        dtype="float16",
    )
    assert set(tei) <= ENGINE_ENV_NAMES and forbidden(tei) == []
