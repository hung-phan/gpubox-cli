"""The environment of the engine containers (deployment spec 2.3; performance study 4.1-4.2). AWS's vLLM image turns
each SM_VLLM_<NAME> into --<name> ("true" a bare flag, "false" no flag, a JSON array one token per item); TEI reads
its own variables, and binds /invocations to one route at startup (TASK, POOLING and the model type decide which:
router/src/http/server.rs). The weights are the Model's primary data source, at /opt/ml/model.

The env is allowlist-only (preflight R58): ENGINE_ENV_NAMES is every name gpubox writes, render.lint refuses any other
on an engine container, and nothing passes through from gpubox.toml ([engine_args] keys are on the per-engine
allowlist, contracts/engine_args.py). It is never a security setting: render.lint refuses FORBIDDEN_ENV on every
container (Global Constraints, R53, R55). render.lint's secret-name check exempts ENGINE_ENV_NAMES (MAX_BATCH_TOKENS
holds "TOKEN" and is no secret). The keys gpubox derives from [engine_args] (max_model_len, the generation config's
output cap, dtype, TEI's pooling) are written once, by engine_args.merge."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from gpubox import engines
from gpubox.contracts import engine_args
from gpubox.contracts.sizing import UTILIZATION, text_config
from gpubox.targets.sagemaker.render import WEIGHTS_MOUNT

if TYPE_CHECKING:
    from gpubox.contracts.select import Selection
    from gpubox.contracts.sizing import SglangLayout, Sizing

WEIGHTS_DIR = "/opt/ml/model"
# R53 final: the vLLM image's hosting library imports <SAGEMAKER_MODEL_PATH>/model.py at start whatever
# --trust-remote-code says, and its standard-supervisor pip-installs <dir>/requirements.txt (STANDARD_AUTO_INSTALL_REQ,
# default true). Spike V: pointed at this empty directory of the pinned image, a planted model.py didn't run and the copy
# served; STANDARD_AUTO_INSTALL_REQ=false stopped the install (docs/spikes/te/v.json r53.verdict). Staging ships no
# *.py and no requirements* to an engine model dir either (ship/weights), which is what covers TEI.
EMPTY_MODEL_PATH = "/srv"
NO_MODEL_CODE = {"SAGEMAKER_MODEL_PATH": EMPTY_MODEL_PATH, "STANDARD_AUTO_INSTALL_REQ": "false"}
OFFLINE = {"HF_HUB_OFFLINE": "1"}  # isolated: nothing to fetch, and nothing tried
VLLM_QUIET = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}
# vLLM 0.31.1's --performance-mode (config/vllm.py PerformanceMode): interactivity captures fine-grained CUDA graphs for
# small batches; throughput doubles max_num_seqs and max_num_batched_tokens. balanced and cost: vLLM's default.
PERFORMANCE_MODE = {"latency": "interactivity", "throughput": "throughput"}
# --tensor-parallel-size: the GPUs the copy's IC reserves (planners.engine_render), which are all the container sees, so
# vLLM's size equals the devices it has (wiki: ml-libraries/vllm, Gotchas 5). gpubox writes it only above 1 (vLLM's
# default), so a one-GPU copy renders as before; [engine_args] can't set it (not on engine_args.VLLM).
TENSOR_PARALLEL = "SM_VLLM_TENSOR_PARALLEL_SIZE"
# vllm-cpu on a Graviton type (decision C): the KV cache's GiB (the arm64 image's default is 40% of host RAM, past the
# copy's reservation), and one OpenMP thread a reserved core, CPU_POOLS' lesson (the image sets
# VLLM_CPU_OMP_THREADS_BIND=nobind, docs/spikes/te/r0.json, so vLLM takes OMP_NUM_THREADS). Untested.
CPU_KVCACHE = "VLLM_CPU_KVCACHE_SPACE"
TEI_DEFAULTS = {
    "MAX_BATCH_TOKENS": "16384",
    "MAX_CLIENT_BATCH_SIZE": "32",
    "AUTO_TRUNCATE": "true",
}
CPU_THREADS = "2"  # the IC's 2-vCPU CPU reservation (render.CPU_IC)
# Every compute pool of TEI's CPU image gets CPU_THREADS (Task 13 review I2): candle's own kernels follow
# RAYON_NUM_THREADS (the image bakes in 8), and MKL, its GEMM, sizes its OpenMP team to the CPUs the container sees,
# never the IC's CFS quota, unless MKL_NUM_THREADS (MKL's own, which wins) and OMP_NUM_THREADS bound it (the image
# sets neither). T1's first run, with 32 CPUs visible under a 2-CPU quota: 40 threads, throttled in 5146 of 5153 periods.
CPU_POOLS = ("RAYON_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
# TEI's queue: at most about QUEUE_S of work waits, so an overloaded copy answers 429 early instead of past 60 s.
# TEI takes one permit per input, not per request (router/src/http/server.rs: every text of a batch, every pair of
# a rerank), so MAX_CONCURRENT_REQUESTS counts inputs, and it is never below one full client batch (else a full batch
# would always get 429). REF_IPS: inputs per second at REF_TOKENS, the fixture's maximum length (the worst case, so
# the cap holds for any input) for a model of REF_BYTES; the estimate scales inversely with the weights and, by
# REF_TOKENS / the length TEI runs (tei_input_tokens), with the input length (final review F3: linearly, a lower bound
# of the work, since attention grows faster at long lengths). Task 13 measures them and tests/unit/test_engine_env.py
# pins them to the evidence.
QUEUE_S = 50
REPLY_CAP_S = 60  # SageMaker's reply cap for a real-time invocation: one input between QUEUE_S and this is close to it
REF_TOKENS = 512  # tests/harness/engines_local.py: "maximum length (truncated at 512 tokens)"
# The CPU fixture Task 13 measures, in the bytes a copy computes with: on a CPU type, float32 (sizing.cpu_bytes, what
# plan_deploy passes for a CPU copy: Task 16 review I1); a float32 checkpoint's, so its staged files' size too
REF_BYTES = 133_000_000
# Task 13's rates (docs/spikes/te/tei-throughput.json). CPU: Task 19's T2 on the IC (ml.c6i.xlarge through /r/ and
# SageMaker, 2026-10-16) ran twice: rerun 1 measured 1.885 inputs/s, rounded to this 1.89, and rerun 2 measured 1.966,
# which is what the record's "cpu" holds now. The pin stays the lower of the two runs, so it errs safe: a rate that
# errs low makes the queue answer 429 early rather than SageMaker's 60 s timeout (an overestimate queues requests past
# it), as T1 local's provisional 1.39 did. GPU: the T2 on ml.g6.xlarge (2026-11-01) measured 223.65 inputs/s for its
# 91.6 MB fixture, 154.04 at REF_BYTES, pinned here as 154 (the estimate before it, 400, overstated it 2.6x); the A100
# run records under "gpu ml.p4d.24xlarge" (589.632) and only checks it isn't an overestimate there.
REF_IPS = {"cpu": 1.8, "gpu": 150.0}  # the measured 1.885 and 154.04 rounded DOWN: a rate may not over-claim
TEI_QUEUE_MIN, TEI_QUEUE_MAX = int(TEI_DEFAULTS["MAX_CLIENT_BATCH_SIZE"]), 512  # TEI's own defaults: 32 and 512
TEI_FLOAT16, TEI_FLOAT32 = "float16", "float32"  # TEI's only dtypes (backends/candle/src/lib.rs: any other refused)
SIMILARITY = "sentence-similarity"  # TEI's TASK value that binds /invocations to /similarity
# TEI ships its Turing build (compute capability 7.5) with flash attention off, for its precision issues (TEI's
# supported_models page); AWS's image turns it on for every GPU, so gpubox turns it back off there (research
# 2026-10-22-instance-types 4(b)).
NO_FLASH = {"USE_FLASH_ATTENTION": "false"}
FLASH_CC = (8, 0)
# SGLang's copy (plan Task 4): gpubox's adapter bundle is the primary data source at /opt/ml/model, where the DLC's
# launch_server finds its plugin (SGLANG_PLUGINS names the `gpubox` entry point) and runs the adapter in that process
# (sglang_adapter.hook); the weights are on their channel (render.WEIGHTS_MOUNT). render.lint passes SGLANG_PLUGIN's
# names on sglang's container only, at these values. GPUBOX_SGLANG_BIND and GPUBOX_SGLANG_PORT are the adapter's test
# overrides: never written, so render.lint refuses them.
SGLANG_PLUGIN = {"PYTHONPATH": "/opt/ml/model", "SGLANG_PLUGINS": "gpubox"}
SGLANG_QUIET = {"HF_HUB_DISABLE_TELEMETRY": "1"}
CACHE_DIT = "SGLANG_CACHE_DIT_ENABLED"  # [engine_args] cache_dit: the native backend reads only this
SGLANG_OUTPUT = {"text-to-video": "video", "image-to-video": "video", "text-to-image": "image"}  # by task
SGLANG_ADAPTER = ("GPUBOX_MODEL_ID", "GPUBOX_REVISION", "GPUBOX_WEIGHTS", "GPUBOX_SGLANG_OUTPUT", "GPUBOX_SGLANG_ARGV")
# The vLLM flags a user may never set (engine_args.FORBIDDEN), as env; model and served_model_name gpubox sets itself.
_VLLM_FORBIDDEN = frozenset(f"SM_VLLM_{k.upper()}" for k in engine_args.FORBIDDEN - {"model", "served_model_name"})
# Security settings and code paths, used with fullmatch: vLLM's dev, LoRA, profiler, plugin and Cohere switches (R55),
# credentials, and every family r0.json records as changing what the image runs (R53: CUSTOM_ handlers, PROCESS_,
# SUPERVISOR_ programs, STANDARD_ installs, SAGEMAKER_ paths). NO_MODEL_CODE's two names pass only with its values.
# A credential is refused under any prefix (\w*), not only its bare name. Measured on the v2.8 image 2026-11-18: its
# entrypoint exports SM_VLLM_HF_TOKEN and SM_VLLM_API_KEY under the names vLLM and the Hub read natively, so a
# container could carry the same credential this check exists to refuse, under a name the bare list did not match.
# No ENGINE_ENV_NAMES entry ends in either name, so nothing gpubox writes moves.
FORBIDDEN_ENV = re.compile(
    r"VLLM_SERVER_DEV_MODE|VLLM_ALLOW_RUNTIME_LORA_UPDATING|VLLM_\w*PROFILE\w*|VLLM_PLUGINS|VLLM_ENABLE_COHERE_API"
    r"|\w*API_KEY|\w*HF_TOKEN|HF_API_TOKEN|HUGGING_FACE_HUB_TOKEN|TRUST_REMOTE_CODE"
    r"|CUSTOM_\w*|PROCESS_\w*|SUPERVISOR_\w*|STANDARD_\w*|SAGEMAKER_\w*"
)
_VLLM_TEI_NAMES = frozenset(
    {
        "SM_VLLM_MODEL",
        "SM_VLLM_SERVED_MODEL_NAME",
        "SM_VLLM_GPU_MEMORY_UTILIZATION",
        "SM_VLLM_RUNNER",
        "SM_VLLM_PERFORMANCE_MODE",
        TENSOR_PARALLEL,
        CPU_KVCACHE,
        *(f"SM_VLLM_{k.upper()}" for k in engine_args.VLLM),
        *VLLM_QUIET,
        *OFFLINE,
        *NO_MODEL_CODE,
        *({engines.VllmCaps.load().telemetry_opt_out} - {""}),
        "HF_MODEL_ID",
        *TEI_DEFAULTS,
        "MAX_CONCURRENT_REQUESTS",
        *CPU_POOLS,
        "TASK",
        "DTYPE",
        *NO_FLASH,
        *(k.upper() for k in engine_args.TEI),
    }
)
# The names only sglang_env writes: render.lint refuses them on a vLLM or TEI container (vLLM's own opt-out stays).
SGLANG_ONLY = (
    frozenset({*SGLANG_ADAPTER, *SGLANG_QUIET, CACHE_DIT, *({engines.SglangCaps.load().telemetry_opt_out} - {""})})
    - _VLLM_TEI_NAMES
)
ENGINE_ENV_NAMES = _VLLM_TEI_NAMES | SGLANG_ONLY


def forbidden(env: dict) -> list[str]:
    """The names in `env` that are security settings or code paths (FORBIDDEN_ENV, the vLLM flags no app may set),
    NO_MODEL_CODE's own names exempt only at its values."""
    return sorted(
        k for k, v in env.items() if (FORBIDDEN_ENV.fullmatch(k) or k in _VLLM_FORBIDDEN) and NO_MODEL_CODE.get(k) != v
    )


def _positive_int(v: object) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def tei_input_tokens(config: dict, st_config: dict, args: dict) -> int:
    """The longest input TEI runs (final review F3; router/src/lib.rs at v1.9.4): the sentence-encoder config's
    max_seq_length (RepoFiles.tei_encoder_config), else config.json's max_position_embeddings (text_config's for a
    multimodal config), never past MAX_BATCH_TOKENS (TEI_DEFAULTS', or the user's [engine_args] max_batch_tokens), at
    which AUTO_TRUNCATE cuts. An unrecorded length is MAX_BATCH_TOKENS, the worst case."""
    cap = _positive_int(int(str(args.get("max_batch_tokens") or TEI_DEFAULTS["MAX_BATCH_TOKENS"])))
    own = _positive_int(st_config.get("max_seq_length")) or _positive_int(
        text_config(config).get("max_position_embeddings")
    )
    return min(own, cap) if own else cap


def tei_sizes(weights_bytes: int, accelerator: str, input_tokens: int = REF_TOKENS) -> tuple[int, int]:
    """(MAX_CLIENT_BATCH_SIZE, MAX_CONCURRENT_REQUESTS): one full batch of maximum-length inputs, and the whole
    queue, each about QUEUE_S of work at the estimated rate, so a request TEI accepts ends inside the 60 s reply cap
    and the rest get TEI's 429 at once (a big encoder on 2 vCPU gets a batch under 32: 32 long texts would take
    longer than 60 s there). `weights_bytes`: the bytes the copy computes with, as REF_BYTES is (on a CPU type,
    sizing.cpu_bytes: TEI's CPU image runs float32, Task 16 review I1). `input_tokens`: the length TEI runs
    (tei_input_tokens); the rate scales by REF_TOKENS / it (F3). At least one input is always taken: a model whose one
    maximum-length input takes longer than QUEUE_S still gets a batch and a queue of 1, and its inputs that long don't
    end inside the reply cap: select puts it on a GPU by default, and plan warns where the CPU is forced (tei_input_s)."""
    work = int(REF_IPS[accelerator] * REF_BYTES / max(weights_bytes, 1) * REF_TOKENS / max(input_tokens, 1) * QUEUE_S)
    batch = max(1, min(TEI_QUEUE_MIN, work))
    return batch, max(batch, min(TEI_QUEUE_MAX, work))


def tei_input_s(weights_bytes: int, accelerator: str, input_tokens: int = REF_TOKENS) -> float:
    """The seconds one input of `input_tokens` takes at tei_sizes' estimated rate (final re-review SEL-RR-1). Over
    QUEUE_S, tei_sizes' floor of one input still outlasts the queue: select moves such an encoder to a GPU by default,
    and where the CPU is forced, plan warns (plan_warnings.plan_warnings) and consent gives this estimate."""
    return max(weights_bytes, 1) * max(input_tokens, 1) / (REF_IPS[accelerator] * REF_BYTES * REF_TOKENS)


def tei_fit_tokens(weights_bytes: int, accelerator: str) -> int:
    """The longest input whose one copy runs inside QUEUE_S at tei_sizes' rate (SEL-RR-1): the length cap
    ([engine_args] max_batch_tokens, at which AUTO_TRUNCATE cuts) the plan warning offers."""
    return max(1, int(QUEUE_S * REF_IPS[accelerator] * REF_BYTES * REF_TOKENS / max(weights_bytes, 1)))


def vllm_env(
    sel: Selection,
    sizing: Sizing,
    *,
    deployment: str,
    model: str,
    goal: str,
    args: dict[str, str],
    dtype: str,
    max_new_tokens: int,
    gpus: int = 1,
    ep: bool = False,
    image: str = "vllm",
    cpu: tuple[int, int] | None = None,
) -> dict[str, str]:
    """`args`: engine_args.check's strings. `dtype`: sizing.vllm_dtype's ("" leaves SM_VLLM_DTYPE unset: vLLM's
    auto keeps a 16-bit checkpoint's dtype). `max_new_tokens`: the default output cap (sizing.non_stream_tokens),
    merged under any override_generation_config the user set (the user's keys win); a pooling model gets none.
    `gpus`: the GPUs the copy reserves, its tensor parallel size (TENSOR_PARALLEL, written above 1); `ep`: expert
    parallel over them (the bare flag --enable-expert-parallel, else none). `image`: the image's lock key, whose
    contract file (engines.VllmCaps.load) the env is written for. `cpu`: vllm-cpu's (reserved cores, KV GiB) on a Graviton type,
    which writes CPU_KVCACHE and OMP_NUM_THREADS in place of the GPU memory flag."""
    caps = engines.VllmCaps.load(image)
    derived = {
        "max_model_len": str(sizing.max_model_len),
        "dtype": dtype,
        "enable_expert_parallel": "true" if ep else "",
    }
    if sel.runner:
        derived["override_generation_config"] = ""  # a pooling model generates nothing
    elif max_new_tokens:  # a generating model: the default output cap keeps a non-streaming reply inside 60 s
        derived["override_generation_config"] = json.dumps({"max_new_tokens": max_new_tokens}, separators=(",", ":"))
    env = {
        "SM_VLLM_MODEL": WEIGHTS_DIR,
        "SM_VLLM_SERVED_MODEL_NAME": json.dumps([deployment, model]),  # both names work as `model` (spike V)
        **(
            {CPU_KVCACHE: str(cpu[1]), "OMP_NUM_THREADS": str(cpu[0])}
            if cpu
            else {"SM_VLLM_GPU_MEMORY_UTILIZATION": f"{UTILIZATION:.2f}"}
        ),
        **VLLM_QUIET,
        **OFFLINE,
        **NO_MODEL_CODE,
    }
    if caps.telemetry_opt_out:
        env[caps.telemetry_opt_out] = "true"
    if sel.runner:
        env["SM_VLLM_RUNNER"] = sel.runner
    if gpus > 1:
        env[TENSOR_PARALLEL] = str(gpus)
    mode = PERFORMANCE_MODE.get(goal)
    if mode and "performance-mode" in caps.flags:
        env["SM_VLLM_PERFORMANCE_MODE"] = mode
    for key, value in sorted(engine_args.merge("vllm", args, derived).items()):
        env[f"SM_VLLM_{key.upper()}"] = value
    return env


def tei_dtype(dtype: str, accelerator: str, model_type: str = "") -> str:
    """TEI's DTYPE (preflight R39): none on CPU, where TEI runs float32; on CUDA, where TEI defaults to float16,
    float16 for a float16 checkpoint and float32 for any other, so no output changes without the user's opt-in
    (product-decisions, quality-changing knobs), and float32 for a model type TEI runs only at float32 (tei.json
    fp32_types). `dtype` is the checkpoint's (sizing.checkpoint_dtype)."""
    if accelerator == "cpu":
        return ""
    caps = engines.TeiCaps.load()
    if model_type in caps.fp32_only(accelerator):
        return TEI_FLOAT32
    if model_type and model_type in caps.model_types("gpu") - caps.model_types("cpu"):
        return TEI_FLOAT16  # R57: TEI runs a CUDA-only type in fp16 only (select allows another checkpoint as a risk)
    return TEI_FLOAT16 if dtype == TEI_FLOAT16 else TEI_FLOAT32


def tei_env(
    sel: Selection,
    *,
    args: dict[str, str],
    weights_bytes: int,
    dtype: str,
    model_type: str = "",
    input_tokens: int = REF_TOKENS,
    cc: tuple[int, ...] = (),
) -> dict[str, str]:
    """`args`: engine_args.check's strings; TEI's pooling is the selection's (select derives it from the user's).
    A user's max_client_batch_size raises the queue with it: it is never under one full batch. `input_tokens`: the
    length TEI runs (tei_input_tokens), which sizes the batch and the queue. `cc`: the GPU's compute capability (none on
    a CPU); below FLASH_CC, flash attention is off (NO_FLASH)."""
    batch, queue = tei_sizes(weights_bytes, sel.accelerator, input_tokens)
    env = {
        "HF_MODEL_ID": WEIGHTS_DIR,
        **OFFLINE,
        **TEI_DEFAULTS,
        "MAX_CLIENT_BATCH_SIZE": str(batch),
        "MAX_CONCURRENT_REQUESTS": str(queue),
    }
    if sel.accelerator == "cpu":
        env |= dict.fromkeys(CPU_POOLS, CPU_THREADS)
    precision = tei_dtype(dtype, sel.accelerator, model_type)
    if precision:
        env["DTYPE"] = precision
    if sel.task == SIMILARITY:
        env["TASK"] = SIMILARITY  # TEI binds /invocations to /similarity (router/src/http/server.rs)
    if cc and cc < FLASH_CC:
        env |= NO_FLASH
    for key, value in sorted(engine_args.merge("tei", args, {"pooling": sel.pooling}).items()):
        env[key.upper()] = value
    if int(env["MAX_CONCURRENT_REQUESTS"]) < int(env["MAX_CLIENT_BATCH_SIZE"]):
        env["MAX_CONCURRENT_REQUESTS"] = env["MAX_CLIENT_BATCH_SIZE"]
    return env


def sglang_env(
    sel: Selection, layout: SglangLayout, *, deployment: str, model: str, revision: str, args: dict[str, str]
) -> dict[str, str]:
    """What the adapter reads (sglang_adapter.adapter.main): the model, its weights, the output kind and `sglang
    serve`'s flags as GPUBOX_SGLANG_ARGV: the layout's (diffusion_layout.sglang_layout: --num-gpus over every replica, --dp-size
    above 1, Ulysses x ring when gpubox splits, FSDP when it is on), the performance mode and the deployment's name,
    then each [engine_args] key (`args`: engine_args.check's strings, true or false for a bool), the user's
    replacing gpubox's. FSDP is said either way beside replicas: SGLang's auto mode turns it on by itself for a model
    that opts in (auto_tune.py maybe_adjust_auto_fsdp_with_offload_enabled, which checks no --dp-size) unless the flag
    is set (_has_explicit_dit_residency). `model` names the repo-named link SGLang's name rules read (adapter.model_link)."""
    flags = {"--num-gpus": str(layout.gpus * layout.replicas)}
    if layout.replicas > 1:
        flags["--dp-size"] = str(layout.replicas)
    if layout.split:
        flags |= {"--ulysses-degree": str(layout.split[0]), "--ring-degree": str(layout.split[1])}
    if layout.fsdp or layout.replicas > 1:  # said beside --dp-size too: SGLang's auto mode would turn FSDP on (I5)
        flags["--use-fsdp-inference"] = "true" if layout.fsdp else "false"
    flags |= {"--performance-mode": layout.mode, "--served-model-name": deployment}
    flags |= {f"--{k.replace('_', '-')}": v for k, v in sorted(args.items()) if k != "cache_dit"}
    env = {
        "GPUBOX_MODEL_ID": model,
        "GPUBOX_REVISION": revision,
        "GPUBOX_WEIGHTS": WEIGHTS_MOUNT,
        "GPUBOX_SGLANG_OUTPUT": SGLANG_OUTPUT[sel.task],
        "GPUBOX_SGLANG_ARGV": json.dumps([x for kv in flags.items() for x in kv]),
        **SGLANG_PLUGIN,
        **OFFLINE,
        **SGLANG_QUIET,
    }
    if args.get("cache_dit") == "true":  # SGLang's native backend reads Cache-DiT's switch from its env only
        env[CACHE_DIT] = "true"
    opt_out = engines.SglangCaps.load().telemetry_opt_out
    if opt_out:
        env[opt_out] = "true"
    return env
