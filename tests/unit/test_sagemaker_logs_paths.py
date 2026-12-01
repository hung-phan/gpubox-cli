"""logs.tail when CloudWatch can't be read: a real boto3 session in the offline tier, which has no credentials anywhere
(tests/conftest.py's offline_tier), so botocore refuses to sign and no call reaches the network. No stub, no fake
service. The reads of a real log group are tests/integration/aws/test_t2_logs.py."""

from pathlib import Path

import boto3
import pytest
from botocore.exceptions import NoCredentialsError

from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker.aws import Aws, Stack
from gpubox.targets.sagemaker.logs import START_LINES, entries, fatal_line, lines, tail
from tests.harness.helpers import DEP


def _no_credentials() -> Aws:
    """A real session as gpubox holds one after connect or connect_operator, in a process with no credentials to
    sign with."""
    stack = Stack("gpubox", "<role>", "<runtime-role>", "<bucket>", "0.7-draft")
    return Aws(boto3.Session(region_name="us-east-1"), "111111111111", "us-east-1", stack, as_operator=True)


# Lines recorded from real starts that served (spike V, docs/spikes/te/v.json a.log and r53.empty.log_lines): never
# fatal.
HEALTHY = [
    (
        "(EngineCore pid=92) INFO 10-14 03:20:59 [core.py:123] Initializing a V1 LLM engine (v0.30.0+amzn2023) with "
        "config: model='/opt/ml/model', speculative_config=None, tokenizer='/opt/ml/model', skip_tokenizer_init=False"
    ),
    (
        "INFO: vLLM server arguments: ['--port', '8080', '--gpu-memory-utilization', '0.90', '--max-model-len', '8192', "
        "'--model', '/opt/ml/model', '--served-model-name', 'gpubox-m0tev-c79a6d', 'Qwen/Qwen3-0.6B']"
    ),
    (
        "[INFO] model_hosting_container_standards.supervisor.scripts.standard_supervisor - standard_supervisor.py:161: "
        "Automatic requirements installation disabled"
    ),
    "(APIServer pid=57) INFO 10-14 04:03:34 [entry.py:139] Starting vLLM server on http://0.0.0.0:8080",
    "(APIServer pid=57) INFO:     Application startup complete.",
]
# The engines' own start-failure messages, as the pinned sources raise them (the placeholders filled): vLLM 0.31.1's
# v1/core/kv_cache_utils.py:1012 and :1029, config/model.py:2635, config/vllm.py:934 and :940, v1/engine/utils.py:1432,
# torch's CUDA allocator; TEI v1.9.4's router/src/lib.rs:296 and :300 under anyhow's `Error:` from main.
FATAL_LINES = [
    (
        "ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization` when "
        "initializing the engine (this flag also controls CPU memory reservation on the CPU backend, despite its name)."
    ),
    (
        "ValueError: To serve at least one request with the model's max seq len (8192), (1.5 GiB KV cache is needed, "
        "which is larger than the available KV cache memory (0.9 GiB). Try increasing `gpu_memory_utilization`"
    ),
    (
        "ValueError: User-specified max_model_len (16384) is greater than the derived max_model_len "
        "(max_position_embeddings=8192 or model_max_length=None in model's config.json)."
    ),
    (
        "ValueError: The quantization method fp8 is not supported for the current GPU. Minimum capability: 89. "
        "Current capability: 75."
    ),
    "ValueError: torch.float16 is not supported for quantization method mxfp4. Supported dtypes: [torch.bfloat16]",
    "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {'EngineCore': 1}",
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 22.03 GiB",
]
# TEI's start failures: fatal under engine "tei" (ENGINE_FATAL), which every TEI deployment's watch passes (S2)
TEI_FATAL_LINES = ["Error: Could not create backend", "Error: Model backend is not healthy"]


def test_a_start_that_cannot_succeed_shows_its_first_fatal_line():
    """Task 10's start watch: the engines' start-failure lines are fatal; the lines of starts that served aren't."""
    from gpubox.targets.sagemaker.logs import fatal_line

    assert fatal_line(HEALTHY) is None
    for line in FATAL_LINES:
        assert fatal_line([*HEALTHY, f"  {line}  ", "INFO: later"]) == line, line
    for line in TEI_FATAL_LINES:
        assert fatal_line([*HEALTHY, f"  {line}  ", "INFO: later"], engine="tei") == line, line


END = "RuntimeError: gpubox start-watch probe"
RAY_START = "Starting Ray Serve for SageMaker..."  # the Ray image's entrypoint, once per container start (spike R)
SUPERVISOR_START = HEALTHY[2]  # vLLM's supervisor, once per container start (spike V r53)


def _recorded_starts() -> list[str]:
    """Every log line spike R and spike V recorded from starts that served: Ray copies (docs/spikes/te/r.json
    ic.*.log.lines, with the color codes CloudWatch kept as #033) and vLLM (v.json)."""
    import json
    from pathlib import Path

    spikes = Path(__file__).resolve().parents[2] / "docs/spikes/te"
    r = json.loads((spikes / "r.json").read_text(encoding="utf-8"))
    v = json.loads((spikes / "v.json").read_text(encoding="utf-8"))
    ray = [x["message"] for ic in r["ic"].values() for x in ic["log"]["lines"]]
    vllm = [*v["a"]["log"]["plugin_lines"], *v["a"]["log"]["server_args"], *v["r53"]["empty"]["log_lines"]]
    assert ray and vllm and any(x.startswith("#033[36m(") for x in ray)
    return ray + vllm


def test_a_crash_loop_is_its_traceback_repeated_across_restarts():
    """M0 (f): a crash-looping container restarts until the startup timeout. Review M7: the same traceback's last line
    counts once per process start: a new container (its start line) or a new pid. REPEATS starts with it are a crash
    loop, whatever the error; the same line logged REPEATS times by one process (a retry loop that may still
    succeed) isn't."""
    from gpubox.targets.sagemaker.logs import REPEATS, fatal_line

    assert fatal_line([RAY_START, "Traceback (most recent call last):", END] * REPEATS) == END
    assert fatal_line([SUPERVISOR_START, END] * REPEATS) == END
    assert fatal_line([RAY_START, *[END] * (REPEATS + 2)]) is None  # one process: a handled, logged retry
    assert fatal_line(["Traceback (most recent call last):", END] * REPEATS) is None  # no restart seen
    assert fatal_line([RAY_START, END] * (REPEATS - 1)) is None
    assert fatal_line([f"KeyError: {i}" for i in range(REPEATS + 2)]) is None


def test_a_crash_loop_counts_its_traceback_under_each_restarts_process_prefix():
    """A process's lines carry its name and pid, colored as Ray's are (spike R: "#033[36m(ServeReplica:app:Probe
    pid=425)#033[0m "), and a restarted process has a new pid: the traceback's last line counts once per process,
    without the prefix, and the watch names it so."""
    from gpubox.targets.sagemaker.logs import REPEATS, fatal_line

    loop = [f"(ServeReplica:app:Model pid={90 + i}, ip=10.0.0.{i}) {END}" for i in range(REPEATS)]
    assert fatal_line(loop) == END
    assert fatal_line(loop[:-1]) is None
    colored = [f"#033[36m(EngineCore pid={90 + i})#033[0m {END}" for i in range(REPEATS)]
    assert fatal_line(colored) == END
    assert fatal_line([f"(EngineCore pid=92) {END}"] * REPEATS) is None  # one process, three times
    assert fatal_line([f"(EngineCore pid={i}) INFO {END}" for i in range(REPEATS)]) is None  # not a traceback's end


def test_every_recorded_start_that_served_is_healthy_to_every_engine():
    """Review M7: the watch never stops a start that serves, on the whole recorded corpus."""
    from gpubox.targets.sagemaker.logs import fatal_line

    lines = [*HEALTHY, *_recorded_starts()]
    for engine in ("", "ray", "vllm", "tei"):
        assert fatal_line(lines, engine=engine) is None, engine


# TEI v1.9.4 exits through anyhow, so its main prints "Error: <context>" once, then the container restarts: M0 (f)'s
# loop (HF_MODEL_ID at a missing dir, docs/spikes/m0/f.json) is router/src/lib.rs:108's context, and a
# default_prompt_name the repo lacks is lib.rs:256's.
TEI_EXITS = [
    "Error: Could not download model artifacts",
    (
        "Error: `default-prompt-name` is set to `qeury` but it was not found in the Sentence Transformers prompts. "
        'Available prompts: ["document", "query"]'
    ),
]


def test_teis_exit_line_is_fatal_at_its_first_occurrence():
    """Task 10 review I3: TEI prints its start failure once per container start as `Error: ...`; the watch stops at
    the first one instead of waiting out the IC's startup timeout. Only for TEI: an app's own `Error:` line isn't."""
    from gpubox.targets.sagemaker.logs import fatal_line

    for line in TEI_EXITS:
        assert fatal_line([*HEALTHY, line, "Caused by:"], engine="tei") == line, line
        assert fatal_line([*HEALTHY, line], engine="ray") is None


# Ray Serve 2.59's controller (python/ray/serve/_private/application_state.py:901 and :914) logs an app that can't be
# built (an import error) once, as "Deploying app '<name>' failed with exception:" and its traceback, then keeps
# running: no restart, no repeat. The Ray image's entrypoint (sagemaker_entrypoint.sh) prints "ERROR: serve run exited
# immediately" when serve run dies at once. The line's prefix is the recorded one; Ray's logger format around the
# message isn't recorded.
RAY_FAILED = [
    (
        "#033[36m(ServeController pid=301)#033[0m ERROR 2026-10-14 10:00:00,000 controller 301 -- Deploying app 'app' "
        "failed with exception:"
    ),
    "#033[36m(ServeController pid=301)#033[0m Traceback (most recent call last):",
    '#033[36m(ServeController pid=301)#033[0m   File "/opt/ml/model/deployment.py", line 1, in <module>',
    f"#033[36m(ServeController pid=301)#033[0m {END}",
]


def test_a_ray_app_that_cant_be_built_is_fatal_at_its_first_occurrence():
    """Task 10 review I5: Ray's own failed-app line ends the start at once, named with its traceback's last line when
    the watch has read it; so does the entrypoint's exit."""
    from gpubox.targets.sagemaker.logs import fatal_line

    assert fatal_line([RAY_START, *RAY_FAILED], engine="ray") == f"Deploying app 'app' failed with exception: {END}"
    assert fatal_line([RAY_START, *RAY_FAILED[:1]], engine="ray") == "Deploying app 'app' failed with exception:"
    assert fatal_line([RAY_START, "ERROR: serve run exited immediately"], engine="ray") == (
        "ERROR: serve run exited immediately"
    )
    assert fatal_line(RAY_FAILED, engine="tei") is None  # TEI never prints it


# A start of TEI's pinned CPU image that served (Task 10 re-review N3): the container's own output (docker logs) in
# Task 13's T1 run, with the env plan renders, trimmed to its start through TEI's "Ready".
TEI_START = Path(__file__).resolve().parents[2] / "docs/spikes/te/tei-start-cpu.log"


def test_a_recorded_healthy_tei_start_is_never_fatal():
    """Task 10 re-review N3: the start watch never stops TEI's own healthy start, read with TEI's rules and every other
    engine's, as the container printed it and as CloudWatch keeps its escape character (#033)."""
    from gpubox.targets.sagemaker.logs import fatal_line

    lines = TEI_START.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 5 and "Ready" in lines[-1], "not a start that served"
    # TEI tries ONNX first and gpubox stages none, so every healthy CPU start logs this ERROR, then candle serves
    assert any('"level":"ERROR"' in x and "Could not start ORT backend" in x for x in lines)
    for engine in ("", "ray", "vllm", "tei"):
        assert fatal_line(lines, engine=engine) is None, engine
        assert fatal_line([x.replace("\x1b", "#033") for x in lines], engine=engine) is None, engine


# A start of the same image whose router panics (Task 13 review I1): the container's own output for the pinned
# distilbert SST-2 fixture, staged as an engine's with the env tei_env renders, which has no tokenizer.json (select
# refuses that repo now; recorded in fix round 1). A panic in TEI's main prints raw to stderr, not as JSON, its
# message on the next line, and the process exits; the IC restarts it until its 900 s startup timeout.
TEI_PANIC = Path(__file__).resolve().parents[2] / "docs/spikes/te/tei-panic-cpu.log"


def test_a_recorded_tei_panic_at_start_is_fatal_with_its_message():
    """Review I1: the watch stops at the panic's first line, named with its location and, from the next line, its
    message, as the container printed it and as CloudWatch keeps its escape character. Only TEI's rules read it."""
    from gpubox.targets.sagemaker.logs import fatal_line

    lines = TEI_PANIC.read_text(encoding="utf-8").splitlines()
    at = next(i for i, x in enumerate(lines) if x.startswith("thread 'main'"))
    assert "panicked at" in lines[at] and "tokenizer.json" in lines[at + 1], lines[at : at + 2]
    want = f"{lines[at]} {lines[at + 1]}"
    assert fatal_line(lines, engine="tei") == want
    assert fatal_line([x.replace("\x1b", "#033") for x in lines], engine="tei") == want.replace("\x1b", "#033")
    assert fatal_line(lines * 3, engine="tei") == want  # a crash loop: the first one
    assert fatal_line(lines, engine="ray") is None and fatal_line(lines[: at + 1], engine="tei") == lines[at]


def test_the_watch_keeps_a_bounded_window_of_short_lines():
    """Caps, with cap + 1 inputs: a line is read up to LINE_MAX characters (a fatal signature past it isn't seen), and
    the watch keeps the newest KEEP lines, so a long crash loop's log never grows its memory."""
    from gpubox.targets.sagemaker.logs import KEEP, LINE_MAX, OVERLAP_MS, StartWatch

    pad = "x" * LINE_MAX
    w = StartWatch(since_ms=1_000, engine="tei", every_s=60, now=lambda: 0.0)
    assert w.add([{"ms": 2_000, "message": pad + "Error: Could not create backend"}]) is None
    assert w.cursor == 1_000  # CloudWatch indexes late: the next read overlaps, never back past the IC's creation
    assert w.add([{"ms": 100_000, "message": "INFO ok"}] * (KEEP + 1)) is None and len(w.kept) == KEEP
    assert w.cursor == 100_000 - OVERLAP_MS
    assert w.add([{"ms": 101_000, "message": "Error: Could not create backend"}]) == "Error: Could not create backend"


def test_the_watch_reads_with_its_engines_own_rules():
    """apply hands the watch the plan's engine family: TEI's exit line stops a TEI start, never another engine's."""
    from gpubox.targets.sagemaker.logs import StartWatch

    batch = [{"ms": 2_000, "message": TEI_EXITS[0]}]
    assert StartWatch(1_000, engine="tei", now=lambda: 0.0).add(batch) == TEI_EXITS[0]
    assert StartWatch(1_000, engine="vllm", now=lambda: 0.0).add(batch) is None


def test_the_watch_reads_once_a_minute():
    from gpubox.targets.sagemaker.logs import StartWatch

    clock = [100.0]
    w = StartWatch(since_ms=0, every_s=60, now=lambda: clock[0])
    assert w.due() is False
    clock[0] = 160.0
    assert w.due() is True and w.due() is False


def test_the_tail_of_unreadable_groups_is_empty_so_it_never_replaces_the_failure():
    """An error's logs_tail is read while gpubox reports that error: both groups failing to read (here botocore's
    NoCredentialsError, a BotoCoreError) leaves the tail empty instead of raising over the failure it explains."""
    aws = _no_credentials()
    assert tail(aws, DEP) == ""
    assert tail(aws, DEP, lines=1) == ""


def test_gpubox_logs_raises_what_it_cannot_read_instead_of_printing_nothing():
    """Unlike the tail, `gpubox logs` raises a failed read (read() turns it into preflight): only a missing group
    means "no lines yet"."""
    with pytest.raises(NoCredentialsError):
        list(lines(_no_credentials(), DEP, 0, follow=False))
    with pytest.raises(NoCredentialsError):  # one call's window (`gpubox logs --request-id`) reads the same way
        list(lines(_no_credentials(), DEP, 0, follow=False, until_ms=1))


def test_a_window_ends_only_when_asked_to():
    """FilterLogEvents' range: `gpubox logs` reads on from its start; `--request-id` stops at the call's end + 5 s."""
    from gpubox.targets.sagemaker.logs import window

    assert window(1_000) == {"startTime": 1_000}
    assert window(1_000, 2_500) == {"startTime": 1_000, "endTime": 2_500}


def test_gpubox_logs_entries_turn_a_read_it_cannot_sign_into_preflight():
    """What `gpubox logs` prints goes through reads(): a read botocore can't sign is no-credentials (preflight), and
    nothing comes before it (P6 salvage: no legacy warning line; a stack of any version reads)."""
    got: list[dict] = []
    with pytest.raises(GpuboxError) as e:
        got.extend(entries(_no_credentials(), DEP, 0, follow=False))
    assert (e.value.cls, e.value.code) == ("preflight", "no-credentials") and got == []
    with pytest.raises(GpuboxError):  # one call's window (`gpubox logs --request-id`) goes through the same reads()
        list(entries(_no_credentials(), DEP, 0, follow=False, until_ms=1))


TRAIN_DEP, JOBS = "tune-0a1b2c", ["gpubox-tune-0a1b2c-00000001", "gpubox-tune-0a1b2c-00000002"]


def test_a_training_run_reads_its_jobs_streams_and_an_endpoint_its_two_groups(gpubox_home):
    """M1c Task 9: gpubox logs of a run reads each job's streams (`<job>/`) in the shared training group, which gpubox
    may read only by GetLogEvents on its own gpubox-* streams (no FilterLogEvents there, R18); an endpoint's, its
    endpoint and IC groups, whole."""
    from gpubox.targets.sagemaker.logs import sources
    from gpubox.targets.sagemaker.render import ResourceNames
    from tests.harness.helpers import deployed, seed_training

    seed_training(TRAIN_DEP, jobs=JOBS)
    assert sources(TRAIN_DEP) == [("train", "/aws/sagemaker/TrainingJobs", f"{j}/") for j in JOBS]
    deployed(DEP)
    assert sources(DEP) == [
        (s, g, None) for s, g in zip(("endpoint", "ic"), ResourceNames.of(DEP).log_groups, strict=True)
    ]
    with pytest.raises(NoCredentialsError):  # a run's lines are read for real, through the stream reader
        list(lines(_no_credentials(), TRAIN_DEP, 0, follow=False))


def test_one_stream_event_read_twice_is_one_line():
    """GetLogEvents has no eventId: the stream reader keys each event by its stream, times and message, so the
    overlap a follow re-reads (lines' overlap_ms) is printed once; another stream's same line is its own."""
    from gpubox.targets.sagemaker.logs import new_lines, stream_event

    e = {"timestamp": 1_000, "ingestionTime": 1_200, "message": "epoch 1 loss 0.4\n"}
    a, b = stream_event(f"{JOBS[0]}/algo-1-1", e), stream_event(f"{JOBS[0]}/algo-1-1", dict(e))
    assert a["eventId"] == b["eventId"] and a["timestamp"] == 1_000
    other = stream_event(f"{JOBS[0]}/algo-1-2", e)
    seen: dict[str, int] = {}
    assert [x["message"] for x in new_lines("train", [a, b, other], seen)] == ["epoch 1 loss 0.4"] * 2


def test_the_start_watch_knows_the_sglang_adapters_lines():
    """M6: the adapter's exit line is fatal at once for an sglang deployment, and its start line counts a restart."""
    line = "gpubox-sglang: sglang serve exited 1: torch.OutOfMemoryError: CUDA out of memory"
    assert fatal_line([line], "sglang") == line
    assert fatal_line(["gpubox-sglang: sglang serve exited 1: ValueError: no model info"], "sglang") == (
        "gpubox-sglang: sglang serve exited 1: ValueError: no model info"
    )
    assert "gpubox-sglang: starting sglang serve" in START_LINES


def test_nccls_out_of_memory_fails_an_sglang_start():
    """The human's trial 2026-10-24: NCCL's buffers that don't fit the GPU fail the start, not a job's VAE decode 11
    minutes in."""
    real = (
        "[2026-10-24 18:49:57] gwBC3PpQeWi8uzoug3lntE0dQ1j64SZfhgNC:385:2058 [4] include/alloc.h:320 "
        "(ncclCuMemAlloc) NCCL WARN Cuda failure 2 'out of memory'"
    )  # the trial's line, verbatim (SGLang's stamp first)
    assert fatal_line([real], "sglang") == "NCCL WARN Cuda failure 2 'out of memory'"
    for said in (
        "include/alloc.h:320 (ncclCuMemAlloc) NCCL WARN Cuda failure 2 out of memory",
        "include/alloc.h:118 NCCL WARN Cuda failure 2 'out of memory'",
    ):
        assert fatal_line([f"ip-10-0-1-2:211:1043 [3] {said}"], "sglang") == said[said.index("NCCL WARN") :]
    assert fatal_line(["ip-10-0-1-2:211:1043 [3] NCCL WARN NET/IB : No device found."], "sglang") is None
    assert fatal_line(["[0] include/alloc.h:320 NCCL WARN Cuda failure 2 'out of memory'"], "vllm") is None
