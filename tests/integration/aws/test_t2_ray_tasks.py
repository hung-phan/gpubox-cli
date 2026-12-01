"""T2 (task-endpoints plan Task 16): Ray task apps on one ml.c6i.xlarge endpoint, four representatives in turn (a
regression scorer, an image classifier, speech to text with OpenAI's multipart route, text to speech: human,
2026-10-15, the default apps are a starting point the coding agent rewrites, so representatives, not every task),
through gpubox ui's /r/ proxy, the OpenAI SDK and a user's own boto3 InvokeEndpoint, then `down` and the sweep. The
speech leg also times whisper-tiny's 60 s clip on the real IC, the measurement T1's local one (docs/spikes/te/
ray-cpu.json `asr`) stands in for: `asr_ic`, written with GPUBOX_RECORD_RATES=1, which tests/unit/test_select_ray.py pins
select.ASR_GPU_BYTES to with `asr` (the slower of the two). What the IC does that the test expected otherwise (the
clip's time past the 55 s deadline, a decode that stopped short of the token cap) is a finding: printed as a FINDING
line when it happens and failing the test only at its end, after `down` and the reaper, as in the other engine T2s.
Run at the plan's end (Task 19: human, 2026-10-14, real-AWS T2 at the end). Each retarget updates the serving IC in
place (Task 17A), on a surge instance for about 16 min each, and the second and third retargets first wait about
10 min for the previous update's surge instance to go (t2.wait_in_service). Cost: about 65-70 min of one
ml.c6i.xlarge at $0.204/h and about 48 min of the second, about $0.40."""

import io
import json
import re
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import openai
import pytest
import soundfile

from gpubox import targets
from gpubox.contracts import catalog
from gpubox.contracts.sizing import cpu_bytes
from gpubox.detect.configs import read
from gpubox.detect.hub import fetch
from gpubox.detect.rules import staged_bytes
from gpubox.targets.deployed import DeployedRecord
from gpubox.targets.sagemaker import render
from gpubox.ui.proxy_key import ProxyKey
from tests.harness import engines_local
from tests.integration.aws import t2 as harness

CAT = catalog.load()
RAY_CPU = Path(__file__).resolve().parents[3] / "docs/spikes/te/ray-cpu.json"
FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
CPUS = render.CPU_IC["NumberOfCpuCoresRequired"]  # the IC's reservation
ASR = "openai/whisper-tiny"
IC_RUNS = 3  # the timed 60 s clips on the IC (about 1.5 min); the slowest is recorded, as T1's ASR_RUNS
MEMORY_LINE = re.compile(r'\{"gpubox": "memory-limit", [^}]*\}')  # serve_runtime.loading.memory_limit's line
# the stubs' generation deadline (max_time_s): past it a call answers the text so far, marked (T-8: the catalog's)
DEADLINE_S = CAT.contract("automatic-speech-recognition", "ray", deployment="d").primary.limits["max_time_s"]


def deploy(approve_plan, app_dir) -> dict:
    """The plan, applied by the T2 files' one deploy (harness.deploy, R52; final review T-5)."""
    doc = harness.plan("deploy", app_dir)
    harness.deploy(doc, approve_plan)
    return doc


def post(srv, dep, path, content, ctype) -> httpx.Response:
    return httpx.post(
        f"http://127.0.0.1:{srv.launch.port}/r/{dep}{path}",
        content=content,
        timeout=120,
        headers={"authorization": f"Bearer {ProxyKey.home().get()}", "content-type": ctype},
    )


finding = harness.finding  # what the IC did that the test expected otherwise (the T2 files share it: T-5)


def tone(seconds: int) -> bytes:
    """The catalog's 1 s tone tiled to `seconds`, as a WAV: a clip the decoder doesn't stop on (T1's dense case)."""
    samples, sr = soundfile.read(io.BytesIO(CAT.example("audio.wav")), dtype="float32", always_2d=False)
    buf = io.BytesIO()
    soundfile.write(buf, np.tile(samples, int(np.ceil(seconds * sr / len(samples))))[: seconds * sr], sr, format="WAV")
    return buf.getvalue()


def token_counter() -> tuple[Callable[[str], int], int]:
    """(a count of a reply's tokens by the model's own tokenizer, the token cap a window: stub_speech.deadline's), as
    T1 counts them (review M1), from the model's staged files in the T1 cache (engines_local.weights_dir, which
    downloads them when missing). Built before the first deploy (re-review m-2): a Hub hiccup or a missing library
    fails here, at $0, never half an hour into the endpoint's life."""
    from transformers import AutoTokenizer

    from gpubox.serve_runtime.stub_speech import START_TOKENS

    weights = engines_local.weights_dir(ASR, FIXTURES[ASR]["sha"])
    positions = json.loads((weights / "config.json").read_text(encoding="utf-8"))["max_target_positions"]
    tokenizer = AutoTokenizer.from_pretrained(str(weights))
    assert tokenizer is not None

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count, positions - positions // 2 - START_TOKENS


def ic_memory_limit(aws, dep: str, since_ms: int, wait_s: float = 120) -> dict | None:
    """The memory-limit line the copy's runtime wrote at load (serve_runtime.loading.memory_limit: its cgroup's
    limit), from the IC's CloudWatch log, which indexes late: polled up to `wait_s`. None when it never shows."""
    from gpubox.targets.sagemaker.logs import fetch as log_lines

    seen: dict[str, int] = {}
    deadline = time.monotonic() + wait_s
    while True:
        for line in log_lines(aws, dep, since_ms, seen):
            found = MEMORY_LINE.search(line["message"])
            if found:
                return json.loads(found.group(0))
        if time.monotonic() > deadline:
            return None
        time.sleep(10)


def record_ic(runs: list[float], tokens: int, cap: int, instance: str, memory: dict | None) -> None:
    """whisper-tiny's 60 s clip on the IC into ray-cpu.json `asr_ic` (GPUBOX_RECORD_RATES=1 only, as T1's `asr`), in
    the float32 bytes its CPU copy runs (sizing.cpu_bytes): the slowest of IC_RUNS, T1's protocol (re-review 2 n-d),
    which the unit pin reads. With it, the copy's own memory limit as its runtime logged it (re-review (6)), for Task
    19 to decide whether a CPU type's fit caps at the IC's reservation. `memory_limit_found` says whether the line
    showed in the IC's log at all (n-b); found with `memory_limit_bytes` null means no limit visible from inside the
    copy's cgroup namespace, which never proves the reservation unenforced (one above the namespace root is out of
    sight)."""
    meta = fetch(ASR, FIXTURES[ASR]["sha"])
    data = json.loads(RAY_CPU.read_text(encoding="utf-8")) if RAY_CPU.exists() else {}
    data["asr_ic"] = {
        "model": ASR,
        "weights_bytes": staged_bytes(meta),
        "cpu_bytes": cpu_bytes(dict(meta.dtypes), read(meta).config, staged_bytes(meta)),
        "audio_s": 60,
        "seconds": round(max(runs), 1),
        "runs_s": [round(s, 1) for s in runs],
        "protocol": f"slowest of {len(runs)} runs on the IC, through gpubox ui's /r/",
        "cpus": CPUS,
        "decoded_tokens": tokens,
        "token_cap": cap,
        "memory_limit_found": memory is not None,
        "memory_limit_bytes": (memory or {}).get("bytes"),
        "memory_limit_file": (memory or {}).get("file"),
        "clip": "the catalog's 1 s tone, tiled",
        "where": f"{instance} IC through gpubox ui's /r/",
        "measured": time.strftime("%Y-%m-%d"),
    }
    RAY_CPU.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.mark.aws
@pytest.mark.aws_instances(2)  # Task 17A: each retarget updates in place, through the surge instance
def test_ray_task_apps_serve_their_contracts_then_down_leaves_nothing(t2, approve_plan):
    cpu = {"instance_type": "ml.c6i.xlarge"}  # one endpoint for all four: text to speech would pick a GPU by default
    count_tokens, cap = token_counter()  # the Hub and the tokenizer, before any AWS call (re-review m-2)
    clip = tone(60)  # built before the timed call, so the encoding isn't timed (review N1)
    dep, app_dir = t2.init_model("ray", "HuggingFaceFW/fineweb-edu-classifier", **cpu)
    names = render.ResourceNames.of(dep)
    findings: list[str] = []
    try:
        doc = deploy(approve_plan, app_dir)
        model = next(r["request"] for r in doc["requests"] if r["kind"] == "model")
        assert model["EnableNetworkIsolation"] is True and doc["engine"]["network"] == "isolated"
        env = model["PrimaryContainer"]["Environment"]
        assert (env["GPUBOX_CPUS"], env["GPUBOX_BATCH"], env["RAYSERVE_BACKEND_TIMEOUT"]) == (str(CPUS), "1", "58")
        assert env["HF_HUB_OFFLINE"] == "1"  # isolated: the Hub library is told it can't reach the Hub
        policy = next(r["request"] for r in doc["requests"] if r["kind"] == "scaling-policy")
        assert policy["TargetTrackingScalingPolicyConfiguration"]["TargetValue"] == 2.0  # perf study 2.4
        assert "copy-start-errors" in {w["code"] for w in doc["warnings"]}  # R67, on every Ray deployment
        with harness.proxy() as srv:
            r = post(
                srv,
                dep,
                "/pipeline/text-classification",
                b'{"inputs": "A lesson on photosynthesis."}',
                "application/json",
            )
            assert r.status_code == 200 and isinstance(r.json()[0]["score"], float), r.text[:300]
            assert post(srv, dep, "/predict", b'{"inputs": "x"}', "application/json").status_code == 200
            t2.retarget(app_dir, "microsoft/resnet-18", **cpu)
            deploy(approve_plan, app_dir)
            r = post(srv, dep, "/pipeline/image-classification", CAT.example("image.png"), "image/png")
            assert r.status_code == 200 and "label" in r.json()[0], r.text[:300]
            raw = t2.admin.client("sagemaker-runtime").invoke_endpoint(  # a user's own boto3 snippet
                EndpointName=names.endpoint,
                InferenceComponentName=names.ic,
                ContentType="image/png",
                CustomAttributes="route=/pipeline/image-classification",
                Body=CAT.example("image.png"),
            )
            assert "label" in json.loads(raw["Body"].read())[0]
            # review R2-11: about 600 s after the update SageMaker releases the surge instance, and a plan while the
            # endpoint is Updating is refused busy
            harness.wait_in_service(t2.admin, dep)
            t2.retarget(app_dir, ASR, **cpu)
            since_ms = int(time.time() * 1000)
            deploy(approve_plan, app_dir)
            assert (
                post(
                    srv, dep, "/pipeline/automatic-speech-recognition", CAT.example("audio.wav"), "audio/wav"
                ).status_code
                == 200
            )
            timed = [
                engines_local.timed(lambda: post(srv, dep, "/pipeline/automatic-speech-recognition", clip, "audio/wav"))
                for _ in range(IC_RUNS)
            ]
            assert all(x.status_code == 200 for x, _ in timed), [x.text[:300] for x, _ in timed]
            long, seconds = max(timed, key=lambda run: run[1])  # the slowest, as T1 records (re-review 2 n-d)
            tokens = count_tokens(long.json()["text"])
            # Re-review (6): the copy's cgroup memory limit, as its runtime logged it at load. Recorded for Task 19,
            # which decides from it whether a CPU type's fit caps at the IC's reservation; nothing asserts it yet, so
            # this FINDING line is printed and not one of the findings that fail the test. null: the line never
            # showed in the log; a line with bytes null: no limit visible from inside the copy, never "not enforced"
            memory = ic_memory_limit(t2.admin, dep, since_ms)
            print(f"\nFINDING ic-memory-limit {json.dumps(memory)} (recorded, not a failure: Task 19 reads it)")
            print(
                f"\nMEASURED {ASR}: a 60 s clip in {seconds:.1f} s at the slowest of "
                f"{[round(s, 1) for _, s in timed]}, {tokens} tokens (cap {cap} a window), on the "
                f"{cpu['instance_type']} IC"
            )
            if tokens < 0.9 * 2 * cap:
                finding(findings, "asr-ic-decode-short", tokens=tokens, cap=cap, seconds=round(seconds, 1))
            elif engines_local.recording():
                record_ic([s for _, s in timed], tokens, cap, cpu["instance_type"], memory)
            if seconds >= DEADLINE_S:
                finding(findings, "asr-ic-past-the-deadline", seconds=round(seconds, 1), deadline_s=DEADLINE_S)
            c = openai.OpenAI(
                base_url=f"http://127.0.0.1:{srv.launch.port}/r/{dep}/v1",
                api_key=ProxyKey.home().get(),
                max_retries=0,
                timeout=120,
            )
            assert "/v1/audio/transcriptions" in DeployedRecord(dep).contract().paths()  # spike R1: served
            text = c.audio.transcriptions.create(model=dep, file=("a.wav", CAT.example("audio.wav")))
            assert isinstance(text.text, str)
            harness.wait_in_service(t2.admin, dep)  # the second update's surge instance goes first (R2-11)
            t2.retarget(app_dir, "facebook/mms-tts-eng", **cpu)
            deploy(approve_plan, app_dir)
            speech = c.audio.speech.create(model=dep, input="Hello from gpubox", voice="default", response_format="wav")
            assert speech.content[:4] == b"RIFF"
        down = harness.plan("down", app_dir)
        rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [], rec  # T-5: as the TEI, vLLM and start-watch T2s check
        assert t2.standing(dep, harness.gone_prefixes(harness.ledger_prefixes(dep), rec)) == []
    finally:
        assert t2.reap(dep) == []  # every deploy's blobs, a failed one's too (N3)
    assert findings == [], "the run's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)
