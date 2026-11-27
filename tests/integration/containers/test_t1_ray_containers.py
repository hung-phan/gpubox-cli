"""Task apps in the pinned Ray CPU image locally (task-endpoints plan Task 16, T1, $0). Each app is what plan builds for
a Ray task on the CPU IC, with no AWS call: plan's own selection (select_engine), init's app for the task
(render_task_app), its contract and its bundle with contract.json in it (prepare.ray_bundle), and the container env
render puts on the Model (engine_render, then deploy_requests: GPUBOX_CPUS, GPUBOX_BATCH, RAYSERVE_BACKEND_TIMEOUT and,
network isolated, HF_HUB_OFFLINE). The bundle is extracted where SageMaker puts a Gzip model data source
(/opt/ml/model) and the model's staged files are at the additional data source's mount (render.WEIGHTS_MOUNT), on an
--internal network (no egress) and the IC's two cores (--cpus 2, a CFS quota), started by the image's own `serve`: its
adapter's /ping, and /invocations with route= in SageMaker's custom attributes.

Representatives only (human, 2026-10-15: the default apps are a starting point the coding agent rewrites): a
regression scorer, an image classifier, speech to text and text to speech; then OpenAI's multipart transcription and
the oip-v2 fixture, PS4's concurrency in the real Serve (32 at once: batched, or backed off), whether Serve hands the
replica the path as sent (Task 14's question), and whisper-tiny's time on two cores, the evidence select.ASR_GPU_BYTES
is pinned to (docs/spikes/te/ray-cpu.json, written only with GPUBOX_RECORD_RATES=1, as Task 13's rates). Read-only AWS:
at most one ecr:GetAuthorizationToken, none once Docker has the image (engines_local.pull). Each test keeps its
container's own output in its tmp_path (run*/engine.log)."""

import io
import json
import re
import shutil
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile

from gpubox import fsops, instances
from gpubox.config import AppConfig, TargetName
from gpubox.contracts import catalog
from gpubox.contracts.sizing import cpu_bytes
from gpubox.detect.configs import read
from gpubox.detect.hub import fetch
from gpubox.detect.rules import staged_bytes
from gpubox.engines import images
from gpubox.engines.planners import engine_render
from gpubox.serve_runtime.contract import Contract, dumps
from gpubox.ship.bundle import build
from gpubox.targets.prepare import ray_bundle, select_engine
from gpubox.targets.sagemaker import render
from gpubox.templates.render import RAY_BATCH, runtime_wanted
from tests.harness import engines_local

pytestmark = [pytest.mark.network, pytest.mark.skipif(shutil.which("docker") is None, reason="needs Docker")]
FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "fixtures/models.json").read_text())
CAT = catalog.load()
IMAGE = images.engine("ray-cpu").uri
CPU_TYPE = instances.picks("cpu")[0]  # plan's first CPU candidate: the IC's shape is the same on each
CPUS = render.CPU_IC["NumberOfCpuCoresRequired"]  # the IC's reservation: Ray's num_cpus, torch's threads, --cpus
PORT = 8080  # the image's adapter, where SageMaker sends /ping and /invocations
# Ray Serve's own HTTP port in the container (the image's sagemaker_entrypoint.sh): the adapter's upstream
SERVE_PORT = 8000
DEP = "dep-1a2b3c"
ATTRS = "x-amzn-sagemaker-custom-attributes"
# The timed 60 s clips; the slowest is recorded, so the bound errs toward the GPU. Three runs' slowest was 16.5 s in
# one run of this test and 16.7 s in the next, either side of the 16.6 s that splits a 400 MB bound from 500 MB
ASR_RUNS = 5
BATCH_LINE = re.compile(r'\{"gpubox": "batch", "calls": (\d+)\}')  # Runtime.run_batch's line, as json.dumps writes it
MEMORY_LINE = re.compile(r'\{"gpubox": "memory-limit", [^}]*\}')  # loading.memory_limit's line
RAY_CPU = Path(__file__).resolve().parents[3] / "docs/spikes/te/ray-cpu.json"
CASES = {  # repo: (task, route, example, content type)
    "HuggingFaceFW/fineweb-edu-classifier": (
        "text-classification",
        "/pipeline/text-classification",
        "text-classification.json",
        "application/json",
    ),  # a regression head
    "microsoft/resnet-18": ("image-classification", "/pipeline/image-classification", "image.png", "image/png"),
    "openai/whisper-tiny": (
        "automatic-speech-recognition",
        "/pipeline/automatic-speech-recognition",
        "audio.wav",
        "audio/wav",
    ),
    "facebook/mms-tts-eng": ("text-to-speech", "/v1/audio/speech", "speech-openai.json", "application/json"),
}


@dataclass(frozen=True)
class Planned:
    """A Ray task app as plan deploys it."""

    task: str
    app_dir: Path  # init's app for the task, its examples beside it
    contract: Contract
    bundle: bytes  # the tar.gz plan uploads, contract.json in it
    env: dict[str, str]  # the Model's container env, as render writes it


def planned(repo: str, app_dir: Path, *, goal: str = "balanced", edit=None) -> Planned:
    """What plan builds for `repo` on the CPU IC, its AWS reads aside (prepare.prepare and plan_deploy, by their own
    functions): the selection, init's app for the task, the contract and bundle, and the Model's env. `edit(app)`
    changes init's app/ before plan bundles it, as a user's edit would."""
    from gpubox.templates.render import render_task_app

    sha = FIXTURES[repo]["sha"]
    meta = fetch(repo, sha)
    files, size = read(meta), staged_bytes(meta)
    cfg = AppConfig(
        deployment=DEP,
        app="t1",
        model=repo,
        revision=sha,
        template="",
        target=TargetName.SAGEMAKER,
        instance_type=CPU_TYPE,
        goal=goal,
    )
    sel = select_engine(cfg, meta, files, size, False)
    assert (sel.engine, sel.accelerator) == ("ray", "cpu"), sel
    render_task_app(app_dir, task=sel.task, deployment=DEP)
    if edit is not None:
        edit(app_dir / "app")
    contract, bundle, warned = ray_bundle(sel, cfg, files, app_dir, {})
    assert warned == ()  # init's own copy of the runtime
    eng = engine_render(
        sel,
        cfg,
        files,
        instance=CPU_TYPE,
        weights_bytes=size,
        where=app_dir,
        cpu_size=cpu_bytes(dict(meta.dtypes), files.config, size),
    )  # as plan_deploy passes it
    assert eng.engine.uri == IMAGE and eng.isolated  # a task app needs nothing the image lacks: no egress
    inp = render.Inputs(
        deployment=DEP,
        app="t1",
        model=repo,
        revision=sha,
        instance_type=CPU_TYPE,
        engine=eng.engine,
        bucket="t1",
        runtime_role_arn="t1",
        weights_files=(),
        bundle_sha256=bundle.sha256,
        env=eng.env,
        isolated=eng.isolated,
        ic=eng.ic,
        startup_s=eng.startup_s,
        target=eng.target,
    )
    model = next(r for r in render.deploy_requests(inp) if r["kind"] == "model")["request"]
    return Planned(sel.task, app_dir, contract, bundle.data, model["PrimaryContainer"]["Environment"])


def run_app(bundle: bytes, env: dict, weights: Path, where: Path, docker_config: Path):
    """The container plan renders for a CPU IC: the bundle extracted as SageMaker extracts a Gzip ModelDataSource
    (/opt/ml/model), the model's files at the additional data source's mount, the Model's env, the IC's cores. The
    container's own output is kept in where/engine.log."""
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as tar:
        tar.extractall(where / "code", filter="data")
    return engines_local.serve(
        IMAGE,
        env,
        where / "code",
        port=PORT,
        docker_config=docker_config,
        cpus=CPUS,
        log=where / "engine.log",
        extra_mounts={weights: render.WEIGHTS_MOUNT},
    )


def weights_of(repo: str) -> Path:
    return engines_local.weights_dir(repo, FIXTURES[repo]["sha"])


def memory_line(log: Path) -> dict | None:
    """The runtime's memory-limit line (serve_runtime.loading.memory_limit, written once at load) in the container's
    own output; None when it isn't there."""
    found = MEMORY_LINE.search(log.read_text(encoding="utf-8", errors="replace"))
    return json.loads(found.group(0)) if found else None


def largest_batch(log: Path) -> int:
    """The largest batch the runtime said Serve handed it (Runtime.run_batch's {"gpubox": "batch", "calls": N} lines,
    review M2), from the container's own output; 1 when it said none."""
    text = log.read_text(encoding="utf-8", errors="replace")
    return max((int(n) for n in BATCH_LINE.findall(text)), default=1)


def record(key: str, value: dict) -> None:
    """One measurement into docs/spikes/te/ray-cpu.json (no account information: a model, its staged bytes, the time,
    what it ran on, the date)."""
    data = json.loads(RAY_CPU.read_text(encoding="utf-8")) if RAY_CPU.exists() else {}
    data[key] = {**value, "measured": time.strftime("%Y-%m-%d")}
    RAY_CPU.parent.mkdir(parents=True, exist_ok=True)
    RAY_CPU.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.mark.parametrize("repo", sorted(CASES))
def test_a_task_app_serves_in_the_pinned_ray_image(repo, tmp_path, docker_config):
    """The app's routes through the image's adapter, and Task 14's question: Serve hands the replica the path as sent
    (the ASGI raw_path), which the runtime decodes once. On Serve's own port, past the adapter (which posts every
    /invocations to "/"): the route with its last letter percent-encoded is the route, and encoded twice it is another
    path, which only a replica given the raw path can tell (a decoded path would be decoded again, to the route)."""
    task, route, example, ctype = CASES[repo]
    app = planned(repo, tmp_path / "app")
    assert app.task == task and app.contract.route(route) is not None
    assert (app.env["HF_HUB_OFFLINE"], app.env["GPUBOX_CPUS"], app.env["GPUBOX_BATCH"]) == ("1", str(CPUS), "1")
    body = (app.app_dir / "examples" / example).read_bytes()
    with (
        run_app(app.bundle, app.env, weights_of(repo), tmp_path / "run", docker_config) as base,
        httpx.Client(timeout=120, trust_env=False) as c,
    ):

        def invoke(attrs: str, content: bytes = body, content_type: str = ctype) -> httpx.Response:
            return c.post(base + "/invocations", content=content, headers={"content-type": content_type, ATTRS: attrs})

        # the first request after /ping, which is healthy before the replica has loaded (R67): Serve holds it until
        # the replica's constructor, which loads the model, returns
        r = invoke(f"route={route},t=1")
        assert r.status_code == 200, r.text[:500]
        if task == "text-to-speech":
            assert soundfile.info(io.BytesIO(r.content)).frames > 0
        assert invoke("route=/predict").status_code == 200  # the primary route's alias
        unknown = invoke("route=/v1/embeddings", b"{}", "application/json")
        assert unknown.status_code == 404 and route in unknown.text, unknown.text[:300]
        serve = base.rsplit(":", 1)[0] + f":{SERVE_PORT}"
        once = route[:-1] + f"%{ord(route[-1]):02X}"
        direct = c.post(serve + once, content=body, headers={"content-type": ctype})
        twice = c.post(serve + once.replace("%", "%25"), content=body, headers={"content-type": ctype})
    print(
        f"\nMEASURED {repo} on Serve's port: {once} {direct.status_code}; {once.replace('%', '%25')} "
        f"{twice.status_code} {twice.text[:160]}"
    )
    assert direct.status_code == 200, direct.text[:300]
    assert twice.status_code == 404 and f"{once} isn't a route" in twice.text, twice.text[:300]


def test_multipart_transcription_and_the_oip_fixture(tmp_path, docker_config):
    """OpenAI's multipart transcription through the adapter (its Content-Type, boundary included, is forwarded), and
    the oip-v2 contract on its fixture app (no model: an empty weights folder)."""
    repo = "openai/whisper-tiny"
    asr = planned(repo, tmp_path / "asr")
    assert asr.contract.route("/v1/audio/transcriptions") is not None  # spike R1: the multipart route is served
    boundary = "gpuboxT1"
    form = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{DEP}\r\n--{boundary}\r\n'
            'Content-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'
        ).encode()
        + CAT.example("audio.wav")
        + f"\r\n--{boundary}--\r\n".encode()
    )
    with run_app(asr.bundle, asr.env, weights_of(repo), tmp_path / "asr-run", docker_config) as base:
        r = httpx.post(
            base + "/invocations",
            content=form,
            timeout=120,
            trust_env=False,
            headers={
                "content-type": f"multipart/form-data; boundary={boundary}",
                ATTRS: "route=/v1/audio/transcriptions",
            },
        )
    assert r.status_code == 200 and isinstance(r.json()["text"], str), r.text[:300]
    oip = tmp_path / "oip"
    shutil.copytree(Path(__file__).resolve().parents[2] / "fixtures/apps/oip_linear", oip / "app")
    fsops.create_tree(oip, runtime_wanted(oip))  # the runtime with its vendored schemas, the oip ones included
    config = resources.files("gpubox.templates").joinpath("apps/skeleton/config.yaml").read_bytes()
    (oip / "app" / "config.yaml").write_bytes(config)
    oc = CAT.contract("oip-v2", "ray", deployment=DEP).to_dict()
    bundle = build(oip / "app", extra={"contract.json": dumps(oc)}).data
    env = {
        "GPUBOX_WEIGHTS": render.WEIGHTS_MOUNT,
        "GPUBOX_CPUS": str(CPUS),
        "GPUBOX_BATCH": "1",
        "HF_HUB_OFFLINE": "1",
        **render.RAY_ENV,
    }
    empty = tmp_path / "no-weights"
    empty.mkdir()
    with run_app(bundle, env, empty, tmp_path / "oip-run", docker_config) as base:
        r = httpx.post(
            base + "/invocations",
            content=CAT.example("oip-infer.json"),
            timeout=60,
            trust_env=False,
            headers={"content-type": "application/json", ATTRS: f"route=/v2/models/{DEP}/infer"},
        )
    assert r.status_code == 200 and r.json()["outputs"][0]["data"] == [3, 5, 7, 9], r.text[:300]


def test_32_at_once_in_the_pinned_image_batch_or_back_off(tmp_path, docker_config):
    """PS4 in the real Ray image and Serve: with batching (goal = "throughput": plan sets GPUBOX_BATCH=8) 32 requests at
    once all answer, each as it answers alone; without it the copy takes max_ongoing + max_queued (3 + 3) at a time and
    Serve answers the rest 503 at once: backpressure, never a request held toward SageMaker's 60 s. A batched answer
    that differs from the same text alone is a finding in the stub's predict_batch (or the runtime's one model
    thread), never a tolerance to widen. That check means something only if Serve formed batches of more than one
    call (review M2): the runtime says each new largest batch on stderr (Runtime.run_batch), in the container's own
    output, and the unbatched copy says none."""
    repo = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    texts = [f"review {i}: an {'excellent' if i % 2 else 'awful'} film" for i in range(32)]
    attrs = {ATTRS: "route=/pipeline/text-classification"}
    seen: dict[str, tuple] = {}
    for goal, batch in (("throughput", RAY_BATCH), ("balanced", 1)):
        app = planned(repo, tmp_path / f"app-{goal}", goal=goal)
        assert app.task == "text-classification" and app.env["GPUBOX_BATCH"] == str(batch), app.env
        with (
            run_app(app.bundle, app.env, weights_of(repo), tmp_path / f"run-{goal}", docker_config) as base,
            httpx.Client(timeout=120, trust_env=False) as c,
        ):

            def call(text: str, c=c, base=base) -> httpx.Response:
                return c.post(base + "/invocations", json={"inputs": text}, headers=attrs)

            alone = [call(t).json() for t in texts]
            with ThreadPoolExecutor(32) as pool:
                results = list(pool.map(lambda t: engines_local.timed(lambda: call(t)), texts))
        answered = [(i, r) for i, (r, _) in enumerate(results) if r.status_code == 200]
        refused = [s for r, s in results if r.status_code == 503]
        largest = largest_batch(tmp_path / f"run-{goal}" / "engine.log")
        seen[goal] = (
            len(answered),
            len(refused),
            round(max(s for _, s in results), 2),
            round(max(refused or [0]), 2),
            largest,
        )
        for i, r in answered:
            assert [p["label"] for p in r.json()] == [p["label"] for p in alone[i]], (i, r.json(), alone[i])
            assert all(abs(g["score"] - w["score"]) < 1e-4 for g, w in zip(r.json(), alone[i], strict=True))
        if batch > 1:
            assert len(answered) == 32, [(r.status_code, r.text[:120]) for r, _ in results]
            assert 1 < largest <= batch, seen  # Serve formed batches of more than one: predict_batch's check counts
        else:
            assert len(answered) >= 6 and len(answered) + len(refused) == 32 and all(s < 5 for s in refused), seen
            assert largest == 1, seen  # one call at a time: no batch at all
    print(f"\nMEASURED 32 at once (answered, refused 503, slowest s, slowest 503 s, largest batch): {seen}")


def test_whisper_tiny_on_two_cores_sizes_the_cpu_audio_cap(tmp_path, docker_config):
    """The CPU audio cap (60 s, Task 10's SPEECH_CPU_SECONDS, plan's contract limit) holds on the IC's two cores: a 60 s
    clip ends inside the 55 s generation limit. The clip is the catalog's tone, a dense case: the decoder doesn't stop
    on it, so each of the clip's two 30 s windows decodes to the token cap (stub_speech.deadline: 220 of Whisper's 448
    positions). The test checks that by tokenising the reply with the model's own tokenizer (review M1), so a decode
    that stopped early can't record a fast time. That guard is this fixture's: whisper-tiny answers the tone with text
    (438 tokens for its 440 generate steps), where another checkpoint can take the same 440 steps and answer empty
    text (whisper-base: re-review n-2), so a timed fixture of another model needs its own guard. A clip whose segments
    end early (dense speech, or a language that takes more tokens a second) can take more than two windows; the 55 s
    deadline is the guarantee: past it the call answers the text so far. The time, the slowest of ASR_RUNS in one
    container start (`protocol`), with the float32 bytes the CPU copy runs (sizing.cpu_bytes), goes to
    docs/spikes/te/ray-cpu.json `asr` with GPUBOX_RECORD_RATES=1: the evidence select.ASR_GPU_BYTES is pinned to,
    against a 50 s target (5 s of headroom: tests/unit/test_select_ray.py). The copy's own memory-limit line (the
    runtime's, from its cgroup: re-review (6)) is in the container's output too, as Task 19 reads it from the IC's."""
    from transformers import AutoTokenizer

    from gpubox.serve_runtime.stub_speech import START_TOKENS

    repo = "openai/whisper-tiny"
    app = planned(repo, tmp_path / "app")
    route = app.contract.route("/pipeline/automatic-speech-recognition")
    assert route is not None and route.limits["max_audio_seconds"] == 60, route
    samples, sr = soundfile.read(io.BytesIO(CAT.example("audio.wav")), dtype="float32", always_2d=False)
    clip = np.tile(samples, int(np.ceil(60 * sr / len(samples))))[: 60 * sr]
    buf = io.BytesIO()
    soundfile.write(buf, clip, sr, format="WAV")
    attrs = {"content-type": "audio/wav", ATTRS: "route=/pipeline/automatic-speech-recognition"}
    with run_app(app.bundle, app.env, weights_of(repo), tmp_path / "run", docker_config) as base:

        def post(body: bytes) -> httpx.Response:
            return httpx.post(base + "/invocations", content=body, headers=attrs, timeout=120, trust_env=False)

        assert post(CAT.example("audio.wav")).status_code == 200  # warm
        runs = [engines_local.timed(lambda: post(buf.getvalue())) for _ in range(ASR_RUNS)]
    assert all(x.status_code == 200 for x, _ in runs), [x.text[:300] for x, _ in runs]
    r, seconds = max(runs, key=lambda run: run[1])  # the slowest: one run's noise moves the bound 100 MB either way
    limit = memory_line(tmp_path / "run" / "engine.log")
    assert limit is not None and set(limit) == {"gpubox", "bytes", "file"}, limit  # Loaded's one line at load
    weights = weights_of(repo)
    tokenizer = AutoTokenizer.from_pretrained(str(weights))
    assert tokenizer is not None
    decoded = len(tokenizer.encode(r.json()["text"], add_special_tokens=False))
    positions = json.loads((weights / "config.json").read_text(encoding="utf-8"))["max_target_positions"]
    cap = positions - positions // 2 - START_TOKENS  # stub_speech.deadline's max_new_tokens a window
    meta = fetch(repo, FIXTURES[repo]["sha"])
    size = staged_bytes(meta)
    run = cpu_bytes(dict(meta.dtypes), read(meta).config, size)
    measured_on = engines_local.where(CPUS)
    print(
        f"\nMEASURED {repo} ({run} float32 bytes, {size} staged): a 60 s clip in {seconds:.1f} s at the slowest of "
        f"{[round(s, 1) for _, s in runs]}, {decoded} tokens "
        f"(cap {cap} a window) on {measured_on}; the copy's memory limit {limit}"
        f"{'' if engines_local.recording() else ' (not recorded: GPUBOX_RECORD_RATES=1 writes it)'}"
    )
    assert decoded >= 0.9 * 2 * cap, f"the tone decoded to {decoded} tokens, not two windows at the cap of {cap}"
    if engines_local.recording():
        record(
            "asr",
            {
                "model": repo,
                "weights_bytes": size,
                "cpu_bytes": run,
                "audio_s": 60,
                "seconds": round(seconds, 1),
                "runs_s": [round(s, 1) for _, s in runs],
                "protocol": f"slowest of {ASR_RUNS} runs, one container start",
                "cpus": CPUS,
                "decoded_tokens": decoded,
                "token_cap": cap,
                "clip": "the catalog's 1 s tone, tiled",
                "where": measured_on,
            },
        )
    assert seconds < 55, f"a 60 s clip took {seconds:.0f} s on {CPUS} cores: lower Task 10's CPU audio cap"


SCALED_TIME_S = 6  # the generation deadline, scaled down from 55 s for the test (the RT3-A verifier's probe)
SCALED_ADAPTER_S = 7  # RAYSERVE_BACKEND_TIMEOUT, scaled from 58 s as the image's adapter reads it


def test_generation_waits_inside_the_replica_where_its_deadline_counts_the_wait(tmp_path, docker_config):
    """Final re-review RT3-A, in the real Serve: a generation task's calls wait inside the replica (max_ongoing 4,
    Serve's smallest queue of 1 before it), where Runtime.handle stamps their arrival, so a call that waited for the
    model thread runs only what is left of its deadline. The deadline is scaled to SCALED_TIME_S. Six calls in 2 s:
    the first runs and answers; the three the replica took get gpubox's own 504 timeout as soon as the model thread
    reaches them (before, two of them waited in Serve's queue unstamped and one then ran a full deadline for a caller
    already gone); one waits in Serve's queue (the residual the smallest queue allows); the sixth is 503 at once."""
    repo = "Falconsai/text_summarization"

    def scaled(app: Path) -> None:
        code = (app / "deployment.py").read_text(encoding="utf-8")
        assert "'max_time_s': 55" in code
        (app / "deployment.py").write_text(code.replace("'max_time_s': 55", f"'max_time_s': {SCALED_TIME_S}"))

    app = planned(repo, tmp_path / "app", edit=scaled)
    assert app.task == "summarization"
    env = {**app.env, "RAYSERVE_BACKEND_TIMEOUT": str(SCALED_ADAPTER_S)}
    attrs = {ATTRS: "route=/pipeline/summarization"}
    long = {
        "inputs": "The river ran past the mill. " * 40,
        "parameters": {"generate_parameters": {"max_new_tokens": 1024, "min_new_tokens": 1024}},
    }
    with (
        run_app(app.bundle, env, weights_of(repo), tmp_path / "run", docker_config) as base,
        httpx.Client(timeout=60, trust_env=False) as c,
    ):

        def call(doc: dict, wait: float = 0.0) -> tuple[httpx.Response, float]:
            time.sleep(wait)
            return engines_local.timed(lambda: c.post(base + "/invocations", json=doc, headers=attrs))

        # Serve holds the first calls until the replica has loaded, past the scaled adapter timeout: retry until warm
        deadline = time.monotonic() + 300
        while True:
            warm = c.post(base + "/invocations", json={"inputs": "The river ran past the mill."}, headers=attrs)
            if warm.status_code != 504 or time.monotonic() > deadline:
                break
            time.sleep(2)
        assert warm.status_code == 200, warm.text[:300]
        time.sleep(SCALED_ADAPTER_S)  # the warm-up calls the adapter gave up on have left the model thread
        with ThreadPoolExecutor(6) as pool:
            burst = list(pool.map(lambda i: (i * 0.4, *call(long, i * 0.4)), range(6)))
        after, after_s = call(long)  # the copy still serves (it runs what is left of this call's own deadline)
    seen = [(sent, r.status_code, round(sent + s, 2), r.text[:80]) for sent, r, s in burst]
    print(
        f"\nMEASURED generation burst (sent s, status, answered s, body): {seen}; then {after.status_code} in "
        f"{after_s:.1f} s; the cut marker {'reached' if ATTRS in burst[0][1].headers else 'did not reach'} the "
        "adapter's reply"
    )
    first, taken, queued, refused = burst[0], burst[1:4], burst[4], burst[5]
    assert first[1].status_code == 200, seen
    for sent, r, s in taken:  # in the replica: stamped on arrival, refused by gpubox when the model thread got to them
        assert r.status_code == 504 and r.json()["error_type"] == "timeout", seen
        assert sent + s < SCALED_TIME_S + 2, seen
    assert queued[1].status_code == 504, seen  # in Serve's queue of 1: the adapter's timeout, as before the fix
    assert refused[1].status_code == 503 and refused[2] < 2, seen  # past max_ongoing + max_queued: at once
    assert after.status_code == 200, (seen, after.text[:300])
