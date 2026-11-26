"""T2 (task-endpoints plan Task 13): TEI on a CPU IC (an embedder, then a reranker on the same endpoint), the rate on
the IC that engine_env.REF_IPS is pinned to with a burst past the in-flight cap, and, where the lock has TEI's CUDA
image, a GPU IC with parity against the reference and its rate; through the /r/ proxy and boto3, with the engine's own
422 restored from the ModelError. Cost: ml.c6i.xlarge about 30 + 20 min ($0.17), plus the surge instance's about
16 min while the reranker updates the embedder's IC in place (about $0.05, Task 17A), and ml.p4d.24xlarge about
30 min ($25.2513/h, instances.json 2026-10-31: about $12.60; every GPU test on p4d, human 2026-11-17).

Before any AWS call each test checks gpubox's own selection from the Hub's small files alone (`planned`): TEI on the
accelerator the test needs, the weights fitting the instance, the smoke request fitting the contract and the env plan
renders, so a selection that moved since Task 13 fails seconds in, not after a paid start. What gpubox controls (the
selection, plan, the env it renders, its proxy's routes, codes, translations and restores) fails at once. What it
doesn't (TEI's and SageMaker's behaviour, a model's quality, the rate the IC gives) is a finding: printed as a FINDING
line when it happens and asserted empty at the very end, after down and the reaper (test_t2_vllm.py's I2), so one
surprise doesn't throw away the rest of a paid run. Written with Task 13 and run at the end with the rest of T2 (the
human's "e2e at the end", Task 19), which re-pins REF_IPS from the rates these tests write to
docs/spikes/te/tei-throughput.json ("cpu", "gpu"; tests/unit/test_engine_env.py pins them)."""

import json
import math
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from gpubox import bench, targets
from gpubox.config import APP_FILE, UserConfig, load_app
from gpubox.contracts.sizing import cpu_bytes
from gpubox.detect import detect
from gpubox.detect.rules import staged_bytes
from gpubox.engines import images
from gpubox.engines.planners import engine_render
from gpubox.errors import GpuboxError
from gpubox.events import validate_doc
from gpubox.invoke.defaults import for_app, smoke_request
from gpubox.invoke.reply import Reply
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import SageMakerCaller
from gpubox.serve_runtime.contract import Contract
from gpubox.ship import weights as staging
from gpubox.targets.prepare import plan_contract, select_engine
from gpubox.targets.sagemaker.engine_env import REF_BYTES, REF_IPS
from gpubox.targets.sagemaker.instance_walk import check_fit
from gpubox.targets.sagemaker.plan_warnings import contract_change
from gpubox.targets.sagemaker.target import smoke_checks, smoke_example
from gpubox.ui.proxy_key import ProxyKey
from tests.harness import engines_local
from tests.integration.aws import t2 as harness

# Test fixtures, never product code (gpubox has no model-specific code; the model-name guard scans src/)
EMBED, RERANK, GPU_EMBED = (
    "BAAI/bge-small-en-v1.5",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
)
DIM = 384  # both embedders' width (config.json hidden_size at their pinned shas)
# The GPU half runs on GPUBOX_AWS_LLM_INSTANCE (harness.llm_instance: the human, 2026-10-15), ml.p4d.24xlarge unless
# .env names another allowlisted GPU type. REF_IPS["gpu"] is pinned to the L4's rate, measured on ml.g6.xlarge
# (2026-11-01, REF_GPU_TYPE: where the pin came from, never launched; the account has no g6 now), so on p4d the rate
# records under its own key and only an overestimate is a finding. The CPU half keeps its.
CPU_TYPE, REF_GPU_TYPE = "ml.c6i.xlarge", "ml.g6.xlarge"
TEXTS = ["gpubox deploys models", "a fruit salad recipe", "Ada Lovelace wrote the first program"]
# A query the reranker can rank: its reference library (sentence-transformers CrossEncoder) scores the CLI 5.95 and the
# fruit -11.30 (logits, 2026-10-16); for "what is gpubox", a word it never saw, both are irrelevant (-10.76, -11.23)
QUERY, DOCS = (
    "which tool deploys models to the cloud",
    ["a fruit", "a CLI that deploys models to your own cloud account"],
)
REPLY_CAP_S = 60  # SageMaker's reply cap for a real-time invocation
BUSY_S = 10  # how soon the excess of a burst gets its 429 through SageMaker and the proxy


finding = harness.finding  # what TEI did that the test expected otherwise (the T2 files share it: T-5)


def env_of(doc: dict) -> dict:
    return harness.model_request(doc)["PrimaryContainer"]["Environment"]


def post(srv, dep: str, path: str, body: dict) -> httpx.Response:
    return httpx.post(
        f"http://127.0.0.1:{srv.launch.port}/r/{dep}{path}",
        json=body,
        timeout=120,
        trust_env=False,
        headers={"authorization": f"Bearer {ProxyKey.home().get()}"},
    )


def engines_own_422(big: GpuboxError, limit: int) -> bool:
    """Whether the error SageMakerCaller.call (`gpubox invoke`) raises for a batch of limit + 1 carries TEI's own 422
    (Review Focus 3, ruled in Task 13 fix round 1: gpubox invoke sends the body as it is, and only gpubox ui's /r/
    refuses it first, 413 too-many-inputs): invoke/ModelError, whose cause is SageMaker's message with TEI's status
    and its Validation body. This test's check, and its offline twin's (test_t2_expectations), which runs it on spike
    V's recorded ModelError."""
    said = big.cause.replace(" ", "")
    return (
        (big.cls, big.code) == ("invoke", "ModelError")
        and "(422)" in said
        and '"error_type":"Validation"' in said
        and f"maximumallowedbatchsize{limit}" in said
    )


def over_limit_finding(send: Callable[[], Reply], limit: int) -> dict | None:
    """The over-limit probe's finding, or None: `send` makes SageMakerCaller.call's call with a batch of limit + 1. TEI's
    own 422 in SageMaker's ModelError (engines_own_422) is what the test expects; any other GpuboxError, or a Reply
    where an error was expected, is how SageMaker or TEI behaves now, so it is a finding and the test goes on to the
    reranker half (review N4; final delta review tests-2)."""
    try:
        reply = send()
    except GpuboxError as e:
        return None if engines_own_422(e, limit) else {"code": e.code, "cause": e.cause[:300]}
    return {"code": "no-error", "status": reply.status, "body": reply.body[:300].decode("utf-8", "replace")}


def cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))


def planned(app: Path, accelerator: str, instance: str) -> tuple[dict, Contract, int]:
    """gpubox's own selection, env and contract for an app dir from the Hub's small files only (no AWS call): TEI on
    `accelerator`, the staged weights of an engine deployment fitting `instance` (prepare's size, code=False, as
    plan checks it), the env plan renders there (engine_render) and the contract plan would deploy, with the smoke
    request fitting it (smoke_checks refuses smoke-route or smoke-shape). Returns the env, the contract and the bytes
    tei_sizes scales by: on the CPU, the float32 bytes TEI's CPU image runs (sizing.cpu_bytes, as plan_deploy passes
    them: Task 16 review I1); on the GPU, the staged ones."""
    cfg = load_app(app / APP_FILE)
    found = detect(cfg.model, cfg.revision)
    sel = select_engine(cfg, found.meta, found.files, staged_bytes(found.meta), False)  # as prepare does
    assert (sel.engine, sel.accelerator) == ("tei", accelerator), (cfg.model, sel)
    staged = sum(n for _, n in staging.select(found.meta.files, code=False))
    cpu_size = cpu_bytes(dict(found.meta.dtypes), found.files.config, staged)
    check_fit(cfg.model, staged, instance, cpu_size=cpu_size)
    env = engine_render(sel, cfg, found.files, instance=instance, weights_bytes=staged, cpu_size=cpu_size).env
    smoke = smoke_request(for_app(app))
    contract = plan_contract(sel, cfg, found.files, env, smoke)
    assert smoke_checks(contract, smoke, smoke_example(smoke)) == [], (cfg.model, smoke.get("custom_attributes"))
    return env, contract, cpu_size if accelerator == "cpu" else staged


def plan_checked(app_dir: Path, accelerator: str, instance: str, env: dict) -> dict:
    """Plan (AWS reads only) and check, before any spend, that it is TEI on `instance` with the env `planned` rendered
    offline, and that a GPU copy reserves one GPU (fix round 1, stack-t2-6)."""
    doc = harness.plan("deploy", app_dir)
    got = (doc["engine"]["family"], doc["engine"]["accelerator"], doc["instance_type"])
    assert got == ("tei", accelerator, instance), doc["engine"]
    made = env_of(doc)
    assert {k: made.get(k) for k in env} == env, (made, env)
    limit = int(made["MAX_CLIENT_BATCH_SIZE"])
    assert doc["contract"]["routes"][0]["limits"]["max_client_batch_size"] == limit, doc["contract"]
    assert (doc["engine"]["tei_batch"], doc["engine"]["tei_in_flight"]) == (limit, int(made["MAX_CONCURRENT_REQUESTS"]))
    if accelerator == "gpu":
        ic = next(r["request"] for r in doc["requests"] if r["kind"] == "inference-component")
        assert ic["Specification"]["ComputeResourceRequirements"]["NumberOfAcceleratorDevicesRequired"] == 1, ic
    return doc


def deploy_checked(approve_plan, app_dir: Path, accelerator: str, instance: str, env: dict) -> dict:
    """plan_checked, then apply."""
    doc = plan_checked(app_dir, accelerator, instance, env)
    harness.deploy(doc, approve_plan)
    return doc


def down(t2, approve_plan, app_dir: Path, dep: str, prefixes: tuple[str, ...]) -> None:
    doc = harness.plan("down", app_dir)
    rec = targets.get("sagemaker").teardown(doc, approve_plan(doc), harness.emitter(dep))["receipt"]
    assert rec["leftovers"] == [], rec
    assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []


def measure(findings: list[str], srv, dep: str, env: dict, acc: str, repo: str, size: int, instance: str) -> float:
    """Inputs per second at the maximum length through the proxy, full client batches, as many in flight as the
    in-flight cap takes (at most 4); written to tei-throughput.json and checked against the pinned REF_IPS
    (tests/unit/test_engine_env.py's band: another value is a finding naming the one to set; Task 19 sets it and
    re-runs the rate test). A failed call counts no inputs but its time (review M4): any failure is a finding and the
    rate is neither written nor checked."""
    batch = int(env["MAX_CLIENT_BATCH_SIZE"])
    body = {"inputs": [engines_local.LONG_TEXT] * batch}
    warm = post(srv, dep, "/embed", body)
    workers = max(1, min(4, int(env["MAX_CONCURRENT_REQUESTS"]) // batch))
    rate, failed = engines_local.inputs_per_second(
        lambda: post(srv, dep, "/embed", body).status_code, batch, seconds=60, workers=workers
    )
    if warm.status_code != 200 or failed:
        finding(
            findings, f"rate-calls-failed-{acc}", warm=warm.status_code, failed=failed, batch=batch, workers=workers
        )
        return rate
    # REF_IPS["gpu"] is pinned to the L4 (REF_GPU_TYPE): on another GPU (GPUBOX_AWS_LLM_INSTANCE) the rate is
    # recorded under its own key, and only an overestimate is a finding (a faster GPU's queue sized on the L4's rate
    # answers 429 early, never past the 60 s cap)
    pinned_here = acc == "cpu" or instance == REF_GPU_TYPE
    key = acc if pinned_here else f"{acc} {instance}"
    engines_local.record_throughput(key, repo, size, rate, f"{instance} IC through gpubox ui's /r/ and SageMaker")
    want = rate * size / REF_BYTES
    # the rate is recorded whatever it is, and only an overestimate is a finding: a slower pin queues less work, so a
    # run that measures faster must not fail the tier (human, 2026-11-23: a test checks the logic, not a measurement)
    if REF_IPS[acc] > 1.1 * want:
        finding(
            findings,
            f"ref-ips-{acc}-off",
            measured_inputs_per_s=round(rate, 3),
            set_ref_ips=round(want, 2),
            pinned=REF_IPS[acc],
        )
    return rate


@pytest.mark.aws
@pytest.mark.aws_instances(2)  # Task 17A: the reranker's update in place holds the surge instance
def test_tei_on_cpu_embeds_and_reranks_through_the_proxy_and_boto3(t2, approve_plan):
    """The embedder through TEI's own route and the proxy's OpenAI translation (D1); a route outside the contract;
    the batch limit (Review Focus 3): through the proxy, its own 413 from the deployed contract before any AWS call
    (Task 8's check), and through `gpubox invoke`'s call (SageMakerCaller.call, no proxy, the body as it is) TEI's own
    422 in SageMaker's ModelError. Then the reranker on the same endpoint (the contract-change warning, the IC updated in
    place (Task 17A)), through /rerank and the proxy's Cohere translation."""
    prefixes: tuple[str, ...] = ()
    findings: list[str] = []
    dep = ""
    try:
        dep, app_dir = t2.init_model("tei", EMBED)
        env, before, _size = planned(app_dir, "cpu", CPU_TYPE)  # Hub reads only, before any AWS call
        copy = t2.tmp / "rerank-preflight"
        shutil.copytree(app_dir, copy)
        t2.retarget(copy, RERANK)
        rerank_env, after, _size = planned(copy, "cpu", CPU_TYPE)
        assert contract_change(before, after) is not None, (before.paths(), after.paths())
        doc = deploy_checked(approve_plan, app_dir, "cpu", CPU_TYPE, env)
        prefixes = harness.blob_prefixes(doc)
        limit = int(env["MAX_CLIENT_BATCH_SIZE"])
        with harness.proxy() as srv:
            r = post(srv, dep, "/embed", {"inputs": TEXTS[:1]})
            assert r.status_code == 200 and len(r.json()[0]) == DIM, r.text
            oa = post(srv, dep, "/v1/embeddings", {"input": TEXTS[:1]})  # the proxy's translation to /embed
            assert oa.status_code == 200 and len(oa.json()["data"][0]["embedding"]) == DIM, oa.text
            same = cosine(oa.json()["data"][0]["embedding"], r.json()[0])
            assert same > 0.9999, same  # one input, one engine: the translation changes no number
            off = post(srv, dep, "/v1/chat/completions", {"messages": []})
            assert (off.status_code, off.json()["error"]["code"]) == (404, "unknown-route"), off.text
            over = post(srv, dep, "/embed", {"inputs": ["x"] * (limit + 1)})  # TEI's family: error, error_type
            assert (over.status_code, over.json()["error_type"]) == (413, "too-many-inputs"), over.text
            assert post(srv, dep, "/embed", {"inputs": ["x"] * limit}).status_code == 200  # the limit is served
        user = UserConfig.load()
        # Review Focus 3: `gpubox invoke`'s call (engine tei, as the CLI passes it) sends the batch as it is, and TEI's
        # own 422 and body come back in SageMaker's ModelError (T1 recorded TEI 1.9.4's; spike V the ModelError). How
        # SageMaker carries it is SageMaker's: a finding, so the reranker half still runs (review N4)
        over_body = json.dumps({"inputs": ["x"] * (limit + 1)}).encode()
        got = over_limit_finding(
            lambda: SageMakerCaller.connect(
                dep, user=user, region=harness.REGION, account=harness.ACCOUNT, engine="tei"
            ).call(InvokeRequest(over_body, route=None, custom_attributes="")),
            limit,
        )
        if got is not None:
            finding(findings, "tei-422-through-sagemaker", **got)
        reply = SageMakerCaller.connect(dep, user=user, region=harness.REGION, account=harness.ACCOUNT).call(
            InvokeRequest(json.dumps({"inputs": "hi"}).encode(), route=None, custom_attributes="")
        )
        assert reply.status == 200 and len(json.loads(reply.body)[0]) == DIM, (reply.status, reply.body[:300])
        t2.retarget(app_dir, RERANK)
        doc = deploy_checked(approve_plan, app_dir, "cpu", CPU_TYPE, rerank_env)
        prefixes += harness.blob_prefixes(doc)
        assert any(w["code"] == "contract-change" for w in doc["warnings"]), doc["warnings"]
        assert any(w["code"] == "update-rolling" for w in doc["warnings"]), doc["warnings"]  # Task 17A: in place
        with harness.proxy() as srv:
            ranked = post(srv, dep, "/rerank", {"query": QUERY, "texts": DOCS})
            assert ranked.status_code == 200 and sorted(x["index"] for x in ranked.json()) == [0, 1], ranked.text
            if ranked.json()[0]["index"] != 1:  # the model's quality: the CLI ranks above the fruit
                finding(findings, "rerank-order", reply=ranked.json())
            cohere = post(srv, dep, "/v1/rerank", {"query": QUERY, "documents": DOCS, "top_n": 1})
            assert cohere.status_code == 200 and len(cohere.json()["results"]) == 1, cohere.text
            assert cohere.json()["results"][0]["index"] == ranked.json()[0]["index"]  # one engine, one order
            gone = post(srv, dep, "/embed", {"inputs": TEXTS[:1]})  # the deployed contract changed with the model
            assert (gone.status_code, gone.json()["error_type"]) == (404, "unknown-route"), gone.text
        down(t2, approve_plan, app_dir, dep, prefixes)
    finally:
        if dep:
            assert t2.reap(dep) == []
    # after down, its receipt, the standing check and the reaper: the cleanup always ran first (I2)
    assert findings == [], "the run's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)


@pytest.mark.aws
def test_tei_on_cpu_rate_and_overload_on_the_ic(t2, approve_plan):
    """The rate REF_IPS["cpu"] is pinned to, on the IC with plan's env (inputs per second at the maximum length),
    then 1.5x the in-flight cap at once through the proxy: the excess is TEI's own 429 within seconds, through
    SageMaker's ModelError and the proxy's restore, and every accepted request ends inside the 60 s reply cap (what
    engine_env.tei_sizes sizes the batch and the cap for). Between the rate and the burst, the benchmark plan's legs:
    plain recommend's bound (bench.cost_of: the ledger and plan.json, no AWS call), then recommend --benchmark through
    the CLI, which reads the state and files the plan (exit 3), approved as this file's down is, measured inside
    its caps (bench.MAX_CALLS a step, bench.MAX_S in all) and shown by plain recommend after; after the burst, `stop`,
    then --benchmark refused not-serving with the IC still at 0 desired copies, and the same approved plan applied once
    more is refused before any invoke. The rate goes to tei-throughput.json's "cpu" unless a
    call failed (then it's a finding, `measure`); a REF_IPS outside its band is a finding naming the value to set
    (Task 19: set it and re-run -k rate_and_overload, about $0.09)."""
    prefixes: tuple[str, ...] = ()
    findings: list[str] = []
    dep = ""
    try:
        dep, app_dir = t2.init_model("tei-rate", EMBED)
        env, _contract, size = planned(app_dir, "cpu", CPU_TYPE)  # Hub reads only, before any AWS call
        doc = deploy_checked(approve_plan, app_dir, "cpu", CPU_TYPE, env)
        prefixes = harness.blob_prefixes(doc)
        batch, cap = int(env["MAX_CLIENT_BATCH_SIZE"]), int(env["MAX_CONCURRENT_REQUESTS"])
        body = {"inputs": [engines_local.LONG_TEXT] * batch}
        k = -(-cap * 3 // (2 * batch))  # requests of a full batch each: 1.5x the cap's inputs
        with harness.proxy() as srv:
            rate = measure(findings, srv, dep, env, "cpu", EMBED, size, CPU_TYPE)
            # The benchmark plan's legs (Task 6): plain recommend's bound; the CLI files the plan once it has read the
            # state (R7); the plan is approved as this file's down is (approve_plan, then the target's apply)
            free = t2.cli("recommend", "--dir", str(app_dir), "--json")
            assert free.returncode == 0, free.stderr.decode()
            cost = json.loads(free.stdout)["benchmark"]
            assert cost == bench.cost_of(dep) and cost["instance_type"] == CPU_TYPE, cost  # no run yet: the bound
            filed = t2.cli("recommend", "--dir", str(app_dir), "--benchmark", "--json")
            last = json.loads(filed.stdout.splitlines()[-1])
            assert filed.returncode == 3 and (last["phase"], last["status"]) == ("result", "needs-approval"), last
            bench_plan = harness.plan("benchmark", app_dir)  # the render gpubox approve and gpubox ui show
            assert bench_plan["plan_hash"] == last["detail"]["plan_hash"] and bench_plan["requests"] == [], bench_plan
            t0 = time.monotonic()
            res = targets.get("sagemaker").apply(bench_plan, approve_plan(bench_plan), harness.emitter(dep))
            took = time.monotonic() - t0
            got = (res["instance_type"], res["engine"], res["copies"], res["evidence"])
            assert got == (CPU_TYPE, "tei", 1, "measured"), res
            steps = res["steps"]
            assert [s["concurrency"] for s in steps] == list(bench.STEPS[: len(steps)]), steps
            assert all(s["calls"] <= bench.MAX_CALLS for s in steps) and took < bench.MAX_S + 180, (took, steps)
            shown = json.loads(t2.cli("recommend", "--dir", str(app_dir), "--json").stdout)
            validate_doc("recommend", shown)
            assert shown["benchmark"] == {**cost, **{k: res[k] for k in bench.MEASURED}}, shown["benchmark"]
            print(f"\nMEASURED benchmark {dep} {json.dumps(steps)}", flush=True)  # dep: for the read-only check after
            if any(s["failed"] for s in steps) or not steps[0]["ok"]:
                finding(findings, "benchmark-failed-calls", steps=steps)
            with ThreadPoolExecutor(k) as pool:
                results = list(
                    pool.map(lambda _: engines_local.timed(lambda: post(srv, dep, "/embed", body)), range(k))
                )
        seen = [(r.status_code, r.text[:200], round(s, 2)) for r, s in results]
        busy = [(r, s) for r, s in results if r.status_code == 429]
        accepted = [s for r, s in results if r.status_code == 200]
        if len(busy) + len(accepted) != k:  # SageMaker answered the container's 429 otherwise (Task 8's restore table)
            finding(findings, "burst-statuses", results=seen)
        if not busy or not all(r.json().get("error_type") == "Overloaded" and s < BUSY_S for r, s in busy):
            finding(findings, "burst-no-prompt-429", results=seen, cap=cap, batch=batch)
        if not accepted or max(accepted) >= REPLY_CAP_S:  # tei_sizes' queue at this rate outlasts the reply cap
            finding(findings, "burst-accepted-past-the-reply-cap", results=seen, rate=round(rate, 3), cap=cap)
        stop = harness.plan("stop", app_dir)  # the benchmark refuses what isn't serving, and files nothing
        targets.get("sagemaker").apply(stop, approve_plan(stop), harness.emitter(dep))
        refused = t2.cli("recommend", "--dir", str(app_dir), "--benchmark", "--json")
        err = json.loads(refused.stdout)["error"]
        assert (refused.returncode, err["code"]) == (10, "not-serving") and "gpubox start" in err["fix"], err
        # The stale approved plan, applied again: stop carries the deployed fields forward, so the fresh render keeps
        # the plan's hash and bench.run's own state read refuses it (not-serving, not plan-changed), before any invoke.
        with pytest.raises(GpuboxError) as stale:
            targets.get("sagemaker").apply(bench_plan, approve_plan(bench_plan), harness.emitter(dep))
        assert stale.value.code == "not-serving", stale.value
        ic = t2.admin.client("sagemaker").describe_inference_component(InferenceComponentName=f"gpubox-{dep}")
        assert ic["RuntimeConfig"]["DesiredCopyCount"] == 0, ic["RuntimeConfig"]  # it read the state: nothing woke
        down(t2, approve_plan, app_dir, dep, prefixes)
    finally:
        if dep:
            assert t2.reap(dep) == []
    assert findings == [], "the run's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one GPU endpoint (GPUBOX_AWS_LLM_INSTANCE); the account's GPU endpoint quota is 1")
@pytest.mark.skipif("gpu" not in images.FAMILIES["tei"], reason="Task 3 found TEI's CUDA image unusable on an IC")
def test_tei_on_gpu_matches_the_reference_with_the_throughput_goal(t2, approve_plan):
    """The throughput goal puts TEI on the GPU with a float32 checkpoint's DTYPE float32 (never TEI's CUDA default
    float16, R39); its vectors against the reference library's on the CPU (cosine at least 0.999, and the same
    length within 1e-3: cosine can't see a wrong normalization, review M2; a parity miss is a finding, whose fix is
    select's rule, never the tolerance), and the rate REF_IPS["gpu"] is pinned to."""
    from sentence_transformers import SentenceTransformer

    prefixes: tuple[str, ...] = ()
    findings: list[str] = []
    dep = ""
    gpu_type = harness.llm_instance()
    try:
        dep, app_dir = t2.init_model("tei-gpu", GPU_EMBED, goal="throughput", instance_type=gpu_type)
        env, _contract, size = planned(app_dir, "gpu", gpu_type)  # Hub reads only, before any AWS call
        assert env["DTYPE"] == "float32", env  # a float32 checkpoint: never TEI's CUDA default float16
        revision = load_app(app_dir / APP_FILE).revision
        want = SentenceTransformer(GPU_EMBED, revision=revision, device="cpu").encode(TEXTS).tolist()
        doc = plan_checked(app_dir, "gpu", gpu_type, env)  # its one-GPU IC checked before any spend (stack-t2-6)
        prefixes = harness.blob_prefixes(doc)
        harness.deploy(doc, approve_plan)
        with harness.proxy() as srv:
            got = post(srv, dep, "/embed", {"inputs": TEXTS})
            assert got.status_code == 200 and [len(v) for v in got.json()] == [DIM] * len(TEXTS), got.text
            sims = [cosine(g, w) for g, w in zip(got.json(), want, strict=True)]
            gaps = [abs(math.hypot(*g) - math.hypot(*w)) for g, w in zip(got.json(), want, strict=True)]
            if min(sims) < 0.999 or max(gaps) > 1e-3:
                finding(findings, "gpu-parity", cosines=[round(s, 5) for s in sims], length_gaps=gaps)
            measure(findings, srv, dep, env, "gpu", GPU_EMBED, size, gpu_type)
        down(t2, approve_plan, app_dir, dep, prefixes)
    finally:
        if dep:
            assert t2.reap(dep) == []
    assert findings == [], "the run's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)
