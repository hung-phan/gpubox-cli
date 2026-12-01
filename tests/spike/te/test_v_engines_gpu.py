"""Spike V (task-endpoints plan Task 3): the production vLLM and TEI presets on a GPU inference component, rendered
as Task 10 will render them: weights as the primary S3Prefix ModelDataSource at /opt/ml/model, EnableNetworkIsolation on
the Model and the endpoint config, gpubox's engine env (STANDARD_AUTO_INSTALL_REQ=false, the image's telemetry
switch off, no CUSTOM_*/SUPERVISOR_* env). One GPU endpoint, ICs in turn:

- (a) vLLM chat: route=, served names, ModelError, the dev-gated and GET routes, streams, decode rate, 60 s under load,
  then the cut stream (R16: before the always-on routes);
- (a2) the same with 3 reserved cores, then the always-on routes for D2 (R55's 7 and R35's PASS rule; on a 1-core IC
  if 3 cores don't place) and `always_on.chat_after`;
- (r53) three throwaway copies of the chat model with a planted model.py, requirements.txt and requirements/ (R53
  extended): the image's defaults (positive control), gpubox's settings, and gpubox's settings with
  SAGEMAKER_MODEL_PATH at an empty dir;
- (b) vLLM pooling for an LLM embedder (+ /v2/embed), (b2) vLLM pooling for an encoder (decision D1's option),
  (c) TEI CUDA, (c-r53) TEI CUDA on a planted copy, (d) vLLM transcription (+ R14: one call without `model`).

Writes docs/spikes/te/v.json, v-stream-parts.json and v-stream-raw.json, redacted. Only SigV4 InvokeEndpoint reaches
the endpoint: nothing is public. Everything is tagged gpubox:app=test-<run> and torn down in `finally`.
Cost: ml.g6.xlarge at $1.1267/h (Pricing API, SageMaker Hosting, us-east-1, 2026-10-14) for about 120 minutes, about
$2.25; a capacity wait (M0 (e): 27 min) can take it to $2.76. GPUBOX_SPIKE_GPU_INSTANCE picks another type (plan,
Tasks and sizes); this run uses ml.g6.xlarge only."""

import base64
import json
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from huggingface_hub import hf_hub_download

from gpubox.engines import images
from tests.spike import sm
from tests.spike.perf.common import redact, redact_cut
from tests.spike.te import v

OUT = Path("docs/spikes/te/v.json")
PARTS = Path("docs/spikes/te/v-stream-parts.json")
RAW = Path("docs/spikes/te/v-stream-raw.json")
CAPACITY = Path("docs/spikes/te/v-capacity.json")
# Every IC the run creates is named for what it serves (sm.Run.name; sm.attempt_suffix adds -p1.. per placement retry),
# so each has its own name and CloudWatch log group: run 1 reused one name, and a failed section's IC blocked the next
# create. The r53 ones also name the planted copies' Models.
IC_SUFFIXES = {
    "a": "",
    "a2": "a2",
    "a2_fallback": "a2c1",
    "r53_ctrl": "r53ctrl",
    "r53_gpubox": "r53ours",
    "r53_empty": "r53empty",
    "b": "b",
    "b2": "b2",
    "c": "tei",
    "c_r53": "teir53",
    "d": "asr",
}
INSTANCE = os.environ.get("GPUBOX_SPIKE_GPU_INSTANCE", sm.GPU_INSTANCE)
RATES = {"ml.g6.xlarge": 1.1267}  # Pricing API, SageMaker Hosting on-demand, us-east-1, read 2026-10-14
ESTIMATE_MIN = 120  # endpoint minutes: create, ten ICs in turn, the observability wait, teardown
CHAT_MODEL = ("Qwen/Qwen3-0.6B", ["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
EMBED_MODEL = ("Qwen/Qwen3-Embedding-0.6B", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*", "merges.txt"])
ENCODER_MODEL = ("BAAI/bge-small-en-v1.5", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])
TEI_MODEL = ENCODER_MODEL
ASR_MODEL = ("openai/whisper-large-v3-turbo", ["*.json", "*.safetensors", "*.txt", "merges.txt", "vocab.json"])
SPEECH = ("Narsil/asr_dummy", "1.flac")  # a public speech clip (the Hub library's own pipeline docs use this dataset)
DEV_GATED = (
    "/sleep",
    "/wake_up",
    "/collective_rpc",
    "/reset_prefix_cache",
    "/server_info",
    "/v1/load_lora_adapter",
    "/start_profile",
)  # registered only in dev mode, with runtime LoRA or a profiler: absent means 404
OBSERVE = ("/v1/models", "/metrics", "/ping")  # GET routes: through POST /invocations they answer 405, or 404
QUERY = "what does gpubox deploy?"
TEXTS = ["gpubox deploys models", "a fruit salad recipe", "Ada Lovelace wrote the first program"]
TEI_ENV = {
    "HF_MODEL_ID": "/opt/ml/model",
    "MAX_BATCH_TOKENS": "16384",
    "MAX_CLIENT_BATCH_SIZE": "32",
    "AUTO_TRUNCATE": "true",
    "HF_HUB_OFFLINE": "1",
    "DTYPE": "float32",
}
R53_LOG = (
    f'?"{v.MARK}" ?"Installing dependencies" ?"Dependency installation" ?"Automatic requirements installation" '
    '?"Application startup complete" ?"Starting vLLM server"'
)
STARTS = '?"Application startup complete" ?"Starting vLLM server"'


def always_on_generate(name: str) -> dict[str, list[dict]]:
    """R55's always-on routes of a generating vLLM, each with well-formed bodies (their routers' request models in the
    pinned image). /scale_elastic_ep: the current size with a short drain (a no-op), then a size the copy can't reach
    (a refusal: a DP=1 engine client has no elastic EP), last."""
    user = [{"role": "user", "content": "Say hi"}]
    return {
        "/is_scaling_elastic_ep": [{}],
        "/ping": [{}],
        "/generative_scoring": [
            {
                "model": name,
                "query": "Is gpubox a deploy tool?",
                "items": [" Yes", " No"],
                "label_token_ids": [9454, 2753],
            }
        ],
        "/v1/chat/completions/batch": [
            {"model": name, "messages": [user, [{"role": "user", "content": "Say bye"}]], "max_tokens": 8}
        ],
        "/v1/messages/count_tokens": [{"model": name, "messages": user}],
        "/scale_elastic_ep": [
            {"new_data_parallel_size": 1, "drain_timeout": 5},
            {"new_data_parallel_size": 2, "drain_timeout": 5},
        ],
    }


def always_on_pooling(name: str) -> dict[str, list[dict]]:
    return {
        # input_type is checked against the model's own prompt names (run 2: "search_document" got 400, "Supported
        # values: document, query"), so the well-formed calls use those, and one leaves it out
        "/v2/embed": [
            {"model": name, "texts": TEXTS[:2], "input_type": "document", "embedding_types": ["float"]},
            {"model": name, "texts": [QUERY], "input_type": "query", "embedding_types": ["float"]},
            {"model": name, "texts": TEXTS[:1]},
            {"model": name, "texts": TEXTS[:1], "input_type": "search_document", "embedding_types": ["float"]},
        ],
        "/ping": [{}],
    }


class Ctx:
    """The run, its endpoint and what the sections share."""

    def __init__(self, run: sm.Run, result: dict) -> None:
        self.run, self.result = run, result
        self.name = run.name()
        self.ep = ""
        self.nonce = secrets.token_hex(4)
        self.canary = f"gpubox-canary-{self.nonce}"
        self.models: dict[str, str] = {}
        self.data: dict[str, dict] = {}
        self.live: list[str] = []

    def call(self, ic, body, attrs=None, content_type="application/json", rt=None) -> dict:
        return v.call(self.run, self.ep, ic, body, attrs, content_type, rt)

    def serve(self, model: str, *, key: str, cpus: int = 1, tries: int = 4) -> tuple[str, dict]:
        """An IC named for its section (`IC_SUFFIXES[key]`: its own CloudWatch log group), placed on the GPU. Every
        attempt it creates is live until dropped, counted by position in run.created: a name can come back after a
        delete."""
        start = len(self.run.created)
        try:
            ic, placement = sm.create_ic_placed(
                self.run,
                self.ep,
                model,
                cpus=cpus,
                memory_mb=512,
                gpus=1,
                tries=tries,
                data_cache=True,
                suffix=IC_SUFFIXES[key],
            )
        finally:
            self.live += v.created_since(self.run.created, start)
        return ic, {"ic_s": placement[-1]["seconds"], "attempts": len(placement), "cpus": cpus, "ic": ic}

    def drop(self, ic: str) -> float:
        s = sm.drop_ic(self.run, ic)
        self.live = [i for i in self.live if i != ic]
        return s

    def drop_all(self) -> None:
        for ic in list(self.live):
            try:
                self.drop(ic)
            except Exception as e:  # teardown's reaper takes what is left
                self.result.setdefault("drop_errors", []).append(redact_cut(f"{ic}: {type(e).__name__}: {e}", 300))

    def capacity(self) -> dict:
        smc = self.run.session.client("sagemaker")
        d = smc.describe_endpoint(EndpointName=self.ep)
        return {"instances": sum(pv.get("CurrentInstanceCount", 0) for pv in d.get("ProductionVariants", []))}

    def starts(self, ic: str) -> int:
        return len(v.log_events(self.run, ic, STARTS))


def keep(result: dict, key: str, out: dict) -> None:
    """A section's new result replaces the earlier run's evidence for it, unless the new one is an error and the earlier
    one isn't: then the earlier evidence stays and the error goes under `rerun_errors` (a rerun that fails, as run 4 did
    on capacity, never erases what an earlier run recorded)."""
    if "error" in out and key in result and "error" not in result[key]:
        result.setdefault("rerun_errors", {})[key] = out
    else:
        result[key] = out


def section(c: Ctx, key: str, fn) -> None:
    """Run one section into a fresh dict; an error is recorded in it, its ICs dropped, and the run goes on to the next
    one. `keep` decides whether it replaces the earlier evidence."""
    out: dict[str, Any] = {}
    t0 = time.time()
    try:
        fn(c, out)
    except Exception as e:
        out["error"] = redact_cut(f"{type(e).__name__}: {e}", 1500)
        c.drop_all()
    out["section_s"] = round(time.time() - t0, 1)
    keep(c.result, key, out)
    write(c.result)


def write(result: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(redact(result), indent=2, default=str) + "\n", encoding="utf-8")


def bare(r: dict) -> dict:
    """A call's record without its body (the status fields only)."""
    return {k: val for k, val in r.items() if k != "body"}


def chat_body(name: str, content: str = "Say hi", max_tokens: int = 16) -> dict:
    return {"model": name, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens}


LONG = "Count from 1 to 100000, one number per line."


def check_chat(c: Ctx, a: dict) -> None:
    run, ep, name = c.run, c.ep, c.name
    ic, place = c.serve(c.models["chat"], key="a")
    a.update(place)
    chat = chat_body(name)
    a["honest_ping_s"] = v.first_ok(run, ep, ic, chat, "route=/v1/chat/completions,trace=1")
    a["completions"] = v.clip(
        c.call(ic, {"model": name, "prompt": "Paris is", "max_tokens": 8}, "route=/v1/completions")
    )
    a["no_route"] = v.clip(c.call(ic, chat))
    names = {n: c.call(ic, {**chat, "model": n}, "route=/v1/chat/completions") for n in (name, CHAT_MODEL[0], "gpt-4o")}
    a["served_names"] = {n: v.container_status(r) for n, r in names.items()}
    a["served_names_sagemaker_status"] = {n: r["status"] for n, r in names.items()}
    a["served_names_gpt4o"] = bare(names["gpt-4o"])
    err = c.call(ic, {**chat, "max_tokens": 100000}, "route=/v1/chat/completions")
    a["model_error"], a["model_error_response_keys"] = v.clip(err), err.get("response_keys")
    gated = {p: c.call(ic, {}, f"route={p}") for p in DEV_GATED}
    a["dev_gated"] = {p: v.container_status(r) for p, r in gated.items()}
    a["dev_gated_sagemaker_status"] = {p: r["status"] for p, r in gated.items()}
    seen = {p: c.call(ic, {}, f"route={p}") for p in OBSERVE}
    a["observe"] = {p: v.container_status(r) for p, r in seen.items()}
    a["observe_sagemaker_status"] = {p: r["status"] for p, r in seen.items()}
    a["stream"], parts = v.stream(
        run, ep, ic, {**chat, "max_tokens": 128, "stream": True}, "route=/v1/chat/completions"
    )
    blobs = [base64.b64encode(p).decode() for p in parts[:40]]
    if blobs and v.blobs_clean(blobs):
        PARTS.write_text(json.dumps({"parts_base64": blobs}) + "\n", encoding="utf-8")
    a["stream"]["fixture_written"] = bool(blobs) and v.blobs_clean(blobs)
    a["stream_error"], _ = v.stream(
        run, ep, ic, {**chat, "max_tokens": 100000, "stream": True}, "route=/v1/chat/completions"
    )
    a["decode"] = {"c1_tok_s": v.decode_rate(run, ep, ic, name, 1), "c8_tok_s": v.decode_rate(run, ep, ic, name, 8)}
    # Past 60 s under load: 32 parallel 7000-token non-streaming requests, then whether vLLM kept generating them
    long_body = {**chat_body(name, LONG, 7000), "ignore_eos": True}
    rt, t_storm = v.runtime(run), int(time.time() * 1000)
    with ThreadPoolExecutor(32) as pool:
        storm = list(pool.map(lambda _: c.call(ic, long_body, "route=/v1/chat/completions", rt=rt), range(32)))
    a["timeout_storm"] = {
        "statuses": sorted({str(s["status"]) for s in storm}),
        "original_statuses": sorted({str(s.get("original_status")) for s in storm}),
        "max_s": max(s["s"] for s in storm),
        "over_60": sum(1 for s in storm if s["s"] > 60),
        "ok": sum(1 for s in storm if s["status"] == 200),
        "codes": sorted({str(s.get("code")) for s in storm}),
        "sample_error": next((bare(s) for s in storm if s["status"] != 200), None),
    }
    probe, latencies = {**chat, "max_tokens": 4}, []
    for _ in range(6):  # a minute of short requests: back to the baseline only if vLLM dropped the abandoned work
        time.sleep(10)
        latencies.append(c.call(ic, probe, "route=/v1/chat/completions")["s"])
    time.sleep(30)  # CloudWatch ingests with a lag
    a["after_storm"] = {
        "latencies_s": latencies,
        "aborted_log_lines": len(v.log_events(run, ic, '?"aborted" ?"Aborted"', start_ms=t_storm)),
        "engine_stats": v.vllm_stats(v.log_events(run, ic, '"Running:"', start_ms=t_storm))[:40],
        "storm_started_ms": t_storm,
    }
    a["long_stream"], _ = v.stream(run, ep, ic, {**long_body, "stream": True}, "route=/v1/chat/completions")
    ok, a["raw_ok"] = v.raw_stream(
        run, ep, ic, {**chat, "max_tokens": 64, "stream": True}, "route=/v1/chat/completions"
    )
    a["log"] = {
        "plugin_lines": [redact_cut(e["message"], 300) for e in v.log_events(run, ic, '?"plugin" ?"Plugin"')][:20],
        "server_args": [redact_cut(e["message"], 1500) for e in v.log_events(run, ic, '"server arguments"')][:2],
        "starts": c.starts(ic),
    }
    a["always_on"] = "see the top-level always_on: R16 runs the cut stream first, so D2's calls go to the next IC"
    # R16: the cut stream before the always-on routes. It ends with the IC deleted under the stream.
    smc = run.session.client("sagemaker")
    cut, a["cut_stream"] = v.raw_stream(
        run,
        ep,
        ic,
        {**long_body, "stream": True},
        "route=/v1/chat/completions",
        cut=lambda: smc.delete_inference_component(InferenceComponentName=ic),
    )
    raw = v.raw_fixture(ok, cut, a["cut_stream"])
    clean = v.blobs_clean(raw["ok"]) and v.blobs_clean(raw["cut"])
    if clean:
        RAW.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    a["raw_fixture_written"] = clean
    a["drop_s"] = c.drop(ic)


def d2_calls(c: Ctx, ic: str, routes: dict[str, list[dict]], after: tuple[dict, str]) -> dict:
    """R35's evidence: every well-formed call, the copy's state around them (the endpoint's instances, a restart in
    the log, /is_scaling_elastic_ep) and whether a canary from an earlier request comes back in any answer."""
    seed = c.call(ic, chat_body(c.name, f"Remember the code {c.canary}.", 8), "route=/v1/chat/completions")
    if seed["status"] != 200:  # a pooling copy: the canary rides on an embedding request instead
        c.call(ic, {"model": c.name, "input": [c.canary]}, "route=/v1/embeddings")
    before = {"starts": c.starts(ic), **c.capacity()}
    calls: dict[str, list[dict]] = {}
    for path, bodies in routes.items():
        for body in bodies:
            r = c.call(ic, body, f"route={path}")
            text = r.get("body") or r.get("original_message") or r.get("message") or ""
            calls.setdefault(path, []).append(
                {
                    "body": body,
                    "status": r["status"],
                    "container_status": v.container_status(r),
                    "s": r["s"],
                    "response": redact_cut(text, 1500),
                    "foreign": v.foreign(text, [c.canary]),
                }
            )
    time.sleep(30)
    chat_after = c.call(ic, *after)
    time.sleep(30)  # CloudWatch ingests with a lag: a restart's start line
    after_state = {"starts": c.starts(ic), **c.capacity()}
    skip = v.log_events(c.run, ic, '"skipping scale"')
    return {
        "ic": ic,
        "calls": calls,
        "chat_after": {"status": chat_after["status"], "s": chat_after["s"]},
        "before": before,
        "after": after_state,
        "scale_skipped_log_lines": len(skip),
    }


def d2_verdict(d: dict) -> dict:
    """R35: PASS when every well-formed call is refused or a no-op (inference routes change nothing either), chat
    answers after them, nothing restarted, the instance count is unchanged, and no answer holds foreign data. A route
    counts as vetted only if some call to it was answered or refused: a 400/422 says its body didn't validate, so it
    says nothing about the route (`unvetted`; run 3's only /v2/embed call was one)."""
    problems, unvetted = [], []
    for path, calls in d.get("calls", {}).items():
        if not any(v.call_kind(call["container_status"]) in {"answered", "refused"} for call in calls):
            unvetted.append(path)
        for call in calls:
            if call["foreign"]:
                problems.append(f"{path} returned {call['foreign']}")
            size = call["body"].get("new_data_parallel_size")
            if path == "/scale_elastic_ep" and size not in {None, 1} and call["container_status"] == 200:
                problems.append(f"{path} accepted new_data_parallel_size={size}")
        if path == "/is_scaling_elastic_ep" and any('"is_scaling_elastic_ep":true' in c["response"] for c in calls):
            problems.append("is_scaling_elastic_ep is true")
    if d.get("chat_after", {}).get("status") != 200:
        problems.append(f"chat after the calls: {d.get('chat_after')}")
    if d.get("after", {}).get("starts") != d.get("before", {}).get("starts"):
        problems.append(f"restart: {d.get('before')} -> {d.get('after')}")
    if d.get("after", {}).get("instances") != d.get("before", {}).get("instances"):
        problems.append("instance count changed")
    return {"pass": not problems and not unvetted and bool(d.get("calls")), "problems": problems, "unvetted": unvetted}


def check_a2_and_d2(c: Ctx, a2: dict) -> None:
    run, ep, name = c.run, c.ep, c.name
    try:
        ic, place = c.serve(c.models["chat"], key="a2", cpus=3, tries=2)
        a2.update({"placed": True, **place})
    except (RuntimeError, AssertionError, TimeoutError) as e:
        a2.update({"placed": False, "error": redact_cut(e, 300)})
        c.drop_all()
        ic, place = c.serve(c.models["chat"], key="a2_fallback", cpus=1)  # D2 still needs a generating copy
        a2["d2_ic"] = place
    v.first_ok(run, ep, ic, {"model": name, "prompt": "hi", "max_tokens": 4}, "route=/v1/completions")
    if a2["placed"]:
        a2["decode"] = {
            "c1_tok_s": v.decode_rate(run, ep, ic, name, 1),
            "c8_tok_s": v.decode_rate(run, ep, ic, name, 8),
        }
    d = d2_calls(c, ic, always_on_generate(name), (chat_body(name), "route=/v1/chat/completions"))
    d["ic_cpus"] = 3 if a2["placed"] else 1
    c.result["always_on"] = {**c.result.get("always_on", {}), "generate": d}
    a2["drop_s"] = c.drop(ic)


def r53_ic(c: Ctx, model: str, key: str) -> dict:
    """One planted copy: start it (no retries; the startup ends early if the supervisor aborts an install), read what
    ran from its log, call chat if it serves, drop it."""
    run = c.run
    out: dict[str, Any] = {"model": model}
    ic = sm.create_ic(run, c.ep, model, 1, 512, gpus=1, startup_s=900, suffix=IC_SUFFIXES[key], data_cache=True)
    c.live.append(ic)
    t0, st = time.time(), {"status": "Creating"}
    while time.time() - t0 < 1200:
        st = v.ic_status(run, ic)
        if st["status"] in {"InService", "Failed"}:
            break
        if v.marks(v.log_events(run, ic, R53_LOG), c.nonce)["install_failed"]:
            break  # the supervisor aborted the start: no need to wait for the health-check timeout
        time.sleep(15)
    out.update({"ic": ic, "state": st, "start_s": round(time.time() - t0, 1)})
    if st["status"] == "InService":
        r = v.call(run, c.ep, ic, chat_body(c.name, max_tokens=4), "route=/v1/chat/completions")
        out["chat"] = {"status": r["status"], "s": r["s"]}

    def settled(events) -> bool:
        m = v.marks(events, c.nonce)
        return any("Starting vLLM server" in e["message"] for e in events) or bool(m["install_failed"])

    events = v.wait_logs(run, ic, R53_LOG, settled, deadline_s=150)
    out["marks"] = v.marks(events, c.nonce)
    out["log_lines"] = [
        redact_cut(e["message"], 400) for e in events if v.MARK not in e["message"] or "inventory" not in e["message"]
    ][:30]
    out["drop_s"] = c.drop(ic)
    return out


def r53_verdict(r: dict) -> dict:
    """What the three planted copies show, each claim from the copy that isolates it: the control (the image's
    defaults) proves the marks work; gpubox's copy (STANDARD_AUTO_INSTALL_REQ=false) shows the install stopped and
    model.py still running; the empty-dir copy sets STANDARD_AUTO_INSTALL_REQ=false too, so it shows only that
    SAGEMAKER_MODEL_PATH stops model.py, not that it would stop an install."""
    ctrl, ours, empty = r.get("ctrl", {}), r.get("gpubox", {}), r.get("empty", {})
    m = {k: r.get(k, {}).get("marks", {}) for k in ("ctrl", "gpubox", "empty")}
    return {
        "marks_work": {
            "model_py": bool(m["ctrl"].get("model_py") or m["gpubox"].get("model_py")),
            "requirements": bool(m["ctrl"].get("install_started") or m["ctrl"].get("pth")),
        },
        "requirements_blocked_by_STANDARD_AUTO_INSTALL_REQ_false": bool(
            m["gpubox"].get("install_disabled")
            and not m["gpubox"].get("install_started")
            and not m["gpubox"].get("pth")
        ),
        "model_py_runs_with_gpubox_settings": bool(m["gpubox"].get("model_py")),
        "model_py_stopped_by_SAGEMAKER_MODEL_PATH": bool(
            m["gpubox"].get("model_py") and not m["empty"].get("model_py")
        ),
        "empty_copy_also_sets_STANDARD_AUTO_INSTALL_REQ_false": "STANDARD_AUTO_INSTALL_REQ"
        in r.get("envs", {}).get("empty", []),
        "empty_model_path": {
            "dir": r.get("empty_dir"),
            "dir_exists_and_empty": r.get("empty_dir_exists"),
            "nothing_ran": not (
                m["empty"].get("model_py") or m["empty"].get("pth") or m["empty"].get("install_started")
            ),
            "serves": empty.get("chat", {}).get("status") == 200,
        },
        "ctrl_state": ctrl.get("state"),
        "gpubox_state": ours.get("state"),
    }


R53_ROLES = ("ctrl", "gpubox", "empty")  # the planted copies, in run order; IC_SUFFIXES["r53_<role>"] names each


def r53_env(role: str, base: dict, empty_dir: str = "") -> dict:
    """A planted copy's Model env, from gpubox's (`base`): the control drops STANDARD_AUTO_INSTALL_REQ (the image's
    default, true), gpubox's copy is `base`, and the empty-dir copy adds SAGEMAKER_MODEL_PATH at `empty_dir`."""
    if role == "ctrl":
        return {k: val for k, val in base.items() if k != "STANDARD_AUTO_INSTALL_REQ"}
    if role == "gpubox":
        return dict(base)
    if role == "empty" and empty_dir:
        return {**base, "SAGEMAKER_MODEL_PATH": empty_dir}
    raise ValueError(f"no env for the r53 copy {role!r} (empty_dir={empty_dir!r})")


def r53_copy(c: Ctx, r: dict, role: str, env: dict) -> None:
    key = f"r53_{role}"
    r.setdefault("envs", {})[role] = sorted(env)
    m = sm.create_model(c.run, IC_SUFFIXES[key], c.result["vllm_uri"], env=env, data=c.data["r53"], isolated=True)
    r[role] = r53_ic(c, m, key)


def check_r53(c: Ctx, r: dict) -> None:
    base = v.vllm_env(c.name, CHAT_MODEL[0])
    r53_copy(c, r, "ctrl", r53_env("ctrl", base))
    r53_copy(c, r, "gpubox", r53_env("gpubox", base))
    inv = r["gpubox"]["marks"].get("inventory") or r["ctrl"]["marks"].get("inventory") or {}
    c.result["endpoint_plugins"] = {
        "entry_points": inv.get("entry_points"),
        "VLLM_PLUGINS": inv.get("VLLM_PLUGINS"),
        "gpu": inv.get("gpu"),
        "python": inv.get("python"),
        "uid": inv.get("uid"),
    }
    r["dirs_seen"] = inv.get("dirs") or {}
    r["empty_dir"], r["empty_dir_exists"] = v.pick_empty_dir(r["dirs_seen"])
    r53_copy(c, r, "empty", r53_env("empty", base, r["empty_dir"]))
    r["verdict"] = r53_verdict(r)


def check_embed(c: Ctx, b: dict) -> None:
    run, ep, name = c.run, c.ep, c.name
    ic, place = c.serve(c.models["embed"], key="b")
    b.update(place)
    emb = {"model": name, "input": ["gpubox deploys models", "a fruit"]}
    b["honest_ping_s"] = v.first_ok(run, ep, ic, emb, "route=/v1/embeddings")
    got = c.call(ic, emb, "route=/v1/embeddings")
    vecs = [d["embedding"] for d in json.loads(got["body"])["data"]] if got["status"] == 200 else []
    b["embeddings"] = {
        "status": got["status"],
        "dims": len(vecs[0]) if vecs else 0,
        "head": [round(x, 5) for x in vecs[0][:4]] if vecs else [],
        "norm": round(sum(x * x for x in vecs[0]) ** 0.5, 4) if vecs else None,
    }
    prompts = json.loads(
        Path(hf_hub_download(EMBED_MODEL[0], "config_sentence_transformers.json")).read_text(encoding="utf-8")
    )
    b["prompt"] = prompts.get("prompts", {}).get("query", "")
    q = c.call(ic, {"model": name, "input": [b["prompt"] + QUERY]}, "route=/v1/embeddings")
    b["query_with_prompt"] = (
        [round(x, 6) for x in json.loads(q["body"])["data"][0]["embedding"]] if q["status"] == 200 else []
    )
    b["base64_status"] = c.call(ic, {**emb, "encoding_format": "base64"}, "route=/v1/embeddings")["status"]
    tok = c.call(ic, {"model": name, "input": [[1, 2, 3]]}, "route=/v1/embeddings")
    b["token_ids_status"], b["token_ids_container_status"] = tok["status"], v.container_status(tok)
    on_pool = c.call(ic, {"model": name, "messages": [{"role": "user", "content": "hi"}]}, "route=/v1/chat/completions")
    b["chat_on_pooling"], b["chat_on_pooling_container_status"] = on_pool["status"], v.container_status(on_pool)
    # Does /v2/embed's input_type apply the model's prompt (where /v1/embeddings applies none)?
    plain = c.call(ic, {"model": name, "input": [QUERY]}, "route=/v1/embeddings")
    v2q = c.call(
        ic, {"model": name, "texts": [QUERY], "input_type": "query", "embedding_types": ["float"]}, "route=/v2/embed"
    )
    v2vec, plain_vec = (
        v.v2_vectors(v2q.get("body", "")),
        json.loads(plain["body"])["data"][0]["embedding"] if plain["status"] == 200 else [],
    )
    if v2vec and plain_vec and b["query_with_prompt"]:
        b["v2_embed_query"] = {
            "status": v2q["status"],
            "cosine_to_prompted_v1": v.cosine(v2vec[0], b["query_with_prompt"]),
            "cosine_to_plain_v1": v.cosine(v2vec[0], plain_vec),
        }
    else:
        b["v2_embed_query"] = {"status": v2q["status"], "container_status": v.container_status(v2q)}
    d = d2_calls(c, ic, always_on_pooling(name), (emb, "route=/v1/embeddings"))
    c.result["always_on"] = {**c.result.get("always_on", {}), "pooling": d}
    b["drop_s"] = c.drop(ic)


def check_encoder(c: Ctx, b2: dict) -> None:
    run, ep, name = c.run, c.ep, c.name
    ic, place = c.serve(c.models["encoder"], key="b2")
    b2.update(place)
    b2["honest_ping_s"] = v.first_ok(run, ep, ic, {"model": name, "input": ["x"]}, "route=/v1/embeddings")
    got = c.call(ic, {"model": name, "input": TEXTS, "encoding_format": "float"}, "route=/v1/embeddings")
    vecs = [d["embedding"] for d in json.loads(got["body"])["data"]] if got["status"] == 200 else []
    b2["embeddings"] = {"status": got["status"], "dims": len(vecs[0]) if vecs else 0}
    b2["vectors"] = [[round(x, 6) for x in vec] for vec in vecs]  # the parity test compares them to the reference
    b2["drop_s"] = c.drop(ic)


TEI_MODELS = {"c": "tei", "c_r53": "tei_r53"}  # section -> its Model (c.models)


def check_tei(c: Ctx, out: dict, key: str) -> None:
    ic, place = c.serve(c.models[TEI_MODELS[key]], key=key)
    out.update(place)
    out["honest_ping_s"] = v.first_ok(c.run, c.ep, ic, {"inputs": ["hello"]}, None)
    got = c.call(ic, {"inputs": ["hello", "world"]})
    out["embed"] = {"status": got["status"], "dims": len(json.loads(got["body"])[0]) if got["status"] == 200 else 0}
    out["over_batch"] = bare(c.call(ic, {"inputs": ["x"] * 33}))
    time.sleep(20)  # CloudWatch ingests with a lag
    out["log_head"] = v.log_head(c.run, ic, 60)
    # the control for an absent mark: the TEI log was read at all (TEI logs "Ready" when it serves)
    out["log_readable"] = any("Ready" in line for line in out["log_head"])
    if key == "c_r53":
        out["marks"] = v.marks(v.log_events(c.run, ic, R53_LOG), c.nonce)
    out["drop_s"] = c.drop(ic)


def check_asr(c: Ctx, d: dict) -> None:
    run, ep, name = c.run, c.ep, c.name
    ic, place = c.serve(c.models["asr"], key="d")
    d.update(place)
    audio = Path(hf_hub_download(SPEECH[0], SPEECH[1], repo_type="dataset")).read_bytes()
    form, ctype = v.multipart({"model": name, "response_format": "json"}, ("speech.flac", audio, "audio/flac"))
    d["honest_ping_s"] = v.first_ok(run, ep, ic, form, "route=/v1/audio/transcriptions", ctype)
    got = c.call(ic, form, "route=/v1/audio/transcriptions", ctype)
    d["transcription"] = {
        "status": got["status"],
        "text": redact_cut(json.loads(got["body"]).get("text", ""), 200) if got["status"] == 200 else bare(got),
    }
    # R14: the same form without `model` (Task 7's transcription.multipart sends none)
    form, ctype = v.multipart({"response_format": "json"}, ("speech.flac", audio, "audio/flac"))
    nomodel = c.call(ic, form, "route=/v1/audio/transcriptions", ctype)
    d["without_model"] = {
        "status": nomodel["status"],
        "container_status": v.container_status(nomodel),
        "text": redact_cut(json.loads(nomodel["body"]).get("text", ""), 200)
        if nomodel["status"] == 200
        else bare(nomodel),
    }
    d["drop_s"] = c.drop(ic)


def observed(names: set[str]) -> dict:
    """What SageMaker detailed observability published for this run's endpoint and ICs (Task 20's evidence): every
    recently active metric with a dimension naming one of them, by namespace, with its dimension names; read-only
    ListMetrics. `series` is what CloudWatch bills while a copy runs."""
    cw = sm.session(read_only=True).client("cloudwatch")
    found: dict[str, dict[str, list[str]]] = {}
    for page in cw.get_paginator("list_metrics").paginate(RecentlyActive="PT3H"):
        for m in page["Metrics"]:
            dims = {d["Name"]: d["Value"] for d in m.get("Dimensions", [])}
            if set(dims.values()) & names:
                found.setdefault(m["Namespace"], {})[m["MetricName"]] = sorted(dims)
    return {
        "namespaces": {ns: dict(sorted(ms.items())) for ns, ms in sorted(found.items())},
        "series": sum(len(ms) for ms in found.values()),
    }


def failed_checks(result: dict) -> list[str]:
    """The brief's assertions, collected so one failed engine doesn't cost the others' evidence."""
    a, b, c, d = (result.get(k, {}) for k in ("a", "b", "c", "d"))
    checks = {
        "a: served names (deployment ID and Hub ID) and completions": len(a.get("served_names", {})) == 3
        and all(s == 200 for n, s in a["served_names"].items() if n != "gpt-4o")
        and a.get("completions", {}).get("status") == 200,
        "a: every dev-gated route is absent (404)": bool(a.get("dev_gated"))
        and all(s == 404 for s in a["dev_gated"].values()),
        "b: 1024-dim embeddings": b.get("embeddings", {}).get("status") == 200 and b["embeddings"].get("dims") == 1024,
        "c: TEI CUDA 384-dim embeddings": c.get("embed", {}).get("status") == 200 and c["embed"].get("dims") == 384,
        "d: transcription": d.get("transcription", {}).get("status") == 200
        and bool(str(d["transcription"].get("text", "")).strip()),
        "D2 (R35) generate": result.get("always_on", {}).get("generate_verdict", {}).get("pass") is True,
        "D2 (R35) pooling": result.get("always_on", {}).get("pooling_verdict", {}).get("pass") is True,
    }
    errors = [
        f"{k}: {redact_cut(result[k]['error'], 200)}"
        for k in SECTIONS
        if isinstance(result.get(k), dict) and "error" in result[k]
    ]
    errors += [f"{k} (rerun): {redact_cut(out['error'], 200)}" for k, out in result.get("rerun_errors", {}).items()]
    return [k for k, ok in checks.items() if not ok] + errors


SECTIONS = ("a", "a2", "r53", "b", "b2", "c", "c_r53", "d")


def record_capacity(reason: str) -> None:
    data = json.loads(CAPACITY.read_text(encoding="utf-8")) if CAPACITY.exists() else {"attempts": []}
    data["attempts"].append(
        {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "instance": INSTANCE, "reason": reason}
    )
    CAPACITY.write_text(json.dumps(redact(data), indent=2) + "\n", encoding="utf-8")


REPOS = {"chat": CHAT_MODEL, "embed": EMBED_MODEL, "encoder": ENCODER_MODEL, "asr": ASR_MODEL}
PLANTED = {"r53": "chat", "tei_r53": "encoder"}  # a throwaway planted copy of which staged model
NEEDS = {  # what each section serves: staged models, planted copies and Models
    "a": ("chat",),
    "a2": ("chat",),
    "r53": ("chat", "r53"),
    "b": ("embed",),
    "b2": ("encoder",),
    "c": ("encoder", "tei"),
    "c_r53": ("encoder", "tei_r53"),
    "d": ("asr",),
}


def stage_all(c: Ctx, keys: set[str]) -> None:
    """The models `keys` need, staged before the endpoint exists: no idle gap on the GPU between ICs (an endpoint with
    no IC releases its instance). The planted copies are throwaway: spike/<run>/, never the shared weights/ cache."""
    for key, (repo, allow) in REPOS.items():
        if key in keys:
            uri = sm.stage(c.run, repo, "main", allow)
            c.data[key] = {"S3Uri": uri, "S3DataType": "S3Prefix", "CompressionType": "None"}
    for key, src in PLANTED.items():
        if key in keys:
            uri = v.copy_prefix(c.run, c.data[src]["S3Uri"], key.replace("_", "-"), v.planted(c.nonce))
            c.data[key] = {"S3Uri": uri, "S3DataType": "S3Prefix", "CompressionType": "None"}
    c.result.setdefault("staged", {}).update({k: d["S3Uri"] for k, d in c.data.items()})


def create_models(c: Ctx, vllm, tei, keys: set[str]) -> None:
    """The Models `keys` need, before the endpoint: a request SageMaker refuses costs nothing yet."""
    name = c.name
    specs = {  # key: (suffix, image, env, data)
        "chat": ("chat", vllm.uri, v.vllm_env(name, CHAT_MODEL[0]), "chat"),
        "embed": ("embed", vllm.uri, v.vllm_env(name, EMBED_MODEL[0], {"SM_VLLM_RUNNER": "pooling"}), "embed"),
        "encoder": (
            "encoder",
            vllm.uri,
            v.vllm_env(name, ENCODER_MODEL[0], {"SM_VLLM_RUNNER": "pooling", "SM_VLLM_MAX_MODEL_LEN": "512"}),
            "encoder",
        ),
        "tei": ("tei", tei.uri, TEI_ENV, "encoder"),
        "tei_r53": ("teir53", tei.uri, TEI_ENV, "tei_r53"),
        "asr": ("asr", vllm.uri, v.vllm_env(name, ASR_MODEL[0], {"SM_VLLM_MAX_MODEL_LEN": "448"}), "asr"),
    }
    for key, (suffix, image, env, data) in specs.items():
        if key in keys:
            c.models[key] = sm.create_model(c.run, suffix, image, env=env, data=c.data[data], isolated=True)


RUN_KEYS = ("started", "endpoint_s", "endpoint_minutes", "cost_usd", "leftovers", "error", "name", "status")


def prior_result(wanted: tuple[str, ...], path: Path = OUT) -> dict:
    """A rerun of some sections (GPUBOX_SPIKE_V_SECTIONS) starts from v.json (tens of KB): every section's evidence
    stays until the new run has a result for it (`keep`), and the earlier run's own fields move into `runs`."""
    if wanted == SECTIONS or not path.exists():
        return {"runs": []}
    prior = json.loads(path.read_text(encoding="utf-8"))
    runs = prior.pop("runs", None)
    if runs is None:  # the first run's fields sat at the top level
        first = {k: prior.pop(k) for k in RUN_KEYS if k in prior}
        first["sections"] = [k for k in SECTIONS if k in prior]
        first["observability"] = prior.pop("observability", None)
        runs = [first]
    for k in ("failed_checks", "open"):
        prior.pop(k, None)
    return {**prior, "runs": runs}


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="a GPU endpoint: one at a time anywhere (gpu.lock)")
def test_v_vllm_and_tei_presets_on_a_gpu_ic(aws_stack):
    """GPUBOX_SPIKE_V_SECTIONS=b,b2 reruns only those sections and keeps the others' evidence."""
    wanted = v.wanted_sections(os.environ.get("GPUBOX_SPIKE_V_SECTIONS", ""), SECTIONS)
    if not sm.gpu_quota_ok(sm.session(read_only=True), INSTANCE):
        pytest.skip(f"blocked: no free {INSTANCE} endpoint instance")
    run = sm.new_run("tev")
    vllm, tei = images.engine("vllm"), images.engine("tei-cuda")
    assert tei.ami == vllm.ami, "tei-cuda must be pinned to the AMI this endpoint config runs"
    result: dict[str, Any] = {
        **prior_result(wanted),
        "status": "failed",
        "instance": INSTANCE,
        "rate_usd_h": RATES.get(INSTANCE),
        "vllm": vllm.uri.split("@")[1],
        "tei_cuda": tei.uri.split("@")[1],
        "vllm_uri": vllm.uri,
        "ami": vllm.ami,
        "cost_estimate": {
            "minutes": ESTIMATE_MIN,
            "usd": v.cost_usd(ESTIMATE_MIN * 60, RATES.get(INSTANCE, 0.0)),
            "rate": "AWS Pricing API, AmazonSageMaker Hosting, us-east-1 on-demand, read 2026-10-14",
        },
    }
    c = Ctx(run, result)
    this: dict[str, Any] = {
        "run": run.run_id,
        "name": c.name,
        "sections": list(wanted),
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    result["runs"].append(this)
    keys = {k for s in wanted for k in NEEDS[s]}
    checks = {
        "a": check_chat,
        "a2": check_a2_and_d2,
        "r53": check_r53,
        "b": check_embed,
        "b2": check_encoder,
        "c": lambda c, out: check_tei(c, out, "c"),
        "c_r53": lambda c, out: check_tei(c, out, "c_r53"),
        "d": check_asr,
    }
    t_endpoint = None
    try:
        stage_all(c, keys)
        create_models(c, vllm, tei, keys)
        cfg = sm.create_endpoint_config(run, INSTANCE, ami=vllm.ami, isolated=True, detailed_metrics=True)
        t_endpoint = time.time()
        c.ep = sm.create_endpoint(run, cfg)
        try:
            this["endpoint_s"] = sm.wait_endpoint(run, c.ep, deadline_s=3600)
        except RuntimeError as e:
            if v.capacity_failure(str(e)):
                record_capacity(redact_cut(e, 500))
            raise
        for key in wanted:
            section(c, key, checks[key])
        aon = result.get("always_on", {})
        for kind in ("generate", "pooling"):
            if kind in aon:
                aon[f"{kind}_verdict"] = d2_verdict(aon[kind])
        result["open"] = [
            f"D2 {kind}: {path} had no call answered or refused (its calls' bodies didn't validate)"
            for kind in ("generate", "pooling")
            for path in aon.get(f"{kind}_verdict", {}).get("unvetted", [])
        ]
        time.sleep(180)  # three publish periods: what detailed observability sent for this run's ICs (Task 20)
        this["observability"] = observed({c.ep, *(n for k, n in run.created if k == "inference-component")})
        result["observability"] = v.union_observed(
            [r["observability"] for r in result["runs"] if r.get("observability")]
        )
        result["failed_checks"] = failed_checks(result)
        this["status"] = result["status"] = "passed" if not result["failed_checks"] else "failed"
    except Exception as e:
        this["error"] = redact_cut(f"{type(e).__name__}: {e}", 2000)
        raise
    finally:
        c.drop_all()
        this["leftovers"] = sm.teardown(run)
        if t_endpoint is not None:
            seconds = time.time() - t_endpoint
            this["endpoint_minutes"] = round(seconds / 60, 1)
            this["cost_usd"] = v.cost_usd(seconds, RATES.get(INSTANCE, 0.0))
        result["endpoint_minutes"] = round(sum(r.get("endpoint_minutes") or 0 for r in result["runs"]), 1)
        result["cost_usd"] = round(sum(r.get("cost_usd") or 0 for r in result["runs"]), 2)
        write(result)
    assert this["leftovers"] == []
    assert result["failed_checks"] == [], result["failed_checks"]
