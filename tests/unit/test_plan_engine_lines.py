"""What plan and consent say about the engine (Task 10), the contract change after a deploy (Review Focus 5), and
the pure steps of a deploy plan: the engine's render, the contract, the smoke checks and the warnings. Pure, on
config.json fields as the Hub has them; plan_deploy's AWS reads are the T2 tests'."""

import json
from dataclasses import replace
from typing import Any

import pytest
from botocore.exceptions import ClientError

from gpubox import engines
from gpubox.card import lines as card_text
from gpubox.card.lines import EngineCard
from gpubox.config import AppConfig, InvokeConfig
from gpubox.contracts import catalog
from gpubox.contracts.select import Selection
from gpubox.detect.configs import parse
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.card import idle_line
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU, IDLE_TAIL_GPU
from gpubox.targets.sagemaker.plan_warnings import contract_warning
from tests.harness.helpers import DEP, deployed

CAT = catalog.load()
DOC = {
    "command": "deploy",
    "deployment": DEP,
    "target": "sagemaker",
    "account": "123456789012",
    "region": "us-east-1",
    "instance_type": "ml.g6.xlarge",
    "price_per_hour": {"usd": 1.1267, "source": "s", "as_of": "d"},
    "idle_tail": "unknown",
    "resources": [],
    "plan_hash": "0" * 64,
    "warnings": [],
    "selection": {
        "task": "chat",
        "task_reason": "the Hub tag text-generation, with a chat template",
        "engine_reason": "vLLM 0.30.0 on GPU: chat; goal balanced",
        "goal": "balanced",
        "pooling": "",
        "prompts": [],
        "notes": [],
    },
    "engine": {
        "family": "vllm",
        "version": "0.30.0",
        "image_tag": "server-sagemaker-cuda-v2.6",
        "accelerator": "gpu",
        "network": "isolated",
        "engine_args": {"max_num_seqs": "64"},
        "max_model_len": 8192,
        "kv": "estimated",
        "kv_tokens": 162000,
        "concurrency": 19.8,
        "max_new_tokens": 1569,
        "reachable": ["/metrics", "/tokenize"],
        "metrics": {"detailed": True},  # [metrics] detailed, the default
        "availability": {
            "copies": 1,
            "instances": 1,
            "scale_to_zero": True,
            "cold_start_min": 15,
            "update_down_min": 12,
        },
    },
    "contract": CAT.contract("chat", "vllm", deployment=DEP, models=(DEP, "org/m")).to_dict(),
}
# The line (spec 2026-11-09): detailed, and that CloudWatch bills each metric; no cost figure
METRICS_LINE = "metrics:  endpoint metrics: detailed (CloudWatch bills each metric)"
TEI_DOC = {
    **DOC,
    "instance_type": "ml.c6i.xlarge",
    "selection": {
        **DOC["selection"],
        "task": "embeddings",
        "task_reason": "the Hub tag feature-extraction",
        "engine_reason": "TEI 1.9.4 on CPU: embeddings; goal balanced",
        "pooling": "cls",
        "prompts": ["query"],
        "notes": ["a note"],
    },
    "engine": {
        "family": "tei",
        "version": "1.9.4",
        "image_tag": "2.0.1-tei1.9.4-cpu-py310-ubuntu24.04",
        "accelerator": "cpu",
        "network": "isolated",
        "engine_args": {},
        "tei_batch": 32,
        "tei_in_flight": 400,
        "metrics": {"detailed": False},  # [metrics] detailed = false
        "availability": {
            "copies": 1,
            "instances": 1,
            "scale_to_zero": True,
            "cold_start_min": 7,
            "update_down_min": 5,
            "update_down_estimate": True,
        },
    },
    "contract": CAT.contract("embeddings", "tei", deployment=DEP).to_dict(),
}
# config.json's fields as the Hub has them at the pinned shas (tests/fixtures/models.json): a small chat LLM's and a
# small CLS-pooled encoder's
LLM = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "hidden_size": 1024,
    "max_position_embeddings": 40960,
    "torch_dtype": "bfloat16",
}
ENCODER = {
    "architectures": ["BertModel"],
    "model_type": "bert",
    "hidden_size": 384,
    "torch_dtype": "float32",
    "max_position_embeddings": 512,
}


def cfg(**kw: Any) -> AppConfig:
    fields: dict[str, Any] = {
        "deployment": DEP,
        "app": "a",
        "model": "org/m",
        "revision": "r",
        "template": "",
        "target": "sagemaker",
    }
    return AppConfig(**{**fields, **kw})


def files(config: dict, **docs):
    present = {"config.json", *docs}
    return parse(
        present, {"config.json": json.dumps(config).encode(), **{k: json.dumps(v).encode() for k, v in docs.items()}}
    )


def test_plan_and_consent_name_the_task_engine_routes_network_and_sizing():
    lines = EngineCard.of(DOC).lines()
    assert lines[0] == "task:     chat (the Hub tag text-generation, with a chat template)"
    assert (
        lines[1]
        == "engine:   vllm 0.30.0 on GPU, network isolated (no egress); vLLM 0.30.0 on GPU: chat; goal balanced"
    )
    assert "routes:   /v1/chat/completions, /v1/completions" in lines
    assert any(x.startswith("vLLM:     max_model_len 8192, KV about 162000 tokens, 19.8 full sequences") for x in lines)
    assert any("replies without max_tokens stop at about 1569 tokens" in x for x in lines)
    assert "engine args: max_num_seqs=64" in lines
    assert (
        "scale:    one copy on one instance, scales to zero when idle: not highly available; a cold start takes "
        "about 15 min" in lines
    )
    assert "update:   an update takes it down for about 12 min and doesn't roll back" in lines
    # trial 2026-11-03: a first deploy has nothing to update, so its card has no update line
    first = {**DOC, "resources": [{"kind": "endpoint", "action": "create", "name": "e"}]}
    assert not [x for x in EngineCard.of(first).lines() if x.startswith("update:")]
    reach = next(x for x in lines if x.startswith("reach:"))
    assert "sagemaker:InvokeEndpoint" in reach and "/metrics, /tokenize" in reach  # R36, R60
    assert _on_the_card(DOC) == lines  # what gpubox approve prints, and the consent page's sections
    # a stop or start plan names none
    assert EngineCard.of({"command": "stop", "contract": DOC["contract"]}).lines() == []


def _on_the_card(doc: dict) -> list[str]:
    """The engine lines of the card both consent surfaces show (ConsentView.card: gpubox approve prints its lines, the
    consent page its sections) for `doc` rendered fresh, put back in EngineCard.lines' own `label:<pad>text` form."""
    from gpubox.card.view import ConsentView

    labels = {x.partition(":")[0] for x in EngineCard.of(doc).lines()}
    out = []
    for s in ConsentView({"plan": doc}, None).card()["sections"]:
        label, _, text = s["line"].strip().partition(":")
        if label in labels:
            out.append(
                next(x for x in EngineCard.of(doc).lines() if x.partition(":")[0] == label and x.endswith(text.strip()))
            )
    return out


def test_the_approve_card_carries_the_engine_lines_the_risk_and_the_warnings():
    """P6 merge: the plan gpubox approve and the consent page render themselves (never the pending record) shows the
    task, engine, routes, sizing, the accepted quality risk and TEI's and vLLM's warnings, one card line each, the
    label padded as the card's own are; a stop, start or down card has none."""
    from gpubox.card.lines import warning_line
    from gpubox.card.view import card_lines

    risky = {**TEI_DOC, "quality_risk": ["pooling=mean"], "warnings": [{"code": "tei-x", "message": "a TEI warning"}]}
    lines, recap = card_lines(risky, None)
    assert _on_the_card(risky) == EngineCard.of(risky).lines()
    assert any(x.startswith("  quality:   accepted unevaluated: pooling=mean") for x in lines), lines
    assert any(x.startswith("  TEI:       up to 32 inputs a call") for x in lines), lines
    assert any(warning_line(risky["warnings"][0]) in x for x in lines) and recap.startswith("  approve:")
    assert any(x.startswith("  engine args: max_num_seqs=64") for x in card_lines(DOC, None)[0])
    stop = {**DOC, "command": "stop", "selection": None, "engine": None}
    assert not any(x.startswith(("  task:", "  engine:")) for x in card_lines(stop, None)[0])


def test_a_tei_contract_is_tei_native_over_invokeendpoint_and_translated_through_gpubox_ui():
    """R34 (D1): TEI's one route over InvokeEndpoint, and the OpenAI or Cohere route gpubox ui's /r/ translates."""
    lines = EngineCard.of(TEI_DOC).lines()
    assert (
        "routes:   /embed (TEI-native over InvokeEndpoint: one route, no route=); gpubox ui's /r/ also serves "
        "/v1/embeddings, translated"
    ) in lines
    tei = next(x for x in lines if x.startswith("TEI:"))
    # trial 2 (2026-11-03): the caps a first user needs, said as estimates, and that a call past them is refused
    assert tei == (
        "TEI:      up to 32 inputs a call and 400 calls at once (estimated caps); past them a call is refused "
        "(413 or 422, or 429 when busy)"
    ), tei
    assert 'prompts:  query (send "prompt_name" per request)' in lines and "note:     a note" in lines
    # Task 10 review I4: TEI on CPU's update downtime has no measurement yet, and the line says so
    assert lines[-1].endswith("an update takes it down for about 5 min (an estimate) and doesn't roll back")


def test_plan_prints_the_endpoint_metrics_line_and_no_cost_it_cannot_back():
    """Spec 2026-11-09: the `metrics:` line follows the vLLM and TEI lines: detailed (the default), with CloudWatch's
    per-metric bill and no price estimate (it varies by GPUs and engine), or standard only with [metrics] detailed =
    false. A plan from before (no `metrics`) prints none."""
    lines = EngineCard.of(DOC).lines()
    reach = next(i for i, x in enumerate(lines) if x.startswith("reach:"))
    assert lines[reach - 1] == METRICS_LINE and lines.count(METRICS_LINE) == 1
    assert "$" not in METRICS_LINE and not any(c.isdigit() for c in METRICS_LINE)
    assert "metrics:  endpoint metrics: standard only ([metrics] detailed = false)" in EngineCard.of(TEI_DOC).lines()
    off = {**DOC, "engine": {**DOC["engine"], "metrics": {"detailed": False}}}
    assert "metrics:  endpoint metrics: standard only ([metrics] detailed = false)" in EngineCard.of(off).lines()
    before = {**DOC, "engine": {k: v for k, v in DOC["engine"].items() if k != "metrics"}}
    assert not any(x.startswith("metrics:") for x in EngineCard.of(before).lines())


def test_the_engine_doc_carries_metrics_detailed_and_no_unmeasured_cost(tmp_path):
    """engine_doc's `metrics` (spec 2026-11-09): [metrics] detailed for every deployment, a Ray app's too, and nothing
    else: no `series` or `usd_per_copy_hour`, since an agent relays `plan --json`'s numbers as a bill."""
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker import target
    from gpubox.targets.sagemaker.target import engine_doc

    assert not any(hasattr(target, k) for k in ("OBS_SERIES", "CW_METRIC_MONTH_USD", "HOURS_PER_MONTH"))
    chat = Selection("chat", "vllm", "gpu", "r", "t")
    vllm = engine_render(chat, cfg(), files(LLM), instance="ml.g6.xlarge", weights_bytes=1_503_300_328)
    assert engine_doc(vllm, chat)["metrics"] == {"detailed": True}
    assert engine_doc(vllm, chat, metrics=False)["metrics"] == {"detailed": False}
    ray_sel = Selection("custom", "ray", "cpu", "r", "t")
    ray = engine_render(ray_sel, cfg(), files({}), instance="ml.c6i.xlarge", weights_bytes=1, where=tmp_path)
    on = engine_doc(ray, ray_sel)
    assert on["metrics"] == {"detailed": True}
    assert METRICS_LINE in EngineCard.of({**DOC, "engine": on}).lines()


def test_an_accepted_quality_risk_is_a_line_of_its_own():
    lines = EngineCard.of({**DOC, "quality_risk": ["kv_cache_dtype=fp8"]}).lines()
    assert (
        "quality:  accepted unevaluated: kv_cache_dtype=fp8 (it changes outputs; gpubox's eval gate comes with the first quality-changing preset)"
        in lines
    )


def test_every_line_is_escaped():
    """What came from the Hub (the task reason is its raw pipeline_tag, M3) or the project reaches the terminal
    through shown()."""
    doc = {
        **DOC,
        "selection": {**DOC["selection"], "task_reason": "the Hub tag \x1b[2Jx", "notes": [chr(0x202E) + "evil"]},
    }
    assert all(" " <= c <= "~" for x in EngineCard.of(doc).lines() for c in x)


def test_gpubox_plan_prints_the_same_lines(gpubox_home):
    from gpubox.cli.lifecycle import _plan_lines

    text = "\n".join(_plan_lines(DOC)) + "\n"
    assert all(x in text for x in EngineCard.of(DOC).lines())


def test_plan_shows_a_contract_change(gpubox_home):
    from gpubox import state

    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": ""})
    deployed(DEP, contract=CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,)).to_dict())
    w = contract_warning(DEP, CAT.contract("embeddings", "tei", deployment=DEP))
    assert w is not None and w["code"] == "contract-change"
    assert "vllm to tei" in w["message"] and "routes lost: /v1/embeddings" in w["message"] and "/embed" in w["message"]
    assert "gpubox ui's /r/ still serves /v1/embeddings" in w["message"]  # D1: translated there
    assert contract_warning(DEP, CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,))) is None
    assert contract_warning("never-deployed-0a1b2c", CAT.contract("chat", "vllm", deployment=DEP)) is None


def test_the_contract_change_is_a_pure_comparison_of_two_contracts():
    """Task 12 fix round 1 (I4): contract_warning's comparison on its own (contract_change: the deployed contract, then
    the new one), so the vLLM T2 checks its five swaps' warnings before any deploy, with no deployed state on disk."""
    from gpubox.targets.sagemaker.plan_warnings import contract_change

    vllm = CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,))
    w = contract_change(vllm, CAT.contract("embeddings", "tei", deployment=DEP))
    assert w is not None and w["code"] == "contract-change" and "vllm to tei" in w["message"]
    assert contract_change(vllm, CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP, "org/e"))) is None
    vision = contract_change(
        CAT.contract("chat", "vllm", deployment=DEP), CAT.contract("vision-chat", "vllm", deployment=DEP)
    )
    assert vision is not None and vision["message"].endswith("routes lost: /v1/completions")


def test_the_smoke_must_fit_the_contract_plan_shows():
    from gpubox.targets.sagemaker.target import smoke_checks

    rerank = CAT.contract("text-ranking", "vllm", deployment=DEP, models=(DEP,))
    tei_body = b'{"query": "q", "texts": ["a"]}'
    for attrs, body, code in (
        (None, tei_body, "smoke-route"),
        ("route=/v1/rerank", tei_body, "smoke-shape"),
        ("route=/v1/embeddings", tei_body, "smoke-route"),
        ("route=/v1/rerank", b"[", "smoke-shape"),
        ("route=/a//b", tei_body, "smoke-route"),
    ):
        with pytest.raises(GpuboxError) as e:
            smoke_checks(rerank, {"custom_attributes": attrs}, body)
        assert e.value.code == code
    assert smoke_checks(rerank, {"custom_attributes": "route=/v1/rerank"}, b'{"query": "q", "documents": ["a"]}') == []
    tei = CAT.contract("text-ranking", "tei", deployment=DEP)
    assert [w["code"] for w in smoke_checks(tei, {"custom_attributes": "route=/rerank"}, tei_body)] == ["smoke-route"]
    assert smoke_checks(tei, {}, tei_body) == []
    asr = CAT.contract("automatic-speech-recognition", "vllm", deployment=DEP, models=(DEP,))
    assert smoke_checks(asr, {"custom_attributes": "route=/v1/audio/transcriptions"}, b"--form") == []  # not JSON


def test_the_embedding_batch_follows_the_dimension():
    from gpubox.targets.prepare import embedding_limits

    emb = CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,))
    big = parse({"config.json"}, {"config.json": b'{"hidden_size": 4096}'})
    small = parse({"config.json"}, {"config.json": b'{"hidden_size": 384}'})
    n = embedding_limits(emb, big)["/v1/embeddings"]["max_client_batch_size"]
    assert 60 < n < 90 and n * 4096 * 20 < 6_291_456
    assert embedding_limits(emb, small)["/v1/embeddings"]["max_client_batch_size"] == 256
    assert embedding_limits(CAT.contract("chat", "vllm", deployment=DEP), big) == {}
    assert embedding_limits(emb, parse(set(), {})) == {}
    # F12: a Dense layer vLLM applies sets the vector's size, so the batch follows its out_features
    modules = [{"path": "", "type": "x.Transformer"}, {"path": "2_Dense", "type": "x.Dense"}]
    projected = files(
        {"hidden_size": 384},
        **{"modules.json": modules, "2_Dense/config.json": {"in_features": 384, "out_features": 4096}},
    )
    assert embedding_limits(emb, projected) == embedding_limits(emb, big)
    # audit 2026-11-17: a model's own modules.json may write that path "./2_Dense", and the file is fetched (and so
    # held) under the name the Hub lists, so the raw path found nothing and the batch followed hidden_size instead
    dotted = [{"path": "", "type": "x.Transformer"}, {"path": "./2_Dense", "type": "x.Dense"}]
    relative = files(
        {"hidden_size": 384},
        **{"modules.json": dotted, "2_Dense/config.json": {"in_features": 384, "out_features": 4096}},
    )
    assert embedding_limits(emb, relative) == embedding_limits(emb, big)


def test_the_tei_batch_limit_is_the_one_plan_sized_and_plan_prints_it():
    from gpubox.targets.prepare import tei_limits

    tei = CAT.contract("embeddings", "tei", deployment=DEP)
    env = {"MAX_CLIENT_BATCH_SIZE": "12", "MAX_CONCURRENT_REQUESTS": "40"}
    assert tei_limits(tei, env) == {"/embed": {"max_client_batch_size": 12}}
    assert tei_limits(CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,)), env) == {}
    doc = {
        "engine": {
            "family": "tei",
            "version": "1.9.4",
            "accelerator": "cpu",
            "network": "isolated",
            "tei_batch": 12,
            "tei_in_flight": 40,
        }
    }
    line = next(x for x in EngineCard.of(doc).lines() if x.startswith("TEI:"))
    assert "up to 12 inputs a call and 40 calls at once" in line
    sized = {"engine": {**doc["engine"], "tei_input_tokens": 8192}}
    long = next(x for x in EngineCard.of(sized).lines() if x.startswith("TEI:"))
    assert "12 inputs of up to 8192 tokens a call" in long


def test_teis_queue_is_sized_at_the_input_length_it_runs_and_plan_says_it():
    """Final review F3: a long-context encoder's batch and in-flight cap are sized at the length TEI runs it at
    (engine_env.tei_input_tokens), and the plan's engine doc records that length for the consent line."""
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker.engine_env import tei_sizes

    sel = Selection("embeddings", "tei", "cpu", "r", "t", pooling="cls")
    long = engine_render(
        sel,
        cfg(),
        files({**ENCODER, "max_position_embeddings": 8192}),
        instance="ml.c6i.xlarge",
        weights_bytes=600_000_000,
        cpu_size=600_000_000,
    )
    assert long.input_tokens == 8192
    want = tei_sizes(600_000_000, "cpu", input_tokens=8192)
    assert (int(long.env["MAX_CLIENT_BATCH_SIZE"]), int(long.env["MAX_CONCURRENT_REQUESTS"])) == want
    assert (
        engine_render(sel, cfg(), files(ENCODER), instance="ml.c6i.xlarge", weights_bytes=600_000_000).input_tokens
        == 512
    )


def test_a_tei_cpu_copy_whose_one_long_input_outlasts_the_queue_is_a_plan_warning_and_consent_says_so(gpubox_home):
    """Final re-review SEL-RR-1: where the CPU is forced (goal cost, a CPU instance type, a head only the CPU loads),
    an encoder whose one maximum-length input takes longer than QUEUE_S gets a plan warning with the per-input
    estimate and the options, and the consent line gives that estimate, never "about 50 s of work"."""
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker.engine_env import QUEUE_S, tei_fit_tokens
    from gpubox.targets.sagemaker.plan_warnings import plan_warnings, tei_slow_warning
    from gpubox.targets.sagemaker.target import engine_doc

    sel = Selection("embeddings", "tei", "cpu", "r", "t", pooling="cls")
    contract = CAT.contract("embeddings", "tei", deployment=DEP)
    big = 2_270_000_000
    long = files(
        {**ENCODER, "max_position_embeddings": 8194}, **{"sentence_bert_config.json": {"max_seq_length": 8192}}
    )
    slow = engine_render(sel, cfg(), long, instance="ml.c6i.xlarge", weights_bytes=big, cpu_size=big)
    assert slow.input_tokens == 8192 and slow.input_s > QUEUE_S
    got = next(
        w
        for w in plan_warnings(DEP, sel, slow, "ml.c6i.xlarge", [], contract, {}, region="us-east-1", goal="balanced")
        if w["code"] == "tei-input-too-slow"
    )
    fit = tei_fit_tokens(big, "cpu")
    input_s = round(slow.input_s)  # the estimate at the product's own rate (engine_env.REF_IPS), never re-typed
    msg = got["message"]
    assert "8192 tokens" in msg and f"{input_s} s" in msg and f"{fit} tokens" in msg, msg
    assert 'goal = "latency"' in msg and "max_batch_tokens" in msg, msg
    on_gpu = tei_slow_warning(slow, "gpu")  # a GPU copy that slow: only the length cap is left to offer
    assert on_gpu is not None and "goal" not in on_gpu["message"] and "GPU copy" in on_gpu["message"]
    doc = engine_doc(slow, sel)
    assert (doc["tei_input_s"], doc["tei_fit_tokens"]) == (input_s, fit)
    line = next(x for x in EngineCard.of({"engine": {**TEI_DOC["engine"], **doc}}).lines() if x.startswith("TEI:"))
    assert f"about {QUEUE_S} s" not in line and f"{input_s} s" in line, line
    assert "8192 tokens" in line and f"{fit} tokens" in line, line
    fast = engine_render(sel, cfg(), files(ENCODER), instance="ml.c6i.xlarge", weights_bytes=600_000_000)
    assert not any(
        w["code"] == "tei-input-too-slow"
        for w in plan_warnings(DEP, sel, fast, "ml.c6i.xlarge", [], contract, {}, region="us-east-1", goal="balanced")
    )
    assert "tei_input_s" not in engine_doc(fast, sel)
    short = next(
        x
        for x in EngineCard.of({"engine": {**TEI_DOC["engine"], **engine_doc(fast, sel)}}).lines()
        if x.startswith("TEI:")
    )
    assert "inputs of up to 512 tokens a call" in short and "reply cap" not in short


def test_a_tei_input_between_the_queue_and_the_reply_cap_is_not_said_to_be_past_the_cap(gpubox_home):
    """NEW-1: one input estimated at 50 to 60 s outlasts the queue's QUEUE_S but not SageMaker's 60 s reply cap: the
    warning and the consent line say it is close to the cap (it may time out), never past it; past 60 s they say past
    it."""
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker.plan_warnings import tei_slow_warning
    from gpubox.targets.sagemaker.target import engine_doc

    sel = Selection("embeddings", "tei", "cpu", "r", "t", pooling="cls")
    big = 2_270_000_000
    long = files(
        {**ENCODER, "max_position_embeddings": 8194}, **{"sentence_bert_config.json": {"max_seq_length": 8192}}
    )
    slow = engine_render(sel, cfg(), long, instance="ml.c6i.xlarge", weights_bytes=big, cpu_size=big)
    near = replace(slow, input_s=55.0)
    w = tei_slow_warning(near, "cpu")
    assert w is not None and "past SageMaker's 60 s" not in w["message"], w
    assert "about 55 s" in w["message"] and "close to SageMaker's 60 s reply cap" in w["message"], w
    assert "past SageMaker's 60 s reply cap" in (tei_slow_warning(slow, "cpu") or {})["message"]
    line = next(
        x
        for x in EngineCard.of({"engine": {**TEI_DOC["engine"], **engine_doc(near, sel)}}).lines()
        if x.startswith("TEI:")
    )
    assert "past the 60 s" not in line and "close to the 60 s reply cap" in line and "55 s" in line, line
    far = next(
        x
        for x in EngineCard.of({"engine": {**TEI_DOC["engine"], **engine_doc(slow, sel)}}).lines()
        if x.startswith("TEI:")
    )
    assert "past the 60 s reply cap" in far
    # consent-init-2: both say the same of one estimate, decided on the seconds they print (60.4 prints 60: close)
    for s, word in ((60.4, "close to"), (60.6, "past")):
        e = replace(slow, input_s=s)
        w = tei_slow_warning(e, "cpu")
        line = next(
            x
            for x in EngineCard.of({"engine": {**TEI_DOC["engine"], **engine_doc(e, sel)}}).lines()
            if x.startswith("TEI:")
        )
        assert w is not None and f"{word} SageMaker's 60 s" in w["message"] and f"{word} the 60 s" in line, (s, w, line)


def _d(x):
    assert isinstance(x, dict)
    return x


def _stack(allowed: str | None):
    from gpubox.targets.sagemaker.aws import Stack

    return Stack(
        "gpubox", "r", "rr", "b", "0.10.0", parameters={} if allowed is None else {"AllowedInstanceTypes": allowed}
    )


def _quota(t: str, ok: bool = True) -> dict:
    return {"quota_code": "L-X", "name": f"{t} for endpoint usage", "needed": 1, "available": int(ok), "ok": ok}


def test_the_cores_warning_suggests_the_cheapest_type_with_the_cores_from_the_catalog():
    """D4: the suggestion is the catalog's ml.g6.2xlarge (its real rate and code, read from instances.json); enabled
    when the stack allows it and its quota has room, else recommended, not enabled; one quota read, only then."""
    from gpubox import instances
    from gpubox.targets.sagemaker.plan_warnings import cores_warning

    usd, code = instances.rates("us-east-1")["ml.g6.2xlarge"], instances.load()["ml.g6.2xlarge"].quota_code
    reads = []

    def read(t: str) -> dict:
        reads.append(t)
        return _quota(t)

    kw = {"region": "us-east-1", "stack": _stack(None), "quota_of": read}
    w = cores_warning("ml.g6.xlarge", "vllm", 1, **kw)
    assert w is not None and "reserves 1 vCPU" in w["message"] and "has 2 and" in w["message"]
    assert (
        "isn't measured on ml.g6.2xlarge" in w["message"] and f"ml.g6.2xlarge (${usd}/h, quota: {code})" in w["message"]
    )
    assert w["recommended"]["quota_code"] == code and "recommended_not_enabled" not in w and reads == ["ml.g6.2xlarge"]
    assert "price_is_estimate" not in w["recommended"] and "estimate not confirmed" not in w["message"]
    # the stack leaves it out: the admin step, and no quota read
    reads.clear()
    w = cores_warning("ml.g6.xlarge", "vllm", 1, **{**kw, "stack": _stack("ml.g6.xlarge")})
    assert (
        w is not None
        and "Recommended, not enabled: ml.g6.2xlarge" in w["message"]
        and "AllowedInstanceTypes" in w["message"]
    )
    assert (
        w["recommended_not_enabled"] == {"type": "ml.g6.2xlarge", "usd_per_hour": usd, "quota_code": code} and not reads
    )
    # the stack allows it, the quota has none
    w = cores_warning("ml.g6.xlarge", "vllm", 1, **{**kw, "quota_of": lambda t: _quota(t, False)})
    assert w is not None and "Recommended, not enabled" in w["message"] and "quota has 0 free" in w["message"]

    # a failed read is advice that is left out, never a failed plan
    def denied(t: str) -> dict:
        raise ClientError({"Error": {"Code": "AccessDenied"}}, "GetServiceQuota")

    w = cores_warning("ml.g6.xlarge", "vllm", 1, **{**kw, "quota_of": denied})
    assert w is not None and "Recommended, not enabled" in w["message"] and "could not read its quota" in w["message"]
    # the row's cores decide, not vcpu // 2; other engines and types with enough cores get none
    assert (
        cores_warning("ml.g6.xlarge", "tei", 1, **kw) is None
        and cores_warning("ml.g6.2xlarge", "vllm", 3, **kw) is None
    )
    assert cores_warning("ml.c6i.xlarge", "ray", 2, **kw) is None
    none = _d(cores_warning("ml.g6.xlarge", "vllm", 1, **{**kw, "region": "nowhere"}))  # no offered type: no suggestion
    assert "Recommended" not in none["message"] and "Available" not in none["message"]
    assert (
        _d(cores_warning("ml.g5.xlarge", "vllm", 1, **kw))["recommended"]["type"] == "ml.g5.2xlarge"
    )  # the same GPU model


def test_the_cores_suggestion_has_none_where_no_type_has_the_cores():
    from gpubox.targets.sagemaker.plan_warnings import cores_suggestion

    assert cores_suggestion("ml.g6.xlarge", "us-east-1") == "ml.g6.2xlarge"
    assert cores_suggestion("ml.c6i.xlarge", "us-east-1") is None  # a CPU type: no GPU model


def test_measured_numbers_on_another_type_say_they_are_carried_over():
    from gpubox.targets.sagemaker.lifecycle import idle_tail_for
    from gpubox.targets.sagemaker.plan_warnings import rolling_warning, update_warning
    from gpubox.targets.sagemaker.target import availability
    from gpubox.targets.sagemaker.update import down_minutes

    assert idle_tail_for("ml.g6.xlarge") == IDLE_TAIL_GPU and idle_tail_for("ml.c6i.xlarge") == IDLE_TAIL_CPU
    g5 = _d(idle_tail_for("ml.g5.xlarge"))
    assert (
        g5["basis"] == "estimate, carried over from ml.g6.xlarge"
        and g5["to_zero_copies_s"] == IDLE_TAIL_GPU["to_zero_copies_s"]
    )
    assert _d(idle_tail_for("ml.m5.xlarge"))["basis"] == "estimate, carried over from ml.c6i.xlarge"
    assert "carried over" not in down_minutes(
        "vllm", "gpu", "ml.g6.xlarge"
    ) and "carried over from ml.g6.xlarge" in down_minutes("vllm", "gpu", "ml.g5.xlarge")
    assert "carried_over_from" not in availability("vllm", "gpu", instance="ml.g6.xlarge")
    assert availability("vllm", "gpu", instance="ml.g5.xlarge")["carried_over_from"] == "ml.g6.xlarge"
    recreate = [{"kind": "inference-component", "action": "delete"}]
    assert (
        "carried over from ml.g6.xlarge"
        in _d(update_warning(recreate, "vllm", "gpu", instance="ml.g6.2xlarge"))["message"]
    )
    rolling = {
        "instance": "ml.g5.xlarge",
        "max_copies": 1,
        "extra_min": 24,
        "extra_usd": 1,
        "fail_min": 30,
        "fail_usd": 2,
    }
    assert "carried over from ml.g6.xlarge" in rolling_warning(rolling, "gpu")["message"]
    assert "carried over" not in rolling_warning({**rolling, "instance": "ml.g6.xlarge"}, "gpu")["message"]
    card = idle_line({"command": "deploy", "idle_tail": g5, "resources": []})
    assert card is not None and card.endswith("(estimate, carried over from ml.g6.xlarge)")
    for doc in ({"command": "stop"}, {"command": "idle", "resources": []}):
        assert "carried over from ml.g6.xlarge" in str(idle_line({**doc, "idle_tail": g5}))
    assert "carried over" not in str(idle_line({"command": "deploy", "idle_tail": IDLE_TAIL_GPU, "resources": []}))
    scale = [
        x
        for x in EngineCard.of(
            {"engine": {**TEI_DOC["engine"], "availability": availability("vllm", "gpu", instance="ml.g5.xlarge")}}
        ).lines()
        if x.startswith(("scale:", "update:"))
    ]
    assert len(scale) == 2 and all(x.count("carried over from ml.g6.xlarge") == 1 for x in scale)


def test_a_deploy_that_moves_its_weights_adds_their_minutes_and_says_it_is_an_estimate():
    """Trial fixes (c), 2026-10-23: the plan said about 15 min and the deploy took 44.5: 29.4 staging about 144 GB,
    5.9 copying them into the model's prefix (the bundle phase), then the start. A phase reused adds nothing; on the
    live endpoint the start is the new copy's (update_down_min), not a cold start; small weights read in MB."""
    from gpubox.targets.sagemaker.target import availability
    from gpubox.targets.sagemaker.update import COPY_BYTES_PER_S, STAGE_BYTES_PER_S, UPDATE_DOWN_MIN, cold_start_min

    h3, p4d = 144 * 10**9, "ml.p4d.24xlarge"
    assert (round(h3 / STAGE_BYTES_PER_S / 60, 1), round(h3 / COPY_BYTES_PER_S / 60, 1)) == (29.3, 6.0)  # the run's
    # the starts come from the source (each measured, then rounded up to a 5-minute mark), never re-typed here
    cold, down = cold_start_min("ray", "gpu"), UPDATE_DOWN_MIN["ray", "gpu"]
    a = availability("ray", "gpu", instance=p4d, stage_bytes=h3, copy_bytes=h3)
    assert (a["stage_min"], a["copy_min"], a["start"], a["deploy_min"]) == (30, 6, "cold", 36 + cold)
    assert "deploy_min" not in availability("ray", "gpu", instance=p4d)

    def scale(a: dict) -> str:  # the time line (trial 2026-11-03: its own line, out of the scale line)
        lines = EngineCard.of({"engine": {**TEI_DOC["engine"], "availability": a}}).lines()
        return next((x for x in lines if x.startswith("time:")), "")

    assert scale(a) == (
        f"time:     this deploy takes about {36 + cold} min, an estimate: about 30 min to stage 144.0 GB of weights, "
        f"about 6 min to copy them into the model's own prefix, then a cold start of about {cold} min (an "
        "estimate, carried over from ml.g6.xlarge)"
    )
    code = scale(availability("ray", "gpu", instance=p4d, copy_bytes=h3, endpoint_up=True))  # new code, weights kept
    assert code.endswith(
        f"this deploy takes about {6 + down} min, an estimate: about 6 min to copy 144.0 GB of weights into the "
        f"model's own prefix, then the new copy's start, about {down} min (an estimate, carried over from "
        "ml.g6.xlarge)"
    )
    cpu_cold = cold_start_min("tei", "cpu")
    small = scale(availability("tei", "cpu", instance="ml.c6i.xlarge", stage_bytes=30 * 10**6))
    assert small.endswith(
        f"this deploy takes about {1 + cpu_cold} min, an estimate: about 1 min to stage 30 MB of weights, then a "
        f"cold start of about {cpu_cold} min"
    )
    reused = availability("ray", "gpu", instance=p4d)
    assert scale(reused) == ""
    assert any(
        x.endswith("; a cold start takes about 15 min (an estimate, carried over from ml.g6.xlarge)")
        for x in EngineCard.of({"engine": {**TEI_DOC["engine"], "availability": reused}}).lines()
    )


def test_a_pair_gpubox_has_not_run_gets_the_not_run_line_and_a_run_one_does_not():
    from gpubox.engines import images
    from gpubox.targets.sagemaker.plan_warnings import not_run_warnings

    vllm = images.engine("vllm")
    (w,) = not_run_warnings(vllm, "ml.g5.xlarge")
    assert w["code"] == "engine-not-run" and w["message"] == (
        "gpubox has not run vllm on g5; inference components are untested there"
    )
    assert (
        not_run_warnings(vllm, "ml.g6.xlarge") == []
        and not_run_warnings(images.engine("ray-cuda"), "ml.g5.xlarge") == []
    )
    own = images.Engine("image", "u", "t", "gpu", None, family="image")
    assert not_run_warnings(own, "ml.g5.xlarge") == []  # an own image has no run to claim


def test_the_cores_penalty_cites_spike_vs_numbers():
    from pathlib import Path

    from gpubox.targets.sagemaker.plan_warnings import V_DECODE

    v = json.loads((Path(__file__).resolve().parents[2] / "docs/spikes/te/v.json").read_text(encoding="utf-8"))
    measured = {1: v["a"]["decode"]["c8_tok_s"], 3: v["a2"]["decode"]["c8_tok_s"]}
    # V_DECODE carries each measurement as a round figure (human, 2026-11-23), never the raw tok/s: a whole 10 within
    # 2% of what spike V measured, so the warning still cites that spike
    assert all(V_DECODE[k] % 10 == 0 and abs(V_DECODE[k] - raw) / raw < 0.02 for k, raw in measured.items()), measured
    assert sorted(V_DECODE) == sorted(measured)


def test_an_update_over_a_live_ic_is_a_downtime_and_availability_is_d3():
    """R11: one warning for one fact. A plan that recreates a live IC (its delete is in the requests) says the
    family's measured downtime and that a failed start doesn't roll back; D3's one copy, one instance."""
    from gpubox.targets.sagemaker.plan_warnings import update_warning
    from gpubox.targets.sagemaker.target import availability
    from gpubox.targets.sagemaker.update import UPDATE_DOWN_MIN, cold_start_min

    recreate = [
        {"kind": "inference-component", "action": "delete"},
        {"kind": "inference-component", "action": "create"},
    ]
    w = update_warning(recreate, "vllm", "gpu")
    # every downtime below is the source's own figure (the measured IC start, rounded up to a 5-minute mark)
    assert (
        w is not None
        and w["code"] == "update-downtime"
        and f"about {UPDATE_DOWN_MIN['vllm', 'gpu']} min" in w["message"]
        and "rollback" in w["message"]
    )
    assert update_warning([{"kind": "inference-component", "action": "create"}], "vllm", "gpu") is None
    # Task 10 review I4: by engine and accelerator, from measured IC starts; TEI on CPU is an estimate, said so
    tei_gpu = update_warning(recreate, "tei", "gpu")
    assert tei_gpu is not None and f"about {UPDATE_DOWN_MIN['tei', 'gpu']} min while" in tei_gpu["message"]
    tei_cpu = update_warning(recreate, "tei", "cpu")
    cpu_down = UPDATE_DOWN_MIN["tei", "cpu"]
    assert tei_cpu is not None and f"about {cpu_down} min (an estimate) while" in tei_cpu["message"]
    assert availability("tei", "cpu") == {
        "copies": 1,
        "instances": 1,
        "scale_to_zero": True,
        "cold_start_min": cold_start_min("tei", "cpu"),
        "update_down_min": cpu_down,
        "update_down_estimate": True,
    }
    tei_gpu_doc = availability("tei", "gpu")
    assert tei_gpu_doc["update_down_min"] == UPDATE_DOWN_MIN["tei", "gpu"]
    assert "update_down_estimate" not in tei_gpu_doc
    assert availability("ray", "gpu")["update_down_min"] == UPDATE_DOWN_MIN["ray", "gpu"]
    assert availability("vllm", "gpu")["update_down_min"] == UPDATE_DOWN_MIN["vllm", "gpu"]


def test_an_endpoint_replace_is_a_downtime_whatever_the_update_mode():
    """d1: a plan that deletes the endpoint (render._reconcile's replace) says the cold start and no rollback, ahead of
    the zero-copies words and an update in place."""
    from gpubox.targets.sagemaker.plan_warnings import update_warning
    from gpubox.targets.sagemaker.update import cold_start_min
    from tests.unit.test_rolling_render import facts, mode, serving, surged

    replace = [{"kind": "inference-component", "action": "delete"}, {"kind": "endpoint", "action": "delete"}]
    cpu = update_warning(replace, "ray", "cpu")
    assert cpu is not None and cpu["code"] == "update-downtime"
    # the cold start as the source carries it (measured, then rounded up to a 5-minute mark)
    assert "replaces the endpoint" in cpu["message"] and f"about {cold_start_min('ray', 'cpu')} min" in cpu["message"]
    assert (
        "no rollback" in cpu["message"]
        and "later updates on the new endpoint go as the update line says" in cpu["message"]
    )
    gpu = update_warning(replace, "ray", "gpu")
    assert gpu is not None and f"about {cold_start_min('ray', 'gpu')} min" in gpu["message"]
    assert update_warning(replace, "ray", "cpu", update={"mode": "recreate", "reason": "zero-copies"}) == cpu
    assert update_warning(replace, "ray", "cpu", update=facts(mode(serving(surged())))) == cpu


def test_the_update_downtimes_are_the_measured_ic_starts():
    """Task 10 review I4: an update recreates the IC, so its downtime is one IC start: spike V's TEI CUDA start
    (v.json c.ic_s, 290.1 s), M0 (a)'s Ray CPU (198.5 s) and M0 (e)'s Ray CUDA (198.4 s), rounded up to whole minutes.
    vLLM's is the v2.7 T2's median swap, from the deploy's start to its smoke's 200 (vllm-update.json, 704.2 s): the
    IC start alone (M0 (j), 381.4 s) left out the old IC's delete. SGLang's is the p4d T2's slower leg's start
    (sglang.json, video 730.2 s); none of them is said as an estimate."""
    import math
    from pathlib import Path

    from gpubox.targets.sagemaker.update import UPDATE_DOWN_ESTIMATED, UPDATE_DOWN_MIN

    root = Path(__file__).resolve().parents[2] / "docs/spikes"
    v = json.loads((root / "te/v.json").read_text(encoding="utf-8"))
    m0 = {k: json.loads((root / f"m0/{k}.json").read_text(encoding="utf-8")) for k in ("a", "e")}
    vllm = json.loads((root / "te/vllm-update.json").read_text(encoding="utf-8"))["median_deploy_s"]
    sglang = json.loads((root / "te/sglang.json").read_text(encoding="utf-8"))
    measured = {
        ("tei", "gpu"): v["c"]["ic_s"],
        ("vllm", "gpu"): vllm,
        ("ray", "cpu"): m0["a"]["ic_s"],
        ("ray", "gpu"): m0["e"]["ic_s"],
        ("sglang", "gpu"): max(sglang[leg]["start_s"] for leg in ("video", "image")),
    }
    for key, seconds in measured.items():
        assert UPDATE_DOWN_MIN[key] >= math.ceil(seconds / 60), key
        assert key not in UPDATE_DOWN_ESTIMATED, key


def test_engine_deployments_are_isolated_and_ray_apps_that_install_or_run_their_own_code_are_not(tmp_path):
    from gpubox.targets.prepare import isolated_for

    def s(engine, task):
        return Selection(task, engine, "cpu", "r", "t")

    assert isolated_for(s("tei", "embeddings"), tmp_path, cfg()) and isolated_for(s("vllm", "chat"), tmp_path, cfg())
    assert isolated_for(s("ray", "token-classification"), tmp_path, cfg())
    assert not isolated_for(s("ray", "custom"), tmp_path, cfg())
    (tmp_path / "app" / "code").mkdir(parents=True)
    # final review S4: a requirements.txt that lists nothing (comments and blank lines, as the skeleton's) installs
    # nothing, so the app keeps its isolation
    (tmp_path / "app" / "code" / "requirements.txt").write_text("# the packages it imports\n\n   # pinned\n")
    assert isolated_for(s("ray", "token-classification"), tmp_path, cfg())
    (tmp_path / "app" / "code" / "requirements.txt").write_text("# a comment\nx\n")
    assert not isolated_for(s("ray", "token-classification"), tmp_path, cfg())
    # merge review init-2: read no-follow (safe_read): a code/ folder reached through a link can't be read so, and
    # counts as listing a package (the network stays, and the bundle refuses the link)
    other = tmp_path / "other"
    other.mkdir()
    (other / "requirements.txt").write_text("# nothing\n")
    linked = tmp_path / "linked"
    (linked / "app").mkdir(parents=True)
    (linked / "app" / "code").symlink_to(other)
    assert not isolated_for(s("ray", "token-classification"), linked, cfg())


def test_vllm_reaches_its_always_on_routes_by_route():
    """R36 and R60 (D2): any principal with sagemaker:InvokeEndpoint reaches vLLM's other registered routes by
    route=, /metrics among them; plan names them, read from vllm.json (never the env- or flag-gated ones gpubox never
    sets). gpubox ui's /r/ and gpubox invoke send only the contract's routes."""
    from gpubox.targets.sagemaker.target import reachable_routes

    chat = CAT.contract("chat", "vllm", deployment=DEP, models=(DEP,))
    got = reachable_routes(chat, "")
    assert "/metrics" in got and "/scale_elastic_ep" in got and "/v1/chat/completions/batch" in got
    assert "/v1/chat/completions" not in got and "/invocations" not in got  # the contract's, and the entry itself
    assert "/sleep" not in got and "/v1/load_lora_adapter" not in got and "/start_profile" not in got  # gated off
    emb = reachable_routes(CAT.contract("embeddings", "vllm", deployment=DEP, models=(DEP,)), "pooling")
    assert "/v2/embed" in emb and "/scale_elastic_ep" not in emb and "/metrics" in emb
    assert reachable_routes(CAT.contract("embeddings", "tei", deployment=DEP), "") == []
    assert set(got) <= {r["path"] for r in engines.VllmCaps.load().routes} | {"/metrics"}


def test_the_d2_gate_passed_on_spike_vs_evidence():
    """R35 and R59: the vLLM preset ships only if spike V's always-on calls changed no cost or serving state and
    leaked no data: every call answered or refused, chat answered after them, no restart, nothing foreign; /v2/embed
    is accepted on the source evidence (R59)."""
    from pathlib import Path

    v = json.loads((Path(__file__).resolve().parents[2] / "docs/spikes/te/v.json").read_text(encoding="utf-8"))
    for group in ("generate", "pooling"):
        seen = v["always_on"][group]
        assert seen["chat_after"]["status"] == 200 and seen["before"] == seen["after"]
        assert all(not c["foreign"] for calls in seen["calls"].values() for c in calls)
    assert v["always_on"]["generate_verdict"]["pass"] is True
    assert v["always_on"]["pooling_verdict"]["unvetted"] == ["/v2/embed"]  # R59 accepts it


def test_the_engine_render_sizes_vllm_from_the_loaded_config_and_writes_dtype_once():
    from gpubox.engines.planners import engine_render

    sel = Selection("chat", "vllm", "gpu", "r", "t")
    out = engine_render(
        sel, cfg(engine_args={"max_num_seqs": 8}), files(LLM), instance="ml.g6.xlarge", weights_bytes=1_503_300_328
    )
    assert out.engine.family == "vllm" and out.isolated and out.size is not None and out.max_new_tokens
    assert out.env["SM_VLLM_MAX_MODEL_LEN"] == "8192" and out.env["SM_VLLM_MAX_NUM_SEQS"] == "8"
    assert "SM_VLLM_DTYPE" not in out.env and out.ic == render.gpu_ic("ml.g6.xlarge", 1)
    assert out.startup_s == render.STARTUP_BY_ENGINE["vllm"] and 1 <= out.target <= 8
    fp32 = engine_render(
        sel, cfg(), files({**LLM, "torch_dtype": "float32"}), instance="ml.g6.xlarge", weights_bytes=3_000_000_000
    )
    assert fp32.env["SM_VLLM_DTYPE"] == "float32"  # fp32 stays fp32
    capped = engine_render(
        sel, cfg(engine_args={"max_model_len": 4096}), files(LLM), instance="ml.g6.xlarge", weights_bytes=1_503_300_328
    )
    assert capped.env["SM_VLLM_MAX_MODEL_LEN"] == "4096"  # the user's cap sizes it
    mx = engine_render(
        sel,
        cfg(),
        files({**LLM, "torch_dtype": "float16", "quantization_config": {"quant_method": "mxfp4"}}),
        instance="ml.g6.xlarge",
        weights_bytes=1_000_000_000,
    )
    assert mx.env["SM_VLLM_DTYPE"] == "bfloat16"  # mxfp4's one dtype, not the config's float16
    pool = engine_render(
        Selection("embeddings", "vllm", "gpu", "r", "t", runner="pooling"),
        cfg(),
        files(LLM),
        instance="ml.g6.xlarge",
        weights_bytes=1_503_300_328,
    )
    assert pool.max_new_tokens is None and "SM_VLLM_OVERRIDE_GENERATION_CONFIG" not in pool.env


@pytest.mark.parametrize("instance", ["ml.g6.xlarge", "ml.p4d.24xlarge"])
def test_gpubox_plans_the_stream_t2s_long_context_and_its_kv_cache_holds_the_queued_prompts(instance):
    """Task 11 fix round 3 (re-review 2, I1): the vLLM T2's chat phase (test_t2_vllm.py, which took in Task 11's
    stream T2) deploys this model (LLM: Qwen3-0.6B's fields) on
    ml.g6.xlarge with init's reasoning parser and [engine_args] max_model_len STREAM_CONTEXT, so that its long
    prompts keep vLLM in prefill for seconds. gpubox's own plan takes that offline: it is under the model's 40960,
    the KV estimate holds it (nothing lowered), and the plan's engine section shows it, not the 8192 default cap. The
    KV cache also holds the hang-up request and the STREAM_AHEAD prompts it queues behind, all at once, so vLLM never
    preempts one of them. That needs 4 x 26214 tokens x 114688 bytes = 12.0 GB of the cache's ~162000 tokens
    (18.6 GB). On the A100 type (GPUBOX_AWS_LLM_INSTANCE, 2026-10-15) prefill runs about 2.6 times faster, so the
    T2 queues stream_ahead("A100") = 8 prompts to keep the same window: 9 x 26214 tokens (27.1 GB) of one A100's
    cache, on the one GPU the copy reserves (its app pins gpus = 1: the layout picker would spread it over all 8)."""
    from gpubox import instances
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker import render
    from gpubox.targets.sagemaker.target import engine_doc
    from tests.harness.helpers import STREAM_AHEAD, STREAM_CONTEXT, STREAM_PROMPT_TOKENS, stream_ahead

    sel = Selection("chat", "vllm", "gpu", "r", "t")
    args = {"reasoning_parser": "qwen3", "max_model_len": STREAM_CONTEXT}
    out = engine_render(sel, cfg(engine_args=args, gpus=1), files(LLM), instance=instance, weights_bytes=1_503_300_328)
    doc = engine_doc(out, sel)
    assert doc["max_model_len"] == STREAM_CONTEXT == 32768 and out.env["SM_VLLM_MAX_MODEL_LEN"] == "32768"
    assert out.size is not None and not any("lowered" in n for n in out.size.notes), out.size
    assert out.size.kv_per_token == 28 * 8 * 128 * 2 * 2 == 114688  # layers x KV heads x head_dim x (K, V) x bf16
    ahead = stream_ahead((instances.load()[instance].gpu or {})["model"])
    assert ahead == (STREAM_AHEAD if instance == "ml.g6.xlarge" else 8)
    assert doc["kv_tokens"] >= (ahead + 1) * STREAM_PROMPT_TOKENS, doc["kv_tokens"]
    assert out.ic == render.gpu_ic(instance, 1)  # one reserved, no tensor parallel


def test_teis_cpu_queue_is_sized_on_the_float32_it_runs():
    """Task 16 review I1: TEI's CPU image runs float32, so its batch and in-flight cap (engine_env.tei_sizes, a rate
    that scales inversely with the weights) come from the CPU run bytes (sizing.cpu_bytes) on a CPU type; on a GPU
    type, from the staged bytes it was given."""
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker.engine_env import tei_sizes

    sel = Selection("embeddings", "tei", "cpu", "r", "t", pooling="cls")
    half = engine_render(
        sel, cfg(), files(ENCODER), instance="ml.c6i.xlarge", weights_bytes=300_000_000, cpu_size=600_000_000
    )
    want = tei_sizes(600_000_000, "cpu")
    assert (int(half.env["MAX_CLIENT_BATCH_SIZE"]), int(half.env["MAX_CONCURRENT_REQUESTS"])) == want
    assert want != tei_sizes(300_000_000, "cpu")
    gpu = engine_render(
        replace(sel, accelerator="gpu"),
        cfg(),
        files(ENCODER),
        instance="ml.g6.xlarge",
        weights_bytes=6_000_000_000,
        cpu_size=12_000_000_000,
    )
    assert int(gpu.env["MAX_CONCURRENT_REQUESTS"]) == tei_sizes(6_000_000_000, "gpu")[1]
    assert tei_sizes(6_000_000_000, "gpu") != tei_sizes(12_000_000_000, "gpu")


def test_the_engine_render_of_tei_and_ray(tmp_path):
    from gpubox.engines.planners import engine_render

    tei = engine_render(
        Selection("embeddings", "tei", "cpu", "r", "t", pooling="cls"),
        cfg(),
        files(ENCODER),
        instance="ml.c6i.xlarge",
        weights_bytes=133_000_000,
    )
    assert tei.env["POOLING"] == "cls" and "DTYPE" not in tei.env and tei.size is None and tei.target == 12.0
    assert tei.ic is None and tei.startup_s == render.STARTUP_BY_ENGINE["tei"] and tei.isolated
    gpu = engine_render(
        Selection("embeddings", "tei", "gpu", "r", "t", pooling="cls"),
        cfg(),
        files({**ENCODER, "torch_dtype": "float16"}),
        instance="ml.g6.xlarge",
        weights_bytes=1,
    )
    assert gpu.env["DTYPE"] == "float16" and gpu.engine.key == "tei-cuda"
    ray = engine_render(
        Selection("custom", "ray", "cpu", "r", "t"),
        cfg(),
        files({}),
        instance="ml.c6i.xlarge",
        weights_bytes=1,
        where=tmp_path,
    )
    # PS4 (Task 15): the custom app answers one call at a time, at the scaling target 2
    assert (ray.env, ray.args, ray.target, ray.isolated, ray.engine.key) == (
        {"GPUBOX_BATCH": "1"},
        {},
        2.0,
        False,
        "ray-cpu",
    )


def test_the_plan_contract_is_the_catalogs_with_its_limits():
    from gpubox.targets.prepare import plan_contract

    tei = plan_contract(
        Selection("embeddings", "tei", "cpu", "r", "t"), cfg(), files(ENCODER), {"MAX_CLIENT_BATCH_SIZE": "12"}, {}
    )
    assert (tei.engine, tei.primary.limits["max_client_batch_size"], tei.models) == ("tei", 12, ())
    chat = plan_contract(Selection("chat", "vllm", "gpu", "r", "t"), cfg(), files(LLM), {}, {})
    assert chat.models == (DEP, "org/m")
    asr = plan_contract(Selection("automatic-speech-recognition", "ray", "cpu", "r", "t"), cfg(), files({}), {}, {})
    assert {r.limits.get("max_audio_seconds") for r in asr.routes} == {60}  # a seq2seq speech decoder on 2 vCPU
    own = plan_contract(
        Selection("custom", "ray", "cpu", "r", "t"),
        cfg(invoke=InvokeConfig(routes=("/extract",))),
        files({}),
        {},
        {"custom_attributes": "route=/score"},
    )
    assert own.paths() == ["/predict", "/extract", "/score"]  # declared, then the smoke's own
    bad = plan_contract(
        Selection("custom", "ray", "cpu", "r", "t"), cfg(), files({}), {}, {"custom_attributes": "route=/a//b"}
    )
    assert bad.paths() == ["/predict"]  # a route gpubox can't send isn't added (smoke_checks refuses it)


def test_the_plan_warnings(gpubox_home):
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker.plan_warnings import plan_warnings

    sel = Selection("chat", "vllm", "gpu", "r", "t", warnings=({"code": "reasoning-max-len", "message": "m"},))
    eng = engine_render(sel, cfg(), files(LLM), instance="ml.g6.xlarge", weights_bytes=1_503_300_328)
    contract = catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP, "org/m"))
    risky = {"kv_cache_dtype": "fp8"}
    assert eng.size is not None
    got = plan_warnings(
        DEP,
        sel,
        replace(eng, size=replace(eng.size, notes=("lowered",))),
        "ml.g6.xlarge",
        [],
        contract,
        risky,
        region="us-east-1",
        goal="balanced",
    )
    codes = [w["code"] for w in got]
    assert codes == ["reasoning-max-len", "vllm-max-model-len", "quality-risk"]
    assert got[-1]["message"] == "accepted unevaluated: kv_cache_dtype=fp8"


def test_finish_makes_the_deploy_plan_from_its_requests(gpubox_home, tmp_path):
    """plan_deploy's step after its AWS reads, on a TEI render's requests (the render tests' placeholder bucket and
    role): lint and validation, the contract with TEI's batch limit, the smoke checks, the warnings, the engine and
    selection docs, no bundle so nothing excluded (R7)."""
    import base64

    from gpubox.config import UserConfig
    from gpubox.engines.planners import engine_render
    from gpubox.targets.base import PlanContext
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker.target import Picked, finish
    from tests.unit.test_render_engines import engine_inputs

    sel = Selection("embeddings", "tei", "cpu", "why", "tag", pooling="cls")
    app, repo = cfg(), files(ENCODER)
    eng = engine_render(sel, app, repo, instance="ml.c6i.xlarge", weights_bytes=133_000_000)
    reqs = render.deploy_requests(
        engine_inputs("tei", "ml.c6i.xlarge", env=eng.env, ic=eng.ic, startup_s=eng.startup_s, target=eng.target)
    )
    smoke = {"body_base64": base64.b64encode(CAT.filled("embed.json")).decode(), "content_type": "application/json"}
    p = DeployPrepared(sel, repo, tmp_path, smoke, None, [("config.json", 1)], 1)
    ctx = PlanContext("deploy", app, UserConfig(), "us-east-1", None)
    plan = finish(ctx, p, eng, reqs, {"region": "us-east-1"}, Picked("ml.c6i.xlarge", unreadable=2))
    assert plan.contract is not None and plan.engine is not None and plan.selection is not None
    assert plan.contract["routes"][0]["limits"]["max_client_batch_size"] == int(eng.env["MAX_CLIENT_BATCH_SIZE"])
    codes = [w["code"] for w in plan.warnings]
    assert codes == ["usage-unknown"] and plan.excluded == [] and plan.quality_risk == ()
    assert (plan.engine["family"], plan.selection["pooling"], plan.instance_type) == ("tei", "cls", "ml.c6i.xlarge")
    with pytest.raises(GpuboxError) as refused:  # the empty example lacks what TEI's embed route needs
        finish(ctx, replace(p, smoke={**smoke, "body_base64": ""}), eng, reqs, {}, Picked("ml.c6i.xlarge"))
    assert refused.value.code == "smoke-shape"


def test_finish_carries_the_extra_warnings_plan_deploy_passes(gpubox_home, tmp_path):
    """Task 17: an account quota gpubox couldn't read is a warning on the plan (preflight.account_checks_or_skip),
    passed to finish as extra_warnings and shown on the card."""
    import base64

    from gpubox.config import UserConfig
    from gpubox.engines.planners import engine_render
    from gpubox.targets.base import PlanContext
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker import preflight
    from gpubox.targets.sagemaker.target import Picked, finish
    from tests.unit.test_render_engines import engine_inputs

    sel = Selection("embeddings", "tei", "cpu", "why", "tag", pooling="cls")
    app, repo = cfg(), files(ENCODER)
    eng = engine_render(sel, app, repo, instance="ml.c6i.xlarge", weights_bytes=133_000_000)
    reqs = render.deploy_requests(
        engine_inputs("tei", "ml.c6i.xlarge", env=eng.env, ic=eng.ic, startup_s=eng.startup_s, target=eng.target)
    )
    smoke = {"body_base64": base64.b64encode(CAT.filled("embed.json")).decode(), "content_type": "application/json"}
    p = DeployPrepared(sel, repo, tmp_path, smoke, None, [("config.json", 1)], 1)
    ctx = PlanContext("deploy", app, UserConfig(), "us-east-1", None)
    checks, skipped = preflight.account_checks_or_skip(
        "us-east-1", {"instances_across_endpoints": 20.0, "instances_per_endpoint": None}, 0, needed=1
    )
    plan = finish(
        ctx, p, eng, reqs, {"region": "us-east-1"}, Picked("ml.c6i.xlarge", checks, 0, extra_warnings=skipped)
    )
    assert [w["code"] for w in plan.warnings] == ["quota-unread"]
    assert "L-ED8DEE9B" in plan.warnings[0]["message"] and len(plan.quota_checks) == 1


def test_a_plan_on_the_8_gpu_type_fills_the_instance_so_nothing_sits_idle(gpubox_home, tmp_path):
    """Fix round 2, N-3, after fill the node: through plan_deploy's own step after its AWS reads (finish, then
    plan_warnings), a TEI plan on the 8-GPU type runs 8 one-GPU copies on it, so it carries no instance-billed-whole
    (no GPU sits idle) and says 8 copies; nor does the same plan on ml.g6.xlarge. Neither carries
    instance-named-only, which is gone (decision B): plan refuses a type the stack leaves out (allowed_by_stack)."""
    import base64

    from gpubox.config import UserConfig
    from gpubox.engines.planners import engine_render
    from gpubox.targets.base import PlanContext
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker.target import Picked, finish
    from tests.unit.test_render_engines import engine_inputs

    sel = Selection("embeddings", "tei", "gpu", "why", "tag", pooling="cls")
    app, repo = cfg(), files(ENCODER)
    smoke = {"body_base64": base64.b64encode(CAT.filled("embed.json")).decode(), "content_type": "application/json"}
    p = DeployPrepared(sel, repo, tmp_path, smoke, None, [("config.json", 1)], 1)
    ctx = PlanContext("deploy", app, UserConfig(), "us-east-1", None)
    codes, plans = {}, {}
    for instance in ("ml.p4d.24xlarge", "ml.g6.xlarge"):
        eng = engine_render(sel, app, repo, instance=instance, weights_bytes=133_000_000)
        reqs = render.deploy_requests(
            engine_inputs("tei", instance, env=eng.env, ic=eng.ic, startup_s=eng.startup_s, target=eng.target)
        )
        plan = finish(ctx, p, eng, reqs, {"region": "us-east-1"}, Picked(instance))
        codes[instance], plans[instance] = [w["code"] for w in plan.warnings], plan
    assert not any("instance-billed-whole" in c for c in codes.values()), codes
    big = plans["ml.p4d.24xlarge"]
    assert big.per_instance == 8 and big.engine["availability"]["copies"] == 8, big.engine["availability"]
    assert plans["ml.g6.xlarge"].per_instance == 1
    assert not any("instance-named-only" in c for c in codes.values()), codes


def test_a_risk_select_accepted_is_the_plans_quality_risk(gpubox_home, tmp_path):
    """Task 10 review I1: TEI's pooling override, accepted in select, is recorded (quality_risk, hashed), warned and
    printed at consent; the approved plan's re-render (accept=bool(quality_risk)) selects the same."""
    import base64

    from gpubox.config import UserConfig
    from gpubox.engines.planners import engine_render
    from gpubox.targets.base import PlanContext
    from gpubox.targets.prepare import DeployPrepared
    from gpubox.targets.sagemaker.target import Picked, finish
    from tests.unit.test_render_engines import engine_inputs

    sel = Selection("embeddings", "tei", "cpu", "why", "tag", pooling="mean", accepted_risks=("pooling=mean",))
    app, repo = cfg(engine_args={"pooling": "mean"}), files(ENCODER)
    eng = engine_render(sel, app, repo, instance="ml.c6i.xlarge", weights_bytes=133_000_000, accept_quality_risk=True)
    reqs = render.deploy_requests(
        engine_inputs("tei", "ml.c6i.xlarge", env=eng.env, ic=eng.ic, startup_s=eng.startup_s, target=eng.target)
    )
    smoke = {"body_base64": base64.b64encode(CAT.filled("embed.json")).decode(), "content_type": "application/json"}
    p = DeployPrepared(sel, repo, tmp_path, smoke, None, [("config.json", 1)], 1)
    ctx = PlanContext("deploy", app, UserConfig(), "us-east-1", None, accept_quality_risk=True)
    plan = finish(ctx, p, eng, reqs, {"region": "us-east-1"}, Picked("ml.c6i.xlarge"))
    assert plan.quality_risk == ("pooling=mean",)
    assert {"code": "quality-risk", "message": "accepted unevaluated: pooling=mean"} in plan.warnings
    doc = {**DOC, "quality_risk": list(plan.quality_risk)}
    assert any(x.startswith("quality:  accepted unevaluated: pooling=mean") for x in EngineCard.of(doc).lines())


def test_the_accepted_risk_is_in_the_hash_and_vllm_never_renders_on_a_cpu_type():
    """Task 10 review M13: consent approves the risk (quality_risk is hashed), and a vLLM selection on a CPU type is
    refused by the image lock (D5) before any env is rendered."""
    from gpubox.engines.planners import engine_render
    from gpubox.plan import plan_hash

    assert plan_hash({**DOC, "quality_risk": ["pooling=mean"]}) != plan_hash(DOC)
    with pytest.raises(GpuboxError) as cpu:
        engine_render(
            Selection("chat", "vllm", "gpu", "r", "t"), cfg(), files(LLM), instance="ml.c6i.xlarge", weights_bytes=1
        )
    assert cpu.value.code == "engine-needs-gpu"


def test_every_ray_plan_warns_of_its_copies_start_errors(gpubox_home):
    """R67: a Ray copy answers /ping about 85 s before its app has loaded (spike R), at the IC's start and at every
    wake alike, so the warning is structural: on for every Ray deployment, never for an engine's. It names the
    still-starting answer a caller may get (invoke.errors.STILL_STARTING, Task 14): both 424s spike R2 recorded,
    and what gpubox reports them as."""
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker.plan_warnings import plan_warnings

    ray = Selection("custom", "ray", "cpu", "r", "t")
    eng = engine_render(ray, cfg(), files({}), instance="ml.c6i.xlarge", weights_bytes=1)
    contract = CAT.contract("custom", "ray", deployment=DEP)
    got = {
        w["code"]: w["message"]
        for w in plan_warnings(DEP, ray, eng, "ml.c6i.xlarge", [], contract, {}, region="us-east-1", goal="balanced")
    }
    assert got["copy-start-errors"] == (
        "a Ray copy answers SageMaker's health check about 85 s before its app has loaded, so a request that reaches "
        "it while it starts (after a deploy, a zero-downtime update too: SageMaker moves the calls to the new copy "
        "once it passes that check, and at every wake from zero) can wait and then get the still-starting answer "
        "after about 60 s: InvokeEndpoint's 424 ModelError (SageMaker's container timeout, or the Ray "
        'adapter\'s 504 {"error": "Request timeout"}), which gpubox invoke and gpubox ui\'s /r/ report as timeout '
        '(504, "it is still loading"): retry it'
    )
    chat = Selection("chat", "vllm", "gpu", "r", "t")
    vllm = engine_render(chat, cfg(), files(LLM), instance="ml.g6.xlarge", weights_bytes=1_503_300_328)
    chat_contract = CAT.contract("chat", "vllm", deployment=DEP)
    codes = {
        w["code"]
        for w in plan_warnings(
            DEP, chat, vllm, "ml.g6.xlarge", [], chat_contract, {}, region="us-east-1", goal="balanced"
        )
    }
    assert "copy-start-errors" not in codes


def test_selection_and_engine_docs():
    from gpubox.engines.planners import engine_render
    from gpubox.targets.sagemaker.target import engine_doc, selection_doc
    from gpubox.targets.sagemaker.update import cold_start_min

    sel = Selection("embeddings", "tei", "cpu", "why", "tag", pooling="cls", prompts=("query",), notes=("n",))
    assert selection_doc(sel, "cost") == {
        "task": "embeddings",
        "task_reason": "tag",
        "engine_reason": "why",
        "goal": "cost",
        "pooling": "cls",
        "prompts": ["query"],
        "notes": ["n"],
    }
    tei = engine_render(sel, cfg(), files(ENCODER), instance="ml.c6i.xlarge", weights_bytes=133_000_000)
    doc = engine_doc(tei, sel)
    assert (doc["family"], doc["network"], doc["tei_batch"], doc["availability"]["cold_start_min"]) == (
        "tei",
        "isolated",
        32,
        cold_start_min("tei", "cpu"),  # the source's own figure: the measured start, rounded up to a 5-minute mark
    )
    assert doc["tei_input_tokens"] == 512  # F3: the length the batch and the in-flight cap are sized at
    assert "reachable" not in doc and "max_model_len" not in doc
    chat = Selection("chat", "vllm", "gpu", "r", "t")
    vllm = engine_doc(
        engine_render(chat, cfg(), files(LLM), instance="ml.g6.xlarge", weights_bytes=1_503_300_328),
        chat,
        CAT.contract("chat", "vllm", deployment=DEP),
    )
    assert vllm["max_model_len"] == 8192 and vllm["kv"] == "estimated" and "/metrics" in vllm["reachable"]
    vllm_render = engine_render(chat, cfg(), files(LLM), instance="ml.g6.xlarge", weights_bytes=1_503_300_328)
    assert vllm_render.size is not None
    fp8 = engine_render(
        chat,
        cfg(engine_args={"kv_cache_dtype": "fp8"}),
        files(LLM),
        instance="ml.g6.xlarge",
        weights_bytes=1_503_300_328,
        accept_quality_risk=True,
    )
    per = vllm_render.size.kv_per_token
    assert per is not None and fp8.size is not None and fp8.size.kv_per_token == per // 2  # F6
    # F9: a second weight variant staged beside the shards doesn't double the GPU weights: the Hub's count sizes them
    twice = engine_render(
        chat,
        cfg(),
        files(LLM),
        instance="ml.g6.xlarge",
        weights_bytes=2 * 1_503_300_328,
        params={"BF16": 1_503_300_328 // 2},
    )
    assert twice.size is not None and twice.size.gpu_weights_bytes == vllm_render.size.gpu_weights_bytes
    no_kv = replace(vllm_render.size, kv_per_token=None, kv_tokens=None, concurrency=None)
    assert engine_doc(replace(vllm_render, size=no_kv), chat)["kv"] == "unknown"
    # Task 10 review M2: a whole number of sequences is an int in the plan, so the TTY ("1") and the page ("1") agree
    one = engine_doc(replace(vllm_render, size=replace(vllm_render.size, concurrency=1.0)), chat)
    assert one["concurrency"] == 1 and isinstance(one["concurrency"], int)
    assert "1 full sequences at once" in " ".join(EngineCard.of({**DOC, "engine": {**DOC["engine"], **one}}).lines())


def test_the_scale_line_says_how_an_update_goes():
    """Task 17A: kept serving while a copy runs, with the surge instance's estimate; or down for the family's minutes
    with why; or, at 0 copies, replaced with nothing serving to take down (review R2-13)."""
    from gpubox.targets.sagemaker.update import UPDATE_REASONS

    base = {"copies": 1, "instances": 1, "scale_to_zero": True, "cold_start_min": 7, "update_down_min": 4}
    rolling = {**base, "update": "rolling", "update_extra_min": 16, "update_extra_usd": 0.05}
    assert card_text.update_clause(rolling) == (
        "an update keeps it serving while a copy runs (a second instance for about 16 min, about $0.05, an "
        "estimate): a new version that can't start leaves the current one serving, and one whose smoke fails is "
        "rolled back"
    )
    assert set(card_text.UPDATE_WHY) == set(UPDATE_REASONS)
    for reason, words in card_text.UPDATE_WHY.items():
        recreate = {**base, "update": "recreate", "update_reason": reason}
        down = f"an update takes it down for about 4 min and doesn't roll back ({words})"
        idle = f"an update replaces it in about 4 min and nothing serving goes down ({words}); it doesn't roll back"
        assert card_text.update_clause(recreate) == (idle if reason == "zero-copies" else down)
    assert card_text.update_clause(base) == "an update takes it down for about 4 min and doesn't roll back"  # pre-17A
    doc = {**DOC, "engine": {**DOC["engine"], "availability": rolling}}
    assert f"update:   {card_text.update_clause(rolling)}" in EngineCard.of(doc).lines()


@pytest.mark.parametrize(
    ("copies", "scale_to_zero", "words"),
    [
        (1, True, "one copy on one instance, scales to zero when idle: not highly available;"),
        (1, False, "one copy on one instance, never scales to zero: not highly available;"),
        (3, False, "up to 3 copies, one per instance, never scales to zero;"),
        (3, True, "up to 3 copies, one per instance, scales to zero when idle;"),
    ],
)
def test_the_scale_line_follows_the_copies_and_the_floor(copies, scale_to_zero, words):
    """Final review plan.0: the card's scale line reads target.availability (config.bounds: warm (1,1), fixed
    (max,max), auto (min,max)), so `auto` with min 1 and max 3 never reads as one copy that scales to zero."""
    a = {**DOC["engine"]["availability"], "copies": copies, "instances": copies, "scale_to_zero": scale_to_zero}
    doc = {**DOC, "engine": {**DOC["engine"], "availability": a}}
    scale = next(x for x in EngineCard.of(doc).lines() if x.startswith("scale:"))
    assert scale.startswith(f"scale:    {words} a cold start takes about 15 min"), scale


def test_the_card_says_how_a_multi_gpu_type_is_split():
    """Task 3: engine_doc's `layout` and the `layout:` line, from the picker's real answer on p4d (NVLink), the
    expert-parallel clause and the closest other splits; a one-GPU type has neither."""
    from gpubox.targets.sagemaker.target import engine_doc
    from tests.unit.test_layout import G6, P4D, dense, moe

    sel = Selection("chat", "vllm", "gpu", "r", "t")
    doc = engine_doc(dense(P4D), sel, instance=P4D)
    assert doc["layout"] == {
        "copies": 2,
        "gpus": 4,
        "ep": False,
        "link": "nvlink",
        "measured": True,
        "close": [{"copies": 1, "gpus": 8}],
        "why": doc["layout"]["why"],
    }
    lines = EngineCard.of({"engine": {**TEI_DOC["engine"], **doc, "family": "vllm"}}).lines()
    assert next(x for x in lines if x.startswith("layout:")) == (
        "layout:   2 copies x 4 GPUs: NVLink between GPUs: goal balanced's best split in the benchmark "
        "(ml.p4d.24xlarge, 2026-10-23); close: 1 copy x 8 GPUs (set gpus = 8)"
    )
    assert "layout" not in engine_doc(dense(G6), sel, instance=G6)
    assert not any(
        x.startswith("layout:")
        for x in EngineCard.of({"engine": {**TEI_DOC["engine"], **engine_doc(dense(G6), sel)}}).lines()
    )
    ep = engine_doc(moe(P4D, gpus=8), sel, instance=P4D)  # gpus = 8: the MoE runs expert parallel (the default is TP 2)
    ep_lines = EngineCard.of({"engine": {**TEI_DOC["engine"], **ep, "family": "vllm"}}).lines()
    assert ep["layout"]["ep"] and ep["layout"]["ep"] == any(
        ", expert parallel" in x for x in ep_lines if x.startswith("engine:")
    )
    two = {  # an unmeasured rule's tag, and at most 2 of the others
        **doc,
        "layout": {
            **doc["layout"],
            "measured": False,
            "close": [{"copies": 4, "gpus": 2}, {"copies": 8, "gpus": 1}, {"copies": 2, "gpus": 4}],
        },
    }
    line = next(x for x in EngineCard.of({"engine": {**TEI_DOC["engine"], **two}}).lines() if x.startswith("layout:"))
    assert line.endswith(
        "other, not measured: 4 copies x 2 GPUs (set gpus = 2); other, not measured: 8 copies x 1 GPU (set gpus = 1)"
    )


# ---- SGLang's card lines (plan Task 5): the engine, layout, placement and jobs lines, from engine_render's real
# layouts on the Hub-copied diffusion fixtures (tests/harness/helpers.py)

SG_VIDEO = Selection("text-to-video", "sglang", "gpu", "SGLang serves the repo's WanPipeline natively", "")
SG_IMAGE = Selection("text-to-image", "sglang", "gpu", "SGLang serves the repo's ZImagePipeline natively", "")
PLACEMENT_AUTO = (
    "placement: SGLang's auto mode keeps the DiT on the GPUs only when each GPU has at least the model's own minimum "
    "free (by default 45 GiB for images, 120 GiB for video; gpubox doesn't read the model's own); each GPU here has "
    "{} GiB in all; else it streams the DiT from host memory each step (slower). Other components move in when "
    'needed. [engine_args] performance_mode = "speed" keeps everything on the GPUs (a large job may then run out of '
    "memory)"
)
JOBS_LINE = (
    "jobs:     calls are jobs (gpubox invoke --job): submit answers at once, status and fetch read the result in 4 MiB "
    "parts; one instance at most; at most {} jobs waiting or running; gpubox sizes the weights, not a job's "
    "activations, so {} can run out of GPU memory, which fails the job or restarts the copy; a job dies when its copy "
    "stops, restarts or scales in, or the warm window ends"
)


def sglang_doc(eng, sel: Selection = SG_VIDEO, instance: str | None = "ml.p4d.24xlarge") -> dict:
    """A deploy plan's selection and engine docs for an sglang render (the sglang contract's routes)."""
    from gpubox.targets.sagemaker.target import engine_doc

    return {
        **DOC,
        "instance_type": instance,
        "contract": CAT.contract(sel.task, "sglang", deployment=DEP).to_dict(),
        "selection": {**DOC["selection"], "task": sel.task, "task_reason": "the Hub tag", "engine_reason": sel.reason},
        "engine": engine_doc(eng, sel, instance=instance),
    }


def by_label(doc: dict) -> dict[str, str]:
    return {x.partition(":")[0]: x for x in EngineCard.of(doc).lines()}


def test_the_card_says_how_sglang_runs_a_video_model():
    """I9, N3: the Wan2.2 fixture on p4d: one copy over the 8 GPUs, SGLang's own split, the weights on the GPUs, its
    auto mode's placement rule beside the A100's 40.0 GiB, and the jobs protocol's limits."""
    from tests.harness.helpers import wan22_render

    doc = sglang_doc(wan22_render())
    assert doc["engine"]["layout"] == {
        "copies": 1,
        "gpus": 8,
        "replicas": 1,
        "split": None,
        "fsdp": False,
        "fits": True,
        "streams": False,
        "mode": "auto",
        "link": "nvlink",
        "gpu_gib": 40.0,
        "why": "video: each job over every GPU of its replica",
    }
    assert doc["engine"]["jobs"] == {
        "max_instances": 1,
        "part_bytes": 4194304,
        "queue": 2,
        "keep_s": 3600,
        "output": "video",
    }
    lines = by_label(doc)
    assert lines["engine"] == (
        "engine:   sglang 0.5.22 on GPU (8 of the instance's 8 GPUs), network isolated (no "
        "egress); SGLang serves the repo's WanPipeline natively"
    )
    assert lines["layout"] == (
        "layout:   1 copy x 8 GPUs (NVLink): video: each job over every GPU of its replica; the "
        "weights fit on the GPUs (SGLang picks CFG parallel and Ulysses)"
    )
    assert lines["placement"] == PLACEMENT_AUTO.format("40.0")
    assert lines["jobs"] == JOBS_LINE.format(2, "a long or high-resolution video")
    # what gpubox approve prints, and the consent page's sections
    assert _on_the_card(doc) == EngineCard.of(doc).lines()


def test_the_card_says_how_sglang_splits_images_heads_and_fsdp(gpubox_home):
    from tests.harness.helpers import (
        WAN21,
        WAN22,
        WAN22_STAGED,
        ZIMAGE,
        ZIMAGE_STAGED,
        pipeline_files,
        sglang_render,
        wan22_render,
    )
    from tests.unit.test_sglang_layout import combined

    zim = parse({n for n, _ in ZIMAGE_STAGED}, pipeline_files(ZIMAGE))
    image = by_label(sglang_doc(sglang_render("text-to-image", "org/z", zim, ZIMAGE_STAGED), SG_IMAGE))
    assert image["layout"] == (
        "layout:   1 copy x 8 GPUs (NVLink): 8 replicas x 1 GPU: images: a replica on "
        "the fewest GPUs that hold it, replicas fill the instance; the weights fit on "
        "the GPUs"
    )
    assert image["jobs"] == JOBS_LINE.format(16, "a high-resolution image")
    twelve = parse({n for n, _ in WAN22_STAGED}, {**pipeline_files(WAN22), **pipeline_files(WAN21)})
    assert by_label(sglang_doc(wan22_render(files=twelve)))["layout"].endswith(
        "; Ulysses 4 x ring 2: the DiT's 12 heads don't split 8 ways; the weights fit on the GPUs"
    )
    assert by_label(sglang_doc(combined()))["layout"].endswith(
        "; FSDP shards the 72.0 GB DiT over the 8 GPUs, one replica; the weights fit on the GPUs (SGLang picks CFG "
        "parallel and Ulysses)"
    )
    assert by_label(sglang_doc(wan22_render(gpus=4)))["layout"].startswith(
        "layout:   1 copy x 8 GPUs (NVLink): 2 replicas x 4 GPUs: video: each job over every GPU of its replica; "
    )


def test_the_card_says_when_sglang_offloads_the_weights(gpubox_home):
    """The offload clause (sglang-offload), on the one-GPU L40S type: no link, no replicas, and each GPU's 44.7 GiB
    (N3); over several GPUs, SGLang's own split is said after it. Streaming layer by layer and moving whole
    components are told apart, as the sglang-offload warning does."""
    from tests.harness.helpers import wan22_render
    from tests.unit.test_sglang_layout import STREAMED, combined

    doc = sglang_doc(combined("ml.g6e.8xlarge", engine_args=STREAMED), instance="ml.g6e.8xlarge")
    lines = by_label(doc)
    assert "gpus" not in doc["engine"] and lines["engine"].startswith("engine:   sglang 0.5.22 on GPU, network")
    assert lines["layout"] == (
        "layout:   1 copy x 1 GPU: video: each job over every GPU of its replica; the weights "
        "don't fit on the GPUs: SGLang streams the DiT from host memory layer by layer (sglang-offload)"
    )
    assert lines["placement"] == PLACEMENT_AUTO.format("44.7")
    eng = wan22_render()
    spilled = sglang_doc(replace(eng, sglang=replace(eng.sglang, fits=False)))
    assert by_label(spilled)["layout"].endswith(
        "SGLang keeps them in host memory and moves each component onto the GPUs as it runs (sglang-offload); "
        "SGLang picks CFG parallel and Ulysses"
    )


MEMORY = "SGLang's memory mode streams components from host memory ({}: slower, least GPU memory)"


@pytest.mark.parametrize(
    ("kw", "placement"),
    [
        ({"goal": "cost"}, MEMORY.format("goal cost")),
        ({"engine_args": {"performance_mode": "memory"}}, MEMORY.format('[engine_args] performance_mode = "memory"')),
        (
            {"engine_args": {"performance_mode": "speed"}, "instance": "ml.p5en.48xlarge"},  # p4d lacks speed's reserve
            '[engine_args] performance_mode = "speed" places the components',
        ),
    ],
)
def test_the_placement_line_follows_the_performance_mode(kw, placement):
    from tests.harness.helpers import wan22_render

    assert by_label(sglang_doc(wan22_render(**kw)))["placement"] == f"placement: {placement}"


def test_an_sglang_doc_with_no_layout_has_no_layout_or_placement_line():
    """A doc engine_doc made without the instance (no layout key) still says the jobs, never a layout."""
    from tests.harness.helpers import wan22_render

    lines = by_label(sglang_doc(wan22_render(), instance=None))
    assert "layout" not in lines and "placement" not in lines and lines["jobs"].startswith("jobs:     calls are jobs")


def test_a_first_deploy_says_what_a_run_likely_costs_if_left_to_scale_to_zero():
    """Trial 2 (2026-11-03): no total before approving. One instance at the plan's $/h for the deploy's minutes, then
    the idle tail (or a longer hold) to 0 instances; no line without a rate, a tail, scale to zero or a first deploy."""
    from gpubox.card.lines import run_of
    from gpubox.targets.sagemaker.target import availability

    small = availability("tei", "cpu", instance="ml.c6i.xlarge", stage_bytes=30 * 10**6)  # a staged deploy's minutes
    doc = {
        **TEI_DOC,
        "price_per_hour": {"usd": 0.204, "source": "s", "as_of": "d"},
        "idle_tail": IDLE_TAIL_CPU,
        "resources": [{"action": "create", "kind": "endpoint", "name": "e"}],
        "engine": {**TEI_DOC["engine"], "availability": small},
    }
    instances_s = IDLE_TAIL_CPU["to_zero_instances_s"]  # from the source: never a re-typed measurement
    release_s = instances_s - IDLE_TAIL_CPU["to_zero_copies_s"]  # 0 copies to 0 instances, past a longer hold
    deploy_min, cold_min = small["deploy_min"], TEI_DOC["engine"]["availability"]["cold_start_min"]
    line = next(x for x in EngineCard.of(doc).lines() if x.startswith("run cost:"))
    usd = round(0.204 * (deploy_min * 60 + instances_s) / 3600, 2)  # (the deploy + the CPU tail) x the plan's rate
    assert line == (
        f"run cost: about ${usd} if left to scale to zero ({deploy_min} min to deploy, then billing stops "
        f"{instances_s / 60:.0f} min after it is done); gpubox down right after use stops it sooner"
    )  # the tail in whole minutes, as every line that shows it does
    held = run_of({**doc, "hold_s": 3 * 3600}, small)
    assert held == (round(0.204 * (deploy_min * 60 + 3 * 3600 + release_s) / 3600, 2), (3 * 3600 + release_s) / 60)
    cold = run_of(doc, TEI_DOC["engine"]["availability"])
    assert cold == (round(0.204 * (cold_min * 60 + instances_s) / 3600, 2), instances_s / 60)  # cold start
    for other in (
        {"price_per_hour": "unknown"},
        {"idle_tail": "unknown"},
        {"idle_tail": {"to_zero_copies_s": 1}},
        {"resources": []},
    ):
        assert not [x for x in EngineCard.of({**doc, **other}).lines() if x.startswith("run cost:")], other
    assert run_of(doc, {**small, "scale_to_zero": False}) is None


def test_the_plan_says_its_type_is_the_cheapest_that_fits_when_it_is_the_recommenders_pick():
    """Trial 2: the pick is the recommender's top row (cheapest on the task's accelerator), and recommend ranks more."""
    doc = {**TEI_DOC, "recommendation": {"instance_type": "ml.c6i.xlarge", "accelerator": "cpu"}}
    assert (
        "pick:     the cheapest CPU type that fits; gpubox recommend ranks the others (free, read-only)"
        in EngineCard.of(doc).lines()
    )
    assert not [x for x in EngineCard.of(TEI_DOC).lines() if x.startswith("pick:")]


def test_a_new_endpoint_with_no_weights_to_move_says_its_deploy_is_the_cold_start():
    """First-user trial 7: an own image moves no weights, and its plan had no time line; on a live endpoint it has none."""
    from gpubox.targets.sagemaker.target import availability

    a = availability("ray", "cpu", instance="ml.c6i.xlarge")
    doc = {"engine": {**TEI_DOC["engine"], "availability": a}}
    new = EngineCard.of({**doc, "resources": [{"kind": "endpoint", "action": "create"}]}).lines()
    assert (
        f"time:     this deploy takes about {a['cold_start_min']} min, an estimate: a cold start, with no weights to "
        "move" in new
    )
    live = EngineCard.of({**doc, "resources": [{"kind": "endpoint", "action": "none"}]}).lines()
    assert not any(x.startswith("time:") for x in live)


def test_an_own_images_route_line_names_its_invocations_not_predict():
    """First-user trial 7: `routes: /predict` read as a path the image must serve; the image answers /invocations."""
    doc = {
        "engine": {**TEI_DOC["engine"], "family": "image"},
        "contract": {"engine": "image", "routes": [{"path": "/predict"}]},
    }
    lines = EngineCard.of(doc).lines()
    assert "routes:   your image's /invocations: gpubox invoke sends the body as is" in lines
    assert not any(x.startswith("routes:   /predict") for x in lines)
