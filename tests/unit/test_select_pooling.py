"""An embedder's pooling, modules and prompts (contracts/select/pooling.py) on TEI and vLLM: pure."""

import json

import pytest

from gpubox.contracts.select import (
    TEI_TOKENIZER,
)
from gpubox.detect.configs import parse
from gpubox.errors import GpuboxError
from tests.unit.test_select import (
    CONVERT,
    CUDA_ONLY,
    ENCODER,
    LAST,
    LLM,
    LLM_TEI,
    MODULES,
    POOL,
    encoder,
    pick,
    refusal,
    refused,
    repo,
    risky,
)


def test_pooling_and_modules_tei_cant_run_are_refused():
    bare = repo({"architectures": ["XModel"], "model_type": ENCODER})
    assert refused("embeddings", bare) == "pooling-required"
    assert pick("embeddings", bare, engine_args={"pooling": "mean"}).pooling == "mean"  # the model card's, no change
    maxed = encoder(**{"1_Pooling__config_dot_json": {"pooling_mode_max_tokens": True}})
    assert refused("embeddings", maxed) == "pooling-unsupported"
    no_prompt = encoder(**{"1_Pooling__config_dot_json": {**POOL, "include_prompt": False}})
    assert refused("embeddings", no_prompt) == "pooling-unsupported"  # TEI pools the prompt tokens too
    no_pool = repo({"architectures": ["XModel"], "model_type": ENCODER}, modules_dot_json=MODULES[::2])
    assert refused("embeddings", no_pool) == "pooling-unsupported"  # modules.json without a Pooling module
    dense = [*MODULES, {"path": "3_Dense", "type": "sentence_transformers.models.Dense"}]
    assert refused("embeddings", encoder(modules_dot_json=dense)) == "module-unsupported"
    # audit 2026-11-17: the gate matched the END of the type, so a repo's own pooling class passed as the library's
    # and TEI then pooled its own way, which is what this refusal exists to stop. The class is the last dotted part.
    for own in ("my_repo.AttentionPooling", "MeanPooling", "custom.modules.WeightedPooling"):
        odd = [MODULES[0], {"path": "1_Pooling", "type": own}, MODULES[2]]
        assert refused("embeddings", encoder(modules_dot_json=odd)) == "module-unsupported", own
    no_norm = pick("embeddings", encoder(modules_dot_json=MODULES[:2]))
    assert [w["code"] for w in no_norm.warnings] == ["tei-normalizes"]
    default_place = repo({"architectures": ["XModel"], "model_type": ENCODER}, **{"1_Pooling__config_dot_json": POOL})
    assert pick("embeddings", default_place).pooling == "cls"  # TEI's own default place, without modules.json


def test_a_pooling_other_than_the_models_own_changes_its_vectors():
    """[engine_args] pooling supplies a missing pooling; replacing the model's own is a quality change."""
    assert pick("embeddings", encoder(), engine_args={"pooling": "cls"}).pooling == "cls"
    assert refused("embeddings", encoder(), engine_args={"pooling": "mean"}) == "eval-gate-required"
    assert pick("embeddings", encoder(), engine_args={"pooling": "mean"}, accept_quality_risk=True).pooling == "mean"
    maxed = encoder(**{"1_Pooling__config_dot_json": {"pooling_mode_max_tokens": True}})
    assert refused("embeddings", maxed, engine_args={"pooling": "mean"}) == "eval-gate-required"


def test_every_eval_gate_fix_names_the_flag_on_plan_and_deploy():
    """Final review docs I1: deploy plans again from its own flags, so each eval-gate-required fix (and the cast's)
    says to plan and deploy with --accept-quality-risk, never plan only."""
    from gpubox.contracts import engine_args

    fixes = [
        refusal("embeddings", encoder(), engine_args={"pooling": "mean"}).fix,
        refusal("text-ranking", repo(LLM), engine_args=CONVERT).fix,
    ]
    with pytest.raises(GpuboxError) as e:
        engine_args.check("vllm", {"kv_cache_dtype": "fp8"})
    fixes.append(e.value.fix)
    if CUDA_ONLY:
        bf16 = {"architectures": ["XModel"], "model_type": CUDA_ONLY[0], "torch_dtype": "bfloat16"}
        fixes.append(
            refusal(
                "embeddings", repo(bf16, modules_dot_json=MODULES, **LAST), engine="tei", instance_type="ml.g6.xlarge"
            ).fix
        )
    for fix in fixes:
        assert "plan and deploy with --accept-quality-risk" in fix, fix


def test_an_accepted_pooling_override_is_a_risk_the_selection_records():
    """Task 10 review I1: the risk select accepted is in the selection, so plan records it (quality_risk, hashed),
    consent shows it, and the approved plan's re-render accepts it again."""
    mean = pick("embeddings", encoder(), engine_args={"pooling": "mean"}, accept_quality_risk=True)
    assert mean.accepted_risks == ("pooling=mean",)
    assert pick("embeddings", encoder(), engine_args={"pooling": "cls"}).accepted_risks == ()  # the repo's own
    bare = repo({"architectures": ["XModel"], "model_type": ENCODER})
    assert pick("embeddings", bare, engine_args={"pooling": "mean"}).accepted_risks == ()  # supplies a missing one
    maxed = encoder(**{"1_Pooling__config_dot_json": {"pooling_mode_max_tokens": True}})
    got = pick("embeddings", maxed, engine_args={"pooling": "mean"}, accept_quality_risk=True)
    assert got.accepted_risks == ("pooling=mean",)


def test_vllm_embeddings_name_the_prompts_the_caller_must_prepend():
    st = {"prompts": {"query": "Instruct: retrieve\nQuery: ", "document": ""}}
    last = {"1_Pooling__config_dot_json": {"pooling_mode_lasttoken": True}}
    sel = pick("embeddings", repo(LLM, modules_dot_json=MODULES, config_sentence_transformers_dot_json=st, **last))
    assert sel.engine == "vllm" and dict(sel.prompt_texts)["query"].startswith("Instruct")
    assert sel.prompts == ("document", "query")
    assert "embedding-prompts" in {w["code"] for w in sel.warnings}
    tei = pick("embeddings", encoder(config_sentence_transformers_dot_json=st))
    assert tei.prompts == ("document", "query") and tei.prompt_texts == ()  # TEI applies them by prompt_name


def test_the_prompt_names_plan_shows_are_capped_in_count_and_length():
    """Task 10 review I2: the names are the repo's (any keys of config_sentence_transformers.json): plan and consent
    show at most PROMPTS_SHOWN of them, each at most PROMPT_NAME_MAX characters, and say how many more there are."""
    from gpubox.contracts.select import PROMPT_NAME_MAX, PROMPTS_SHOWN

    many = {f"p{i:03d}": "" for i in range(PROMPTS_SHOWN + 5)} | {"x" * (PROMPT_NAME_MAX + 1): ""}
    sel = pick("embeddings", encoder(config_sentence_transformers_dot_json={"prompts": many}))
    assert len(sel.prompts) == PROMPTS_SHOWN and all(len(p) <= PROMPT_NAME_MAX for p in sel.prompts)
    assert any(n.startswith("the repo names 6 more prompts") for n in sel.notes), sel.notes


def test_the_prompt_texts_vllms_warning_quotes_are_cut_to_their_start_and_length():
    """Task 10 re-review N1: a prompt's text is the repo's (any length), so the embedding-prompts warning quotes its
    start and its length past PROMPT_TEXT_SHOWN characters, as consent shows a long smoke header."""
    from gpubox.contracts.select import PROMPT_TEXT_SHOWN

    fits, long = "x" * PROMPT_TEXT_SHOWN, "Instruct: " + "y" * (PROMPT_TEXT_SHOWN + 1)
    st = {"prompts": {"query": long, "document": fits}}
    last = {"1_Pooling__config_dot_json": {"pooling_mode_lasttoken": True}}
    sel = pick("embeddings", repo(LLM, modules_dot_json=MODULES, config_sentence_transformers_dot_json=st, **last))
    warning = next(w["message"] for w in sel.warnings if w["code"] == "embedding-prompts")
    assert f"query: {long[:PROMPT_TEXT_SHOWN]!r}... ({len(long)} characters)" in warning, warning
    assert f"document: {fits!r}" in warning and long not in warning
    assert dict(sel.prompt_texts)["query"] == long  # the whole text stays the selection's, for the render


def test_a_default_prompt_name_the_repo_lacks_is_refused_at_plan():
    """Task 10 review M10: TEI exits at start when --default-prompt-name names no prompt of the repo's (router lib.rs
    253, 256 at v1.9.4), so plan refuses it first."""
    st = {"prompts": {"query": "q: ", "document": ""}}
    files = encoder(config_sentence_transformers_dot_json=st)
    assert pick("embeddings", files, engine_args={"default_prompt_name": "query"}).engine == "tei"
    err = refusal("embeddings", files, engine_args={"default_prompt_name": "qeury"})
    assert err.code == "engine-arg-bad-value" and "qeury" in err.cause and "document, query" in err.cause
    assert refused("embeddings", encoder(), engine_args={"default_prompt_name": "query"}) == "engine-arg-bad-value"


def test_vllm_embeddings_refuse_a_pooling_vllm_would_replace():
    """I4: vLLM 0.31.1 skips a Pooling mode outside CLS, MEAN and LAST, never reads include_prompt, and never reads
    1_Pooling/config.json without modules.json (transformers_utils/config.py get_pooling_config), falling back to the
    architecture's default: silently different vectors, so the same checks as TEI's."""

    def llm_emb(pool: dict, modules=MODULES, config=LLM):
        return repo(config, modules_dot_json=modules, **{"1_Pooling__config_dot_json": pool})

    err = refusal("embeddings", llm_emb({"pooling_mode_weightedmean_tokens": True}))
    assert (err.code, err.engine) == ("pooling-unsupported", "vllm")
    assert "plan and deploy with --accept-quality-risk" in err.fix, err.fix  # final re-review RR-6, SEL-RR-6
    assert refused("embeddings", llm_emb({"pooling_mode_max_tokens": True})) == "pooling-unsupported"
    no_prompt = {"pooling_mode_lasttoken": True, "include_prompt": False}
    assert refused("embeddings", llm_emb(no_prompt)) == "pooling-unsupported"
    odd = [*MODULES, {"path": "3_Norm", "type": "sentence_transformers.models.LayerNorm"}]
    assert refused("embeddings", llm_emb({"pooling_mode_lasttoken": True}, odd)) == "module-unsupported"  # unread
    no_pool = [MODULES[0], MODULES[2]]  # modules.json without a Pooling module: vLLM pools with its default
    assert refused("embeddings", llm_emb({"pooling_mode_lasttoken": True}, no_pool)) == "pooling-unsupported"
    own_pooler = {"pooler_config": {"seq_pooling_type": "MEAN"}}
    chosen = pick("embeddings", llm_emb({"pooling_mode_max_tokens": True}), engine_args=own_pooler, **risky())
    assert chosen.engine == "vllm"  # the user's pooler, risk accepted
    unread = repo(LLM, **LAST)  # 1_Pooling without modules.json: vLLM never reads it
    assert (refusal("embeddings", unread).code, refusal("embeddings", unread).engine) == ("pooling-unsupported", "vllm")
    fallback = pick("embeddings", repo(LLM_TEI, **LAST))  # where tei.json serves the model type, TEI reads it
    assert (fallback.engine, fallback.pooling) == ("tei", "last-token")
    assert any("vLLM" in n for n in fallback.notes)
    # re-review N5: vLLM also reads a string pooling_mode (transformers_utils/config.py parse_pooling_type)
    assert pick("embeddings", llm_emb({"pooling_mode": "lasttoken"})).engine == "vllm"
    for mode in ("max", "weightedmean", "mean_sqrt_len_tokens"):  # skipped, or read as plain mean: not the model's
        assert refused("embeddings", llm_emb({"pooling_mode": mode})) == "pooling-unsupported", mode
    both = {"pooling_mode": "cls", "pooling_mode_lasttoken": True}
    assert refused("embeddings", llm_emb(both)) == "pooling-unsupported"


def test_vllm_runs_a_dense_layer_it_can_load():
    """adapters.py _load_st_projector and pooler_for_embed: vLLM 0.31.1 runs a sentence-transformers Dense layer, and
    skips one it can't load (no config or sizes, no weights file, an activation it lacks) with only a log line."""
    dense = [*MODULES, {"path": "3_Dense", "type": "sentence_transformers.models.Dense"}]
    layer = {"in_features": 64, "out_features": 32, "activation_function": "torch.nn.modules.activation.Tanh"}

    def with_dense(cfg, weights=True):
        extra = {"3_Dense__config_dot_json": cfg, **({"3_Dense__model_dot_safetensors": b""} if weights else {})}
        return repo(LLM, modules_dot_json=dense, **LAST, **extra)

    assert pick("embeddings", with_dense(layer)).engine == "vllm"
    assert (
        pick("embeddings", with_dense({**layer, "activation_function": "torch.nn.modules.linear.Identity"})).engine
        == "vllm"
    )
    assert refused("embeddings", with_dense(layer, weights=False)) == "module-unsupported"
    assert refused("embeddings", with_dense({**layer, "activation_function": "made.up.Act"})) == "module-unsupported"
    assert refused("embeddings", with_dense({"out_features": 32})) == "module-unsupported"
    # re-review N5: vLLM maps identity only under the torch.nn.modules. prefix; a bare one raises and drops the layer
    assert refused("embeddings", with_dense({**layer, "activation_function": "identity"})) == "module-unsupported"
    plain = {k: v for k, v in layer.items() if k != "activation_function"}  # no activation at all
    assert pick("embeddings", with_dense(plain)).engine == "vllm"
    assert refused("embeddings", repo(LLM, modules_dot_json=dense, **LAST)) == "module-unsupported"  # no config
    # audit 2026-11-17: a model's own modules.json may write that path "./3_Dense", and the folder's files are fetched
    # (and so held) under the name the Hub lists, so the raw path found nothing and vLLM refused a repo it can serve
    dotted = [*MODULES, {"path": "./3_Dense", "type": "sentence_transformers.models.Dense"}]
    extra = {"3_Dense__config_dot_json": layer, "3_Dense__model_dot_safetensors": b""}
    assert pick("embeddings", repo(LLM, modules_dot_json=dotted, **LAST, **extra)).engine == "vllm"


def test_dense_and_tei_weights_are_checked_as_plan_stages_them():
    """Final review F1: select checks a Dense layer's weights and TEI's against the files plan stages for an engine
    (ship.weights.select, code=False), never the Hub listing alone, so vLLM never skips a layer whose weights staging
    left out. A Dense folder holding only a pickle beside root safetensors keeps it (staging's folder rule): vLLM loads
    the layer. A layer in a folder staging never ships (an export folder) is refused. A root pickle beside root
    safetensors shards with no index is dropped by staging, so TEI, whose backend loads neither, isn't picked."""
    from gpubox.ship import weights

    dense = [*MODULES, {"path": "3_Dense", "type": "sentence_transformers.models.Dense"}]
    layer = {"in_features": 64, "out_features": 32}
    pickled = repo(
        LLM,
        modules_dot_json=dense,
        **LAST,
        **{"3_Dense__config_dot_json": layer, "3_Dense__pytorch_model_dot_bin": b""},
    )
    assert pick("embeddings", pickled).engine == "vllm"
    assert "3_Dense/pytorch_model.bin" in [n for n, _ in weights.select([(p, 1) for p in pickled.present], code=False)]
    exported = [*MODULES, {"path": "onnx", "type": "sentence_transformers.models.Dense"}]
    dropped = repo(LLM, modules_dot_json=exported, **LAST, onnx__config_dot_json=layer, onnx__model_dot_safetensors=b"")
    assert refused("embeddings", dropped) == "module-unsupported"
    cfg = {"architectures": ["XForSequenceClassification"], "model_type": ENCODER, "id2label": {"0": "a", "1": "b"}}
    shards = parse(
        {"config.json", TEI_TOKENIZER, "pytorch_model.bin", "model-00001-of-00001.safetensors"},
        {"config.json": json.dumps(cfg).encode()},
    )
    assert pick("text-classification", shards).engine == "ray"
