"""vLLM's selection (contracts/select/vllm.py): the architectures, heads and warnings of the pinned vLLM: pure."""

import json

from gpubox.detect.configs import parse
from tests.unit.test_select import (
    CONVERT,
    DECODER_ARCH,
    LAST,
    LLM,
    MODULES,
    OTHER_ARCH,
    SEQ_ARCH,
    VLM_ARCH,
    V,
    pick,
    refusal,
    refused,
    repo,
    risky,
)


def test_llm_tasks_go_to_vllm_on_a_gpu():
    chat = pick("chat", repo(LLM, tokenizer_config_dot_json={"chat_template": "{{ m }}"}))
    assert (chat.engine, chat.accelerator, chat.runner) == ("vllm", "gpu", "")
    assert (chat.task_reason, chat.notes) == ("test", ("a note",)) and "vLLM" in chat.reason
    assert refused("chat", repo(LLM), instance_type="ml.c6i.xlarge") == "engine-needs-gpu"  # D5: no CPU vLLM
    assert pick("completion", repo(LLM), instance_type="ml.g6.xlarge").engine == "vllm"
    vision = pick("vision-chat", repo({**LLM, "architectures": [VLM_ARCH]}, chat_template_dot_jinja=b"{{ m }}"))
    assert vision.engine == "vllm"
    assert refused("vision-chat", repo({**LLM, "architectures": [VLM_ARCH]})) == "no-chat-template"
    assert refused("vision-chat", repo(LLM, chat_template_dot_jinja=b"x")) == "architecture-unsupported"  # text only
    assert refused("chat", repo({**LLM, "architectures": ["MadeUpForCausalLM"]})) == "architecture-unsupported"
    assert refused("chat", repo({**LLM, "architectures": [SEQ_ARCH]})) == "architecture-unsupported"  # no generation


def test_what_vllm_runs_only_on_its_library_backend_is_refused_by_vllm_saying_so():
    """D2: an architecture vLLM 0.31.1 runs only on its Transformers backend, and its base model and classifier head
    by the suffix rule, is still an LLM, refused by vLLM's own check (never TEI's model-type check) as on a backend
    gpubox doesn't count yet. A text classifier of the family stays Ray's."""
    arch = sorted(a for a in V.library_backend if a.endswith("ForCausalLM"))[0]
    family = arch.removesuffix("ForCausalLM")
    for task, a, more in (
        ("chat", arch, {}),
        ("text-ranking", family + "Model", {}),  # refused before the head check asks for hf_overrides
    ):
        err = refusal(task, repo({**LLM, "architectures": [a], **more}))
        assert (err.code, err.engine) == ("architecture-unsupported", "vllm"), (task, err.cause)
        assert f"runs {a} only on its Transformers backend, which gpubox doesn't count yet" in err.cause
    head = repo({**LLM, "architectures": [family + "ForSequenceClassification"]})
    assert pick("text-classification", head).engine == "ray"
    # E1: an embedder or a one-label reranker of the family goes to its task's Ray app, which runs it with the library
    assert pick("embeddings", repo({**LLM, "architectures": [family + "Model"]})).engine == "ray"
    one = repo({**LLM, "architectures": [family + "ForSequenceClassification"], "num_labels": 1})
    assert pick("text-ranking", one).engine == "ray"
    assert "doesn't serve" in refusal("chat", head).cause  # vLLM has no generating model for a classifier head


def test_llm_embedders_and_rerankers_go_to_vllm_pooling():
    """D6: LLM embedders and rerankers run on vLLM's pooling runner; R56: a classifier built from a causal LM the
    registry lists is served, though the score table doesn't list it."""
    last = {"1_Pooling__config_dot_json": {"pooling_mode_lasttoken": True}}
    emb = pick("embeddings", repo(LLM, modules_dot_json=MODULES, **last))
    assert (emb.engine, emb.runner, emb.pooling) == ("vllm", "pooling", "")
    base = pick("embeddings", repo({**LLM, "architectures": [DECODER_ARCH.removesuffix("ForCausalLM") + "Model"]}))
    assert (base.engine, base.runner) == ("vllm", "pooling")  # an LLM's base model: never TEI, whatever TEI lists
    assert refused("text-ranking", repo(LLM)) == "engine-args-required"
    rr = pick("text-ranking", repo(LLM), engine_args=CONVERT, accept_quality_risk=True)
    assert (rr.engine, rr.runner) == ("vllm", "pooling")
    assert refused("text-ranking", repo(LLM), engine_args=CONVERT) == "eval-gate-required"  # I3: overrides are a risk
    assert pick("text-ranking", repo({**LLM, "architectures": [SEQ_ARCH], "num_labels": 1})).engine == "vllm"  # own
    # overrides that name no scoring head would embed, not score
    no_head = {"hf_overrides": {"classifier_from_token": ["no", "yes"]}}
    assert refused("text-ranking", repo(LLM), engine_args=no_head, accept_quality_risk=True) == "engine-args-required"
    unknown = {"hf_overrides": {**CONVERT["hf_overrides"], "architectures": ["NoSuchForSequenceClassification"]}}
    assert refused("text-ranking", repo(LLM), engine_args=unknown, **risky()) == "architecture-unsupported"
    # an LLM classifier: TEI declines LLMs, the task's other engine is Ray
    classifier = repo({**LLM, "architectures": [SEQ_ARCH], "id2label": {"0": "a", "1": "b"}})
    assert pick("text-classification", classifier).engine == "ray"


def test_chat_proposes_a_matching_reasoning_parser_and_warns_on_tools():
    parser = sorted(V.reasoning_parsers)[0]
    thinking = b"{% if enable_thinking %}<think>{% endif %}{{ tools }}"
    sel = pick("chat", repo({**LLM, "model_type": parser}, chat_template_dot_jinja=thinking))
    assert dict(sel.proposed_args) == {"reasoning_parser": parser}  # a match on vendored data, no model named
    assert "tools-off" in {w["code"] for w in sel.warnings}
    tool = sorted(V.tool_parsers)[0]
    args = {"reasoning_parser": parser, "tool_call_parser": tool, "enable_auto_tool_choice": True}
    set_up = pick("chat", repo({**LLM, "model_type": parser}, chat_template_dot_jinja=thinking), engine_args=args)
    assert set_up.proposed_args == () and {w["code"] for w in set_up.warnings} == {"reasoning-max-len"}


def test_overrides_are_checked_as_the_model_vllm_loads():
    """I3: hf_overrides apply to config.json before the checks, so the head may change, never the family, and an
    overridden quantization is checked like the repo's own."""
    other = OTHER_ARCH.removesuffix("ForCausalLM") + "ForSequenceClassification"
    family = {"hf_overrides": {**CONVERT["hf_overrides"], "architectures": [other]}}
    err = refusal("text-ranking", repo(LLM), engine_args=family, **risky())
    assert err.code == "architecture-unsupported" and "family" in err.cause
    swap = {"hf_overrides": {"architectures": [OTHER_ARCH]}}
    assert (
        refused("chat", repo(LLM, chat_template_dot_jinja=b"x"), engine_args=swap, **risky())
        == "architecture-unsupported"
    )
    quant = {"hf_overrides": {"quantization_config": {"quant_method": "made-up"}}}
    assert refused("chat", repo(LLM), engine_args=quant, **risky()) == "quantization-unsupported"
    same = {"hf_overrides": {"max_position_embeddings": 4096}}
    assert pick("chat", repo(LLM, chat_template_dot_jinja=b"x"), engine_args=same, **risky()).engine == "vllm"
    # re-review N5: with no architectures in config.json, vLLM takes the model type's own class (MODEL_MAPPING_NAMES):
    # the family is the model type's
    family = "".join(c for c in DECODER_ARCH.removesuffix("ForCausalLM").lower() if c.isalnum())
    bare = {k: v for k, v in LLM.items() if k != "architectures"}
    named = {"hf_overrides": {"architectures": [DECODER_ARCH]}}
    assert (
        pick(
            "chat", repo({**bare, "model_type": family}, chat_template_dot_jinja=b"x"), engine_args=named, **risky()
        ).engine
        == "vllm"
    )
    for odd in ({**bare, "model_type": "x"}, {**bare, "model_type": family, "architectures": []}):
        err = refusal("chat", repo(odd, chat_template_dot_jinja=b"x"), engine_args=swap, **risky())
        assert err.code == "architecture-unsupported" and "family" in err.cause


def test_an_llm_reranker_s_head_has_one_score():
    """M6: as TEI checks a cross-encoder, vLLM's text-ranking needs a 1-label head that isn't a regression scorer; a
    head converted from the LM (models/adapters.py) needs its LM-head tokens and a method vLLM has, giving 1 score."""
    own = {**LLM, "architectures": [SEQ_ARCH]}
    assert refused("text-ranking", repo({**own, "id2label": {"0": "a", "1": "b", "2": "c"}})) == "head-mismatch"
    assert refused("text-ranking", repo({**own, "num_labels": 1, "problem_type": "regression"})) == "head-mismatch"
    head = CONVERT["hf_overrides"]
    bare = {"hf_overrides": {"architectures": [SEQ_ARCH]}}  # the plain load path: score weights the checkpoint lacks
    assert refused("text-ranking", repo(LLM), engine_args=bare, **risky()) == "engine-args-required"
    one = {"hf_overrides": {**head, "classifier_from_token": ["Yes"], "method": "no_post_processing"}}
    assert pick("text-ranking", repo(LLM), engine_args=one, **risky()).engine == "vllm"
    two = {"hf_overrides": {**head, "method": "no_post_processing"}}  # two scores
    assert refused("text-ranking", repo(LLM), engine_args=two, **risky()) == "head-mismatch"
    three = {"hf_overrides": {**head, "classifier_from_token": ["a", "b", "c"], "method": "from_2_way_softmax"}}
    assert refused("text-ranking", repo(LLM), engine_args=three, **risky()) == "engine-args-required"
    made_up = {"hf_overrides": {**head, "method": "made-up"}}
    assert refused("text-ranking", repo(LLM), engine_args=made_up, **risky()) == "engine-args-required"
    one_implied = {"hf_overrides": {**head, "classifier_from_token": ["Yes"]}}  # no method: only 2 tokens imply one
    assert refused("text-ranking", repo(LLM), engine_args=one_implied, **risky()) == "engine-args-required"
    no_tokens = {"hf_overrides": {"architectures": [SEQ_ARCH], "method": "no_post_processing"}}  # vLLM asserts them
    assert refused("text-ranking", repo(LLM), engine_args=no_tokens, **risky()) == "engine-args-required"
    # 2 tokens and no method: vLLM converts them only where the family's own flag says so, so plan warns
    implied = pick("text-ranking", repo(LLM), engine_args=CONVERT, **risky())
    assert "reranker-method" in {w["code"] for w in implied.warnings}
    stated = {"hf_overrides": {**head, "method": "from_2_way_softmax"}}
    assert pick("text-ranking", repo(LLM), engine_args=stated, **risky()).warnings == ()


def test_pickled_weights_of_unrecorded_dtype_are_a_plan_warning():
    """Final review F8: a pickle-only checkpoint (no safetensors, so no Hub dtype count) whose config.json names no
    dtype leaves SM_VLLM_DTYPE unset, and vLLM's auto then serves it at half precision, a float32 checkpoint too:
    plan says so. Safetensors, a recorded dtype or a declared [engine_args] dtype give no warning."""
    texts = {
        "config.json": json.dumps(LLM).encode(),
        "tokenizer_config.json": json.dumps({"chat_template": "{{ m }}"}).encode(),
    }
    pickled = parse({*texts, "tokenizer.json", "pytorch_model.bin"}, texts)
    codes = [w["code"] for w in pick("chat", pickled).warnings]
    assert codes.count("dtype-unrecorded") == 1, codes
    safetensors = repo(LLM, tokenizer_config_dot_json={"chat_template": "{{ m }}"})
    assert "dtype-unrecorded" not in [w["code"] for w in pick("chat", safetensors).warnings]
    typed = {**texts, "config.json": json.dumps({**LLM, "torch_dtype": "float32"}).encode()}
    recorded = pick("chat", parse({*typed, "pytorch_model.bin"}, typed))
    assert "dtype-unrecorded" not in [w["code"] for w in recorded.warnings]
    declared = pick("chat", pickled, engine_args={"dtype": "float32"}, accept_quality_risk=True)
    assert "dtype-unrecorded" not in [w["code"] for w in declared.warnings]
    # final re-review SEL-RR-4: only the root's weights count; a Dense folder's safetensors don't record the root
    # pickle's dtype, and a pickle in a folder alone isn't the checkpoint vLLM casts
    reverse = parse(
        {*texts, "tokenizer.json", "pytorch_model.bin", "2_Dense/config.json", "2_Dense/model.safetensors"}, texts
    )
    assert [w["code"] for w in pick("chat", reverse).warnings].count("dtype-unrecorded") == 1
    rooted = parse(
        {*texts, "tokenizer.json", "model.safetensors", "2_Dense/config.json", "2_Dense/pytorch_model.bin"}, texts
    )
    assert "dtype-unrecorded" not in [w["code"] for w in pick("chat", rooted).warnings]


def test_the_pooling_runner_never_casts_a_float32_model_unasked():
    """Re-review 2 M-a: vLLM's auto casts a float32 config to float16 on the pooling runner (config/model.py
    _resolve_auto_dtype). gpubox renders float32 for it, an explicit "auto" included, and a half dtype is gated."""
    from gpubox.contracts import sizing

    fp32 = {**LLM, "torch_dtype": "float32"}
    emb = repo(fp32, modules_dot_json=MODULES, **LAST)
    assert pick("embeddings", emb, engine_args={"dtype": "auto"}).engine == "vllm"
    assert sizing.vllm_dtype(fp32, "auto") == "float32"  # what Task 10 renders: no cast
    for half in ("float16", "bfloat16"):
        assert refused("embeddings", emb, engine_args={"dtype": half}) == "eval-gate-required", half
        assert pick("embeddings", emb, engine_args={"dtype": half}, **risky()).engine == "vllm"
