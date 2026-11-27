"""Engine selection by task and goal, and the plan refusals (study 2.2, 6.3; production ruling): pure."""

import json

import pytest

from gpubox import engines
from gpubox.contracts.select import (
    TEI_TOKENIZER,
    TEI_WEIGHTS,
    SelectionRefused,
    is_decoder,
    is_llm,
    select,
)
from gpubox.detect.configs import parse
from gpubox.detect.hub import HubMeta
from gpubox.detect.rules import TaskChoice
from gpubox.errors import GpuboxError

TEI = engines.TeiCaps.load()
TEI_CPU = sorted(TEI.model_types("cpu"))
ENCODER = "bert" if "bert" in TEI_CPU else TEI_CPU[0]
CUDA_ONLY = sorted(TEI.model_types("gpu") - TEI.model_types("cpu"))  # TEI's flash-attention, fp16-only CUDA types
V = engines.VllmCaps.load()
DECODER_ARCH = sorted(a for a in V.generate if a.endswith("ForCausalLM"))[0]
SEQ_ARCH = DECODER_ARCH.removesuffix("ForCausalLM") + "ForSequenceClassification"  # R56: built from the causal LM
VLM_ARCH = sorted(V.multimodal)[0]
POOLING_ARCH = sorted(V.pooling)[0]  # R2: an architecture vLLM's pooling table lists, read from the vendored data
POOL = {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}
MODULES = [
    {"path": "", "type": "sentence_transformers.models.Transformer"},
    {"path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
    {"path": "2_Normalize", "type": "sentence_transformers.models.Normalize"},
]
LLM = {
    "architectures": [DECODER_ARCH],
    "model_type": "x",
    "num_hidden_layers": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "max_position_embeddings": 32768,
}
RLO = chr(0x202E)  # a bidi control, as a hostile config.json could carry
OTHER_ARCH = sorted(a for a in V.generate if a.endswith("ForCausalLM"))[1]  # another model family's causal LM
# vLLM's documented shape of an LLM reranker's conversion: the classifier head, read from two LM-head tokens
CONVERT = {"hf_overrides": {"architectures": [SEQ_ARCH], "classifier_from_token": ["no", "yes"]}}
LAST = {"1_Pooling__config_dot_json": {"pooling_mode_lasttoken": True}}
LLM_TEI = {**LLM, "model_type": ENCODER}  # an LLM-family config of a model type tei.json lists on CPU


def meta(tag=None) -> HubMeta:
    return HubMeta(
        repo="org/m",
        sha="0" * 40,
        library_name=None,
        pipeline_tag=tag,
        architectures=(),
        tags=(),
        gated=False,
        files=(("config.json", 10), ("model.safetensors", 100_000_000)),
    )


def repo(config: dict, **docs):
    """config.json and `docs` (path__to_dot_json: content), in a repo that also lists the fast tokenizer's file and
    a root model.safetensors, as the repos TEI serves do (TEI_TOKENIZER, TEI_WEIGHTS: a test of a repo without one
    builds it with parse)."""
    texts = {"config.json": json.dumps(config).encode()}
    texts.update(
        {
            k.replace("__", "/").replace("_dot_", "."): (v if isinstance(v, bytes) else json.dumps(v).encode())
            for k, v in docs.items()
        }
    )
    return parse({*texts, TEI_TOKENIZER, TEI_WEIGHTS[0]}, texts)


def encoder(**docs):
    """R1: one dict, so a test can replace modules.json or the pooling config."""
    return repo(
        {"architectures": ["XModel"], "model_type": ENCODER},
        **{"modules_dot_json": MODULES, "1_Pooling__config_dot_json": POOL, **docs},
    )


def pick(task, files, *, tag=None, weights=100_000_000, **kw):
    return select(meta(tag), files, choice=TaskChoice(task, "test", ("a note",)), weights_bytes=weights, **kw)


def refusal(task, files, **kw) -> SelectionRefused:
    with pytest.raises(GpuboxError) as e:
        pick(task, files, **kw)
    err = e.value
    assert isinstance(err, SelectionRefused) and err.cls == "preflight" and err.code != "not-this-engine"
    return err


def refused(task, files, **kw) -> str:
    return refusal(task, files, **kw).code


def test_refused_tasks_declared_engines_and_warnings():
    err = refusal("translation", repo(LLM))
    assert err.code == "task-refused" and err.engine == ""
    err = refusal("chat", repo(LLM, chat_template_dot_jinja=b"x"), engine="ray")
    assert (err.code, err.engine) == ("engine-not-for-task", "vllm")
    thinking = pick("chat", repo(LLM, chat_template_dot_jinja=b"{% if enable_thinking %}<think>{% endif %}"))
    assert {w["code"] for w in thinking.warnings} == {"reasoning-max-len", "reasoning-in-content"}  # model type "x"
    off = '"chat_template_kwargs": {"enable_thinking": false} in the request body'  # trial 3: say how, per request
    assert off in next(w["message"] for w in thinking.warnings if w["code"] == "reasoning-max-len")
    think_only = pick("chat", repo(LLM, chat_template_dot_jinja=b"<think>"))
    assert off not in next(w["message"] for w in think_only.warnings if w["code"] == "reasoning-max-len")
    custom = pick("custom", repo(LLM))
    assert custom.engine == "ray" and [w["code"] for w in custom.warnings] == ["generic-app-on-gpu"]
    tagged = select(meta("text-generation"), repo({}), choice=TaskChoice("custom", "t"), weights_bytes=1)
    assert [w["code"] for w in tagged.warnings] == ["generic-app-on-gpu"]
    assert pick("custom", repo({"architectures": ["XModel"]})).warnings == ()
    # a repo that names its own config class gets no "set task = chat for vLLM" advice: vLLM refuses such a repo
    # outright (no engine stages a .py), so the advice would send the reader into that refusal
    own_config = pick("custom", repo({**LLM, "auto_map": {"AutoConfig": "m.XConfig", "AutoModel": "m.X"}}))
    assert own_config.engine == "ray" and own_config.warnings == ()
    with pytest.raises(ValueError, match="isn't in the catalog"):
        pick("no-such-task", repo(LLM))


def test_an_encoder_on_a_declared_vllm_and_the_internal_code_never_surfaces():
    if not V.pooling:
        pytest.skip("engines/vllm.json lists no pooling architecture: Task 2's probe data is missing (R2)")
    pooled = encoder(config_dot_json={"architectures": [POOLING_ARCH], "model_type": ENCODER})
    emb = pick("embeddings", pooled, engine="vllm")  # decision D1's option: OpenAI's /v1/embeddings on a GPU
    assert (emb.engine, emb.runner, emb.accelerator) == ("vllm", "pooling", "gpu")
    one = {"architectures": ["XForSequenceClassification"], "model_type": ENCODER, "id2label": {"0": "LABEL_0"}}
    err = refusal("text-ranking", repo(one), engine="vllm")
    assert err.code == "engine-not-for-model" and "TEI" in err.fix
    # I5: a declared TEI is honoured for an LLM-family model, so TEI's own reason is the refusal
    err = refusal("embeddings", repo(LLM, modules_dot_json=MODULES), engine="tei")
    assert err.code == "architecture-unsupported" and err.engine == "tei"
    sim = pick("sentence-similarity", repo(LLM))  # the task's only engine, TEI, can't: the embeddings task's vLLM
    assert (sim.task, sim.engine) == ("embeddings", "vllm")
    cos = pick("sentence-similarity", repo(LLM_TEI, modules_dot_json=MODULES, **LAST))
    assert (cos.engine, cos.pooling) == ("tei", "last-token")


def test_refusals_carry_the_engine_that_refused():
    err = refusal("text-ranking", repo(LLM))
    assert (err.code, err.engine) == ("engine-args-required", "vllm")  # init writes vLLM's contract
    err = refusal("chat", repo({**LLM, "quantization_config": {"quant_method": "made-up"}}))
    assert (err.code, err.engine) == ("quantization-unsupported", "vllm")


def test_the_cpu_fit_is_the_float32_bytes_for_tei_and_ray():
    """Task 16 review I1: TEI's CPU image and a Ray CPU copy both run float32, so whether a model fits a CPU type
    (instances.fit, through select's TEI accelerator and rules.accelerator) is judged on sizing.cpu_bytes: 1.5 billion
    half-precision parameters stage 3 GB, which fit a CPU type, but run as 6 GB, which don't."""
    from dataclasses import replace

    big = replace(meta(), dtypes=(("F16", 1_500_000_000),))
    choice = TaskChoice("embeddings", "test", ())
    # 128 tokens: one input runs inside TEI's queue on a CPU copy (SEL-RR-1 moves a slower one to a GPU)
    short = repo(
        {"architectures": ["XModel"], "model_type": ENCODER, "max_position_embeddings": 128},
        modules_dot_json=MODULES,
        **{"1_Pooling__config_dot_json": POOL},
    )
    assert pick("embeddings", short, weights=3_000_000_000).accelerator == "cpu"
    assert select(big, short, choice=choice, weights_bytes=3_000_000_000).accelerator == "gpu"
    image = repo({"architectures": ["XForImageClassification"], "model_type": "x"})
    assert pick("image-classification", image, weights=3_000_000_000).accelerator == "cpu"
    choice = TaskChoice("image-classification", "test", ())
    assert select(big, image, choice=choice, weights_bytes=3_000_000_000).accelerator == "gpu"


FP4 = {"num_bits": 4, "type": "float"}


def ct(weights: dict, inputs: dict | None) -> dict:
    groups = {"g": {"weights": weights, "input_activations": inputs}}
    return {"quant_method": "compressed-tensors", "config_groups": groups}


def test_quality_changing_engine_args_need_the_risk_accepted():
    chat = repo(LLM, chat_template_dot_jinja=b"x")
    assert refused("chat", chat, engine_args={"kv_cache_dtype": "fp8"}) == "eval-gate-required"
    assert pick("chat", chat, engine_args={"kv_cache_dtype": "fp8"}, accept_quality_risk=True).engine == "vllm"


def test_hub_strings_reach_a_refusal_escaped():
    hostile = {"architectures": ["XModel"], "model_type": f"x{RLO}", "auto_map": {"AutoModel": "m.X"}}
    err = refusal("embeddings", encoder(config_dot_json=hostile))
    assert RLO not in err.cause and "\\u{202E}" in err.cause
    err = refusal("token-classification", repo({"architectures": [f"X{RLO}Model"], "model_type": "x"}))
    assert RLO not in err.cause and "\\u{202E}" in err.cause
    err = refusal("chat", repo({**LLM, "quantization_config": {"quant_method": f"q{RLO}"}}))
    assert RLO not in err.cause and RLO not in err.fix
    st = {"prompts": {"query": f"Q{RLO}: "}}
    sel = pick("embeddings", repo(LLM, config_sentence_transformers_dot_json=st))
    assert all(RLO not in w["message"] for w in sel.warnings)


def test_the_generic_signals():
    assert is_decoder(repo(LLM)) and is_decoder(repo({"architectures": ["XModel"], "is_decoder": True}))
    assert not is_decoder(repo({"architectures": ["XModel"]})) and not is_decoder(repo({"architectures": "XModel"}))
    assert is_llm(repo({"architectures": [SEQ_ARCH]})) and not is_llm(repo({"architectures": ["XForMaskedLM"]}))


def risky(**kw):
    return {"accept_quality_risk": True, **kw}


def test_goal_cost_and_a_declared_tei_reach_tei_for_an_llm_embedder():
    """I5: D6 puts LLM embedders and rerankers on vLLM for the default goals; goal cost picks TEI on CPU where
    tei.json serves the model type, and a declared engine = "tei" is honoured. Otherwise plan recommends it."""
    from gpubox import instances

    emb = repo(LLM_TEI, modules_dot_json=MODULES, **LAST)
    cheap = pick("embeddings", emb, goal="cost")
    assert (cheap.engine, cheap.accelerator, cheap.pooling) == ("tei", "cpu", "last-token")
    assert pick("embeddings", emb, engine="tei").engine == "tei"
    fast = pick("embeddings", emb)
    assert fast.engine == "vllm"
    cpu, gpu = instances.picks("cpu")[0], instances.picks("gpu")[0]
    note = next(n for n in fast.notes if "TEI on CPU" in n)
    usd = {t: instances.price(t, instances.HINT_REGION)["usd"] for t in (cpu, gpu)}
    assert f"${usd[cpu]}/h" in note and f"${usd[gpu]}/h" in note
    assert 'goal = "cost"' in note and fast.notes[0] == "a note"
    assert pick("embeddings", emb, region="eu-west-1").notes == fast.notes  # no rates there: the default region's
    assert not any("TEI on CPU" in n for n in pick("embeddings", repo(LLM, modules_dot_json=MODULES, **LAST)).notes)
    chosen_gpu = pick("embeddings", emb, goal="latency", instance_type="ml.g6.xlarge")
    assert not any("TEI on CPU" in n for n in chosen_gpu.notes)
    assert not any("TEI on CPU" in n for n in pick("embeddings", emb, weights=8_000_000_000).notes)  # fits no CPU type
    reranker = refusal("text-ranking", repo(LLM_TEI), goal="cost")  # TEI can't (no classifier head): vLLM's reason
    assert (reranker.code, reranker.engine) == ("engine-args-required", "vllm")
    # D6's cost exception is the embedders' and rerankers': an LLM classifier stays on the task's other engine
    tagged = {**LLM_TEI, "architectures": [SEQ_ARCH], "id2label": {"0": "a", "1": "b"}}
    assert pick("text-classification", repo(tagged), goal="cost").engine == "ray"
    gpu_anyway = pick("embeddings", repo(LLM_TEI), goal="cost")  # TEI needs a pooling the repo doesn't name
    assert gpu_anyway.engine == "vllm" and any("goal cost" in n and "pooling" in n for n in gpu_anyway.notes)


def test_an_instance_type_off_the_allowlist_is_a_refusal():
    """M8: never a KeyError."""
    err = refusal("chat", repo(LLM), instance_type="ml.inf2.xlarge")
    assert err.code == "instance-not-allowed" and "no Neuron or Habana engine" in err.fix


REMOTE = {"architectures": ["XModel"], "model_type": "made-up", "auto_map": {"AutoModel": "m.X"}}


def test_a_custom_app_with_engine_args_gets_rays_refusal_not_a_key_error():
    """The catalog lists "image" (own container) as a custom engine; plan never picks it, so Ray's refusal stands."""
    err = refusal("custom", repo(LLM), engine_args={"bogus": 1})
    assert err.engine == "ray", err
