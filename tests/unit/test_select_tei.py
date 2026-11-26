"""TEI's selection (contracts/select/tei.py): the model types, heads, tokenizer, weights and accelerator it
loads: pure."""

import json

import pytest

from gpubox.contracts.select import (
    TEI_TOKENIZER,
    SelectionRequest,
    Sizes,
)
from gpubox.contracts.select.tei import TeiSelector
from gpubox.detect.configs import parse
from gpubox.engines import images
from gpubox.errors import GpuboxError
from tests.unit.test_select import (
    CUDA_ONLY,
    ENCODER,
    LLM,
    LLM_TEI,
    MODULES,
    POOL,
    POOLING_ARCH,
    SEQ_ARCH,
    TEI,
    encoder,
    meta,
    pick,
    refusal,
    refused,
    repo,
)


def ask(task, files) -> SelectionRequest:
    """TEI asked on its own, declining an LLM-family model (decision D6), as select asks it when another engine serves
    the task."""
    return SelectionRequest(task, meta(), files, {}, "balanced", "", Sizes(1, 1), d6=True)


def test_encoder_embeddings_go_to_tei_and_the_goal_picks_the_accelerator():
    cheap = pick("embeddings", encoder())
    assert (cheap.engine, cheap.accelerator, cheap.pooling, cheap.warnings) == ("tei", "cpu", "cls", ())
    fast = pick("embeddings", encoder(), goal="throughput")
    assert fast.engine == "tei"
    assert fast.accelerator == ("gpu" if "gpu" in images.FAMILIES["tei"] else "cpu")  # spike V (c): TEI CUDA serves
    assert pick("embeddings", encoder(), instance_type="ml.g6.xlarge").accelerator == "gpu"
    assert pick("sentence-similarity", encoder()).engine == "tei"
    big = pick("embeddings", encoder(), weights=8_000_000_000)  # fits no CPU type: TEI on the GPU
    assert big.accelerator == "gpu"


def test_classifiers_keep_their_contract():
    three = {
        "architectures": ["XForSequenceClassification"],
        "model_type": ENCODER,
        "id2label": {"0": "a", "1": "b", "2": "c"},
    }
    assert pick("text-classification", repo(three)).engine == "tei"
    one = {**three, "id2label": {"0": "LABEL_0"}}
    assert pick("text-classification", repo(one)).engine == "ray"  # TEI would bind /rerank to a 1-label model
    assert pick("text-ranking", repo(one)).engine == "tei"
    assert refused("text-ranking", repo({**one, "problem_type": "regression"}), engine="tei") == "head-mismatch"
    assert refused("text-ranking", repo(three), engine="tei") == "head-mismatch"
    assert refused("text-classification", repo({**three, "architectures": ["XModel"]}), engine="tei") == "head-mismatch"
    assert refused("embeddings", encoder(config_dot_json=three)) == "head-mismatch"  # a classifier isn't an embedder


def test_sparse_embeddings_need_the_masked_lm_head_and_tei_s_modules():
    mlm = {"architectures": ["XForMaskedLM"], "model_type": ENCODER}
    sparse = [
        {"path": "0_MLMTransformer", "type": "sentence_transformers.sparse_encoder.models.MLMTransformer"},
        {"path": "1_SpladePooling", "type": "sentence_transformers.sparse_encoder.models.SpladePooling"},
    ]
    sel = pick("sparse-embeddings", repo(mlm, modules_dot_json=sparse))
    assert (sel.engine, sel.pooling) == ("tei", "splade")
    assert pick("sparse-embeddings", repo(mlm)).pooling == "splade"
    assert refused("sparse-embeddings", repo({**mlm, "architectures": ["XModel"]})) == "head-mismatch"
    odd = [*sparse, {"path": "2_Other", "type": "sentence_transformers.models.Dense"}]
    assert refused("sparse-embeddings", repo(mlm, modules_dot_json=odd)) == "module-unsupported"


def test_a_multi_label_or_regression_classifier_never_goes_to_tei():
    """TEI 1.9.4's /predict softmaxes every head with more than one label (core/src/infer.rs) and never reads
    problem_type: the Hub library's pipeline (Ray) applies the sigmoid a multi-label model needs."""
    three = {
        "architectures": ["XForSequenceClassification"],
        "model_type": ENCODER,
        "id2label": {"0": "a", "1": "b", "2": "c"},
    }
    assert pick("text-classification", repo({**three, "problem_type": "multi_label_classification"})).engine == "ray"
    assert pick("text-classification", repo({**three, "problem_type": "regression"})).engine == "ray"
    assert pick("text-classification", repo({**three, "problem_type": "single_label_classification"})).engine == "tei"


def test_tei_serves_only_a_repo_with_the_fast_tokenizer_it_loads():
    """Task 13's T1 finding: TEI 1.9.4 loads only tokenizer.json at the model root (router/src/lib.rs:150 panics
    without it, so the copy restarts until its startup timeout), and the pinned distilbert SST-2 fixture has only
    vocab.txt. A repo without tokenizer.json isn't TEI's: plan takes the task's next engine (the Hub library's
    pipeline on Ray for a classifier), or refuses, naming the file, where TEI is the only engine or declared."""
    cfg = {"architectures": ["XForSequenceClassification"], "model_type": ENCODER, "id2label": {"0": "a", "1": "b"}}
    slow = parse(
        {"config.json", "tokenizer_config.json", "vocab.txt", "model.safetensors"},
        {"config.json": json.dumps(cfg).encode()},
    )
    assert pick("text-classification", slow).engine == "ray"
    assert pick("text-classification", repo(cfg)).engine == "tei"  # repo() lists tokenizer.json
    declared = refusal("text-classification", slow, engine="tei")
    assert declared.code == "engine-not-for-model" and "tokenizer.json" in declared.cause, declared
    mlm = {"architectures": ["XForMaskedLM"], "model_type": ENCODER}
    sparse = parse({"config.json", "vocab.txt", "model.safetensors"}, {"config.json": json.dumps(mlm).encode()})
    only = refusal("sparse-embeddings", sparse)  # TEI is the task's only engine
    assert only.code == "engine-not-for-model" and "tokenizer.json" in only.cause, only


def test_tei_serves_only_a_weight_layout_its_backend_loads():
    """Task 13 review M8: TEI 1.9.4's candle backend loads a root model.safetensors, a root pytorch_model.bin, or a
    root model.safetensors.index.json with its shards (backends/candle/src/lib.rs:170-211), and exits with `Error:
    Could not create backend` on any other layout staging keeps (sharded pickles, .pt, .pth, .ckpt, weights only in a
    folder). Such a repo isn't TEI's: plan takes the task's next engine, or refuses naming the files, before a paid
    start."""
    cfg = {"architectures": ["XForSequenceClassification"], "model_type": ENCODER, "id2label": {"0": "a", "1": "b"}}

    def layout(*names: str):
        return parse({"config.json", TEI_TOKENIZER, *names}, {"config.json": json.dumps(cfg).encode()})

    for ok in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"):
        assert pick("text-classification", layout(ok)).engine == "tei", ok
    odd = [
        ("pytorch_model-00001-of-00002.bin", "pytorch_model.bin.index.json"),
        ("model.pt",),
        ("x/model.safetensors",),
    ]
    for names in odd:
        assert pick("text-classification", layout(*names)).engine == "ray", names
    declared = refusal("text-classification", layout("model.ckpt"), engine="tei")
    assert declared.code == "engine-not-for-model" and "model.safetensors" in declared.cause, declared
    mlm = parse(
        {"config.json", TEI_TOKENIZER, "model.pth"},
        {"config.json": json.dumps({"architectures": ["XForMaskedLM"], "model_type": ENCODER}).encode()},
    )
    assert refusal("sparse-embeddings", mlm).code == "engine-not-for-model"  # TEI is the task's only engine


def test_a_tei_encoder_whose_one_long_input_outlasts_the_queue_on_a_cpu_goes_to_a_gpu_by_default():
    """Final re-review SEL-RR-1: as ASR_GPU_BYTES does for speech, an encoder whose one maximum-length input takes
    longer than QUEUE_S on a CPU copy (2.27 GB in float32 at 8192 tokens: about 144 s) goes to TEI on a GPU under goal
    balanced, with a note saying why. Goal cost and a CPU instance type keep the CPU (plan warns: the target's test);
    the same weights at 512 tokens, inside the queue, stay on the CPU."""
    if "gpu" not in images.FAMILIES["tei"]:  # pragma: no cover  TEI CUDA is on the allowlist (spike V)
        pytest.skip("no TEI GPU image")
    weights = 2_270_000_000

    def long(length: int):
        return repo(
            {"architectures": ["XModel"], "model_type": ENCODER, "max_position_embeddings": length + 2},
            modules_dot_json=MODULES,
            sentence_bert_config_dot_json={"max_seq_length": length},
            **{"1_Pooling__config_dot_json": POOL},
        )

    moved = pick("embeddings", long(8192), weights=weights)
    assert (moved.engine, moved.accelerator) == ("tei", "gpu"), moved
    note = next(n for n in moved.notes if n.startswith("TEI on a GPU"))
    # the seconds come from the product's own estimate (tei_input_s, bounded in test_engine_env): this checks the
    # note names the input, says the estimate is a CPU copy's and offers the fix, never what the rate works out to
    assert "8192 tokens" in note and "s on a CPU copy" in note and 'goal = "cost"' in note, note
    assert "(inputs that long then time out)" in note, note  # past the 60 s reply cap
    # consent-init-3: a weight whose estimate lands between QUEUE_S and the reply cap (0.866 GB) gets the softer
    # wording. The bound is asserted from the product's own estimate, never from the seconds it works out to.
    from gpubox.targets.sagemaker.engine_env import QUEUE_S, tei_input_s

    assert QUEUE_S < tei_input_s(866_000_000, "cpu", 8192) < 60
    close = next(n for n in pick("embeddings", long(8192), weights=866_000_000).notes if n.startswith("TEI on a GPU"))
    assert "s on a CPU copy" in close and "(inputs that long then may time out)" in close, close
    cost = pick("embeddings", long(8192), weights=weights, goal="cost")
    assert cost.accelerator == "cpu" and not any(n.startswith("TEI on a GPU") for n in cost.notes)
    assert pick("embeddings", long(8192), weights=weights, instance_type="ml.c6i.xlarge").accelerator == "cpu"
    short = pick("embeddings", long(512), weights=weights)
    assert short.accelerator == "cpu" and not any(n.startswith("TEI on a GPU") for n in short.notes)
    capped = pick("embeddings", long(8192), weights=weights, engine_args={"max_batch_tokens": 512})
    assert capped.accelerator == "cpu"  # the length cap the user set: TEI cuts at 512, inside the queue
    assert refused("embeddings", long(512), weights=weights, engine_args={"max_batch_tokens": "many"}) != ""


def test_remote_code_on_tei_and_a_repo_the_library_cant_load():
    """R54: TEI support is its own model types; auto_map alone refuses nothing TEI implements itself."""
    auto = {"AutoModel": "m.X"}
    own = encoder(config_dot_json={"architectures": ["XModel"], "model_type": ENCODER, "auto_map": auto})
    assert pick("embeddings", own).engine == "tei"
    foreign = encoder(config_dot_json={"architectures": ["XModel"], "model_type": "made-up", "auto_map": auto})
    assert refused("embeddings", foreign) == "remote-code"
    unknown = encoder(config_dot_json={"architectures": ["XModel"], "model_type": "made-up"})
    assert (pick("sentence-similarity", unknown).task, pick("embeddings", unknown).task) == ("embeddings", "embeddings")
    assert pick("embeddings", unknown).engine == "ray"  # E1: a type neither engine runs goes to the Ray app
    for mt in sorted(TEI.remote_code_types & TEI.model_types("cpu"))[:1]:  # TEI's own implementation of the family
        family = encoder(config_dot_json={"architectures": ["XModel"], "model_type": mt, "auto_map": auto})
        assert pick("embeddings", family).engine == "tei"
    remote_llm = repo({**LLM, "architectures": ["MadeUpForCausalLM"], "auto_map": auto}, chat_template_dot_jinja=b"x")
    assert refused("chat", remote_llm) == "remote-code"
    # the rule above is about the MODEL class; a config class is different, because config.json must parse first
    config_class = {"AutoConfig": "m.XConfig", "AutoModel": "m.X"}
    own_config = repo({**LLM, "auto_map": config_class}, chat_template_dot_jinja=b"x")
    assert refused("chat", own_config) == "remote-code"  # vLLM serves the architecture and still can't read the config
    model_only = repo({**LLM, "auto_map": {"AutoModel": "m.X"}}, chat_template_dot_jinja=b"x")
    assert pick("chat", model_only).engine == "vllm"  # R54 again: vLLM's own implementation needs no repo code

    raw = parse({"config.json", "model.pth"}, {"config.json": json.dumps({"dim": 512}).encode()})
    sel = pick("text-to-speech", raw)
    assert sel.engine == "ray" and "default-load-unfit" in {w["code"] for w in sel.warnings}
    pth = parse({"config.json", "model.pth"}, {"config.json": json.dumps({"model_type": "x"}).encode()})
    unfit = pick("text-to-speech", pth).warnings[0]
    assert "only raw checkpoint files" in unfit["message"]
    # N4: the reason as its own field, for init's README and text (never parsed out of the message)
    assert unfit["reason"].endswith("this repo has only raw checkpoint files") and unfit["message"].startswith(
        unfit["reason"]
    )
    assert next(w for w in sel.warnings if w["code"] == "default-load-unfit")["reason"].endswith(
        "no model_type in config.json"
    )


def test_tei_cuda_only_types_run_only_an_fp16_checkpoint():
    """R57: the model types TEI implements only on CUDA (tei.json's GPU list minus its CPU list) run only in fp16 with
    flash attention (TEI's lib.rs at the pinned commit), so another checkpoint dtype would be cast: not TEI."""
    if not CUDA_ONLY:
        pytest.skip("tei.json lists no CUDA-only model type")
    cfg = {"architectures": [POOLING_ARCH], "model_type": CUDA_ONLY[0]}
    half = encoder(config_dot_json={**cfg, "torch_dtype": "float16"})
    bf16 = encoder(config_dot_json={**cfg, "torch_dtype": "bfloat16"})
    sel = pick("embeddings", half)
    assert (sel.engine, sel.accelerator) == ("tei", "gpu")  # balanced: the CPU image doesn't run it
    err = refusal("embeddings", bf16)
    assert err.code == "engine-not-for-model" and "fp16" in err.cause and 'engine = "vllm"' in err.fix
    err = refusal("embeddings", bf16, engine="tei")
    assert err.code == "engine-not-for-model" and err.engine == "tei"
    assert refused("embeddings", half, instance_type="ml.c6i.xlarge") == "architecture-unsupported"  # CUDA only


def test_a_bf16_checkpoint_of_a_cuda_only_tei_type_is_cast_only_as_an_accepted_risk():
    """Task 9's carry (Task 10 review M11): engine = "tei" with --accept-quality-risk serves a bf16 checkpoint of a
    CUDA-only type at float16, the cast recorded as the accepted risk; never picked unasked, never unaccepted."""
    if not CUDA_ONLY:
        pytest.skip("tei.json lists no CUDA-only model type")
    cfg = {"architectures": [POOLING_ARCH], "model_type": CUDA_ONLY[0], "torch_dtype": "bfloat16"}
    bf16 = encoder(config_dot_json=cfg)
    sel = pick("embeddings", bf16, engine="tei", accept_quality_risk=True)
    assert (sel.engine, sel.accelerator, sel.accepted_risks) == ("tei", "gpu", ("dtype=float16 (cast from bfloat16)",))
    assert refusal("embeddings", bf16, engine="tei").code == "engine-not-for-model"  # not accepted
    undeclared = refusal("embeddings", bf16, accept_quality_risk=True)  # never cast unasked, accepted or not
    assert undeclared.code == "engine-not-for-model" and "set engine = " in undeclared.fix
    half = encoder(config_dot_json={**cfg, "torch_dtype": "float16"})
    assert pick("embeddings", half, engine="tei", accept_quality_risk=True).accepted_risks == ()


def test_the_d6_refusal_says_why_and_how():
    with pytest.raises(GpuboxError) as e:
        TeiSelector().select(ask("embeddings", repo(LLM_TEI)))
    assert "decision D6" in e.value.cause and 'goal = "cost"' in e.value.cause
    with pytest.raises(GpuboxError) as e:
        TeiSelector().select(ask("embeddings", repo(LLM)))
    assert "decision D6" in e.value.cause and "goal" not in e.value.cause  # TEI doesn't list the model type


def test_tei_serves_a_classifier_head_only_where_its_model_loads_one():
    """Re-review N1: TEI v1.9.4 refuses the classifier head for some model types it lists (their candle model's
    Classifier arm bails; tei.json classifier_types). Such a reranker or classifier goes to the task's next engine."""
    assert "qwen3" in TEI.model_types("cpu") and "qwen3" not in TEI.classifiers("cpu")
    reranker = repo({**LLM, "model_type": "qwen3", "architectures": [SEQ_ARCH], "num_labels": 1})
    cheap = pick("text-ranking", reranker, goal="cost")
    assert (cheap.engine, cheap.runner) == ("vllm", "pooling")  # TEI can't load it, vLLM scores with its own head
    assert not any("TEI on CPU" in n for n in pick("text-ranking", reranker).notes)  # nor recommends it
    declared = refusal("text-ranking", reranker, engine="tei")
    assert declared.code == "engine-not-for-model" and "classifier" in declared.cause and "vllm" in declared.fix
    with pytest.raises(GpuboxError) as e:
        TeiSelector().select(ask("text-ranking", reranker))
    assert "decision D6" in e.value.cause and "goal" not in e.value.cause  # no cheaper TEI to point at
    labels = {"0": "a", "1": "b"}
    mpnet = {"architectures": ["MPNetForSequenceClassification"], "model_type": "mpnet", "id2label": labels}
    assert pick("text-classification", repo(mpnet)).engine == "ray"  # Ray's pipeline serves it; TEI can't start
    two = {"architectures": ["XForSequenceClassification"], "model_type": "distilbert", "id2label": labels}
    assert pick("text-classification", repo(two)).engine == "tei"  # TEI's CPU model loads it
    on_gpu = pick("text-classification", repo(two), instance_type="ml.g6.xlarge")
    assert on_gpu.engine == "ray"  # TEI's flash model doesn't


def test_a_head_only_tei_s_cpu_loads_runs_on_the_cpu():
    """Re-review 2 M-c: TEI's flash model refuses a distilbert classifier head; its CPU model loads it. So a GPU goal
    runs a distilbert cross-encoder on TEI's CPU, with a note, and a pinned GPU type is refused naming the CPU route."""
    cross = repo({"architectures": ["XForSequenceClassification"], "model_type": "distilbert", "id2label": {"0": "s"}})
    for goal in ("latency", "throughput", "balanced"):
        sel = pick("text-ranking", cross, goal=goal)
        assert (sel.engine, sel.accelerator) == ("tei", "cpu"), goal
    assert any("CPU" in n and "classifier" in n for n in pick("text-ranking", cross, goal="latency").notes)
    assert not any("classifier" in n for n in pick("text-ranking", cross).notes)  # balanced: the CPU anyway
    err = refusal("text-ranking", cross, instance_type="ml.g6.xlarge")
    assert err.code == "engine-not-for-model" and "instance_type" in err.fix and "ml.c6i.xlarge" in err.fix
