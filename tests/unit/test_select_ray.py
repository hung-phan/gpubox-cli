"""Ray's selection (contracts/select/ray.py): the task's runtime or own code, speech on CPU or GPU, and the Ray app
for an embedder or a reranker the engines refused (E1): pure."""

import json

import pytest

from gpubox.contracts.select import (
    select,
)
from gpubox.detect.configs import parse
from gpubox.detect.rules import TaskChoice
from tests.unit.test_select import ENCODER, MODULES, REMOTE, V, encoder, meta, pick, refusal, refused, repo


def test_ray_tasks_check_the_head_the_tokenizer_and_remote_code():
    ok = {"architectures": ["XForTokenClassification"], "model_type": "x"}
    assert pick("token-classification", repo(ok, tokenizer_dot_json={})).engine == "ray"
    assert refused("token-classification", repo({**ok, "architectures": ["XModel"]})) == "head-mismatch"
    spm = parse({"config.json", "spiece.model"}, {"config.json": json.dumps(ok).encode()})
    assert refused("token-classification", spm) == "tokenizer-needs-sentencepiece"
    assert refused("token-classification", repo({**ok, "auto_map": {"AutoModel": "m.X"}})) == "remote-code"
    assert refused("token-classification", repo(ok), engine_args={"pooling": "mean"}) == "engine-args-for-ray"
    gpu = pick("token-classification", repo(ok), instance_type="ml.g6.xlarge")
    assert (gpu.engine, gpu.accelerator) == ("ray", "gpu")
    image_cfg = {"architectures": ["XForImageClassification"], "model_type": "x"}
    image = parse({"config.json", "spiece.model"}, {"config.json": json.dumps(image_cfg).encode()})
    assert pick("image-classification", image).engine == "ray"  # a media task reads no tokenizer


def test_trust_remote_code_lifts_rays_remote_code_refusal_and_falls_back_from_a_refusing_engine():
    """Part B: the human's opt-in lets the task's Ray app run the repo's code; engines keep refusing, and each fix
    names what the user can do: the key where the task has a Ray app, init --custom always."""
    ok = {"architectures": ["XForTokenClassification"], "model_type": "x", "auto_map": {"AutoModel": "m.X"}}
    fix = refusal("token-classification", repo(ok)).fix
    assert "trust_remote_code = true" in fix and "gpubox init <model> --custom" in fix
    assert pick("token-classification", repo(ok), trust_remote_code=True).engine == "ray"
    head = {
        "architectures": ["XForSequenceClassification"],
        "model_type": "made-up",
        "id2label": {"0": "a", "1": "b"},
        "auto_map": {"AutoModel": "m.X"},
    }
    assert refused("text-classification", repo(head)) == "remote-code"  # TEI's, then Ray's: the first is shown
    assert pick("text-classification", repo(head), trust_remote_code=True).engine == "ray"  # TEI refuses: Ray's app
    own = {
        "architectures": ["Guard"],
        "model_type": "made-up",
        "id2label": {"0": "a", "1": "b"},
        "auto_map": {"AutoModelForSequenceClassification": "m.Guard"},
    }
    assert pick("text-classification", repo(own), trust_remote_code=True).engine == "ray"  # auto_map names the head
    assert (
        refused("text-classification", repo({**own, "auto_map": {"AutoModel": "m.Guard"}}), trust_remote_code=True)
        == "remote-code"
    )  # no head: TEI's refusal shows, Ray's was head-mismatch
    embed = encoder(config_dot_json={"architectures": ["XModel"], "model_type": "made-up", "auto_map": {"A": "m.X"}})
    assert pick("embeddings", embed, trust_remote_code=True).engine == "ray"  # E1: the embeddings Ray app
    sim = pick("sentence-similarity", embed, trust_remote_code=True)  # TEI-only task: the embeddings Ray app
    assert (sim.task, sim.engine) == ("embeddings", "ray")


def test_a_tei_or_ray_task_that_falls_to_ray_refuses_the_tei_args():
    multi = {
        "architectures": ["XForSequenceClassification"],
        "model_type": ENCODER,
        "id2label": {"0": "a", "1": "b"},
        "problem_type": "multi_label_classification",
    }
    assert refused("text-classification", repo(multi), engine_args={"auto_truncate": True}) == "engine-args-for-ray"


def test_speech_goes_to_vllm_on_a_gpu_and_to_ray_on_cpu():
    arch = sorted(V.transcription)[0]
    asr = repo({"architectures": [arch], "model_type": "x"})
    task = "automatic-speech-recognition"
    assert pick(task, asr).engine == "ray"  # small, balanced: Ray on CPU
    assert pick(task, asr, goal="latency").engine == "vllm"
    assert pick(task, asr, weights=1_600_000_000).engine == "vllm"  # over the CPU line
    assert pick(task, asr, instance_type="ml.g6.xlarge").engine == "vllm"
    assert pick(task, asr, instance_type="ml.c6i.xlarge").engine == "ray"
    assert refused(task, asr, engine="vllm", instance_type="ml.c6i.xlarge") == "engine-needs-gpu"
    assert pick(task, asr, engine="vllm").engine == "vllm"  # declared: no size rule


def test_speech_vllm_doesnt_transcribe_goes_to_ray_on_a_gpu_over_the_bound_or_for_a_gpu_goal():
    """Final review F2: the speech bound and a GPU goal put speech on a GPU whatever serves it. When vLLM doesn't
    transcribe the architecture, Ray serves it on a GPU (Ray CUDA), and a note says why: vLLM's refusal, and the goal
    or the bound. A small model under goal balanced stays on Ray's CPU, and instance_type still picks either."""
    from gpubox.contracts.select import ASR_GPU_BYTES

    arch, task = "XForCTC", "automatic-speech-recognition"
    assert arch not in V.transcription
    asr = repo({"architectures": [arch], "model_type": "x"})
    small = pick(task, asr)
    assert (small.engine, small.accelerator) == ("ray", "cpu") and not any("GPU" in n for n in small.notes), small
    fast = pick(task, asr, goal="latency")
    assert (fast.engine, fast.accelerator) == ("ray", "gpu"), fast
    assert any(n.startswith("Ray on a GPU") and "goal latency" in n and "vLLM" in n for n in fast.notes), fast.notes
    for goal in ("balanced", "cost"):
        big = pick(task, asr, weights=ASR_GPU_BYTES + 1_000_000, goal=goal)
        assert (big.engine, big.accelerator) == ("ray", "gpu"), big
        assert any(n.startswith("Ray on a GPU") and "CPU speech bound" in n for n in big.notes), big.notes
        assert not any(n.startswith("goal cost, yet a GPU") for n in big.notes), big.notes
    pinned = pick(task, asr, goal="latency", instance_type="ml.c6i.xlarge")
    assert (pinned.engine, pinned.accelerator) == ("ray", "cpu")
    # final re-review SEL-RR-3: a declared engine = "ray" keeps the goal and the bound (instance_type is the override)
    for kw, why in (({"goal": "latency"}, "goal latency"), ({"weights": 3 * ASR_GPU_BYTES}, "CPU speech bound")):
        declared = pick(task, asr, engine="ray", **kw)
        assert (declared.engine, declared.accelerator) == ("ray", "gpu"), declared
        assert any(n.startswith("Ray on a GPU") and why in n for n in declared.notes), declared.notes
    small_declared = pick(task, asr, engine="ray")
    assert small_declared.accelerator == "cpu" and not any("GPU" in n for n in small_declared.notes)
    assert pick(task, asr, engine="ray", goal="latency", instance_type="ml.c6i.xlarge").accelerator == "cpu"


def test_the_asr_cpu_bound_is_the_slowest_measurement():
    """ASR_GPU_BYTES is the largest speech model, in the float32 bytes its CPU copy runs (sizing.cpu_bytes), whose 60 s
    clip ends inside a 50 s target on the IC's cores: 5 s (10%) of headroom inside the stubs' 55 s deadline (re-review
    m-1), since separate container starts of the same run vary by more than one 100 MB step of the bound. It is scaled
    about linearly with the weights from the slowest record in docs/spikes/te/ray-cpu.json, then rounded down to a
    multiple of 100 MB. The records are T1's local `asr` (Task 16) and, once Task 19's T2 has run, `asr_ic` on the IC
    itself, each saying how it was timed (`protocol`). So a new record is a data update: this test names the value to
    set. A record counts only if its decode reached the token cap in both of the clip's 30 s windows (review M1): one
    that stopped early would time less work, and raise the bound."""
    from pathlib import Path

    from gpubox.contracts.select import ASR_GPU_BYTES
    from gpubox.targets.sagemaker.render import CPU_IC

    target_s = 50
    data = json.loads((Path(__file__).resolve().parents[2] / "docs/spikes/te/ray-cpu.json").read_text())
    records = [data[k] for k in ("asr", "asr_ic") if k in data]
    assert "asr" in data
    for r in records:
        assert (r["audio_s"], r["cpus"]) == (60, CPU_IC["NumberOfCpuCoresRequired"]), r
        assert r["decoded_tokens"] >= 0.9 * 2 * r["token_cap"] and r["protocol"], r
    fits = min(r["cpu_bytes"] * target_s / r["seconds"] for r in records)
    want = int(fits // 100_000_000) * 100_000_000
    # the threshold must not promise more than the slowest record supports; a lower one only sends more to GPU
    assert want >= ASR_GPU_BYTES, f"set select.ASR_GPU_BYTES = {want:_} (the slowest record: {fits:,.0f} bytes)"


def test_speech_is_sized_in_the_float32_its_cpu_copy_runs():
    """Task 16 review I1: the speech bound compares the bytes the CPU copy runs (sizing.cpu_bytes), never the staged
    ones. A half-precision checkpoint under the bound as stored, but over it in float32, goes to vLLM. A repo whose
    staged bytes are mostly a second weight variant stays on Ray when its float32 weights are under the bound. Without
    the Hub's count, the config's dtype says how wide the staged weights are."""
    from dataclasses import replace

    from gpubox.contracts.select import ASR_GPU_BYTES

    arch, task = sorted(V.transcription)[0], "automatic-speech-recognition"
    asr = repo({"architectures": [arch], "model_type": "x"})
    choice = TaskChoice(task, "test", ())
    params = ASR_GPU_BYTES // 4 + 1  # just over the bound in float32
    half = replace(meta(), dtypes=(("F16", params),))
    assert select(half, asr, choice=choice, weights_bytes=2 * params).engine == "vllm"
    variants = replace(meta(), dtypes=(("F32", ASR_GPU_BYTES // 8),))
    assert select(variants, asr, choice=choice, weights_bytes=3 * ASR_GPU_BYTES).engine == "ray"
    half_config = repo({"architectures": [arch], "model_type": "x", "torch_dtype": "float16"})
    assert pick(task, half_config, weights=ASR_GPU_BYTES // 2 + 1).engine == "vllm"
    assert pick(task, asr, weights=ASR_GPU_BYTES // 2 + 1).engine == "ray"


def test_a_quantized_speech_checkpoint_goes_to_vllm_never_called_small():
    """Task 16 re-review I-1: select narrows a quantized checkpoint to vLLM, the one engine gpubox gives it (Ray
    refuses quantized-needs-vllm), so vLLM never declines one as "a small speech model on CPU: Ray serves it", which
    left a refusal naming an engine that refuses it too: vLLM's own checks decide. A GPTQ checkpoint whose float32
    bytes would be under the bound goes to vLLM; its packed weights count at 4 bytes an element (sizing.cpu_bytes),
    so a real one (a GPTQ whisper-medium, tests/integration/hub/test_select_hub.py) is over the bound anyway."""
    from dataclasses import replace

    from gpubox.contracts.select import ASR_GPU_BYTES

    arch, task = sorted(V.transcription)[0], "automatic-speech-recognition"
    quant = {"quant_method": "gptq", "bits": 4}
    gptq = repo({"architectures": [arch], "model_type": "x", "quantization_config": quant})
    small = replace(meta(), dtypes=(("F16", 1_000_000), ("I32", 1_000_000)))  # 8 MB as it would run
    sel = select(small, gptq, choice=TaskChoice(task, "test", ()), weights_bytes=4_000_000)
    assert (sel.engine, sel.accelerator) == ("vllm", "gpu"), sel
    assert pick(task, gptq, weights=ASR_GPU_BYTES // 8).engine == "vllm"  # no count: the same
    assert refused(task, gptq, engine="ray") == "quantized-needs-vllm"  # what Ray says


def test_a_remote_code_embedder_goes_to_the_ray_app_with_the_opt_in_and_its_checks():
    """E1: with trust_remote_code, the embedder TEI and vLLM refuse goes to the embeddings Ray app, which runs the
    repo's own pooling or refuses what it can't run as the model does; without the key the refusal stays."""
    own = encoder(config_dot_json=REMOTE)
    sel = pick("embeddings", own, trust_remote_code=True)
    assert (sel.engine, sel.accelerator, sel.warnings) == ("ray", "cpu", ())
    assert refused("embeddings", own) == "remote-code"
    bare = repo(REMOTE)  # no modules.json, no Pooling config: mean, normalized, and said
    assert [w["code"] for w in pick("embeddings", bare, trust_remote_code=True).warnings] == [
        "embeddings-pooling-guessed"
    ]
    dense = [*MODULES, {"path": "3_Dense", "type": "sentence_transformers.models.Dense"}]
    assert refused("embeddings", encoder(config_dot_json=REMOTE, modules_dot_json=dense), trust_remote_code=True) == (
        "remote-code"  # TEI's refusal shows: the Ray app refused module-unsupported
    )
    assert (
        refused(
            "embeddings", encoder(config_dot_json=REMOTE, modules_dot_json=dense), engine="ray", trust_remote_code=True
        )
        == "module-unsupported"
    )
    both = {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": True}
    two = encoder(config_dot_json=REMOTE, **{"1_Pooling__config_dot_json": both})
    assert refused("embeddings", two, engine="ray", trust_remote_code=True) == "pooling-unsupported"
    maxed = encoder(config_dot_json=REMOTE, **{"1_Pooling__config_dot_json": {"pooling_mode_max_tokens": True}})
    assert pick("embeddings", maxed, trust_remote_code=True).engine == "ray"  # a mode TEI lacks, the app runs
    head = {**REMOTE, "architectures": ["XForSequenceClassification"]}
    assert refused("embeddings", encoder(config_dot_json=head), engine="ray", trust_remote_code=True) == "head-mismatch"


def test_with_the_opt_in_the_repos_own_code_wins_over_a_refusing_engine_whatever_its_reason():
    """E1 (the real run): a reranker TEI implements only on fp16 CUDA is refused with a quality gate; with
    trust_remote_code and the repo's own head, the Ray app runs the repo's code instead; without the key, TEI's."""
    own = {
        "architectures": ["Scorer"],
        "model_type": "made-up",
        "id2label": {"0": "s"},
        "auto_map": {"AutoModelForSequenceClassification": "m.Scorer"},
    }
    assert pick("text-ranking", repo(own), trust_remote_code=True).engine == "ray"
    assert refused("text-ranking", repo(own)) != ""


def test_a_remote_code_sentence_similarity_model_falls_back_to_the_embeddings_ray_app():
    """E1 (the real run): most embedders carry the sentence-similarity tag, whose only engine is TEI; when TEI can't
    run the model, the embeddings Ray app serves it (a similarity is two vectors' cosine); without the key, TEI's."""
    own = encoder(config_dot_json=REMOTE)
    sim = pick("sentence-similarity", own, trust_remote_code=True)
    assert (sim.task, sim.engine) == ("embeddings", "ray")
    assert refused("sentence-similarity", own) == "remote-code"


def test_a_remote_code_reranker_goes_to_the_ray_app_only_with_one_label():
    """E1: a one-label sequence head (by its architecture or the class auto_map names) is the rerank app's; any other
    head is head-mismatch, and a reranker an engine serves stays there."""
    one = {**REMOTE, "architectures": ["XForSequenceClassification"], "id2label": {"0": "LABEL_0"}}
    assert pick("text-ranking", repo(one), trust_remote_code=True).engine == "ray"
    named = {**one, "architectures": ["X"], "auto_map": {"AutoModelForSequenceClassification": "m.X"}}
    assert pick("text-ranking", repo(named), trust_remote_code=True).engine == "ray"
    two = {**one, "id2label": {"0": "a", "1": "b"}}
    err = refusal("text-ranking", repo(two), engine="ray", trust_remote_code=True)
    assert err.code == "head-mismatch" and "1-label" in err.cause
    lm = {**REMOTE, "architectures": ["XForCausalLM"]}
    assert refused("text-ranking", repo(lm), engine="ray", trust_remote_code=True) == "head-mismatch"
    cross = repo({"architectures": ["XForSequenceClassification"], "model_type": ENCODER, "id2label": {"0": "s"}})
    assert pick("text-ranking", cross, trust_remote_code=True).engine == "tei"  # unchanged: TEI serves it


def test_the_ray_embeddings_app_reads_one_pooling_mode():
    from gpubox.serve_runtime.stub_embed import pooling_of, unknown_modules

    assert pooling_of({"pooling_mode_lasttoken": True}) == ("lasttoken", True)
    assert pooling_of({"pooling_mode_mean_tokens": True, "include_prompt": False}) == ("mean", False)
    assert pooling_of({"pooling_mode_weightedmean_tokens": True, "pooling_mode_cls_token": False})[0] == "weightedmean"
    assert pooling_of({"pooling_mode": "mean_sqrt_len_tokens"}) == ("mean_sqrt_len_tokens", True)  # the new format
    assert pooling_of({"pooling_mode": ["cls"], "include_prompt": False}) == ("cls", False)
    for bad in (
        {},
        {"pooling_mode_cls_token": True, "pooling_mode_max_tokens": True},
        {"pooling_mode": ["cls", "max"]},
    ):
        with pytest.raises(ValueError, match="one is run"):
            pooling_of(bad)
    with pytest.raises(ValueError, match="doesn't run"):
        pooling_of({"pooling_mode": "magic"})
    assert unknown_modules([*MODULES, {"type": "x.LayerNorm"}, "junk"]) == ["x.LayerNorm"]
