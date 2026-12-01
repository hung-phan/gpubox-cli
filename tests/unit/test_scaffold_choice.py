"""What init writes for a model (Task 10): the task and engine plan would choose, from the Hub files alone, and for a
vLLM or TEI task the contract's route, Content-Type and filled example, with no app/. Pure, on config.json fields as
the Hub has them; the real Hub repos are tests/integration/hub/test_init_engine_tasks.py's."""

import json

import pytest

from gpubox.config import InvokeConfig
from gpubox.contracts import catalog
from gpubox.detect.configs import parse
from gpubox.detect.hub import HubMeta
from gpubox.errors import GpuboxError, UsageError
from gpubox.scaffold.choice import ENGINE_PRESETS, init_choice
from gpubox.scaffold.initializers import eks_node_selector, init_type, init_weight_names
from gpubox.scaffold.invoke import init_invoke, init_routes, init_ui_routes, write_invoke
from gpubox.scaffold.lines import init_lines
from gpubox.targets.eks.hardware import INSTANCE_LABEL
from gpubox.targets.eks.preflight import EKS_LLM_TASKS, EKS_SGLANG_TASKS
from tests.harness.helpers import WAN22, WAN22_STAGED, pipeline_files

DEP = "m-0a1b2c"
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
THINKING = "{% if enable_thinking %}<think>{% endif %}{{ messages }}"


def meta(tag, *, gated=False, library=None) -> HubMeta:
    return HubMeta(
        repo="org/m",
        sha="0" * 40,
        library_name=library,
        pipeline_tag=tag,
        architectures=(),
        tags=(),
        gated=gated,
        files=(("config.json", 1), ("model.safetensors", 1_503_300_328)),
    )


def files(config, **docs):
    texts = {"config.json": json.dumps(config).encode(), **{k: json.dumps(v).encode() for k, v in docs.items()}}
    return parse(set(texts), texts)


def test_a_chat_llm_is_vllm_with_its_reasoning_parser_proposed():
    got = init_choice(meta("text-generation"), files(LLM, tokenizer_config_dot_json={}), "sagemaker", "gpu")
    assert (got.task, got.engine, got.accelerator) == ("completion", "vllm", "gpu")  # no template: completion
    chat = files(LLM, **{"tokenizer_config.json": {"chat_template": THINKING}})
    got = init_choice(meta("text-generation"), chat, "sagemaker", "gpu")
    assert (got.task, got.engine) == ("chat", "vllm") and got.proposed.get("reasoning_parser")
    codes = [w["code"] for w in got.warnings]
    assert "task-note" in codes and "reasoning-max-len" in codes


def test_a_refused_selection_keeps_the_refusing_engines_contract_and_a_refused_task_gets_none():
    reranker = {**LLM, "architectures": ["Qwen3ForCausalLM"]}
    got = init_choice(meta("text-ranking"), files(reranker), "sagemaker", "gpu")
    assert (got.task, got.engine) == ("text-ranking", "vllm")
    assert any(w["code"] == "engine-args-required" for w in got.warnings)
    refused = init_choice(meta("translation"), files(LLM), "sagemaker", "gpu")
    assert (refused.task, refused.engine) == ("translation", "") and refused.warnings[-1]["code"] == "task-refused"
    assert init_routes("translation", "", DEP) == []


def test_init_custom_is_task_custom_on_ray_with_rays_accelerator_for_any_model():
    """Part A1: --custom forces task custom and Ray, whatever the model routes to; the accelerator is Ray's
    selection's (a GPU type gives a GPU), and an LLM gets Ray's generic-app-on-gpu warning."""
    embed = init_choice(
        meta("feature-extraction"),
        files({"architectures": ["XModel"], "model_type": "made-up", "auto_map": {"AutoModel": "m.X"}}),
        "sagemaker",
        "cpu",
        custom=True,
    )
    assert (embed.task, embed.engine, embed.accelerator) == ("custom", "ray", "cpu")
    llm = init_choice(
        meta("text-generation"), files(LLM), "sagemaker", "cpu", instance_type="ml.g6.xlarge", custom=True
    )
    assert (llm.task, llm.engine, llm.accelerator) == ("custom", "ray", "gpu")
    assert "generic-app-on-gpu" in [w["code"] for w in llm.warnings]
    eks = init_choice(meta("text-generation"), files(LLM), "eks", "gpu", custom=True)
    assert (eks.task, eks.engine) == ("custom", "ray")
    guard = files(
        {
            "architectures": ["Guard"],
            "model_type": "made-up",
            "id2label": {"0": "a", "1": "b"},
            "auto_map": {"AutoModelForSequenceClassification": "m.Guard"},
        }
    )
    assert init_choice(meta("text-classification"), guard, "sagemaker", "cpu").warnings[-1]["code"] == "remote-code"
    trusted = init_choice(meta("text-classification"), guard, "sagemaker", "cpu", trust=True)  # --trust-remote-code
    assert (trusted.task, trusted.engine) == ("text-classification", "ray")


def test_eks_keeps_an_llm_that_generates_and_a_gated_repo_gets_the_same_as_any_other():
    """M4b ruling 35: on EKS an LLM that generates keeps vLLM (Ray Serve LLM), with its contract's routes; anything
    else EKS gets is the Ray skeleton. M2b: a gated repo's files are read with the person's own login (without access,
    init stops at gated-repo), so it gets the selection any repo gets."""
    eks = init_choice(meta("text-generation"), files(LLM), "eks", "gpu")
    assert (eks.task, eks.engine) == ("completion", "vllm") and init_routes(eks.task, eks.engine, DEP) == [
        "/v1/completions"
    ]
    reranker = init_choice(meta("text-ranking"), files({**LLM, "architectures": ["Qwen3ForCausalLM"]}), "eks", "gpu")
    assert reranker.engine == "ray"  # refused by select: the skeleton, as before
    pooled = init_choice(meta("feature-extraction"), files(LLM), "eks", "gpu")
    assert (pooled.task, pooled.engine) == ("embeddings", "ray")  # vLLM's pooling runner: not on EKS
    chat = files(LLM, **{"tokenizer_config.json": {"chat_template": THINKING}})
    gated = init_choice(meta("text-generation", gated=True), chat, "sagemaker", "gpu")
    assert gated == init_choice(meta("text-generation"), chat, "sagemaker", "gpu") and gated.proposed


def test_every_task_init_handles_on_eks_plans_there_or_is_refused_at_init():
    """2026-11-10 (examples run): on EKS each catalog task gets the Ray task app whose engine init records (plan then
    serves it on Ray, never TEI), vLLM for a text chat or completion LLM (a refused one keeps vLLM's files and the
    refusal, as on SageMaker), SGLang for video and image generation (EKS step 1, likewise), or engine-not-on-eks at
    init for a task Ray doesn't serve, naming --custom."""
    bert = {"architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384, "num_hidden_layers": 12}
    for name, spec in catalog.load().tasks.items():
        for config in (LLM, bert):
            try:
                got = init_choice(meta(None), files(config), "eks", "gpu", task=name)
            except GpuboxError as e:
                assert "ray" not in spec.engines and name not in EKS_LLM_TASKS | EKS_SGLANG_TASKS, name
                assert e.code == "engine-not-on-eks" and "--custom --on eks" in e.fix, name
                continue
            if name in EKS_LLM_TASKS:
                assert (got.task, got.engine) == (name, "vllm"), name
            elif name in EKS_SGLANG_TASKS:
                assert (got.task, got.engine) == (name, "sglang"), name
            else:
                assert got.engine == "ray" and "ray" in catalog.load().tasks[got.task].engines, name
    refused = init_choice(meta(None), files(bert), "eks", "gpu", task="chat")
    assert refused.engine == "vllm" and refused.warnings[-1].get("refused")


def test_an_eks_instance_type_is_an_ec2_node_type_written_as_the_node_selector():
    """Serving init --on eks --instance-type, as train init's: an EC2 type gpubox knows (never ml.*, which no EKS node
    is labelled), written as [eks] node_selector's instance-type label; train init takes a GPU type only."""
    assert eks_node_selector("p4d.24xlarge") == {INSTANCE_LABEL: "p4d.24xlarge"} and eks_node_selector(None) == {}
    assert eks_node_selector("c6i.xlarge") == {INSTANCE_LABEL: "c6i.xlarge"}
    assert (init_type("c6i.xlarge", "eks"), init_type("g6.xlarge", "eks")) == ("cpu", "gpu")
    for bad, gpu in (("ml.p4d.24xlarge", False), ("zz9.huge", False), ("c6i.xlarge", True)):
        with pytest.raises(UsageError, match="must be an EC2"):
            eks_node_selector(bad, gpu=gpu)
    with pytest.raises(UsageError, match="sagemaker or eks"):
        init_type("ml.g6.xlarge", "bedrock")


def test_the_preset_invoke_and_example_are_the_contracts():
    invoke, body = init_invoke("chat", "vllm", DEP, None)
    assert (invoke.content_type, invoke.custom_attributes, invoke.example) == (
        "application/json",
        "route=/v1/chat/completions",
        "examples/chat.json",
    )
    assert json.loads(body)["messages"]
    tei, tei_body = init_invoke("embeddings", "tei", DEP, {"content": "[MASK]"})
    assert (tei.custom_attributes, tei.example) == (None, "examples/embed.json") and json.loads(tei_body)["inputs"]
    asr, form = init_invoke("automatic-speech-recognition", "vllm", DEP, None)
    assert asr.content_type == catalog.MULTIPART_CONTENT_TYPE and form == catalog.load().example(
        "transcription.multipart"
    )
    # Task 10 review M9: the routes InvokeEndpoint serves, and apart, those only gpubox ui's /r/ serves (translated)
    assert init_routes("embeddings", "tei", DEP) == ["/embed"]
    assert init_ui_routes("embeddings", "tei", DEP) == ["/v1/embeddings"] and init_ui_routes("chat", "vllm", DEP) == []
    assert init_ui_routes("translation", "", DEP) == []


def test_an_sglang_model_is_an_engine_preset_with_the_ping_example(tmp_path):
    """I4, offline: init's choice for a diffusion pipeline SGLang serves (the Wan2.2 fixture's files) is an engine
    preset, so init writes no app/ and stages no code, and its [invoke] is the jobs route's ping example (the real
    `gpubox init` on the Hub repo: tests/integration/hub/test_init_engine_tasks.py)."""
    texts = pipeline_files(WAN22)
    m = HubMeta(
        repo="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        sha="0" * 40,
        library_name="diffusers",
        pipeline_tag="text-to-video",
        architectures=(),
        tags=(),
        gated=False,
        files=WAN22_STAGED,
    )
    got = init_choice(m, parse({n for n, _ in WAN22_STAGED}, texts), "sagemaker", "gpu")
    assert (got.task, got.engine, got.accelerator, got.proposed, got.warnings) == (
        "text-to-video",
        "sglang",
        "gpu",
        {},
        [],
    )
    assert got.engine in ENGINE_PRESETS and not any(
        f.endswith(".py") for f in init_weight_names(WAN22_STAGED, code=False)
    )
    invoke = write_invoke(tmp_path, task=got.task, engine=got.engine, dep=DEP, mask_token=None)
    assert invoke == InvokeConfig("application/json", "application/json", None, "examples/jobs-ping.json")
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()] == [invoke.example]
    assert json.loads((tmp_path / invoke.example).read_text()) == {"op": "ping"}
    assert init_routes(got.task, got.engine, DEP) == ["/jobs"]


def test_write_invoke_writes_inits_example_and_returns_inits_invoke(tmp_path):
    """Task 12 Step 1: write_invoke is init's preset branch on its own (init_invoke, then the example under
    examples/), so what T2.retarget writes for a model it swaps in is what `gpubox init` writes for that model: a vLLM
    preset's route= and catalog example, TEI's none and its native example. An example already there is kept, as init
    keeps one."""
    pinned = {
        ("chat", "vllm"): InvokeConfig(
            "application/json", "application/json", "route=/v1/chat/completions", "examples/chat.json"
        ),
        ("embeddings", "tei"): InvokeConfig("application/json", "application/json", None, "examples/embed.json"),
    }
    for (task, engine), want in pinned.items():
        d = tmp_path / engine
        invoke, body = init_invoke(task, engine, DEP, None)
        assert invoke == want
        assert write_invoke(d, task=task, engine=engine, dep=DEP, mask_token=None) == want
        assert sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()) == [want.example]
        assert (d / (want.example or "")).read_bytes() == body
    mine = tmp_path / "vllm" / "examples" / "chat.json"
    mine.write_bytes(b'{"mine": true}')
    write_invoke(tmp_path / "vllm", task="chat", engine="vllm", dep=DEP, mask_token=None)
    assert mine.read_bytes() == b'{"mine": true}'


def test_init_names_a_route_only_gpubox_ui_serves_as_such():
    doc = {
        "app_dir": "/a",
        "model": "org/e",
        "edit": [],
        "engine": "tei",
        "task": "embeddings",
        "target": "eks",
        "routes": ["/embed"],
        "ui_routes": ["/v1/embeddings"],
        "accelerator": "cpu",
        "engine_args": {},
    }
    assert init_lines(doc)[0] == (
        "Nothing to edit: tei serves org/e with the embeddings API (/embed; gpubox ui's /r/ "
        "also serves /v1/embeddings, translated)."
    )


def test_a_repos_mask_token_fills_the_example_only_when_it_is_one():
    """The tokenizer's mask_token (a string, or an AddedToken table) at most MASK_MAX characters, cap + 1 refused."""
    from gpubox.scaffold.invoke import MASK_MAX

    cases = (
        ("<mask>", "<mask>"),
        ({"content": "<m>"}, "<m>"),
        ("x" * MASK_MAX, "x" * MASK_MAX),
        ("x" * (MASK_MAX + 1), "[MASK]"),
        (3, "[MASK]"),
        ("", "[MASK]"),
    )
    for mask, want in cases:
        _, body = init_invoke("fill-mask", "ray", DEP, mask)
        assert json.loads(body)["inputs"] == f"Paris is the {want} of France", mask


def test_init_says_nothing_needs_editing_for_a_preset_and_names_the_proposed_args():
    doc = {
        "app_dir": "/a b",
        "model": "org/m",
        "edit": [],
        "engine": "vllm",
        "task": "chat",
        "target": "sagemaker",
        "routes": ["/v1/chat/completions"],
        "accelerator": "gpu",
        "engine_args": {"reasoning_parser": "qwen3"},
    }
    lines = init_lines(doc)
    assert lines[0] == "Nothing to edit: vllm serves org/m with the chat API (/v1/chat/completions)."
    assert lines[1].startswith("Hint: task chat on vllm;")
    assert lines[2].startswith("[engine_args] reasoning_parser = 'qwen3': proposed")
    assert lines[3] == "Next: gpubox plan --dir '/a b'"
    ray = init_lines({**doc, "edit": ["app/deployment.py"], "engine_args": {}, "target": "eks"})
    assert ray[0].startswith("Edit app/deployment.py to load and call org/m") and ray[1].startswith("Next:")


def test_inits_hint_names_the_type_init_was_given_instead_of_the_one_plan_would_pick():
    doc = {
        "app_dir": "/a",
        "model": "org/m",
        "edit": [],
        "engine": "vllm",
        "task": "chat",
        "target": "sagemaker",
        "routes": ["/v1/chat/completions"],
        "accelerator": "gpu",
        "engine_args": {},
        "instance_type": "ml.g6.xlarge",
    }
    hint = init_lines(doc)[1]
    assert hint.startswith("Hint: task chat on vllm; plan uses ml.g6.xlarge ($") and "instance_type" in hint
    assert "plan picks" not in hint
    assert "plan picks a GPU instance" in init_lines({**doc, "instance_type": None})[1]


def test_init_says_why_a_task_app_needs_its_load_written_from_the_warnings_reason():
    """N4: the reason is the default-load-unfit warning's own field, whatever its message says."""
    doc = {
        "app_dir": "/a",
        "model": "org/raw",
        "edit": ["app/deployment.py"],
        "engine": "ray",
        "task": "text-to-speech",
        "target": "sagemaker",
        "routes": ["/v1/audio/speech"],
        "accelerator": "cpu",
        "engine_args": {},
        "warnings": [
            {
                "code": "default-load-unfit",
                "message": "worded otherwise",
                "reason": "this repo has only raw checkpoint files",
            }
        ],
    }
    assert init_lines(doc)[0] == (
        "Edit app/deployment.py to load and call org/raw: this repo has only raw checkpoint files."
    )


def test_an_added_one_label_classifier_is_read_as_text_ranking_on_an_engine():
    from gpubox.scaffold.choice import add_model_choice

    scorer = files(
        {
            "architectures": ["XLMRobertaForSequenceClassification"],
            "model_type": "xlm-roberta",
            "id2label": {"0": "LABEL_0"},
        }
    )
    plain = init_choice(meta("text-classification"), scorer, "sagemaker", "gpu")
    assert plain.engine not in ENGINE_PRESETS and any("text-ranking" in w["message"] for w in plain.warnings)
    got = add_model_choice(meta("text-classification"), scorer, "sagemaker", "gpu", instance_type="ml.g6.12xlarge")
    assert got.task == "text-ranking" and got.engine in ENGINE_PRESETS
    two = files(
        {"architectures": ["BertForSequenceClassification"], "model_type": "bert", "id2label": {"0": "NEG", "1": "POS"}}
    )
    assert add_model_choice(meta("text-classification"), two, "sagemaker", "gpu").task == "text-classification"


def test_a_refused_choice_says_plan_refuses_it_never_nothing_to_edit():
    guard = files(
        {
            "architectures": ["Guard"],
            "model_type": "made-up",
            "id2label": {"0": "a", "1": "b"},
            "auto_map": {"AutoModelForSequenceClassification": "m.Guard"},
        }
    )
    got = init_choice(meta("text-classification"), guard, "sagemaker", "cpu")
    doc = {
        "app_dir": "/a",
        "model": "org/m",
        "edit": [],
        "engine": got.engine,
        "task": got.task,
        "target": "eks",
        "routes": ["/predict"],
        "accelerator": "cpu",
        "engine_args": {},
        "warnings": got.warnings,
    }
    assert init_lines(doc)[0] == (
        "gpubox plan refuses org/m as it is (remote-code): the remote-code warning below says the fix. "
        "/a holds only this refused scaffold: run init again with --dir <new dir>, or delete it first."
    )  # trial 14: the next init into the same folder fails app-dir-exists


def test_on_eks_a_sentence_similarity_model_gets_the_embeddings_ray_app():
    """The real EKS run: EKS runs no TEI, so a model the Hub tags sentence-similarity is the embeddings task's Ray app."""
    sim = init_choice(
        meta("sentence-similarity"), files({"architectures": ["XModel"], "model_type": "bert"}), "eks", "cpu"
    )
    assert (sim.task, sim.engine) == ("embeddings", "ray")


def test_a_target_with_no_selection_gets_the_ray_skeleton():
    """Bedrock gets no selection: init_choice returns the task's Ray skeleton without reading an engine."""
    got = init_choice(meta("text-generation"), files(LLM), "bedrock", "gpu")
    assert (got.task, got.engine, got.proposed) == ("completion", "ray", {})


def test_the_two_warnings_init_adds_name_what_blocks_the_next_command_and_whose_fix_it_is():
    """Cold-start trials, 2026-11-19: two agents following the skill verbatim died after init, one at `plan`
    (`no-region`, because init had silently recorded no region) and one on a CPU it never asked for (own code has no
    model to size). Both warnings name the next command they block, and the no-region one names which half of the
    fix the agent may run (the flag) and which is the person's (the config line)."""
    from gpubox.scaffold.choice import blank_cpu_warning, no_region_warning

    region = no_region_warning()
    assert region["code"] == "no-region"
    assert "--region" in region["message"] and "gpubox config set aws.region" in region["message"]
    assert "no-region" in region["message"]  # the code the next command refuses with, so the agent can match them

    cpu = blank_cpu_warning()
    assert cpu["code"] == "blank-cpu"
    assert "--instance-type" in cpu["message"] and "GPU" in cpu["message"]
