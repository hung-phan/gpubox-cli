"""The task catalog (study 3, 4.3, 6.4; production ruling; D1/R34): every task's engines and routes, as data."""

import json
import re
from pathlib import Path

import pytest

from gpubox import engines
from gpubox.contracts import catalog
from gpubox.serve_runtime.routes import normalize

CAT = catalog.load()
DEP = "dep-1a2b3c"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/models.json"
REPO = Path(__file__).resolve().parents[2]


def at(contract, path: str):
    """The contract's route at `path`; a missing one fails here rather than as an attribute of None."""
    r = contract.route(path)
    assert r is not None, (contract.task, path)
    return r


def test_llm_tasks_are_vllm_only_and_encoders_are_tei_first():
    for task in ("chat", "completion", "vision-chat"):
        assert list(CAT.tasks[task].engines) == ["vllm"], task
    # D1: TEI on CPU is the default; E1: Ray last, for a model neither runs
    assert list(CAT.tasks["embeddings"].engines) == ["tei", "vllm", "ray"]
    assert list(CAT.tasks["text-ranking"].engines) == ["tei", "vllm", "ray"]
    assert list(CAT.tasks["text-classification"].engines) == ["tei", "ray"]
    assert list(CAT.tasks["sparse-embeddings"].engines) == ["tei"]
    assert list(CAT.tasks["automatic-speech-recognition"].engines) == ["vllm", "ray"]  # vLLM on a GPU, Ray on CPU


TEXT_SHAPES = {
    "hf.text-classification",
    "hf.token-classification",
    "hf.zero-shot-classification",
    "hf.fill-mask",
    "hf.question-answering",
    "hf.summarization",
    "hf.text2text-generation",
    "hf.text-to-speech",
    "openai.speech",
}


def test_every_ray_text_route_has_a_length_limit_and_no_batch_limit():
    """The HF task specs take one input per request (their schemas refuse arrays), so length is what binds. TEI's
    routes on the Ray embeddings and rerank apps (E1) take a list, held to TEI's batch limit."""
    for name, spec in CAT.tasks.items():
        for r in spec.engines.get("ray", ()):
            tei = r.shape.startswith("tei.") or r.proxy_only
            assert ("max_client_batch_size" in r.limits) == tei, (name, r.path)
            if r.shape in TEXT_SHAPES:
                assert {"max_input_length", "max_context_length"} & set(r.limits), (name, r.path)


def test_engine_routes_name_their_required_keys_and_limits_override_per_deployment():
    for name, spec in CAT.tasks.items():
        for engine, routes in spec.engines.items():
            for r in routes:
                if engine in {"tei", "vllm"} and r.media == ("application/json",):
                    assert CAT.required.get(r.shape), (name, engine, r.path)
    c = CAT.contract("embeddings", "vllm", deployment="d", limits={"/v1/embeddings": {"max_client_batch_size": 76}})
    assert c.primary.limits["max_client_batch_size"] == 76
    assert CAT.tasks["embeddings"].engines["vllm"][0].limits["max_client_batch_size"] == 256  # the catalog is unchanged


def test_no_ray_route_for_chat_completion_or_embeddings():
    for task in ("chat", "completion", "vision-chat", "sparse-embeddings"):
        assert "ray" not in CAT.tasks[task].engines, task


def test_tei_contracts_have_one_engine_route_and_ray_contracts_alias_predict():
    for name, spec in CAT.tasks.items():
        if "tei" in spec.engines:
            assert len([r for r in spec.engines["tei"] if not r.proxy_only]) == 1, name
            assert not spec.engines["tei"][0].proxy_only, name  # the primary is what the engine serves
        if "ray" in spec.engines and name != "custom":
            c = CAT.contract(name, "ray", deployment=DEP)
            assert at(c, "/predict").alias_of == c.primary.path, name


def test_proxy_only_routes_are_d1s_two_translations_on_tei():
    """D1/R34: gpubox ui's /r/ serves OpenAI /v1/embeddings and Cohere /v1/rerank on TEI by translating them to the
    primary route; nothing else is proxy-only, and a direct InvokeEndpoint stays TEI-native."""
    found = {
        (name, engine, r.path, r.shape)
        for name, spec in CAT.tasks.items()
        for engine, routes in spec.engines.items()
        for r in routes
        if r.proxy_only
    }
    assert found == {
        ("embeddings", "tei", "/v1/embeddings", "openai.embeddings"),
        ("text-ranking", "tei", "/v1/rerank", "cohere.rerank"),
        ("embeddings", "ray", "/v1/embeddings", "openai.embeddings"),  # E1: the Ray apps serve TEI's routes
        ("text-ranking", "ray", "/v1/rerank", "cohere.rerank"),
    }


def test_a_proxy_only_route_follows_the_primarys_per_deployment_limits():
    """A translated request lands on the primary route, so its limits are the primary's unless set for it."""
    c = CAT.contract(
        "embeddings", "tei", deployment=DEP, models=(DEP,), limits={"/embed": {"max_client_batch_size": 8}}
    )
    assert (
        c.primary.limits["max_client_batch_size"] == 8 and at(c, "/v1/embeddings").limits["max_client_batch_size"] == 8
    )
    own = CAT.contract(
        "embeddings",
        "tei",
        deployment=DEP,
        limits={"/embed": {"max_client_batch_size": 8}, "/v1/embeddings": {"max_client_batch_size": 4}},
    )
    assert at(own, "/v1/embeddings").limits["max_client_batch_size"] == 4 and own.models == ()


def test_every_route_is_a_normal_path_with_an_example_or_a_file_input():
    for name, spec in CAT.tasks.items():
        for engine, routes in spec.engines.items():
            for r in routes:
                assert normalize(r.path.replace("{deployment}", DEP)) == r.path.replace("{deployment}", DEP)
                assert r.example or r.media == ("multipart/form-data",), (name, engine, r.path)
                if r.example:
                    assert CAT.example(r.example), r.example


def test_every_json_example_is_one_line_of_json_with_the_keys_its_route_requires():
    for spec in CAT.tasks.values():
        for routes in spec.engines.values():
            for r in routes:
                if r.example.endswith(".json"):
                    text = CAT.example(r.example).decode("utf-8")
                    assert text.endswith("\n") and text.count("\n") == 1, r.example
                    doc = json.loads(text)
                    assert set(CAT.required.get(r.shape, ())) <= set(doc), (r.example, r.shape)


def test_the_transcription_example_is_a_form_with_the_audio_and_no_model():
    """R14: the deployment is the model, so the form carries no `model` field (spike R: it reaches Ray byte for byte;
    spike V: vLLM takes its served name as the default)."""
    form, b = CAT.example("transcription.multipart"), catalog.MULTIPART_BOUNDARY.encode()
    assert form.startswith(b"--" + b + b"\r\n") and form.endswith(b"\r\n--" + b + b"--\r\n")
    content_type = catalog.MULTIPART_CONTENT_TYPE
    assert content_type == f"multipart/form-data; boundary={catalog.MULTIPART_BOUNDARY}"
    assert b'name="file"; filename="audio.wav"' in form and CAT.example("audio.wav") in form
    assert b'name="model"' not in form
    assert CAT.example("image.png").startswith(b"\x89PNG\r\n\x1a\n") and CAT.example("audio.wav")[:4] == b"RIFF"


def test_every_vllm_route_is_one_the_pinned_vllm_registers():
    served = {r["path"] for r in engines.VllmCaps.load().routes if r["method"] == "POST"}
    for name, spec in CAT.tasks.items():
        for r in spec.engines.get("vllm", ()):
            assert r.path in served, (name, r.path)


def test_no_contract_names_an_always_on_admin_route_or_metrics():
    """R55/R59/R60: the always-on vLLM routes and /metrics stay reachable only through route=; /r/ forwards only
    contract routes, so none of them is in any contract."""
    admin = {
        "/metrics",
        "/scale_elastic_ep",
        "/is_scaling_elastic_ep",
        "/ping",
        "/generative_scoring",
        "/v1/chat/completions/batch",
        "/v1/messages/count_tokens",
        "/v2/embed",
        "/invocations",
    }
    for name, spec in CAT.tasks.items():
        for engine in spec.engines:
            if name != "custom":
                assert admin.isdisjoint(CAT.contract(name, engine, deployment=DEP).paths()), (name, engine)


def test_the_oip_route_names_the_deployment():
    c = CAT.contract("oip-v2", "ray", deployment=DEP)
    assert c.primary.path == "/v2/models/dep-1a2b3c/infer" and c.paths()[1] == "/v2/models/dep-1a2b3c"
    assert at(c, "/predict").alias_of == "/v2/models/dep-1a2b3c/infer"
    tight = CAT.contract("oip-v2", "ray", deployment=DEP, limits={"/v2/models/{deployment}/infer": {"max_bytes": 9}})
    assert tight.primary.limits == {"max_bytes": 9}


def test_custom_takes_its_declared_routes():
    c = CAT.contract("custom", "ray", deployment=DEP, extra_routes=("/score",))
    assert c.paths() == ["/predict", "/score"]
    assert CAT.contract("custom", "ray", deployment=DEP, extra_routes=("/predict", "/a", "/a")).paths() == [
        "/predict",
        "/a",
    ]
    assert at(c, "/score").example == "" and at(c, "/score").media == ("*",)


def test_translations_refusal_points_at_own_code_with_vendored_deps():
    text = catalog.load().refused["translation"]
    assert "M1b" not in text and 'task = "custom"' in text and "requirements.txt" in text


def test_the_image_refusal_promises_gpu_own_code_only_once_spike_e_passed():
    text = catalog.load().refused["image-to-image"]
    passed = json.loads((REPO / "docs/spikes/m1b/e.json").read_text(encoding="utf-8"))["status"] == "passed"
    assert "comes with M1b" not in text and 'task = "custom"' in text
    assert ("on a GPU" in text and "requirements.txt" in text) is passed


def test_the_diffusion_tasks_are_sglangs_jobs_route_and_the_rest_stay_refused():
    for task in ("text-to-video", "image-to-video", "text-to-image"):
        c = CAT.contract(task, "sglang", deployment=DEP)
        assert list(CAT.tasks[task].engines) == ["sglang"] and c.paths() == ["/jobs"], task
        assert (c.primary.family, c.primary.shape, c.primary.example) == ("jobs", "gpubox.jobs", "jobs-ping.json")
        assert c.primary.limits == {"part_bytes": 4 * 2**20, "max_wait_s": 50, "max_inputs": 16}, task
    assert CAT.tasks["image-to-video"].hub == ("image-to-video", "image-text-to-video")
    assert json.loads(CAT.example("jobs-ping.json")) == {"op": "ping"}  # what the deploy smoke posts
    assert set(CAT.refused) == {
        "translation",
        "image-to-image",
        "audio-text-to-text",
        "any-to-any",
        "video-text-to-text",
    }


def test_refused_tasks_say_why():
    assert set(CAT.refused) >= {"translation", "image-to-image", "audio-text-to-text"}
    assert all(len(why) > 40 for why in CAT.refused.values())
    assert set(CAT.refused).isdisjoint(CAT.tasks)
    with pytest.raises(KeyError):
        CAT.contract("translation", "ray", deployment=DEP)
    with pytest.raises(KeyError):
        CAT.contract("chat", "ray", deployment=DEP)  # no Ray row for chat


def test_ray_rows_say_which_stub_and_heads_and_hub_tags_are_strings():
    for name, spec in CAT.tasks.items():
        assert all(isinstance(t, str) and t for t in spec.hub), name
        assert spec.when in {"", "chat-template", "no-chat-template"}, name
        if "ray" in spec.engines:
            assert spec.ray.get("stub") and isinstance(spec.ray.get("heads"), list), name
    assert CAT.tasks["summarization"].ray["generation"] is True and CAT.task("nope") is None


def test_the_catalog_loads_once():
    assert catalog.load() is CAT


def test_every_fixture_model_names_a_catalog_task_or_a_refusal():
    """tests/fixtures/models.json (the Hub tier detects each at its sha): every expected task is one the catalog has."""
    for repo, f in json.loads(FIXTURES.read_text(encoding="utf-8")).items():
        assert len(f["sha"]) == 40 and set(f["use"]) <= {"detect", "t1", "t2"} and "detect" in f["use"], repo
        want = f["task"]
        if want.startswith("refused:"):
            assert want.removeprefix("refused:") in {*CAT.refused, "no-weights"}, repo
        else:
            assert want in CAT.tasks, repo


def test_init_writes_every_example_as_a_request_its_route_takes():
    """Task 10: Catalog.filled fills an example's placeholders ({mask}: the tokenizer's mask token; {image_base64}: the
    catalog's image.png), and example_type is the Content-Type that sends it."""
    import base64

    filled = json.loads(CAT.filled("fill-mask.json", "<mask>"))
    assert filled == {"inputs": "Paris is the <mask> of France"}
    assert "[MASK]" in CAT.filled("fill-mask.json").decode()
    assert json.loads(CAT.filled("fill-mask.json", 'a"}\\b'))["inputs"] == 'Paris is the a"}\\b of France'  # the repo's
    vision = CAT.filled("vision-chat.json").decode()
    assert "{image_base64}" not in vision and base64.b64encode(CAT.example("image.png")).decode() in vision
    assert CAT.filled("chat.json") == CAT.example("chat.json")
    assert [CAT.example_type(n) for n in ("chat.json", "image.png", "audio.wav", "transcription.multipart")] == [
        "application/json",
        "image/png",
        "audio/wav",
        catalog.MULTIPART_CONTENT_TYPE,
    ]
    for spec in CAT.tasks.values():
        for routes in spec.engines.values():
            for r in routes:
                if r.example.endswith(".json"):
                    assert not re.search(r"\{[a-z_]+\}", CAT.filled(r.example).decode()), r.example


@pytest.mark.parametrize("name", ["", "../catalog.json", "a/b.json", ".hidden", "..\\catalog.json"])
def test_an_example_name_is_a_plain_file_name(name):
    with pytest.raises(ValueError, match="not an example name"):
        CAT.example(name)
