"""The study's detection order (2.2) on configs shaped like the real ones (the Hub tier reads the real files): pure."""

import json

import pytest

from gpubox.detect.configs import RepoFiles, parse
from gpubox.detect.hub import HubMeta
from gpubox.detect.rules import (
    choose_task,
    is_one_label_scorer,
    is_sparse,
)


def meta(tag=None, library=None, tags=(), files=("config.json",)) -> HubMeta:
    return HubMeta(
        repo="org/m",
        sha="0" * 40,
        library_name=library,
        pipeline_tag=tag,
        architectures=(),
        tags=tuple(tags),
        gated=False,
        files=tuple((f, 10) for f in files),
    )


def repo(**docs) -> RepoFiles:
    texts = {
        k.replace("__", "/").replace("_dot_", "."): (v if isinstance(v, bytes) else json.dumps(v).encode())
        for k, v in docs.items()
    }
    return parse(set(texts), texts)


CE = {
    "architectures": ["XForSequenceClassification"],
    "id2label": {"0": "LABEL_0"},
    "sbert_ce_default_activation_function": "torch.nn.modules.linear.Identity",
}
ONE = {"architectures": ["XForSequenceClassification"], "id2label": {"0": "LABEL_0"}}
REG = {**ONE, "problem_type": "regression"}
SPARSE = [{"path": "", "type": "sentence_transformers.sparse_encoder.models.MLMTransformer"}]


@pytest.mark.parametrize(
    "m,files,declared,task",
    [
        (meta("text-generation"), repo(tokenizer_config_dot_json={"chat_template": "{{x}}"}), "", "chat"),
        (meta("text-generation"), repo(config_dot_json={}), "", "completion"),
        (meta("image-text-to-text"), repo(config_dot_json={}), "", "vision-chat"),
        (meta("image-to-text"), repo(chat_template_dot_jinja=b"{{x}}"), "", "vision-chat"),
        (meta("image-to-text"), repo(config_dot_json={}), "", "image-to-text"),
        (meta("feature-extraction"), repo(config_dot_json={}), "", "embeddings"),
        (meta("sentence-similarity", "sentence-transformers"), repo(config_dot_json={}), "", "embeddings"),
        (meta("sentence-similarity", None, ["sentence-transformers"]), repo(config_dot_json={}), "", "embeddings"),
        (meta("sentence-similarity"), repo(config_dot_json={}), "", "sentence-similarity"),
        (meta("feature-extraction"), repo(modules_dot_json=SPARSE), "", "sparse-embeddings"),
        (meta("fill-mask", None, ["sparse-encoder"]), repo(config_dot_json={}), "", "sparse-embeddings"),
        (
            meta(None),
            repo(config_sentence_transformers_dot_json={"model_type": "SparseEncoder"}),
            "",
            "sparse-embeddings",
        ),
        (meta("text-classification"), repo(config_dot_json=CE), "", "text-ranking"),
        (
            meta("text-classification"),
            repo(config_sentence_transformers_dot_json={"model_type": "CrossEncoder"}),
            "",
            "text-ranking",
        ),
        (meta("text-classification"), repo(config_dot_json=ONE), "", "text-classification"),
        (meta("text-ranking"), repo(config_dot_json={}), "", "text-ranking"),
        (meta(None), repo(config_dot_json=ONE), "", "text-ranking"),  # TEI's rule, only without a tag
        (meta(None), repo(config_dot_json=REG), "", "custom"),  # a regression scorer is no reranker
        (meta(None, "sentence-transformers"), repo(config_dot_json={}), "", "embeddings"),
        (meta(None, "gliner2"), repo(config_dot_json={}), "", "custom"),
        (meta("depth-estimation"), repo(config_dot_json={}), "", "custom"),
        (meta("translation"), repo(config_dot_json={}), "", "translation"),  # refused later, with its reason
        (meta("text-to-audio"), repo(config_dot_json={}), "", "text-to-speech"),  # the catalog's hub tags
        (meta("summarization"), repo(config_dot_json={}), "", "summarization"),
        (meta("text-classification"), repo(config_dot_json=CE), "text-classification", "text-classification"),
        (meta("text-generation"), repo(config_dot_json={}), "custom", "custom"),
        (meta("text-generation"), repo(config_dot_json={}), "oip-v2", "oip-v2"),
        (meta(None), repo(config_dot_json={}), "text-generation", "completion"),  # an older init's Hub tag
        (meta(None), repo(config_dot_json={}), "text-to-audio", "text-to-speech"),
        (meta(None), repo(config_dot_json={}), "depth-estimation", "custom"),
        (meta("feature-extraction"), repo(modules_dot_json=SPARSE), "embeddings", "embeddings"),  # declared wins
        (meta("feature-extraction"), repo(modules_dot_json=SPARSE), "feature-extraction", "sparse-embeddings"),
        (meta(None), repo(), "", "custom"),
    ],
)
def test_detection_order(m, files, declared, task):
    assert choose_task(m, files, declared).task == task


def test_a_one_label_classifier_gets_a_hint_and_reasons_name_their_source():
    got = choose_task(meta("text-classification"), repo(config_dot_json=ONE))
    assert any('task = "text-ranking"' in n for n in got.notes)
    ce = choose_task(meta("text-classification"), repo(config_dot_json=CE))
    assert "config.json" in ce.reason and "text-classification" in ce.reason and ce.notes == ()
    assert choose_task(meta("text-generation"), repo(config_dot_json={})).reason == (
        "the Hub tag text-generation, without a chat template"
    )
    chat = choose_task(meta("text-generation"), repo(tokenizer_config_dot_json={"chat_template": "{{x}}"}))
    assert "with a chat template" in chat.reason and any("model card" in n for n in chat.notes)
    assert choose_task(meta("text-generation"), repo(), "chat").reason == "gpubox.toml sets task"
    assert "gpubox.toml's task text-generation" in choose_task(meta(None), repo(), "text-generation").reason
    assert choose_task(meta(None), repo(config_dot_json=ONE)).reason.startswith("config.json: a 1-label")
    sparse = choose_task(meta("feature-extraction"), repo(modules_dot_json=SPARSE))
    assert sparse.reason.startswith("modules.json")
    assert "sparse-encoder" in choose_task(meta("fill-mask", None, ["sparse-encoder"]), repo()).reason
    st = repo(config_sentence_transformers_dot_json={"model_type": "SparseEncoder"})
    assert "model_type" in choose_task(meta(None), st).reason
    assert "text-to-speech contract" in choose_task(meta("text-to-audio"), repo()).reason


def test_an_older_inits_hub_tag_is_read_as_a_tag_not_a_choice():
    """Task 7 M5: an init before Task 10 wrote the Hub's pipeline_tag as `task` (gpubox.toml v 1). One equal to a
    catalog task name is read as the tag it is (`hint`), with its promotions; only a task the new init wrote (v 2) or
    the user set is a choice. A choice the detection agrees with keeps the detection's reason and notes."""
    ce = repo(config_dot_json=CE)
    assert choose_task(meta("text-classification"), ce, "text-classification").task == "text-classification"
    hinted = choose_task(meta("text-classification"), ce, "text-classification", hint=True)
    assert hinted.task == "text-ranking" and "gpubox.toml's task text-classification" in hinted.reason
    tagged = choose_task(meta("sentence-similarity", "sentence-transformers"), repo(), "sentence-similarity", hint=True)
    assert tagged.task == "embeddings"
    chat = repo(tokenizer_config_dot_json={"chat_template": "{{x}}"})
    agreed = choose_task(meta("text-generation"), chat, "chat")
    assert agreed.reason == "the Hub tag text-generation, with a chat template" and agreed.notes


def test_a_v1_files_hand_set_catalog_task_is_read_as_the_users_choice():
    """Task 10 review M12: a v 1 init wrote the Hub's tag (task_of); a catalog task in a v 1 file that isn't that tag
    was set by hand, so it is the user's choice, and the reason says how it was read."""
    ce = repo(config_dot_json=CE)
    mine = choose_task(meta("text-classification"), ce, "embeddings", hint=True)
    assert mine.task == "embeddings" and mine.reason == "gpubox.toml sets task (v 1, not the Hub's tag: your choice)"
    still_tag = choose_task(meta("text-classification"), ce, "text-classification", hint=True)
    assert still_tag.task == "text-ranking"  # the tag init wrote: read as the tag


def test_custom_says_what_to_write():
    for got in (choose_task(meta("depth-estimation"), repo()), choose_task(meta(None), repo())):
        assert got.task == "custom" and any("app/deployment.py" in n and "oip-v2" in n for n in got.notes)
    assert "depth-estimation" in choose_task(meta("depth-estimation"), repo()).reason


def test_the_config_helpers():
    assert is_one_label_scorer(repo(config_dot_json={"architectures": ["XForSequenceClassification"], "num_labels": 1}))
    assert not is_one_label_scorer(
        repo(config_dot_json={"architectures": ["XForTokenClassification"], "num_labels": 1})
    )
    assert not is_one_label_scorer(
        repo(config_dot_json={"architectures": "XForSequenceClassification", "num_labels": 1})
    )
    assert not is_one_label_scorer(repo(config_dot_json=REG)) and repo(config_dot_json=REG).is_regression
    assert repo(config_dot_json=CE).is_cross_encoder and not repo(config_dot_json=ONE).is_cross_encoder
    assert is_sparse(meta(None), repo(modules_dot_json=SPARSE)) and not is_sparse(meta(None), repo(config_dot_json={}))


TEMPLATE = {"chat_template": "{{x}}"}


@pytest.mark.parametrize(
    "tags",
    [
        ("base_model:finetune:org/pretrained",),  # a fine-tune or instruct model derived from a base
        ("base_model:adapter:org/pretrained",),
        ("base_model:merge:org/pretrained", "text-generation"),
        (
            "base_model:quantized:org/instruct",
            "4-bit",
            "awq",
        ),  # a quantized copy, nearly always of a post-trained model
    ],
)
def test_the_base_model_warning_is_silent_for_a_derived_model(tags):
    chat = choose_task(meta("text-generation", tags=tags), repo(tokenizer_config_dot_json=TEMPLATE))
    assert chat.task == "chat" and chat.notes == ()


# the Hub tags a base model that ships a chat template `conversational` too (a -Base model's tags, 2026-10-16)
@pytest.mark.parametrize("tags", [(), ("transformers", "safetensors", "conversational", "text-generation")])
def test_the_base_model_warning_still_fires_when_nothing_says_the_model_is_post_trained(tags):
    chat = choose_task(meta("text-generation", tags=tags), repo(tokenizer_config_dot_json=TEMPLATE))
    assert any("base model" in n for n in chat.notes)
