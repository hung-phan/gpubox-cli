"""Part D: init --add-model NAME=REPO, the pure parts: the values it takes and the [models.<name>] table it writes
from init's choice for a repo (a dump and load round trip through config)."""

import pytest

from gpubox.config import MODELS_MAX, AppConfig, TargetName, dump_app, load_app_bytes
from gpubox.errors import UsageError
from gpubox.scaffold.choice import InitChoice, add_model_pairs, model_spec

SHA = "a" * 40


def test_pairs_are_names_and_hub_ids_each_once_and_at_most_the_cap():
    assert add_model_pairs(["emb=org/emb", "rr=org/rerank"]) == [("emb", "org/emb"), ("rr", "org/rerank")]
    for bad in (
        ["emb"],
        ["Emb=org/emb"],
        ["emb=notarepo"],
        ["a" * 32 + "=org/x"],
        ["e=org/a", "e=org/b"],
        ["a=org/x", "b=org/x"],
        [f"m{i}=org/m{i}" for i in range(MODELS_MAX + 1)],
    ):
        with pytest.raises(UsageError):
            add_model_pairs(bad)


def test_an_engine_choice_writes_its_table_and_a_ray_one_is_refused(tmp_path):
    spec = model_spec("emb", "org/emb", SHA, InitChoice("embeddings", "tei", "gpu", {"pooling": "cls"}, []))
    cfg = AppConfig(
        deployment="chat-a1b2c3",
        app="chat",
        model="org/chat",
        revision=SHA,
        template="",
        target=TargetName.SAGEMAKER,
        instance_type="ml.g6.12xlarge",
        task="chat",
        v=3,
        models=(spec,),
    )
    back = load_app_bytes(dump_app(cfg).encode(), tmp_path / "gpubox.toml")
    assert back.models == (spec,) and (spec.engine, spec.revision, spec.engine_args) == ("tei", SHA, {"pooling": "cls"})
    with pytest.raises(UsageError, match="pipeline app"):
        model_spec("ner", "org/ner", SHA, InitChoice("token-classification", "ray", "gpu", {}, []))
