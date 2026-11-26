"""target = "bedrock" in gpubox.toml (M2a Task 3): a Bedrock model ID, no endpoint keys, chat only, no Hub read."""

import pytest

from gpubox import ids, targets
from gpubox.config import APP_FILE, TargetName, UserConfig, dump_app, load_app_bytes
from gpubox.errors import GpuboxError
from tests.harness.stand_in import PlannedTarget

DEP = "vendor-model-a1b2c3"


def toml(**extra: str) -> bytes:
    lines = [
        "v = 3",
        f'deployment = "{DEP}"',
        'app = "vendor-model"',
        'model = "vendor.model-a-v1:0"',
        'revision = ""',
        'task = "chat"',
        'target = "bedrock"',
        'region = "us-east-1"',
        *(f"{k} = {v}" for k, v in extra.items()),
    ]
    return ("\n".join(lines) + "\n").encode()


def refused(data: bytes, tmp_path, match: str) -> None:
    with pytest.raises(GpuboxError, match=match) as e:
        load_app_bytes(data, tmp_path / APP_FILE)
    assert e.value.code == "bad-config"


def test_a_bedrock_app_loads_and_dumps_without_endpoint_keys(tmp_path):
    cfg = load_app_bytes(toml(), tmp_path / APP_FILE)
    assert (cfg.target, cfg.model, cfg.task) == (TargetName.BEDROCK, "vendor.model-a-v1:0", "chat")
    text = dump_app(cfg)
    assert "idle" not in text and "warm_window" not in text and "wake" not in text
    assert load_app_bytes(text.encode(), tmp_path / APP_FILE) == cfg


@pytest.mark.parametrize("model", ["us.vendor.model-a-v1:0", "vendor.model-b", "vendor-x.name.v2:1"])
def test_bedrock_ids_are_accepted(model):
    assert ids.BEDROCK_MODEL_RE.match(model)


def test_model_ids_belong_to_their_target(tmp_path):
    refused(toml().replace(b'"vendor.model-a-v1:0"', b'"org/name"'), tmp_path, "Bedrock model ID")
    refused(toml().replace(b'"vendor.model-a-v1:0"', b'""'), tmp_path, "Bedrock model ID")  # a Bedrock app needs one
    refused(toml().replace(b'target = "bedrock"', b'target = "sagemaker"'), tmp_path, "Hugging Face model ID")
    for bad in (
        "global.vendor.model",
        "us-gov.vendor.model",
        "eu.eu.model",
        "Vendor.Model",
        "vendor",
        "vendor.model\n",
        "us.vendor",
        "org/name",
    ):
        assert not ids.BEDROCK_MODEL_RE.match(bad), bad
    for geo in ids.GEOS:  # any Region's geographic profile (human 2026-10-29: any region), its model behind it
        assert (
            ids.BEDROCK_MODEL_RE.match(f"{geo}.vendor.model-a-v1:0") and ids.bedrock_fm(f"{geo}.vendor.m") == "vendor.m"
        )
    assert ids.bedrock_fm("vendor.model-a-v1:0") == "vendor.model-a-v1:0"


@pytest.mark.parametrize(
    "key,value",
    [
        ("engine", '"vllm"'),
        ("idle", '"off"'),
        ("warm_window", '"1h"'),
        ("network", '"open"'),
        ("image", '"x"'),
        ("instance_type", '"ml.c6i.xlarge"'),
        ("template", '"x"'),
    ],
)
def test_endpoint_keys_are_refused_for_bedrock(tmp_path, key, value):
    refused(toml(**{key: value}), tmp_path, f"`{key}` ")  # the key's own refusal, not idle's or scale's


def test_bedrock_serves_chat_only(tmp_path):
    refused(toml().replace(b'task = "chat"', b'task = "feature-extraction"'), tmp_path, "chat")
    refused(toml().replace(b'task = "chat"\n', b""), tmp_path, "chat")


def test_a_bedrock_plan_reads_no_hub(gpubox_home, tmp_path):
    """make_plan skips detect for a Bedrock ID (B3): detect would refuse it, since it is no org/name repo."""

    class BedrockStandIn(PlannedTarget):
        name: str = TargetName.BEDROCK

    targets.register(BedrockStandIn())
    try:
        doc = targets.make_plan(
            "deploy", load_app_bytes(toml(), tmp_path / APP_FILE), UserConfig.load(), region="us-east-1"
        )
    finally:
        targets.unregister(TargetName.BEDROCK)
    assert (doc["target"], doc["model"], doc["revision"]) == (TargetName.BEDROCK, "vendor.model-a-v1:0", "")


@pytest.mark.parametrize("made,now", [(TargetName.BEDROCK, "sagemaker"), ("sagemaker", TargetName.BEDROCK)])
def test_a_deploy_on_another_target_than_init_made_is_refused(gpubox_home, tmp_path, made, now):
    """gpubox.toml edited to the other target: the deploy is refused before the Hub, any target or AWS (no stand-in
    is registered), since one ledger would then hold both targets' resources and down plans only the first one's."""
    from gpubox import state
    from gpubox.config import AppConfig

    state.put_deployment(DEP, {"target": made, "state": "serving", "app_dir": str(tmp_path)})
    model = "vendor.model-a-v1:0" if now == TargetName.BEDROCK else "org/name"
    cfg = AppConfig(DEP, "vendor-model", model, "", "", now, "us-east-1", task="chat")
    with pytest.raises(GpuboxError) as e:
        targets.make_plan("deploy", cfg, UserConfig.load(), region="us-east-1")
    fix = f"gpubox down -d {DEP}, then gpubox init --on {now} a new deployment"
    assert (e.value.code, e.value.fix) == ("target-changed", fix)
    assert made in e.value.cause and now in e.value.cause


def test_a_train_on_another_target_than_init_made_is_refused(gpubox_home, tmp_path):
    """A gpubox.toml edited to the training target over a serving deployment: the train is refused like a deploy,
    before the Hub or any target, and writes nothing (it would put a job and releases in the serving ledger)."""
    from gpubox import state
    from gpubox.config import AppConfig, TargetName

    state.put_deployment(DEP, {"target": "sagemaker", "state": "serving", "app_dir": str(tmp_path)})
    before = state.get_deployment(DEP)
    cfg = AppConfig(DEP, "m", "org/name", "", "", TargetName.SAGEMAKER_TRAINING, "us-east-1", task="chat")
    with pytest.raises(GpuboxError) as e:
        targets.make_plan("train", cfg, UserConfig.load(), region="us-east-1")
    assert e.value.code == "target-changed" and TargetName.SAGEMAKER_TRAINING in e.value.cause
    assert e.value.fix == f"gpubox down -d {DEP}, then gpubox train init a new deployment"
    assert state.get_deployment(DEP) == before and state.last_plan(DEP) is None
