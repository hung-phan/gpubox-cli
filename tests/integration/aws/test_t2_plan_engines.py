"""Plans of engine deployments against the test account (Task 10): read-only, nothing created, $0. The real quota,
live-state and botocore validation paths, with the engine's image, env, isolation and contract."""

import json

import pytest

from gpubox.card.lines import EngineCard
from gpubox.config import APP_FILE, load_app
from tests.integration.aws import t2 as harness
from tests.integration.aws.t2 import model_request

# R39: TEI on CUDA runs a float32 checkpoint at float32 (float16 only for a float16 one). This model's safetensors are
# F32 (the Hub's per-dtype counts at sha 1110a243 on 2026-10-14: F32 22713216, I64 512).
MINILM, MINILM_DTYPE = "sentence-transformers/all-MiniLM-L6-v2", "float32"


def _llm_type() -> tuple[str, dict]:
    """GPUBOX_AWS_LLM_INSTANCE (harness.llm_instance) and what instances.json says of it."""
    from gpubox import instances

    t = harness.llm_instance()
    return t, {"vcpu": instances.load()[t].vcpu, "gpus": instances.gpu_count(t)}


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="its preflight counts the account's free GPU endpoint (GPUBOX_AWS_LLM_INSTANCE, quota 1)")
def test_a_chat_plan_is_vllm_on_the_gpu_isolated(t2):
    from gpubox.targets.sagemaker.plan_warnings import CORES_FOR_VLLM

    llm, facts = _llm_type()
    dep, app_dir = t2.init_model("chat", "Qwen/Qwen3-0.6B", instance_type=llm)
    try:
        doc = harness.plan("deploy", app_dir)
        assert (doc["engine"]["family"], doc["instance_type"], doc["engine"]["network"]) == (
            "vllm",
            llm,
            "isolated",
        )
        assert doc["engine"]["max_model_len"] == 8192 and doc["contract"]["models"] == [dep, "Qwen/Qwen3-0.6B"]
        made = model_request(doc)
        env = made["PrimaryContainer"]["Environment"]
        assert env["SM_VLLM_MODEL"] == "/opt/ml/model" and made["EnableNetworkIsolation"] is True
        assert "AdditionalModelDataSources" not in made["PrimaryContainer"]  # the weights are the primary S3Prefix
        codes = {w["code"] for w in doc["warnings"]}
        assert "reasoning-max-len" in codes and "generic-app-on-gpu" not in codes
        # the type's own facts: fewer physical cores than vLLM wants (the L4 type's 2) warn; more GPUs than the copy
        # reserves say the instance is billed whole (the A100 type: 1 of 8)
        assert ("vllm-cpu-cores" in codes) is (facts["vcpu"] // 2 < CORES_FOR_VLLM), codes
        assert "instance-billed-whole" not in codes, codes  # one-GPU copies fill a multi-GPU type: no GPU sits idle
        cap = json.loads(env["SM_VLLM_OVERRIDE_GENERATION_CONFIG"])["max_new_tokens"]
        assert cap == doc["engine"]["max_new_tokens"]
        copies = doc["engine"]["availability"]["copies"]
        assert copies == 1 if facts["gpus"] == 1 else copies >= 1, doc["engine"]["availability"]  # the type's count
        assert doc["engine"]["engine_args"].get("reasoning_parser")  # init proposed it; plan renders it
        assert env.get("SM_VLLM_REASONING_PARSER") == doc["engine"]["engine_args"]["reasoning_parser"]
        assert [r["kind"] for r in doc["resources"]][:2] == ["weights", "model"]  # no bundle (R7)
        assert doc["excluded"] == []
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
def test_an_embedding_plan_is_tei_on_cpu(t2):
    dep, app_dir = t2.init_model("emb", "BAAI/bge-small-en-v1.5")
    try:
        cpu = harness.plan("deploy", app_dir)
        assert (cpu["engine"]["family"], cpu["instance_type"]) == ("tei", "ml.c6i.xlarge")
        env = model_request(cpu)["PrimaryContainer"]["Environment"]
        assert env["POOLING"] == "cls" and int(env["MAX_CONCURRENT_REQUESTS"]) >= int(env["MAX_CLIENT_BATCH_SIZE"])
        assert "DTYPE" not in env  # TEI runs float32 on CPU (R39)
        limit = cpu["contract"]["routes"][0]["limits"]["max_client_batch_size"]
        assert limit == int(env["MAX_CLIENT_BATCH_SIZE"]) and any(
            x.startswith("TEI:") for x in EngineCard.of(cpu).lines()
        )
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="the throughput goal puts TEI on the account's free GPU endpoint (quota 1)")
def test_the_throughput_goal_moves_tei_to_the_gpu(t2):
    """The goal alone moves TEI to the GPU: plan's own selection on the Hub's files, with no instance type named, is
    TEI on the GPU (fix round 1, stack-t2-7: tested whatever the LLM instance, and before any AWS read, so an account
    without the L4 type's quota still checks it). Then the plan, with GPUBOX_AWS_LLM_INSTANCE (ml.p4d.24xlarge, every
    GPU test on p4d) named in gpubox.toml: plan never picks a named-only type on its own, and its own pick would be
    the cheapest GPU type, which the test account doesn't have."""
    from gpubox.detect import detect
    from gpubox.detect.rules import staged_bytes
    from gpubox.targets.prepare import select_engine

    llm, _ = _llm_type()
    fast, fast_dir = t2.init_model("emb-fast", MINILM, goal="throughput")
    try:
        cfg = load_app(fast_dir / APP_FILE)
        found = detect(cfg.model, cfg.revision)
        sel = select_engine(cfg, found.meta, found.files, staged_bytes(found.meta), False)
        assert (sel.engine, sel.accelerator) == ("tei", "gpu"), sel  # the goal's move, no type named
        cfg.instance_type = llm  # named: plan's own pick is the cheapest GPU type, whatever the LLM tests use
        harness.rewrite_app(fast_dir, cfg)
        quick = harness.plan("deploy", fast_dir)
        assert quick["engine"]["family"] == "tei" and quick["selection"]["goal"] == "throughput"
        assert (quick["engine"]["accelerator"], quick["instance_type"]) == ("gpu", llm)
        assert model_request(quick)["PrimaryContainer"]["Environment"]["DTYPE"] == MINILM_DTYPE
    finally:
        assert t2.reap(fast) == []
