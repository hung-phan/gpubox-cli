"""T2 GPU (spec 2026-11-09): SageMaker GPU partitions (MIG), the person's `partition`, for real once. One [models]
endpoint on 1 x ml.p4d.24xlarge: a small LLM on vLLM at mig-3g.20gb (the main model) and an embedder on TEI at
mig-1g.5gb ([models.embed]). gpubox derives the layout per GPU, [mig-3g.20gb, mig-1g.5gb] (4 of 7 compute, 5 of 8
memory units), and each IC asks for its one partition.

Checks: the plan's layout and partitions before any spend; both models answer one invoke (gpubox invoke, boto3's
InvokeEndpoint); DescribeEndpointConfig's variant has the layout; each DescribeInferenceComponent has its partition
type; the IC logs name the MIG device when the engine prints it (recorded with harness.measured, never a failure: an
engine may print nothing). Then down, its receipt and the standing check, and the reaper in `finally`. What gpubox
controls fails at once; what vLLM, TEI or SageMaker do otherwise is a FINDING, asserted empty after the cleanup.

Run (the real account in .env, GPUBOX_T2=1; one GPU endpoint at a time):
    GPUBOX_T2=1 uv run pytest -m aws -s tests/integration/aws/test_t2_mig.py
    python -m tests.reaper.reap --verify
Cost: one ml.p4d.24xlarge ($25.2513/h, us-east-1, billed whole) for about 30-40 min (the endpoint about 15-20 min
up, MIG adds about 17 s; two IC starts; down), about $13-17."""

import json
import time

import pytest

from gpubox import targets
from gpubox.config import APP_FILE, ModelSpec, load_app
from gpubox.targets.sagemaker import render
from tests.integration.aws import t2 as harness

# Test fixtures, never product code (gpubox has no model-specific code; the model-name guard scans src/)
CHAT, EMBED = "Qwen/Qwen3-0.6B", "BAAI/bge-small-en-v1.5"  # test_t2_vllm.py's chat model, test_t2_tei.py's embedder
P4D = "ml.p4d.24xlarge"
LLM_PART, EMBED_PART = "mig-3g.20gb", "mig-1g.5gb"
LAYOUT = [LLM_PART, EMBED_PART]
CHAT_ROUTE = "/v1/chat/completions"
HI = {
    "messages": [{"role": "user", "content": "Say hi in one word."}],
    "max_tokens": 32,
    "chat_template_kwargs": {"enable_thinking": False},
}

finding = harness.finding


def invoke(t2, dep: str, *args: str) -> dict:
    r = t2.cli("invoke", "-d", dep, *args, "--json", timeout=300)
    assert r.returncode == 0, r.stderr.decode()
    return json.loads(r.stdout)["body"]


def mig_lines(t2, dep: str, slot: int) -> list[str]:
    """The IC's log lines that name MIG (the device as CUDA or the engine reports it), read as admin."""
    logs, group = t2.admin.client("logs"), render.ResourceNames.of(dep, slot).log_groups[1]
    try:
        pages = logs.get_paginator("filter_log_events").paginate(logGroupName=group, filterPattern='"MIG"')
        return [e["message"][:300] for page in pages for e in page["events"]]
    except logs.exceptions.ResourceNotFoundException:
        return []


@pytest.mark.aws
@pytest.mark.aws_gpu(reason="one ml.p4d.24xlarge endpoint with MIG partitions; the GPU endpoint quota is 1")
@pytest.mark.aws_instances(2)  # the [models] endpoint's ceiling allows a surge instance
def test_two_models_on_mig_partitions_answer_then_down_leaves_nothing(t2, approve_plan):
    prefixes: tuple[str, ...] = ()
    findings: list[str] = []
    dep = ""
    try:
        _, embed_dir = t2.init_model("mig-embed", EMBED, engine="tei", instance_type=P4D)  # Hub reads only: its pin
        embed = load_app(embed_dir / APP_FILE)
        dep, app_dir = t2.init_model(
            "mig",
            CHAT,
            instance_type=P4D,
            partition=LLM_PART,
            models=(ModelSpec("embed", EMBED, embed.revision, embed.task, engine="tei", partition=EMBED_PART),),
        )
        doc = harness.plan("deploy", app_dir)
        assert (doc["engine"]["family"], doc["instance_type"]) == ("vllm", P4D), doc["engine"]
        assert doc["engine"]["partitions"]["layout"] == LAYOUT, doc["engine"]  # what plan and the card print
        config_req = next(r for r in doc["requests"] if r["kind"] == "endpoint-config")
        variant = config_req["request"]["ProductionVariants"][0]
        assert variant["AcceleratorPartitionLayouts"] == [{"AcceleratorPartitionTypes": LAYOUT}], variant
        ics = {
            r["name"]: r["request"]["Specification"]["ComputeResourceRequirements"]
            for r in doc["requests"]
            if r["kind"] == "inference-component"
        }
        want = {render.ResourceNames.of(dep, 0).ic: LLM_PART, render.ResourceNames.of(dep, 1).ic: EMBED_PART}
        assert {n: c["AcceleratorPartitionType"] for n, c in ics.items()} == want, ics
        assert all(c["NumberOfAcceleratorDevicesRequired"] == 1 for c in ics.values()), ics
        prefixes = harness.blob_prefixes(doc)
        t0 = time.monotonic()
        harness.deploy(doc, approve_plan)
        deploy_s = round(time.monotonic() - t0, 1)
        sm = t2.admin.client("sagemaker")
        live = sm.describe_endpoint_config(EndpointConfigName=config_req["name"])["ProductionVariants"][0]
        assert live.get("AcceleratorPartitionLayouts") == [{"AcceleratorPartitionTypes": LAYOUT}], live
        for name, part in want.items():
            got = sm.describe_inference_component(InferenceComponentName=name)
            assert got["InferenceComponentStatus"] == "InService", got.get("FailureReason")
            assert got["Specification"]["ComputeResourceRequirements"].get("AcceleratorPartitionType") == part, got
        reply = invoke(t2, dep, "--route", CHAT_ROUTE, "--data", json.dumps(HI))
        if not reply["choices"][0]["message"]["content"]:
            finding(findings, "chat-empty", reply=reply)
        vectors = invoke(t2, dep, "--model", "embed", "--data", json.dumps({"inputs": ["hi"]}))
        assert isinstance(vectors, list) and len(vectors) == 1 and len(vectors[0]) == 384, str(vectors)[:300]
        harness.measured(
            "mig p4d",
            deploy_s=deploy_s,
            llm_mig_lines=mig_lines(t2, dep, 0)[:3],
            embed_mig_lines=mig_lines(t2, dep, 1)[:3],
        )
        down = harness.plan("down", app_dir)
        rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        assert rec["leftovers"] == [], rec
        assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
    finally:
        if dep:
            assert t2.reap(dep) == []
    # after down, its receipt, the standing check and the reaper: the cleanup always ran first
    assert findings == [], "the run's findings (each printed as FINDING when it happened):\n" + "\n".join(findings)
