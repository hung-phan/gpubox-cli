"""SageMaker GPU partitions (MIG, spec 2026-11-09): the person's `partition`, the profile table, the layout derivation
and its refusals, the render (the layout on the variant, the partition on each IC), the memory check, the AMI rule and
the card lines. An unset partition renders today's requests byte for byte. Pure: no AWS call."""

import dataclasses
import hashlib
import json
from typing import Any

import pytest

from gpubox import config, instances
from gpubox.card import lines as card_text
from gpubox.card.lines import EngineCard
from gpubox.contracts.select import Selection
from gpubox.engines import images, planners
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import card as sm_card, render
from gpubox.targets.sagemaker.models import models_inputs, partition_doc, partitioned
from tests.unit.test_multi_gpu import CHAT, LARGE, P4D, SMALL, cfg, files
from tests.unit.test_sagemaker_render import DEP, SHA, inputs
from tests.unit.test_several_models import lives_of, planning, three

P5, G7E, G6 = "ml.p5.48xlarge", "ml.g7e.2xlarge", "ml.g6.xlarge"
TOML = f"""v = 3
deployment = "{DEP}"
app = "stack"
model = "org/chat"
revision = "{SHA}"
task = "chat"
target = "sagemaker"
instance_type = "{P4D}"
partition = "mig-3g.20gb"

[models.embed]
model = "org/embed"
revision = "{SHA}"
task = "feature-extraction"
engine = "tei"
partition = "mig-1g.5gb"
"""


def load(text: str = TOML) -> config.AppConfig:
    return config.load_app_bytes(text.encode(), config.Path("gpubox.toml"))


def code(text: str) -> str:
    with pytest.raises(GpuboxError) as e:
        load(text)
    return e.value.code


def unset_renders() -> str:
    """The endpoint config and IC requests of a whole-GPU vLLM copy on p4d, a three-model endpoint and a CPU copy, as
    JSON, without the tags and Model names (they carry gpubox's version and the image pins): only APIs main has, so
    the same function measured GOLDEN there. The full requests matched main's byte for byte too, on 2026-11-09."""
    eng = planners.engine_render(CHAT, cfg(instance_type=P4D), files(SMALL), instance=P4D, weights_bytes=1_500_000_000)
    vllm = inputs(
        instance_type=P4D,
        engine=eng.engine,
        ic=eng.ic,
        env=eng.env,
        bundle_sha256=None,
        bundle_files=(),
        isolated=True,
        max_copies=8,
    )
    every = [
        r["request"]
        for x in (vllm, three(max_copies=2, surge=1), inputs())
        for r in render.deploy_requests(x)
        if r["kind"] in {"endpoint-config", "inference-component"}
    ]
    for r in every:
        r.pop("Tags")
        r.get("Specification", {}).pop("ModelName", None)
    return json.dumps(every, sort_keys=True)


# sha256 of unset_renders() at main 64bd6294, before partitions existed: re-measure only for a change that is meant to
# change these requests
GOLDEN = "4738c858ee18351a699f8f120f53f6aa06c30cce33a62d489af11eaa2e8018dc"


def test_an_unset_partition_renders_todays_requests_byte_for_byte():
    assert hashlib.sha256(unset_renders().encode()).hexdigest() == GOLDEN
    assert "Partition" not in unset_renders()
    assert (
        load(TOML.replace('partition = "mig-3g.20gb"\n', "").replace('partition = "mig-1g.5gb"\n', "")).partition == ""
    )


def test_the_profile_table_by_gpu():
    assert list((instances.partitions_of(P4D) or ((0, 0), {}))[1]) == [
        "mig-1g.5gb",
        "mig-1g.10gb",
        "mig-2g.10gb",
        "mig-3g.20gb",
        "mig-4g.20gb",
        "mig-7g.40gb",
    ]
    assert instances.partition_units(P5, "mig-3g.40gb") == (3, 4, 7, 8)
    assert instances.partition_units(G7E, "mig-2g.48gb") == (2, 2, 4, 4)
    assert instances.partition_units("ml.g7.2xlarge", "mig-1g.16gb") == (1, 1, 2, 2)
    assert instances.partitions_of(G6) is None and instances.partitions_of("ml.p4de.24xlarge") is None
    assert instances.partitions_of("ml.c6i.xlarge") is None
    assert instances.partition_gb("mig-3g.20gb") == 20 and instances.partition_gb("mig-1g.5gb") == 5
    for (_, mu), profiles in instances.PARTITIONS.values():  # every profile's units fit its device
        assert all(1 <= m <= mu for _, m in profiles.values())


def test_the_layout_is_ceil_copies_over_gpus_of_each_type_and_must_fit_one_gpu():
    assert instances.partition_layout(P4D, [("mig-3g.20gb", 8)]) == ("mig-3g.20gb",)
    assert instances.partition_layout(P4D, [("mig-3g.20gb", 1), ("mig-1g.5gb", 1)]) == ("mig-3g.20gb", "mig-1g.5gb")
    assert instances.partition_layout(P4D, [("mig-1g.5gb", 9), ("mig-1g.5gb", 8)]) == ("mig-1g.5gb",) * 3
    with pytest.raises(GpuboxError, match="9 of 7 compute units and 12 of 8 memory") as e:
        instances.partition_layout(P4D, [("mig-3g.20gb", 24)])
    assert e.value.code == "partition-layout-too-big"
    assert instances.partition_ami(P4D, ("mig-1g.10gb",)) == images.GPU_4_1
    assert (
        instances.partition_ami(P4D, ("mig-3g.20gb",)) is None and instances.partition_ami(P5, ("mig-1g.10gb",)) is None
    )


def test_config_reads_dumps_and_refuses_partition():
    c = load()
    assert c.partition == "mig-3g.20gb" and c.models[0].partition == "mig-1g.5gb"
    assert load(config.dump_app(c)) == c
    one = TOML.split("\n[models", 1)[0] + "\n"
    assert load(one).partition == "mig-3g.20gb"
    assert code(TOML.replace('partition = "mig-1g.5gb"\n', "")) == "partition-mixed"
    assert code(TOML.replace('partition = "mig-3g.20gb"\n', "")) == "partition-mixed"
    assert code(one.replace("mig-3g.20gb", "mig-3g.40gb")) == "partition-unknown"
    assert code(TOML.replace("mig-1g.5gb", "mig-9g")) == "partition-unknown"
    assert code(one.replace(P4D, G6)) == "partition-not-supported"
    for old, new in (
        (f'instance_type = "{P4D}"\n', ""),
        ('target = "sagemaker"', 'target = "eks"'),
        ('target = "sagemaker"', 'target = "bedrock"'),
        ('target = "sagemaker"', 'target = "sagemaker-training"\n[train]'),
        ("v = 3", "v = 2"),
    ):
        assert code(one.replace(old, new)) == "bad-config", (old, new)
    assert (
        code(one + 'image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/x@sha256:' + "a" * 64 + '"\n') == "bad-config"
    )
    assert code(one.replace('partition = "mig-3g.20gb"', "partition = 3")) == "bad-config"


def test_vllm_in_a_partition_is_sized_on_its_memory_at_tensor_parallel_1():
    whole = planners.engine_render(
        CHAT, cfg(instance_type=P4D), files(SMALL), instance=P4D, weights_bytes=1_500_000_000
    )
    c = cfg(instance_type=P4D, partition="mig-3g.20gb")
    eng = planners.engine_render(CHAT, c, files(SMALL), instance=P4D, weights_bytes=1_500_000_000)
    assert eng.ic == {**render.gpu_ic(P4D, 1), "AcceleratorPartitionType": "mig-3g.20gb"}
    assert eng.layout and whole.size and eng.size and eng.max_new_tokens and whole.max_new_tokens
    assert eng.layout.gpus == 1 and eng.layout.why == "one mig-3g.20gb partition"
    assert (eng.size.kv_tokens or 0) < (whole.size.kv_tokens or 0)  # 20 GB, not 40 GB
    assert eng.env["SM_VLLM_GPU_MEMORY_UTILIZATION"] == whole.env["SM_VLLM_GPU_MEMORY_UTILIZATION"]
    assert eng.max_new_tokens <= whole.max_new_tokens  # half the bandwidth
    # another type the recommender ranks is sized whole: a partition is the named type's
    other = planners.engine_render(CHAT, c, files(SMALL), instance="ml.g6e.xlarge", weights_bytes=1_500_000_000)
    assert "AcceleratorPartitionType" not in (other.ic or {})
    cases: tuple[tuple[dict[str, Any], Selection, str], ...] = (
        ({"partition": "mig-1g.5gb"}, CHAT, "partition-too-small"),
        ({"gpus": 2}, CHAT, "partition-tp"),
        ({"engine_args": {"enable_expert_parallel": True}}, CHAT, "partition-tp"),
        ({}, Selection("chat", "ray", "gpu", "r", "t"), "partition-engine"),
    )
    for kw, sel, why in cases:
        with pytest.raises(GpuboxError) as e:
            planners.engine_render(
                sel,
                dataclasses.replace(c, **kw),
                files(LARGE if why.endswith("small") else SMALL),
                instance=P4D,
                weights_bytes=20_000_000_000 if why.endswith("small") else 1_500_000_000,
            )
        assert e.value.code == why, kw


def test_tei_in_a_partition_must_fit_its_memory(gpubox_home, tmp_path):
    from tests.unit.test_select import encoder

    sel = Selection("embeddings", "tei", "gpu", "why", "tag", pooling="cls")
    c = cfg(task="embeddings", instance_type=P4D, partition="mig-1g.5gb")
    eng = planners.engine_render(sel, c, encoder(), instance=P4D, weights_bytes=100_000_000)
    ic = eng.ic or {}
    assert ic["AcceleratorPartitionType"] == "mig-1g.5gb" and ic["NumberOfAcceleratorDevicesRequired"] == 1
    with pytest.raises(GpuboxError, match=r"needs about 6\.00 GB") as e:
        planners.engine_render(sel, c, encoder(), instance=P4D, weights_bytes=4_000_000_000)
    assert e.value.code == "partition-too-small"


def mig_models(gpubox_home, tmp_path, *, copies=1):
    ctx, main, eng = planning(gpubox_home, tmp_path, "embeddings")
    app = dataclasses.replace(
        ctx.app,
        partition="mig-3g.20gb",
        models=tuple(dataclasses.replace(m, partition="mig-1g.5gb") for m in ctx.app.models),
    )
    sel = Selection("embeddings", "tei", "gpu", "why", "tag", pooling="cls")
    from tests.unit.test_select import encoder

    eng = planners.engine_render(sel, app, encoder(), instance=P4D, weights_bytes=100_000_000)
    main = dataclasses.replace(main, ic=eng.ic, max_copies=copies)
    inp, docs = models_inputs(dataclasses.replace(ctx, app=app), main, eng, None, "us-east-1")
    return inp, docs


def test_models_on_partitions_derive_one_layout_and_each_ic_asks_its_partition(gpubox_home, tmp_path):
    inp, _ = mig_models(gpubox_home, tmp_path)
    got = partitioned(inp, "us-east-1")
    assert got.partitions == ("mig-3g.20gb", "mig-1g.5gb")
    reqs = render.deploy_requests(got)
    render.validate(reqs)
    render.lint(reqs)
    variant = next(r for r in reqs if r["kind"] == "endpoint-config")["request"]["ProductionVariants"][0]
    assert variant["AcceleratorPartitionLayouts"] == [{"AcceleratorPartitionTypes": ["mig-3g.20gb", "mig-1g.5gb"]}]
    assert variant["InferenceAmiVersion"] == images.GPU_4_1
    ics = [
        r["request"]["Specification"]["ComputeResourceRequirements"] for r in reqs if r["kind"] == "inference-component"
    ]
    assert [x["AcceleratorPartitionType"] for x in ics] == ["mig-3g.20gb", "mig-1g.5gb"]
    assert ics[0] == render.partition_ic(P4D, "mig-3g.20gb", 16)  # 8 GPUs x 2 partitions share the host
    assert ics[0]["NumberOfCpuCoresRequired"] == 1 and ics[0]["MinMemoryRequiredInMb"] == 2304
    # a new layout is a new endpoint config, which a [models] endpoint refuses (models-endpoint-change)
    lives = lives_of(reqs, (0, 1))
    other = render.deploy_requests(
        partitioned(dataclasses.replace(inp, ic={**inp.ic, "AcceleratorPartitionType": "mig-2g.10gb"}), "us-east-1")
    )
    with pytest.raises(GpuboxError) as e:
        render.reconcile_models(other, lives, dep=DEP, wake="start")
    assert e.value.code == "models-endpoint-change"


def test_partitioned_refuses_a_region_a_layout_and_an_ami(gpubox_home, tmp_path):
    inp, _ = mig_models(gpubox_home, tmp_path)
    with pytest.raises(GpuboxError) as e:
        partitioned(inp, "sa-east-1")
    assert e.value.code == "partition-region"
    big = dataclasses.replace(inp, max_copies=24)
    with pytest.raises(GpuboxError) as e:
        partitioned(big, "us-east-1")
    assert e.value.code == "partition-layout-too-big"
    ray = dataclasses.replace(
        inp, engine=images.for_instance(P4D, "ray"), models=(), ic={**inp.ic, "AcceleratorPartitionType": "mig-1g.10gb"}
    )
    with pytest.raises(GpuboxError, match=images.GPU_3_1) as e:
        partitioned(ray, "us-east-1")
    assert e.value.code == "partition-ami"


def test_one_model_on_a_partition_takes_one_on_each_gpu():
    c = cfg(instance_type=P4D, partition="mig-3g.20gb")
    eng = planners.engine_render(CHAT, c, files(SMALL), instance=P4D, weights_bytes=1_500_000_000)
    inp = inputs(
        instance_type=P4D,
        engine=eng.engine,
        ic=eng.ic,
        env=eng.env,
        bundle_sha256=None,
        bundle_files=(),
        isolated=True,
        max_copies=16,
    )
    got = partitioned(inp, "us-west-2")
    assert got.partitions == ("mig-3g.20gb",) and got.ic == eng.ic and got.per_instance == 8
    reqs = render.deploy_requests(got)
    render.validate(reqs)
    doc = partition_doc(got, [])
    assert doc == {"layout": ["mig-3g.20gb"], "each": [["", "mig-3g.20gb"]]}
    assert card_text.partition_lines(doc, P4D) == [
        "partition: mig-3g.20gb (3 of 7 compute, 20 of 40 GB) on each of 8 GPUs",
        "partitions: per GPU [mig-3g.20gb]; each instance has 8 x mig-3g.20gb",
    ]
    eng_doc = {"family": "vllm", "version": "v", "accelerator": "gpu", "network": "isolated", "partitions": doc}
    assert EngineCard.of({"engine": eng_doc, "instance_type": P4D}).lines()[-2:] == card_text.partition_lines(doc, P4D)
    for bad in (None, {"layout": ["mig-9g"], "each": [["", "mig-9g"]]}, {"layout": [["x"]], "each": []}):
        assert card_text.partition_lines(bad, P4D) == []
    assert card_text.partition_lines(doc, "ml.unknown") == []
    assert sm_card._models({"deployment": DEP, "instance_type": P4D}, reqs) == []


def test_the_card_names_each_models_partition_and_its_estimated_share(gpubox_home, tmp_path):
    inp, docs = mig_models(gpubox_home, tmp_path)
    reqs = render.deploy_requests(partitioned(inp, "us-east-1"))
    p = {
        "deployment": DEP,
        "instance_type": P4D,
        "models": docs,
        "price_per_hour": {"usd": 28.0},
        "contract": {"engine": "tei"},
    }
    rows = sm_card._models(p, reqs)
    assert rows[:2] == [
        ("  model:     ", "main: tei, a mig-3g.20gb partition"),
        ("  model:     ", "m0: tei-cuda, a mig-1g.5gb partition"),
    ]
    doc = partition_doc(partitioned(inp, "us-east-1"), ["m0"])
    assert card_text.partition_lines(doc, P4D) == [
        "partition: main: mig-3g.20gb (3 of 7 compute, 20 of 40 GB) on each of 8 GPUs",
        "partition: m0: mig-1g.5gb (1 of 7 compute, 5 of 40 GB) on each of 8 GPUs",
        "partitions: per GPU [mig-3g.20gb, mig-1g.5gb]; each instance has 8 x mig-3g.20gb, 8 x mig-1g.5gb",
    ]
    # 28 x 3 / 56 and 28 x 1 / 56: one copy each of the instance's 56 compute units
    share = "estimate, instance billed whole $28.0/h: main $1.500/h, m0 $0.500/h, unused $26.000/h"
    assert rows[-1] == ("  shares:    ", share)
    assert sm_card._models({**p, "price_per_hour": None}, reqs)[-1][1] == "the instance is billed whole, rate unknown"
    # a layout the type's GPU lacks reads as no partitions, never a crash
    bad = json.loads(json.dumps(reqs).replace('"mig-1g.5gb"]', '"mig-9g.1gb"]'))
    assert sm_card._partitions(p, bad) is None
    odd = json.dumps(reqs).replace('"AcceleratorPartitionType": "mig-1g.5gb"', '"AcceleratorPartitionType": "x"')
    assert sm_card._partitions(p, json.loads(odd)) is None
