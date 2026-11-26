"""[eks] partition (spec 2026-11-09) and `gpubox cluster create --mig`: the key and its refusals, the worker's MIG
slice in the render and the linter, the node read on fixture node JSON, HyperPod's pick, the card lines, and the
HyperPod create's labels, chart values and checks. Unset, every manifest, request and value renders as main's
byte for byte. Pure: no cluster or AWS call."""

import dataclasses
import hashlib
import json
import re
from pathlib import Path

import boto3
import pytest

from gpubox import config, state
from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.contracts.select import Selection
from gpubox.detect.configs import RepoFiles
from gpubox.engines import images
from gpubox.errors import GpuboxError, UsageError
from gpubox.events import Emitter
from gpubox.ledger import Ledger
from gpubox.ship import bundle as bundles
from gpubox.targets.cluster import spec, steps
from gpubox.targets.eks import hardware, hyperpod, preflight, rayservice, render
from gpubox.targets.eks.plan import deploy as deploy_plan
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.prepare import DeployPrepared
from gpubox.templates.render import render_app
from tests.harness import eks_llm
from tests.unit.test_eks_hyperpod import STATIC

P4D = {hardware.INSTANCE_LABEL: "p4d.24xlarge"}
MIG = "mig-3g.20gb"
SLICE = "nvidia.com/mig-3g.20gb"
RAY_GPU = Selection("custom", "ray", "gpu", "own code", "a model")
DEP = "app-a1b2c3"


def app(selector=None, partition: str = MIG, **kw) -> AppConfig:
    eks = EksConfig("ctx", "team-a", node_selector=dict(P4D if selector is None else selector), partition=partition)
    return AppConfig(DEP, "app", "", "", "custom", TargetName.EKS, v=3, eks=eks, **kw)


def ray_app(size: int = 0) -> DeployPrepared:
    return DeployPrepared(RAY_GPU, RepoFiles.EMPTY, Path(), {}, None, [], size)


def refused(fn, *args, **kw) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        fn(*args, **kw)
    return e.value


# --- unset: today's renders, byte for byte ------------------------------------------------------------------------

# unset_renders' hashes, measured on main (274be776) with that tree's src on the path; an engine bump keeps them (the
# images are normalized), a sizing or manifest change on main means measuring again there
GOLDEN = {
    # 2026-11-18, the ray-cpu bump to serve-ml-sagemaker-cpu-v1.5.9: the image URI is normalised out of these
    # digests (_hash), but the bundle's own gpubox.lock records the freeze it resolved against, and configmap ship
    # embeds the bundle in the manifest. The new image's freeze moved 8 library versions, so this digest moves with
    # it while `llm` (no user bundle) does not. An engine bump is not a render change; a freeze change is.
    # 2026-11-22: the app skeleton's first line stopped saying "the SageMaker Ray image" (it is wrong on every
    # EKS app). The bundle is in the manifest, so this digest moves with the text; `llm` has no bundle and did
    # not move, which is how you can tell nothing else changed.
    "ray": "4bbb957eec52458461932afa5725ade854e6fa84d8303df1056d54c150541503",
    "llm": "b8f992b72af803d5682e86ee7e9ea082f63b5e6dba90843a4f7cbebff82e99af",  # + the probe, ingress 1:1 (2026-11-10)
    "doc": "4f0ffe7287683f25e5797030a0506edd4e1b38c753d0573e7d47cf4ed2051f4f",
    # 2026-11-18: the coredns add-on request carries configurationValues now, so CoreDNS tolerates the CPU pool and
    # spreads by hostname instead of sharing one node (measured on a live cluster)
    # 2026-11-26: the pinned CloudWatch add-on moved with the cluster to EKS 1.37, and with HyperPod its Neuron
    # exporter stays on, because HyperPod observability runs none of its own. Later the same day the pin went to
    # v8.0.0-eksbuild.1, one below the default, whose dcgm-exporter crash-loops on an NVSwitch GPU node
    "requests": "0f24c57929991ba7de93c1079f6b1d80f5a58bcafa66a20eb10438f876488a93",
    "create": "79ffd9dbf9f0603d7625691fb8df06c712da9d419a0c632159ddf8a9abe30e80",
    "values": "df5d6dde1537ea6eb51a597dc6608866df3d497a2e0b3e0c13e86e6b14950a23",
}


def _hash(x) -> str:
    text = json.dumps(x, sort_keys=True)
    for uri in images.uris():  # every pinned image, whatever its tag: an engine bump isn't a render change
        text = text.replace(uri, "<image>")
    return hashlib.sha256(text.encode()).hexdigest()


def unset_renders(tmp: Path) -> dict[str, str]:
    """A whole-GPU Ray app and LLM on p4d, and a --hyperpod cluster's spec, requests, CreateCluster and chart values,
    each hashed (_hash; the version tag dropped), from APIs main has."""
    render_app(tmp)
    base = AppConfig(
        DEP,
        "app",
        "",
        "",
        "custom",
        TargetName.EKS,
        gpus=1,
        v=3,
        eks=EksConfig("ctx", "team-a", node_selector=dict(P4D)),
    )
    ray = render.manifests(
        base,
        image=images.engine("ray-cuda").uri,
        bundle=bundles.build(tmp / "app"),
        env={},
        fetch=None,
        row=hardware.row_for(P4D),
        gpus=1,
    )
    llm = deploy_plan.llm_render(
        eks_llm.ctx_of(eks_llm.cfg(P4D)), eks_llm.prepared(), image=images.engine("ray-llm").uri, fetch=eks_llm.FETCH
    )
    doc = spec.doc_of("c", "us-east-1", False, [("ml.m5.xlarge", 1), ("ml.p4d.24xlarge", 1)], False)
    out = {"NodeRoleArn": "r", "FrameSg": "sg", "ClusterSg": "csg", "PrivateSubnets": "s1,s2", "EksArn": "e"}
    untagged = json.loads(
        json.dumps(spec.requests_for("c-000000", doc, {}, bucket="b", body="x")).replace(
            json.dumps(spec.ids.aws_tags("c", "c-000000")), "[]"
        )
    )
    create = {k: v for k, v in spec.create_cluster_request("c-000000", doc, out).items() if k != "Tags"}
    return {
        "ray": _hash(ray),
        "llm": _hash(llm),
        "doc": _hash(doc),
        "requests": _hash(untagged),
        "create": _hash(create),
        "values": _hash(spec.HP_VALUES),
    }


def test_unset_renders_every_manifest_and_request_as_main_did(tmp_path):
    assert unset_renders(tmp_path) == GOLDEN
    assert app(partition="").eks == EksConfig("ctx", "team-a", node_selector=dict(P4D))  # pyrefly: ignore[missing-attribute]


# --- the key ------------------------------------------------------------------------------------------------------

TOML = """v = 3
deployment = "app-a1b2c3"
app = "app"
model = ""
revision = ""
target = "{target}"
{extra}
[eks]
context = "ctx"
namespace = "team-a"
ship = "s3"
partition = {partition}
{train}"""


def load(partition: str = f'"{MIG}"', target_: str = "eks", extra: str = "") -> AppConfig:
    text = TOML.format(target=target_, partition=partition, extra=extra, train="[train]\n" * (target_ != "eks"))
    return config.load_app_bytes(text.encode(), Path("gpubox.toml"))


def test_the_key_reads_back_as_written_and_refuses_what_isnt_a_profile():
    cfg = load()
    assert cfg.eks.partition == MIG and 'partition = "mig-3g.20gb"' in config.dump_app(cfg)  # pyrefly: ignore[missing-attribute]
    assert "partition" not in config.dump_app(dataclasses.replace(cfg, eks=dataclasses.replace(cfg.eks, partition="")))  # pyrefly: ignore[bad-specialization]
    for bad in ('"3g.20gb"', '"mig-3g"', "3", '"mig-9g.20gb"'):
        e = refused(load, bad)
        assert e.code == "bad-config" and "MIG profile" in e.cause, bad


def test_a_training_run_with_a_partition_is_bad_config():
    e = refused(load, target_="eks-training")
    assert e.code == "bad-config" and "NCCL" in e.cause


# --- the render and the linter ------------------------------------------------------------------------------------


def test_the_worker_asks_one_slice_with_its_share_of_the_node_and_lints(tmp_path):
    render_app(tmp_path)
    m = render.manifests(
        app(),
        image=images.engine("ray-cuda").uri,
        bundle=bundles.build(tmp_path / "app"),
        env={},
        fetch=None,
        row=hardware.row_for(P4D),
        gpus=1,
    )
    group = m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]
    worker = group["template"]["spec"]
    # 0.75 of a p4d's 96 vCPUs and 1152 GiB over its 8 GPUs, times the slice's 3 of 7 compute units
    res = {"requests": {"cpu": "3", "memory": "46Gi", SLICE: "1"}, "limits": {"memory": "46Gi", SLICE: "1"}}
    assert worker["containers"][0]["resources"] == res
    assert (
        worker["tolerations"][0] == render.GPU_TOLERATION and group["rayStartParams"] == render.MIG_START
    )  # Ray's autoscaler counts only "*gpu" keys
    assert group["maxReplicas"] == 1  # no fill: the node's slices are the admin's layout
    assert RayServiceView(m[-1]).worker_gpus == 0 and render.accelerator(worker["containers"][0]["resources"]) == SLICE
    render.lint(m, DEP, "team-a")
    lead = m[-1]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]["containers"][0]["resources"]
    lead["requests"][SLICE] = lead["limits"][SLICE] = "1"
    assert f"only the worker asks {SLICE}" in refused(render.lint, m, DEP, "team-a").cause
    assert rayservice.sizes(m[-1]).endswith(f"and 1 {SLICE}")


def test_an_llm_sizes_on_the_slice_with_tensor_parallel_1():
    whole, _ = deploy_plan.llm_render(
        eks_llm.ctx_of(eks_llm.cfg(P4D)), eks_llm.prepared(), image=images.engine("ray-llm").uri, fetch=eks_llm.FETCH
    )
    c = dataclasses.replace(eks_llm.cfg(P4D), eks=dataclasses.replace(eks_llm.cfg(P4D).eks, partition=MIG))  # pyrefly: ignore[bad-specialization]
    m, lines = deploy_plan.llm_render(
        eks_llm.ctx_of(c), eks_llm.prepared(), image=images.engine("ray-llm").uri, fetch=eks_llm.FETCH
    )

    def kwargs(ms):
        import yaml

        return yaml.safe_load(ms[-1]["spec"]["serveConfigV2"])["applications"][0]["args"]["llm_configs"][0][
            "engine_kwargs"
        ]

    assert "tensor_parallel_size" not in kwargs(m) and kwargs(m)["max_model_len"] <= kwargs(whole)["max_model_len"]
    worker = m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]
    assert worker["resources"]["limits"][SLICE] == "1" and render.GPU not in worker["resources"]["limits"]
    assert f"the worker asks 1 {SLICE}" in next(x["message"] for x in lines if x["code"] == "eks-gpu")
    render.lint(m, eks_llm.DEP, eks_llm.NS)


# --- the refusals that need no cluster ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "code", "words"),
    [
        ({"gpus": 2}, "partition-tp", "slice of one GPU"),
        ({"engine_args": {"enable_expert_parallel": True}}, "partition-tp", "expert parallel"),
        ({"selector": {hardware.INSTANCE_LABEL: "g6.xlarge"}}, "partition-not-supported", "L4 has no MIG"),
        (
            {"selector": {hardware.INSTANCE_LABEL: "p5.48xlarge"}, "partition": "mig-1g.5gb"},
            "partition-unknown",
            "p5.48xlarge",
        ),
        ({"selector": {}, "partition": "mig-5g.9gb"}, "partition-unknown", "any GPU gpubox knows"),
    ],
)
def test_what_a_slice_cant_hold_is_refused_before_any_read(kw, code, words):
    e = refused(deploy_plan.gpu_worker, app(**kw), ray_app())
    assert (e.code, words in e.cause) == (code, True), e


def test_weights_past_the_slice_are_partition_too_small_and_no_type_is_fit_unchecked():
    e = refused(deploy_plan.gpu_worker, app(partition="mig-1g.5gb"), ray_app(10 * 10**9))
    assert e.code == "partition-too-small" and "needs about 15 GB" in e.cause
    assert deploy_plan.gpu_worker(app(partition="mig-1g.5gb"), ray_app(3 * 10**9))[1] == 1
    row, gpus, lines = deploy_plan.gpu_worker(app({}), ray_app())
    assert (row, gpus, [x["code"] for x in lines]) == (None, 1, ["eks-gpu", "gpu-fit-unchecked"])


# --- the node read (fixture node JSON) and its refusal ------------------------------------------------------------


def node(itype: str, alloc: dict, *, ready: bool = True, cordoned: bool = False, health: str | None = None) -> dict:
    labels = {hardware.INSTANCE_LABEL: itype, **({render.HEALTH: health} if health else {})}
    return {
        "metadata": {"name": itype, "labels": labels},
        "spec": {"unschedulable": True} if cordoned else {},
        "status": {"allocatable": alloc, "conditions": [{"type": "Ready", "status": str(ready)}]},
    }


def test_the_slices_the_usable_nodes_offer_by_type():
    nodes = [
        node("ml.p4d.24xlarge", {SLICE: "16", "cpu": "96"}, health="Schedulable"),
        node("ml.p4d.24xlarge", {SLICE: "16"}, health="UnschedulablePendingReboot"),
        node("ml.p4d.24xlarge", {SLICE: "16"}, cordoned=True),
        node("p4d.24xlarge", {SLICE: "16"}, ready=False),
        node("p4d.24xlarge", {"nvidia.com/mig-1g.5gb": "7", "nvidia.com/mig-3g.20gb": "2", render.GPU: "0"}),
    ]
    assert preflight.offered_slices(nodes) == {
        SLICE: {"ml.p4d.24xlarge": 16, "p4d.24xlarge": 2},
        "nvidia.com/mig-1g.5gb": {"p4d.24xlarge": 7},
    }


@pytest.mark.parametrize(
    ("auto", "hp", "fix"),
    [
        (True, False, "EKS Auto Mode can't run MIG"),
        (True, True, "HyperPod instance group's label"),
        (False, False, "the NVIDIA GPU Operator, mixed strategy"),
    ],
)
def test_no_node_offering_the_slice_is_refused_with_who_turns_mig_on(auto, hp, fix):
    found = {"nvidia.com/mig-1g.5gb": {"p4d.24xlarge": 7}, SLICE: {"p4d.24xlarge": 0}}
    e = refused(deploy_plan.partition_offered, found, MIG, auto=auto, hyperpod=hp, dep=DEP)
    assert (
        e.code == "partition-not-offered" and "the nodes offer nvidia.com/mig-1g.5gb, nvidia.com/mig-3g.20gb" in e.cause
    )
    assert fix in e.fix and "all-3g.20gb" in e.fix if auto or hp else fix in e.fix
    assert (
        "no MIG slice at all"
        in refused(deploy_plan.partition_offered, {}, MIG, auto=False, hyperpod=False, dep=DEP).cause
    )
    assert deploy_plan.partition_offered(None, MIG, auto=False, hyperpod=False, dep=DEP) is None  # unread: no refusal
    assert deploy_plan.partition_offered({SLICE: {"p4d.24xlarge": 2}}, MIG, auto=auto, hyperpod=hp, dep=DEP) == {
        "p4d.24xlarge": 2
    }


def test_the_card_line():
    row = hardware.row_for(P4D)
    assert deploy_plan.partition_line(MIG, row, {"p4d.24xlarge": 16})["message"] == (
        "partition: mig-3g.20gb (3 of 7 compute, 20 GB): 16 on the cluster's schedulable nodes; the node bills whole, "
        "and the slice's share of it is an estimate"
    )
    assert "(3 of 7 compute, 20 GB)" in deploy_plan.partition_line(MIG, None, {"ml.p4d.24xlarge": 2})["message"]
    unread = deploy_plan.partition_line(MIG, None, None)["message"]
    assert unread.startswith("partition: mig-3g.20gb (20 GB): gpubox couldn't read the nodes")


# --- HyperPod: the pick and the money line ------------------------------------------------------------------------


def test_hyperpod_picks_only_a_group_whose_nodes_offer_the_slice():
    c = app({})
    _, _, picks = deploy_plan.place(
        eks_llm.ctx_of(c),
        ray_app(),
        STATIC,
        region="us-east-1",
        image="",
        fetch=None,
        s3=None,
        offered={"ml.p4d.24xlarge": 16},
    )
    assert picks["worker"] == "ml.p4d.24xlarge"
    e = refused(
        deploy_plan.place,
        eks_llm.ctx_of(c),
        ray_app(),
        STATIC,
        region="us-east-1",
        image="",
        fetch=None,
        s3=None,
        offered={"ml.g5.xlarge": 1},
    )
    assert e.code == "hyperpod-no-group" and f"ml.p4d.24xlarge: its nodes offer no {SLICE}" in e.cause
    lines = hyperpod.money_lines(
        STATIC,
        worker="ml.p4d.24xlarge",
        worker_running=1,
        head=None,
        head_running=0,
        gpus=0,
        kueue="none",
        region="us-east-1",
        part=MIG,
    )
    assert lines[0]["message"].startswith(f"uses one {MIG} slice of the cluster's ml.p4d.24xlarge nodes")


# --- gpubox cluster create --mig ----------------------------------------------------------------------------------

HP = [("ml.m5.xlarge", 1), ("ml.p4d.24xlarge", 1)]
OUT = {"NodeRoleArn": "r", "FrameSg": "sg", "ClusterSg": "csg", "PrivateSubnets": "s1,s2", "EksArn": "e"}


def test_mig_configs_by_name():
    assert spec.mig_profiles("all-3g.20gb") == [(MIG, 1)]
    assert spec.mig_profiles("mixed-3-1g.5gb-1-4g.20gb") == [("mig-1g.5gb", 3), ("mig-4g.20gb", 1)]
    assert spec.mig_profiles("all-balanced") == [] and spec.mig_profiles("all-3g.20gb;x") == []


@pytest.mark.parametrize(
    ("mig", "groups", "words"),
    [
        ("all-3g.20gb", [], "works only with --hyperpod"),
        ("all-3g.20gb", [("ml.m5.xlarge", 1)], "for a --hyperpod GPU group"),
        ("all-balanced", HP, "a MIG config of HyperPod's chart"),
        ("all-3g.40gb", HP, "ml.p4d.24xlarge's GPU has no mig-3g.40gb slice"),
        ("all-3g.20gb", [("ml.g5.xlarge", 1)], "has no mig-3g.20gb slice; it has none (no MIG)"),
    ],
)
def test_mig_refusals(mig, groups, words):
    with pytest.raises(UsageError, match=re.escape(words)):
        spec.doc_of("c", "us-east-1", False, groups, False, mig=mig)


def test_a_mixed_config_past_one_gpu_is_refused():
    with pytest.raises(GpuboxError, match="partition-layout-too-big"):
        spec.check_mig("mixed-2-4g.20gb", ["ml.p4d.24xlarge"])


def test_mig_labels_the_gpu_group_and_swaps_the_device_plugin_for_the_gpu_operator():
    doc = spec.doc_of("c", "us-east-1", False, HP, False, mig="all-3g.20gb")
    assert (
        doc["mig"] == "all-3g.20gb"
        and spec.resumed(doc, no_gpu=True, hyperpod=[], task_governance=None, region=None, mig="all-1g.5gb")["mig"]
        == "all-1g.5gb"
    )
    label = {"KubernetesConfig": {"Labels": {"nvidia.com/mig.config": "all-3g.20gb"}}}
    groups = spec.create_cluster_request("c-000000", doc, OUT)["InstanceGroups"]
    assert [{k: g[k] for k in g if k == "KubernetesConfig"} for g in groups] == [{}, label]
    reqs = {(r["kind"], r["name"]): r["request"] for r in spec.requests_for("c-000000", doc, {}, bucket="b", body="x")}
    assert (
        reqs["hyperpod-cluster", spec.names("c-000000")["hyperpod"]]["InstanceGroups"][1]["KubernetesConfig"]
        == label["KubernetesConfig"]
    )
    release = reqs["helm-release", "hyperpod-dependencies"]
    assert release["values"] == spec.HP_MIG_VALUES and release["images"] == [spec.pinned(spec.NFD)]
    values = spec.HP_MIG_VALUES
    assert values["nvidia-device-plugin"] == {"devicePlugin": {"enabled": False}} and values["gpu-operator"]["enabled"]
    p = {"command": "deploy", "deployment": "c-000000", "requests": [{"kind": "cluster-spec", "request": doc}]}
    assert spec.CARD_MIG.format(mig="all-3g.20gb") in spec.card_lines(p)


def test_create_waits_for_the_slices_not_the_whole_gpus():
    whole = [node("ml.p4d.24xlarge", {render.GPU: "8"})]
    cut = [node("ml.p4d.24xlarge", {render.GPU: "0", SLICE: "16"})]
    assert spec.gpus_ready(whole, "ml.p4d.24xlarge", 1) and not spec.gpus_ready(whole, "ml.p4d.24xlarge", 1, mig=True)
    assert spec.gpus_ready(cut, "ml.p4d.24xlarge", 1, mig=True) and not spec.gpus_ready(cut, "ml.p4d.24xlarge", 1)


POLICY = """---
# Source: gpu-operator/templates/clusterpolicy.yaml
apiVersion: nvidia.com/v1
kind: ClusterPolicy
spec:
  devicePlugin:
    repository: 123456789012.dkr.ecr.us-east-1.amazonaws.com
    image: mirror-k8s-device-plugin
    version: v0.20.0
  driver:
    enabled: false
    repository: nvcr.io/nvidia
    image: driver
"""


def test_the_gpu_operators_policy_is_kept_when_all_it_runs_is_on_ecr():
    nfd = "---\nkind: DaemonSet\nspec:\n  containers:\n  - image: registry.k8s.io/nfd/node-feature-discovery:v0.19.0\n"
    out = spec.pin_images(POLICY + nfd)
    assert out.startswith(POLICY) and out.endswith(f"- image: {spec.pinned(spec.NFD)}\n")
    on = POLICY.replace("enabled: false", "enabled: true")
    assert "driver pulls from nvcr.io/nvidia" in refused(spec.pin_images, on).cause
    # as the chart renders an off sandbox plugin: no `enabled` key; it runs only with sandboxWorkloads on
    sandbox = POLICY + "  sandboxDevicePlugin:\n    repository: nvcr.io/nvidia\n    image: kubevirt-gpu-device-plugin\n"
    assert spec.pin_images(sandbox) == sandbox
    with_vms = sandbox + "  sandboxWorkloads:\n    enabled: true\n"
    assert "sandboxDevicePlugin pulls from nvcr.io/nvidia" in refused(spec.pin_images, with_vms).cause


def test_the_create_refuses_a_config_or_region_the_chart_lacks(gpubox_home, tmp_path):
    doc = {"region": "us-east-1", "name": "hyperpod", "hyperpod": [list(HP[1])], "mig": "all-3g.20gb"}
    c = steps.Create(
        boto3.Session(region_name="us-east-1"),
        "hyperpod-3f9a1c",
        doc,
        Ledger(gpubox_home / "l.jsonl"),
        Emitter("hyperpod-3f9a1c", path=state.events_path("hyperpod-3f9a1c"), json_out=False, echo=False),
        bucket="b",
        profile=None,
        body="{}",
    )
    c.chart = tmp_path
    (tmp_path / spec.HP_MIG_CONFIGS).parent.mkdir(parents=True)
    (tmp_path / spec.HP_MIG_CONFIGS).write_text("mig-configs:\n  all-disabled: []\n  all-1g.5gb: []\n")
    e = refused(c._mig_chart, "all-3g.20gb")
    assert (e.code, e.cause, e.fix) == (
        "hyperpod-step-failed",
        "HyperPod's chart has no MIG config all-3g.20gb",
        "pick one of all-1g.5gb",
    )
    assert "no GPU Operator mirror in us-east-1" in refused(c._mig_chart, "all-1g.5gb").cause
