"""HyperPod on EKS (M4c rulings 40-44) on API-shaped data from the SageMaker and EKS API references."""

import dataclasses
import os
import shutil
from fractions import Fraction
from pathlib import Path

import pytest

from gpubox import instances
from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.contracts.select import Selection
from gpubox.detect.configs import RepoFiles
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.targets import aws_session
from gpubox.targets.eks import hardware, hyperpod, preflight, render, ship as eks_ship, workload
from gpubox.targets.eks.kube import Kube
from gpubox.targets.eks.plan import deploy as deploy_plan
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.prepare import DeployPrepared
from tests.harness import eks_llm, hyperpod_frame as hf
from tests.harness.hyperpod_shapes import DATA, EKS, KARPENTER, NODES, REAL_EKS, STATIC, load


def test_orchestrates_matches_the_eks_arn_only():
    assert hyperpod.orchestrates(load("describe_cluster_static.json"), EKS)
    assert not hyperpod.orchestrates(load("describe_cluster_static.json"), EKS.replace("team-eks", "other"))
    assert not hyperpod.orchestrates(load("describe_cluster_slurm.json"), EKS)


def test_hyperpod_of_counts_running_nodes_per_group_and_keeps_taints():
    hp = hyperpod.hyperpod_of(
        load("describe_cluster_static.json"), load("list_cluster_nodes.json")["ClusterNodeSummaries"]
    )
    by = {g.name: g for g in hp.groups}
    assert (by["cpu"].running, by["t3"].running) == ({"ml.m5.xlarge": 1}, {})  # DeepHealthCheckInProgress isn't Running
    assert by["gpu-b"].taints == ({"Key": "team", "Value": "a", "Effect": "NoSchedule"},)
    assert by["big"].types == ("ml.p4d.24xlarge",) and by["cpu"].taints == ()
    assert not hp.karpenter and hp.status == "InService"


def test_a_flexible_group_lists_its_current_types_and_karpenter_is_read():
    hp = hyperpod.hyperpod_of(
        load("describe_cluster_karpenter.json"), load("list_cluster_nodes_karpenter.json")["ClusterNodeSummaries"]
    )
    by = {g.name: g for g in hp.groups}
    flex = by["flex"]
    assert flex.types == ("ml.g6.xlarge", "ml.g5.xlarge")
    assert flex.running == {"ml.g5.xlarge": 1}  # counted by the node's own type: none toward the g6 pool (review M10)
    assert by["cpu"].running == {}
    assert hp.karpenter


def test_types_of_a_group_with_no_type_is_empty():
    assert hyperpod.types_of({"InstanceGroupName": "x"}) == ()


@pytest.mark.parametrize(
    ("status", "mode", "want"),
    [("InService", "Enable", True), ("Creating", "Enable", False), ("InService", "Disable", False)],
)
def test_autoscaled_needs_karpenter_enabled_and_in_service(status, mode, want):
    d = {"AutoScaling": {"Mode": mode, "Status": status, "AutoScalerType": "Karpenter"}}
    assert hyperpod.autoscaled(d) is want


def test_unread_names_the_three_reads():
    w = hyperpod.unread("AccessDeniedException")
    assert w["code"] == "hyperpod-unread"
    assert all(a in w["message"] for a in hyperpod.READS) and "plain EKS" in w["message"]


@pytest.mark.parametrize(
    ("compute", "code"),
    [
        (None, None),
        ({"enabled": False}, None),
        ({"enabled": True, "nodePools": ["general-purpose", "system"]}, None),
        ({"enabled": True, "nodePools": ["system"]}, "amd64-pool-unseen"),
    ],
)
def test_auto_mode_note_only_without_the_general_purpose_pool(compute, code):
    note = hyperpod.auto_mode_note(compute)
    assert (note or {}).get("code") == code


def test_auto_mode_note_reads_the_recorded_eks_shape():
    assert hyperpod.auto_mode_note(load("eks_describe_cluster_auto.json")["cluster"]["computeConfig"])


def test_moved_names_each_way_the_hyperpod_cluster_changed():
    plan = {"cluster_arn": EKS, "hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"}
    d = load("describe_cluster_static.json")
    assert hyperpod.moved(d, plan) is None
    assert "gone" in str(hyperpod.moved(None, plan))
    assert "another EKS cluster" in str(hyperpod.moved({**d, "Orchestrator": {"Eks": {"ClusterArn": EKS + "x"}}}, plan))
    assert "Deleting" in str(hyperpod.moved({**d, "ClusterStatus": "Deleting"}, plan))
    assert hyperpod.moved({**d, "ClusterStatus": "SystemUpdating"}, plan) is None  # still serves pods


def test_lookup_skips_a_context_that_is_not_an_eks_arn():
    assert hyperpod.lookup("k3d-gpubox-test", None) == (None, [])  # no AWS call at all


def test_no_credentials_plans_as_plain_eks_with_the_warning():
    # the unit tier's offline guard strips every credential source, so botocore's own resolution fails for real
    hp, notes = hyperpod.lookup(EKS, None)
    assert hp is None and [n["code"] for n in notes] == ["hyperpod-unread"]


def test_pin_does_nothing_without_a_hyperpod_arn():
    hyperpod.pin({"cluster_arn": EKS})  # no read, no error


def test_pin_without_credentials_fails_closed():
    with pytest.raises(GpuboxError) as e:
        hyperpod.pin(
            {"cluster_arn": EKS, "hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"}
        )
    assert e.value.cause.startswith("the plan's HyperPod cluster can't be read before the write")


def test_lookup_uses_quick_reads():
    # review I6: a host that can't reach SageMaker mustn't stall every plain-EKS plan; the pin alone fails closed
    assert hyperpod.READ_CONFIG is aws_session.QUICK_READ and hyperpod.PIN_CONFIG is aws_session.CONFIG


def test_live_refuses_a_cluster_that_does_not_serve_pods():
    nodes = load("list_cluster_nodes.json")["ClusterNodeSummaries"]
    hyperpod.hyperpod_of(load("describe_cluster_static.json"), nodes).live()  # InService: passes
    creating = hyperpod.hyperpod_of({**load("describe_cluster_static.json"), "ClusterStatus": "Creating"}, nodes)
    with pytest.raises(GpuboxError) as e:
        creating.live()
    assert e.value.code == "hyperpod-not-in-service" and "Creating" in e.value.cause


@pytest.mark.parametrize(
    ("kind", "strerror"), [("missing", "No such file or directory"), ("not-executable", "Permission denied")]
)
def test_a_credential_process_that_can_t_start_is_no_credentials(gpubox_home, tmp_path, monkeypatch, kind, strerror):
    """As test_sagemaker_aws's: botocore lets the OSError of a credential_process it can't start through. The lookup
    plans as plain EKS with the warning; the pin refuses with no-credentials, not a crash."""
    helper = tmp_path / "helper.sh"
    helper.write_text("#!/bin/sh\nexit 0\n")
    helper.chmod(0o600)
    process = "gpubox-no-such-process-x" if kind == "missing" else str(helper)
    config = tmp_path / "aws-config"
    config.write_text(f"[profile op]\ncredential_process = {process}\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    (gpubox_home / ".gpubox").mkdir()
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nprofile = "op"\nregion = "us-east-1"\n')
    hp, notes = hyperpod.lookup(EKS, "op")
    assert hp is None and [n["code"] for n in notes] == ["hyperpod-unread"] and strerror in notes[0]["message"]
    with pytest.raises(GpuboxError) as e:
        hyperpod.pin(
            {"cluster_arn": EKS, "hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"}
        )
    assert e.value.code == "no-credentials" and strerror in e.value.cause
    assert e.value.cause.startswith("read the plan's HyperPod cluster: the AWS config's credential_process can't start")
    unread = hyperpod.health("arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl", "ml.g5.xlarge")
    assert strerror in unread["unread"]  # status goes on with the reason


# ---- the group pick (ruling 42, pure) ---------------------------------------------------------------------------

FITS = lambda _t: None  # noqa: E731  every type fits
RATE = {
    "ml.g5.xlarge": 1.408,
    "ml.p4d.24xlarge": 25.91,
    "ml.m5.xlarge": 0.23,
    "ml.c5.xlarge": 0.204,
    "ml.t3.large": 0.10,
}.get
TEAM_A = {"key": "team", "operator": "Equal", "value": "a", "effect": "NoSchedule"}
GPU_TOL = [render.GPU_TOLERATION]  # what a GPU worker tolerates by itself (ruling 42)


def test_groups_of_one_type_are_one_pool():
    assert {g.name for g in STATIC.pools()["ml.g5.xlarge"]} == {"gpu-a", "gpu-b"}


@pytest.mark.parametrize(
    ("taint", "tols", "want"),
    [
        ({"Key": "team", "Value": "a", "Effect": "NoSchedule"}, [TEAM_A], True),
        ({"Key": "team", "Value": "a", "Effect": "NoSchedule"}, [{"key": "team", "operator": "Exists"}], True),
        ({"Key": "team", "Value": "a", "Effect": "NoSchedule"}, [{**TEAM_A, "value": "b"}], False),
        ({"Key": "team", "Value": "a", "Effect": "NoExecute"}, [TEAM_A], False),
        ({"Key": "nvidia.com/gpu", "Effect": "NoSchedule"}, GPU_TOL, True),
    ],
)
def test_tolerated_follows_kubernetes_rules(taint, tols, want):
    assert hyperpod.tolerated(taint, tols) is want


def test_an_untolerated_taint_skips_that_group_and_counts_only_the_rest():
    t, running = STATIC.pick_worker(gpu=True, tolerations=GPU_TOL, fits=FITS, rate=RATE)
    assert (t, running) == ("ml.g5.xlarge", 1)  # gpu-b (team=a) is skipped: only gpu-a's node counts
    _, running = STATIC.pick_worker(gpu=True, tolerations=[*GPU_TOL, TEAM_A], fits=FITS, rate=RATE)
    assert running == 2  # the person tolerates team=a: both groups count


def test_an_untolerated_taint_skips_the_group_and_names_it():
    d = load("describe_cluster_static.json")
    d["InstanceGroups"] = [g for g in d["InstanceGroups"] if g["InstanceGroupName"] == "gpu-b"]
    with pytest.raises(GpuboxError, match="hyperpod-no-group") as e:
        hyperpod.hyperpod_of(d, NODES).pick_worker(gpu=True, tolerations=GPU_TOL, fits=FITS, rate=RATE)
    assert "tainted team=a:NoSchedule: add it to [eks] tolerations if your team may use this group" in e.value.cause


def test_the_nvidia_taint_is_tolerated_by_a_gpu_worker_alone():
    t, _ = STATIC.pick_worker(gpu=True, tolerations=GPU_TOL, fits=lambda t: None if "p4d" in t else "no", rate=RATE)
    assert t == "ml.p4d.24xlarge"  # big carries nvidia.com/gpu:NoSchedule


def test_a_type_that_does_not_fit_falls_to_the_next():
    t, _ = STATIC.pick_worker(
        gpu=True, tolerations=GPU_TOL, fits=lambda t: "too small" if t == "ml.g5.xlarge" else None, rate=RATE
    )
    assert t == "ml.p4d.24xlarge"


def test_a_static_group_with_no_running_node_is_skipped():
    hp = hyperpod.hyperpod_of(load("describe_cluster_static.json"), [])  # nothing Running
    with pytest.raises(GpuboxError, match="hyperpod-no-group") as e:
        hp.pick_worker(gpu=True, tolerations=GPU_TOL, fits=FITS, rate=RATE)
    assert "no running node" in e.value.cause


def test_karpenter_groups_at_zero_are_candidates_and_flexible_types_count_by_node_type():
    t, running = KARPENTER.pick_worker(
        gpu=True, tolerations=GPU_TOL, fits=FITS, rate={"ml.g6.xlarge": 1.127, "ml.g5.xlarge": 1.408}.get
    )
    assert (t, running) == ("ml.g6.xlarge", 0)  # cheaper, and Karpenter scales it; flex's g5 node isn't counted here


def test_an_unknown_rate_ranks_last_then_running_nodes_decide():
    t, running = STATIC.pick_worker(
        gpu=True, tolerations=[*GPU_TOL, TEAM_A], fits=FITS, rate={"ml.p4d.24xlarge": 25.91}.get
    )
    assert (t, running) == ("ml.p4d.24xlarge", 1)
    t, running = STATIC.pick_worker(gpu=True, tolerations=[*GPU_TOL, TEAM_A], fits=FITS, rate=lambda _t: None)
    assert (t, running) == ("ml.g5.xlarge", 2)  # no rates: the most running nodes win


def test_the_users_instance_type_narrows_the_pick():
    t, _ = STATIC.pick_worker(gpu=True, tolerations=GPU_TOL, fits=FITS, rate=RATE, want="p4d.24xlarge")
    assert t == "ml.p4d.24xlarge"
    with pytest.raises(GpuboxError, match="hyperpod-no-group"):
        STATIC.pick_worker(gpu=True, tolerations=GPU_TOL, fits=FITS, rate=RATE, want="g6.xlarge")


def test_the_refusal_names_every_type_and_why():
    with pytest.raises(GpuboxError) as e:
        STATIC.pick_worker(gpu=True, tolerations=GPU_TOL, fits=lambda _t: "needs 30 GB", rate=RATE)
    assert "ml.g5.xlarge: needs 30 GB" in e.value.cause and "ml.p4d.24xlarge: needs 30 GB" in e.value.cause
    assert (
        "ml.t3.large: not in gpubox's hosting catalog" in e.value.cause and "ml.m5.xlarge: a CPU type" in e.value.cause
    )


def test_a_cpu_type_too_small_for_the_worker_is_refused():
    # review I4: ml.c5.xlarge is cheaper than ml.m5.xlarge, but 8 GiB x CPU_USABLE (6 GiB) can't hold the worker's 8 GiB
    t, _ = STATIC.pick_worker(gpu=False, tolerations=[], fits=FITS, rate=RATE)
    assert t == "ml.m5.xlarge"
    d = load("describe_cluster_static.json")
    d["InstanceGroups"] = [g for g in d["InstanceGroups"] if g["InstanceGroupName"] in {"small", "gpu-a"}]
    with pytest.raises(GpuboxError) as e:
        hyperpod.hyperpod_of(d, NODES).pick_worker(gpu=False, tolerations=[], fits=FITS, rate=RATE)
    assert "ml.c5.xlarge: too small for the worker" in e.value.cause and "ml.g5.xlarge: a GPU type" in e.value.cause


def test_a_type_that_is_not_amd64_is_refused():
    d = load("describe_cluster_static.json")
    d["InstanceGroups"] = [{**d["InstanceGroups"][0], "InstanceType": "ml.c7g.xlarge"}]
    nodes = [{**NODES[0], "InstanceType": "ml.c7g.xlarge"}]
    with pytest.raises(GpuboxError) as e:
        hyperpod.hyperpod_of(d, nodes).pick_worker(gpu=False, tolerations=[], fits=FITS, rate=RATE)
    assert "ml.c7g.xlarge: not amd64" in e.value.cause
    with pytest.raises(GpuboxError, match="hyperpod-no-head-group") as e:
        hyperpod.hyperpod_of(d, nodes).pick_head(rate=RATE)
    assert "ml.c7g.xlarge: not an amd64 CPU type gpubox knows" in e.value.cause


def test_the_head_takes_the_cheapest_untainted_cpu_group_that_holds_it():
    t, _ = STATIC.pick_head(rate=RATE)
    assert t == "ml.c5.xlarge"  # holds the head's 1.5 CPU and 4.5 GiB; ml.t3.large's one node isn't Running


def test_a_head_for_more_workers_needs_a_bigger_group():
    """M4g: past 4 workers the head is 4 CPU and 8 GiB (render.head_size), which no CPU group here holds beside the
    autoscaler."""
    assert hyperpod.head_needs(4) == hyperpod.HEAD_NEEDS and hyperpod.head_needs(5) == (4.5, 8.5)
    with pytest.raises(GpuboxError, match="hyperpod-no-head-group") as e:
        STATIC.pick_head(rate=RATE, workers=5)
    assert "ml.c5.xlarge: too small for the head" in e.value.cause
    # [eks] head_cpu and head_memory (2026-10-30): the pick asks the effective size, override or computed
    eks = EksConfig(context="c", namespace="n", head_cpu="1", head_memory="2Gi")
    assert hyperpod.head_needs(5, eks=eks) == (1.5, 2.5)
    assert STATIC.pick_head(rate=RATE, workers=5, eks=eks)[0] == "ml.c5.xlarge"
    with pytest.raises(GpuboxError, match="hyperpod-no-head-group"):
        STATIC.pick_head(rate=RATE, eks=EksConfig(context="c", namespace="n", head_memory="1536Mi", head_cpu="8"))


def test_a_tainted_cpu_group_never_takes_the_head():
    d = load("describe_cluster_static.json")
    for g in d["InstanceGroups"]:
        g["KubernetesConfig"]["CurrentTaints"] = [{"Key": "team", "Value": "a", "Effect": "NoSchedule"}]
    with pytest.raises(GpuboxError, match="hyperpod-no-head-group") as e:
        hyperpod.hyperpod_of(d, NODES).pick_head(rate=RATE)
    assert "ml.m5.xlarge: tainted team=a:NoSchedule" in e.value.cause


def test_only_gpu_groups_refuse_the_head():
    d = load("describe_cluster_static.json")
    d["InstanceGroups"] = [g for g in d["InstanceGroups"] if g["InstanceType"].startswith(("ml.g5", "ml.p4d"))]
    with pytest.raises(GpuboxError, match="hyperpod-no-head-group"):
        hyperpod.hyperpod_of(d, NODES).pick_head(rate=RATE)


def test_needs_match_the_render():
    # the head's 2 CPU and 4Gi plus the autoscaler sidecar's 500m and 512Mi; the worker's 2 CPU and 8 GiB (ruling 16)
    head, worker = hyperpod.HEAD_NEEDS, hyperpod.WORKER_NEEDS
    assert (head, worker) == ((2.5, 4.5), (2.0, 8.0))
    assert (render.HEAD_CPU, render.HEAD_MEMORY, render.AUTOSCALER) == ("2", "4Gi", {"cpu": "500m", "memory": "512Mi"})


def test_placed_narrows_the_selector_and_leaves_tolerations_alone():
    app = AppConfig(
        "app-a1b2c3",
        "app",
        "",
        "",
        "custom",
        TargetName.EKS,
        v=3,
        eks=EksConfig("ctx", "ns", node_selector={"karpenter.sh/nodepool": "gpu"}, tolerations=[TEAM_A]),
    )
    cfg = hyperpod.placed(app, "ml.g5.xlarge")
    assert cfg.eks.node_selector == {"karpenter.sh/nodepool": "gpu", "node.kubernetes.io/instance-type": "ml.g5.xlarge"}  # pyrefly: ignore[missing-attribute]
    assert cfg.eks.tolerations == [TEAM_A] and app.eks.node_selector == {"karpenter.sh/nodepool": "gpu"}  # pyrefly: ignore[missing-attribute]


# ---- deploy_plan.place: the pick through the plain-EKS sizing (ruling 42, pure) -------------------------------------------


def _llm_head_fits() -> hyperpod.HyperPod:
    """STATIC with its "cpu" group an ml.m5.4xlarge (64 GiB), which holds an LLM's head (render.LLM_HEAD_GIB)."""
    d = load("describe_cluster_static.json")
    d["InstanceGroups"][0]["InstanceType"] = "ml.m5.4xlarge"
    nodes = [{**n, "InstanceType": "ml.m5.4xlarge"} if n["InstanceType"] == "ml.m5.xlarge" else n for n in NODES]
    return hyperpod.hyperpod_of(d, nodes)


LLM_HEAD_FITS = _llm_head_fits()


def test_an_llm_is_placed_on_the_group_its_sizing_fits_and_the_head_on_a_cpu_group():
    c = eks_llm.cfg({})

    def place(hp):
        return deploy_plan.place(
            eks_llm.ctx_of(c),
            eks_llm.prepared(),
            hp,
            region="us-east-1",
            image=images.engine(render.LLM_KEY).uri,
            fetch=eks_llm.FETCH,
            s3=None,
        )

    # an LLM head (4 CPU, 28 GiB, plus the autoscaler's) fits no 16 GiB CPU group: refused, saying what fits
    with pytest.raises(GpuboxError, match="hyperpod-no-head-group") as e:
        place(STATIC)
    assert (
        "the Ray head (4.5 CPU and 28.5 GiB" in e.value.cause
        and "ml.m5.xlarge: too small for the head" in e.value.cause
    )
    assert "at least 6 vCPUs and 38 GiB" in e.value.fix and "head_memory" in e.value.fix
    app, hp, picks = place(LLM_HEAD_FITS)
    # HyperPod's us-east-1 rates: g5 is cheaper than p4d; the head on the one CPU type that holds it
    assert picks == {"worker": "ml.g5.xlarge", "worker_running": 1, "head": "ml.m5.4xlarge", "head_running": 1}
    assert app.eks.node_selector == {"node.kubernetes.io/instance-type": "ml.g5.xlarge"}  # pyrefly: ignore[missing-attribute]
    assert hp == render.Placement(head_type="ml.m5.4xlarge") and c.eks.node_selector == {}  # pyrefly: ignore[missing-attribute]
    m, _ = deploy_plan.llm_render(
        eks_llm.ctx_of(app), eks_llm.prepared(), image=images.engine(render.LLM_KEY).uri, fetch=eks_llm.FETCH, hp=hp
    )
    head = m[-1]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]
    assert head["nodeSelector"]["node.kubernetes.io/instance-type"] == "ml.m5.4xlarge"
    assert (
        RayServiceView(m[-1]).worker_gpus == 1 and RayServiceView({"spec": {"rayClusterConfig": {}}}).worker_gpus == 0
    )
    render.lint(m, eks_llm.DEP, eks_llm.NS)


def test_a_cpu_ray_worker_is_placed_on_a_cpu_group_that_holds_it():
    sel = Selection("custom", "ray", "cpu", "own code", "no model")
    p = DeployPrepared(sel, RepoFiles.EMPTY, Path(), {}, None, [], 0)
    app, _, _ = deploy_plan.place(
        eks_llm.ctx_of(eks_llm.cfg({})), p, STATIC, region="us-east-1", image="", fetch=None, s3=None
    )
    assert app.eks.node_selector[hardware.INSTANCE_LABEL] == "ml.m5.xlarge"  # pyrefly: ignore[missing-attribute]


@pytest.mark.parametrize("key", ["eks.amazonaws.com/instance-gpu-name", "karpenter.sh/nodepool"])
def test_a_node_selector_key_hyperpod_nodes_lack_is_refused_in_the_plan(key):
    c = eks_llm.cfg({key: "x", hardware.INSTANCE_LABEL: "ml.g5.xlarge"})
    with pytest.raises(GpuboxError) as e:  # kept, the worker would never schedule on a HyperPod node
        deploy_plan.place(
            eks_llm.ctx_of(c),
            eks_llm.prepared(),
            STATIC,
            region="us-east-1",
            image=images.engine(render.LLM_KEY).uri,
            fetch=eks_llm.FETCH,
            s3=None,
        )
    assert e.value.code == "hyperpod-node-selector" and key in e.value.cause


def test_a_model_no_group_fits_is_refused_with_each_sizing_cause():
    sel = Selection("custom", "ray", "gpu", "own code", "a model")
    p = DeployPrepared(sel, RepoFiles.EMPTY, Path(), {}, None, [], 2 * 10**12)  # 2 TB of weights
    with pytest.raises(GpuboxError, match="hyperpod-no-group") as e:
        deploy_plan.place(eks_llm.ctx_of(eks_llm.cfg({})), p, STATIC, region="us-east-1", image="", fetch=None, s3=None)
    assert "ml.g5.xlarge: the model needs" in e.value.cause and "ml.p4d.24xlarge: the model needs" in e.value.cause


def test_placing_an_app_without_eks_is_a_caller_bug():
    app = dataclasses.replace(eks_llm.cfg({}), eks=None)
    with pytest.raises(ValueError, match=r"\[eks\]"):
        hyperpod.placed(app, "ml.g5.xlarge")
    with pytest.raises(ValueError, match=r"\[eks\]"):
        deploy_plan.place(
            eks_llm.ctx_of(app), eks_llm.prepared(), STATIC, region="us-east-1", image="", fetch=None, s3=None
        )


def test_a_tie_goes_to_the_smallest_type_not_the_first_name():
    d = load("describe_cluster_karpenter.json")
    d["InstanceGroups"] = [
        {**d["InstanceGroups"][1], "InstanceGroupName": n, "InstanceType": t}
        for n, t in (("big", "ml.g5.12xlarge"), ("one", "ml.g5.xlarge"))
    ]
    hp = hyperpod.hyperpod_of(d, [])  # Karpenter, both at 0 nodes, no rates: "ml.g5.12xlarge" sorts first by name
    assert hp.pick_worker(gpu=True, tolerations=GPU_TOL, fits=FITS, rate=lambda _t: None) == (
        "ml.g5.xlarge",
        0,
    )
    d["InstanceGroups"] = [
        {**g, "InstanceType": t} for g, t in zip(d["InstanceGroups"], ("ml.m5.2xlarge", "ml.m5.xlarge"), strict=True)
    ]
    assert hyperpod.hyperpod_of(d, []).pick_head(rate=lambda _t: None) == ("ml.m5.xlarge", 0)


def test_a_refusal_that_no_type_changes_is_raised_as_itself():
    p = eks_llm.prepared(config={**eks_llm.SMALL, "architectures": ["NoSuchForCausalLM"]})
    with pytest.raises(GpuboxError) as e:
        deploy_plan.place(
            eks_llm.ctx_of(eks_llm.cfg({})),
            p,
            STATIC,
            region="us-east-1",
            image=images.engine(render.LLM_KEY).uri,
            fetch=eks_llm.FETCH,
            s3=None,
        )
    assert e.value.code == "architecture-unsupported" and e.value.fix == deploy_plan.LLM_IMAGE_FIX


# ---- the card's money lines (ruling 44, pure) -----------------------------------------------------------------------


def test_static_groups_say_billed_by_the_cluster():
    lines = hyperpod.money_lines(
        STATIC,
        worker="ml.g5.xlarge",
        worker_running=1,
        head="ml.m5.xlarge",
        head_running=1,
        gpus=1,
        kueue="none",
        region="us-east-1",
    )
    (line,) = lines
    assert (
        line["code"] == "hyperpod-static"
        and "billed by the HyperPod cluster whether this runs or not" in line["message"]
    )
    assert "uses 1 GPU of the cluster's ml.g5.xlarge nodes (1 running)" in line["message"]
    assert "the head runs on its ml.m5.xlarge nodes" in line["message"]
    cpu = hyperpod.money_lines(
        STATIC,
        worker="ml.m5.xlarge",
        worker_running=2,
        head="ml.m5.xlarge",
        head_running=2,
        gpus=0,
        kueue="unread",
        region="us-east-1",
    )
    assert [x["code"] for x in cpu] == ["hyperpod-static"] and "uses CPU of the cluster's" in cpu[0]["message"]


@pytest.mark.parametrize("kueue", ["queue", "served"])
def test_karpenter_says_may_add_at_the_rate_and_the_quota_line_follows_kueue(kueue):
    lines = hyperpod.money_lines(
        KARPENTER,
        worker="ml.g5.xlarge",
        worker_running=0,
        head="ml.m5.xlarge",
        head_running=0,
        gpus=1,
        kueue=kueue,
        region="us-east-1",
    )
    assert [x["code"] for x in lines] == ["hyperpod-karpenter", "hyperpod-quota"]
    g5, m5 = (instances.cluster_rate(t, "us-east-1") for t in ("ml.g5.xlarge", "ml.m5.xlarge"))
    assert g5 is not None and m5 is not None and g5["as_of"] == m5["as_of"]
    assert lines[0]["message"] == (
        f"may add up to 1 x ml.g5.xlarge at ${hyperpod.money(g5['usd'])}/h (HyperPod's us-east-1 rate, {g5['as_of']}) while the "
        f"worker runs, and 1 x ml.m5.xlarge for the head at ${hyperpod.money(m5['usd'])}/h (HyperPod's us-east-1 rate, "
        f"{m5['as_of']}), billed until gpubox stop or down; idle scales the worker to zero and Karpenter removes the "
        "worker's node"
    )
    assert "stop gives it back, idle doesn't" in lines[1]["message"]


def test_karpenter_with_a_running_head_node_and_an_unpriced_type():
    (line,) = hyperpod.money_lines(
        KARPENTER,
        worker="ml.nope.xlarge",
        worker_running=0,
        head="ml.m5.xlarge",
        head_running=1,
        gpus=1,
        kueue="none",
        region="us-east-1",
    )
    assert line["message"] == (
        "may add up to 1 x ml.nope.xlarge at HyperPod's rate (not in gpubox's table) while the "
        "worker runs; idle scales the worker to zero and Karpenter removes the worker's node"
    )


@pytest.mark.parametrize(
    ("usd", "shown"), [(1.0, "1.00"), (1.408, "1.408"), (0.23, "0.23"), (25.2513, "25.2513"), (0.0408, "0.0408")]
)
def test_a_rate_is_shown_as_money(usd, shown):
    assert hyperpod.money(usd) == shown


# ---- status (Task 5) ---------------------------------------------------------------------------------------------


def test_health_of_counts_the_workers_type_nodes_by_status():
    h = STATIC.health_of("ml.g5.xlarge", NODES)
    assert h == {"cluster": STATIC.name, "group": "gpu-a, gpu-b", "type": "ml.g5.xlarge", "nodes": {"Running": 2}}
    t3 = STATIC.health_of("ml.t3.large", NODES)
    assert (t3["group"], t3["nodes"]) == ("t3", {"DeepHealthCheckInProgress": 1})
    assert STATIC.health_of("ml.g6.xlarge", NODES)["nodes"] == {}  # no group of that type


def test_health_of_a_flexible_group_counts_only_that_types_nodes():
    nodes = load("list_cluster_nodes_karpenter.json")["ClusterNodeSummaries"]
    assert KARPENTER.health_of("ml.g6.xlarge", nodes)["nodes"] == {}  # flex's one node is a g5
    assert KARPENTER.health_of("ml.g5.xlarge", nodes)["nodes"] == {"Running": 1}


def test_health_without_credentials_is_unread():
    h = hyperpod.health("arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl", "ml.g5.xlarge")
    assert list(h) == ["unread"] and h["unread"]


# Task 7 Step 6.10: the frame's real shapes, scrubbed (tests/fixtures/hyperpod/real-<run>-*.json), through Tasks 1-2's
# pure functions; run 1's frame has group cpu only, run 2's cpu and gpu. Empty until the billed runs record them.
REAL = sorted({p.name.split("-")[1] for p in DATA.glob("real-run*-describe_cluster.json")})


@pytest.mark.parametrize("run", REAL)
def test_the_frames_real_shapes_pick_as_the_frame_ran(run):
    described = load(f"real-{run}-describe_cluster.json")
    assert hyperpod.orchestrates(described, REAL_EKS)
    assert [s["ClusterName"] for s in load(f"real-{run}-list_clusters.json")["ClusterSummaries"]] == [
        REAL_EKS.rsplit("/", 1)[1]
    ]
    hp = hyperpod.hyperpod_of(described, load(f"real-{run}-list_cluster_nodes.json")["ClusterNodeSummaries"])
    assert hp.status in hyperpod.LIVE and not hp.karpenter
    assert hp.pick_head(rate=lambda _: None)[0] == hf.GROUPS["cpu"]  # the frame's CPU group, as it ran
    gpu = run == "run2"
    tol = [render.GPU_TOLERATION] if gpu else []
    worker = hp.pick_worker(gpu=gpu, tolerations=tol, fits=lambda _: None, rate=lambda _: None)
    assert worker[0] == ("ml.g5.xlarge" if gpu else hf.GROUPS["cpu"]) and worker[1] >= 1  # run 2 recorded on the g5
    compute = load(f"real-{run}-eks_describe_cluster.json")["cluster"].get("computeConfig")
    # the frame is a gpubox cluster with Auto Mode's built-in pools left as EKS has them (human 2026-10-28): both
    # system and general-purpose, so an amd64 pool is there and no note either way
    assert compute["nodePools"] == ["system", "general-purpose"]
    assert hyperpod.auto_mode_note(compute, gpubox_cluster=True) is None and hyperpod.auto_mode_note(compute) is None


def test_status_reads_hyperpod_with_the_profile_it_was_given(gpubox_home):
    """M4c review: `gpubox status --profile X` reads the HyperPod cluster as X (the real botocore path: a profile that
    doesn't exist is refused by name)."""
    got = hyperpod.health(
        "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl", None, profile="gpubox-no-such-profile-x"
    )
    assert "gpubox-no-such-profile-x" in got["unread"], got


def test_a_moved_hyperpod_cluster_is_refused_identity_mismatch():
    """M4c final review: pin's refusal, on the described cluster (pure): gone, another EKS cluster, not live."""
    plan = {"cluster_arn": EKS, "hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"}
    d = load("describe_cluster_static.json")
    assert hyperpod.refusal(d, plan) is None
    for described, why in (
        (None, "is gone"),
        ({**d, "ClusterStatus": "Failed"}, "is Failed"),
        ({**d, "Orchestrator": {"Eks": {"ClusterArn": EKS + "x"}}}, "another EKS cluster"),
    ):
        e = hyperpod.refusal(described, plan)
        assert e is not None and (e.cls, e.code) == ("preflight", "identity-mismatch") and why in e.cause, e
        assert "abcdefghijkl" in e.cause and "plan again" in e.fix


def test_a_live_match_wins_over_a_failed_one_listed_first():
    """M4c final review M5: two HyperPod clusters orchestrate one EKS cluster (a failed one left behind): the live one."""
    d = load("describe_cluster_static.json")
    failed = {**d, "ClusterName": "old", "ClusterStatus": "Failed"}
    assert (hyperpod.matched([failed, d], EKS) or {}).get("ClusterName") == d["ClusterName"]
    assert (hyperpod.matched([failed], EKS) or {}).get("ClusterName") == "old"  # no live one: the first match
    assert hyperpod.matched([{**d, "Orchestrator": {"Eks": {"ClusterArn": EKS + "x"}}}], EKS) is None


def test_the_newest_deploy_start_or_idle_names_the_hyperpod_cluster_not_the_first_header(gpubox_home):
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.eks import preflight, teardown
    from tests.unit.test_eks_rayservice import DEP, PLAN

    hp = "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"
    led = Ledger(state.ledger_path(DEP))
    workload.record(led, PLAN)  # a plain EKS first deploy: its header has no HyperPod cluster
    for kind in ("intent", "created"):
        led.append(kind, resource_kind="rayservice", name=f"gpubox-{DEP}")
    workload.record(led, {**PLAN, "plan_hash": "2" * 64, "hyperpod_arn": hp})  # the redeploy: HyperPod now
    st = led.replay()
    assert hyperpod.header_of(st)["hyperpod_arn"] == hp
    assert eks_ship.mode_fields(hyperpod.header_of(st), {})["hyperpod_arn"] == hp
    assert teardown.receipt_args(None, {}, st)["hyperpod"] is True
    with pytest.raises(GpuboxError) as e:  # its live objects sit on hp: a plan naming another cluster is refused
        preflight.ledger_identity(st, {**{k: PLAN[k] for k in preflight.IDENTITY}, "hyperpod_arn": hp[:-1] + "x"})
    assert e.value.code == "identity-mismatch"
    workload.record(led, {**PLAN, "command": "idle", "idle": "on", "plan_hash": "3" * 64})  # no longer HyperPod
    assert "hyperpod_arn" not in hyperpod.header_of(led.replay())
    workload.record(led, {**PLAN, "command": "stop", "plan_hash": "4" * 64})  # a stop names no cluster: it keeps that
    assert "hyperpod_arn" not in hyperpod.header_of(led.replay())


# --- M4d Task 10: the HyperPod Inference Add-on, detected read-only --------------------------------------------------


def test_addon_absent():
    from gpubox.targets.eks import hyperpod

    assert hyperpod.addon_of(None, []) == {"present": False, "version": None}


def test_addon_version_from_operator_image():
    from gpubox.targets.eks import hyperpod

    def dep(*images):
        return {
            "metadata": {"name": "hyperpod-inference-operator-controller-manager"},
            "spec": {"template": {"spec": {"containers": [{"image": i} for i in images]}}},
        }

    crd = {"kind": "CustomResourceDefinition"}
    ecr = "000000000000.dkr.ecr.us-east-1.amazonaws.com"
    got = hyperpod.addon_of(
        crd, [dep(f"{ecr}/hyperpod-inference-operator-init-container:v3.7", f"{ecr}/hyperpod-inference-operator:v3.7")]
    )
    assert got == {"present": True, "version": "v3.7"}
    assert hyperpod.addon_of(crd, [dep(f"{ecr}/hyperpod-inference-operator@sha256:" + "0" * 64)])["version"] is None
    assert hyperpod.addon_of(crd, [{"spec": {}}]) == {"present": True, "version": None}


def test_doctor_line():
    from gpubox import doctor

    assert "not installed" in doctor.inference_addon_check({"present": False, "version": None}).detail
    c = doctor.inference_addon_check({"present": True, "version": "v2.1.0"})
    assert c.status == "ok" and "v2.1.0" in c.detail and "gpubox deploys beside it" in c.detail
    assert "(version unread)" in doctor.inference_addon_check({"present": True, "version": None}).detail


def test_the_scrub_names_both_arns_of_one_cluster_alike():
    """Real try 2: the HyperPod cluster's Orchestrator ARN and EKS's own ARN of one run scrub to the same fake, so the
    recorded shapes still say which EKS cluster the HyperPod cluster runs."""
    from tests.harness.hyperpod_shapes import REAL_DEP, scrubbed

    run, dep = "0a1b2c3d", "test-0a1b2c3d-b4a75b"
    eks = f"arn:aws:eks:us-east-1:000000000000:cluster/gpubox-{dep}"
    described = {
        "ClusterArn": "arn:aws:sagemaker:us-east-1:000000000000:cluster/qwertyuiop12",
        "ClusterName": f"gpubox-{dep}",
        "Orchestrator": {"Eks": {"ClusterArn": eks}},
        "InstanceGroups": [{"ExecutionRole": f"arn:aws:iam::000000000000:role/gpubox-{dep}-node"}],
    }
    got, own = scrubbed(described, run, dep), scrubbed({"arn": eks}, run, dep)["arn"]
    assert own == REAL_EKS and hyperpod.orchestrates(got, own)
    assert got["ClusterName"] == f"gpubox-{REAL_DEP}" and got["ClusterArn"].endswith("cluster/abcdefgh1234")
    text = str(got)
    assert run not in text and dep not in text and "000000000000" not in text


def test_an_unreadable_addon_warns_and_never_fails_doctor():
    """Real try 2: the confined runner can't read CRDs cluster-wide, so doctor's inference-addon read failed and doctor
    exited 10. A read it isn't allowed is a warning naming why; the add-on is information, never a blocker."""
    from gpubox import doctor

    c = doctor.inference_addon_check(
        {"present": None, "version": None, "unread": "Forbidden: get customresourcedefinitions"}
    )
    assert c.status == "warn" and "Forbidden" in c.detail and c.fix
    assert doctor.DoctorReport([c]).to_dict()["ok"]


# ---- M4e ruling 66: the head on Auto Mode -----------------------------------------------------------------------


def test_auto_head():
    assert hyperpod.auto_head({"enabled": True, "nodePools": ["general-purpose"]})
    assert not hyperpod.auto_head({"enabled": True, "nodePools": ["system"]}) and not hyperpod.auto_head(None)
    assert not hyperpod.auto_head({"enabled": False, "nodePools": ["general-purpose"]})


def test_an_auto_mode_orchestrator_takes_the_head_off_the_groups():
    c = eks_llm.cfg({})
    auto = dataclasses.replace(STATIC, auto_head=True)
    _, hp, picks = deploy_plan.place(
        eks_llm.ctx_of(c),
        eks_llm.prepared(),
        auto,
        region="us-east-1",
        image=images.engine(render.LLM_KEY).uri,
        fetch=eks_llm.FETCH,
        s3=None,
    )
    assert hp == render.Placement(head_type=None, head_auto=True) and picks["head"] is None
    money = hyperpod.money_lines(auto, **picks, gpus=1, kueue="none", region="us-east-1")
    assert "an EKS Auto Mode node (gpubox-cpu on a gpubox cluster" in money[0]["message"]


# ---- hyperpod try 7: the GPU worker fitted to its node's free room (pure) ----------------------------------------

GIB = 2**30


def node(name: str, *, ready: str = "True", health: str = "Schedulable", cordoned: bool = False) -> dict:
    """A ml.g5.xlarge node as `kubectl get nodes -o json` gives it (try 7's: 4 vCPU, 16 GiB, less the kubelet's
    reserve)."""
    return {
        "metadata": {"name": name, "labels": {hardware.INSTANCE_LABEL: "ml.g5.xlarge", render.HEALTH: health}},
        "spec": {"unschedulable": True} if cordoned else {},
        "status": {
            "allocatable": {"cpu": "3920m", "memory": "15155392Ki", render.GPU: "1", "pods": "58"},
            "conditions": [{"type": "Ready", "status": ready}],
        },
    }


def pod(
    on: str,
    cpu: str,
    memory: str,
    *,
    ns: str = "kube-system",
    phase: str = "Running",
    labels=None,
    gpu: str | None = None,
    **spec,
) -> dict:
    ask = {"cpu": cpu, "memory": memory, **({render.GPU: gpu} if gpu else {})}
    return {
        "metadata": {"namespace": ns, "labels": labels or {}},
        "status": {"phase": phase},
        "spec": {"nodeName": on, "containers": [{"name": "c", "resources": {"requests": ask}}], **spec},
    }


# What held try 7's g5 node: HyperPod's agents, the CNI, kube-proxy, and the observability add-on's DaemonSets
TRY7 = [
    pod("hp-1", "250m", "512Mi"),
    pod("hp-1", "25m", "128Mi"),
    pod("hp-1", "100m", "256Mi"),
    pod("hp-1", "500m", "1Gi", ns="hyperpod-observability"),
    pod("hp-1", "500m", "1560Mi", ns="hyperpod-observability"),
    pod("hp-1", "100m", "64Mi", ns="kueue-system"),
]


def test_a_pod_asks_its_containers_and_sidecars_or_a_bigger_init_container():
    side = {"name": "s", "restartPolicy": "Always", "resources": {"requests": {"cpu": "100m", "memory": "100Mi"}}}
    big = {"name": "i", "resources": {"requests": {"cpu": "2", "memory": "10Mi"}}}
    p = pod("n", "500m", "1Gi", initContainers=[side, big], overhead={"cpu": "10m"})
    got = preflight.pod_requests(p)
    # cpu: the init container with the sidecar before it (2.1) beats the run (0.6); memory: the run (1Gi + 100Mi)
    assert got["cpu"] == Fraction(211, 100) and got["memory"] == GIB + 100 * 2**20 and got[render.GPU] == 0


def test_node_room_is_allocatable_less_what_the_other_pods_ask():
    own = pod("hp-1", "3", "12Gi", ns="ns", labels={"gpubox/deployment": "dep"}, gpu="1")  # the old cluster's worker
    done = pod("hp-1", "3", "12Gi", phase="Succeeded")
    nodes = [
        node("hp-1"),
        node("hp-2", ready="False"),
        node("hp-3", health="UnschedulablePendingReplacement"),
        node("hp-4", cordoned=True),
    ]
    # 3.92 - 1.475 = 2.445 CPU; 14.45 - 3.47 = 10.98 GiB: floored to 2 CPU and 10 GiB, the GPU free
    assert preflight.node_room(nodes, [*TRY7, own, done], dep="dep", ns="ns") == ((2, 10, 1),)
    assert preflight.node_room(nodes, [*TRY7, own], dep="other", ns="ns") == ((0, 0, 0),)  # overcommitted: 0


def test_the_gpu_worker_asks_at_most_the_emptiest_node_s_free_room():
    g5 = instances.load()["ml.g5.xlarge"]
    assert render.worker_resources(g5, 1)["requests"] == {"cpu": "3", "memory": "12Gi", render.GPU: "1"}  # catalog
    fitted = render.worker_resources(g5, 1, ((2, 11, 1), (3, 4, 0)))  # the second node's GPU is taken
    assert fitted == {
        "requests": {"cpu": "2", "memory": "11Gi", render.GPU: "1"},
        "limits": {"memory": "11Gi", render.GPU: "1"},
    }
    assert render.worker_resources(g5, 1, ((8, 64, 1),))["requests"]["cpu"] == "3"  # never more than the catalog's
    assert render.worker_resources(None, 0, ((1, 1, 0),))["requests"]["cpu"] == render.WORKER_CPU  # a CPU worker
    # a 4-GPU worker on an 8-GPU node asks half the node's usable CPU and memory, so a second one fits beside it
    p4d = instances.load()["ml.p4d.24xlarge"]
    half, whole = render.worker_resources(p4d, 4)["requests"], render.worker_resources(p4d, 8)["requests"]
    assert (int(half["cpu"]) * 2, int(half["memory"].removesuffix("Gi")) * 2) <= (
        int(whole["cpu"]) + 1,
        int(whole["memory"].removesuffix("Gi")) + 1,
    )
    assert int(half["cpu"]) * 2 <= p4d.vcpu * instances.CPU_USABLE
    assert render.emptiest((), 1) is None and render.emptiest(((2, 11, 1), (2, 12, 1)), 1) == (2, 12)


def test_an_llm_worker_on_a_full_node_is_fitted_and_its_engine_kwargs_are_unchanged():
    c = eks_llm.cfg({})
    app, hp, _ = deploy_plan.place(
        eks_llm.ctx_of(c),
        eks_llm.prepared(),
        LLM_HEAD_FITS,
        region="us-east-1",
        image=images.engine(render.LLM_KEY).uri,
        fetch=eks_llm.FETCH,
        s3=None,
    )
    kw = {"image": images.engine(render.LLM_KEY).uri, "fetch": eks_llm.FETCH}
    plain, _ = deploy_plan.llm_render(eks_llm.ctx_of(app), eks_llm.prepared(), **kw, hp=hp)
    full, _ = deploy_plan.llm_render(
        eks_llm.ctx_of(app), eks_llm.prepared(), **kw, hp=dataclasses.replace(hp, room=((2, 11, 1),))
    )
    worker = full[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]
    assert worker["resources"]["requests"] == {"cpu": "2", "memory": "11Gi", render.GPU: "1"}
    assert full[-1]["spec"]["serveConfigV2"] == plain[-1]["spec"]["serveConfigV2"]  # vLLM sizes from the GPU alone
    render.lint(full, eks_llm.DEP, eks_llm.NS)


def test_no_room_for_the_smallest_worker_is_refused_naming_the_group_and_the_numbers():
    e = preflight.room_refusal(STATIC, "ml.g5.xlarge", ((0, 3, 1), (4, 16, 0)), 1)
    assert e is not None and (e.cls, e.code) == ("preflight", "hyperpod-no-room")
    groups = ", ".join(g.name for g in STATIC.groups if "ml.g5.xlarge" in g.types)
    assert f"group {groups}" in e.cause and "0 CPU and 3 GiB free" in e.cause and "at least 1 CPU and 4 GiB" in e.cause
    assert preflight.room_refusal(STATIC, "ml.g5.xlarge", ((2, 11, 1),), 1) is None
    assert preflight.room_refusal(STATIC, "ml.g5.xlarge", (), 1) is None  # unmeasured: the catalog's size


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_unreadable_nodes_size_from_the_catalog_with_a_note(gpubox_home, monkeypatch):
    monkeypatch.setenv("KUBECONFIG", os.devnull)  # no context at all: kubectl fails before any cluster call
    room, notes = preflight.worker_room(Kube("no-such-context", "ns"), "ml.g5.xlarge", dep="dep")
    assert room == () and [n["code"] for n in notes] == ["hyperpod-room-unread"]
    assert "get on nodes and list on pods cluster-wide" in notes[0]["message"]
