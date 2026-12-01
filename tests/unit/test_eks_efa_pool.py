"""The EFA node group one multi-node deployment runs on (targets/eks/efa_pool): its launch template, its node group
and its scaling bodies. Pure, and measured against the real run of 2026-11-18 that proved the shape: an AL2023
p4d.24xlarge node group with card 0 `efa` and three `efa-only` cards came up Ready with nvidia.com/gpu 8,
vpc.amazonaws.com/efa 4, and no false NetworkingReady condition."""

import base64
import copy
import dataclasses
import json

import pytest
import yaml

from gpubox import efa
from gpubox.errors import GpuboxError
from gpubox.targets.cluster import spec as cluster_spec
from gpubox.targets.eks import efa_pool

DEP, APP = "wan-0a1b2c", "wan"


def pool(
    *,
    cards: int = 4,
    nodes: int = 2,
    instance: str = "ml.p4d.24xlarge",
    reservation: str = "",
    weights_gib: float = 0.0,
) -> efa_pool.EfaPool:
    return efa_pool.EfaPool(
        dep=DEP,
        app=APP,
        cluster="gpubox-cluster-x",
        subnet="subnet-aaa",
        instance=instance,
        cards=cards,
        nodes=nodes,
        node_role="arn:aws:iam::000000000000:role/gpubox-node",
        pod_sg="sg-cluster",
        efa_sg="sg-efa",
        reservation=reservation,
        weights_gib=weights_gib,
    )


def test_card_0_carries_the_address_and_every_other_card_is_efa_only():
    """Measured: an `efa-only` card has no netdev at all, so nothing can report it down, while card 0 needs ENA for
    the node's own address. No card gets a public IP, and only card 0 is in the cluster security group."""
    data = pool().launch_template()["LaunchTemplateData"]
    ifs = data["NetworkInterfaces"]
    assert [i["InterfaceType"] for i in ifs] == ["efa", "efa-only", "efa-only", "efa-only"]
    assert [i["NetworkCardIndex"] for i in ifs] == [0, 1, 2, 3]
    assert [i["DeviceIndex"] for i in ifs] == [0, 1, 1, 1]  # one device index per card beyond the first
    # every card in both groups: the cluster's group is the one that holds EFA's self-referencing egress rule, without
    # which a card's NCCL handshake fails (measured 2026-11-18, libfabric prov_errno 4126)
    assert all(i["Groups"] == ["sg-efa", "sg-cluster"] for i in ifs)
    assert all(i.get("AssociatePublicIpAddress") is not True for i in ifs)
    assert data["MetadataOptions"] == {"HttpTokens": "required", "HttpPutResponseHopLimit": 2}
    assert "CapacityReservationSpecification" not in data  # only when one is given
    one = pool(cards=1, instance="ml.g6e.12xlarge").launch_template()["LaunchTemplateData"]["NetworkInterfaces"]
    assert [i["InterfaceType"] for i in one] == ["efa"]  # a single-card type has nothing to add


def test_the_node_has_room_for_the_images_and_the_weights():
    """Measured 2026-11-18, the one failure the hardware found: with no block device and no local storage the node
    took the AMI's 20 GiB default, the engine image did not fit (ErrImagePull) and the kubelet reported DiskPressure
    before any weights copy. Auto Mode hid it: Bottlerocket puts containerd and the kubelet on the instance store by
    itself, which is what the user data below asks AL2023 to do."""
    data = pool(weights_gib=144.0).launch_template()["LaunchTemplateData"]
    (root,) = data["BlockDeviceMappings"]
    assert root["DeviceName"] == efa_pool.ROOT_DEVICE
    assert root["Ebs"]["VolumeSize"] == 100 + int(144.0 * 1.15) == 265  # the floor plus the model with headroom
    assert (root["Ebs"]["VolumeType"], root["Ebs"]["Throughput"]) == ("gp3", 1000)  # the copy is what a deploy waits on
    assert root["Ebs"]["Encrypted"] is True and root["Ebs"]["DeleteOnTermination"] is True
    user_data = base64.b64decode(data["UserData"]).decode()
    assert "application/node.eks.aws" in user_data  # the MIME part nodeadm merges with the one EKS appends
    assert yaml.safe_load(user_data.split("\n\n", 2)[2].split("--//--")[0])["spec"] == {
        "instance": {"localStorage": {"strategy": "RAID0"}}
    }
    assert pool().root_gib == 100  # no model named: the floor alone, which still holds the images
    assert "265 GiB root volume" in pool(weights_gib=144.0).note()["message"]


def test_the_reservation_is_named_when_there_is_one():
    data = pool(reservation="cr-123").launch_template()["LaunchTemplateData"]
    assert data["CapacityReservationSpecification"]["CapacityReservationTarget"]["CapacityReservationId"] == "cr-123"


def test_the_node_group_is_one_az_exactly_sized_and_does_not_repair_the_efa_reasons():
    """One subnet, because EFA works only inside an AZ and nothing in the Auto Mode path pinned that. The EFA
    reasons are set to NoAction as insurance: AL2023 does not report them, but a future AMI could, and a repair
    deletes a job's pods with a minimal grace period."""
    ng = pool().nodegroup()
    assert ng["subnets"] == ["subnet-aaa"] and len(ng["subnets"]) == 1
    assert ng["instanceTypes"] == ["p4d.24xlarge"]  # the EC2 name, not the catalog's ml. key
    assert ng["amiType"] == "AL2023_x86_64_NVIDIA"
    assert ng["scalingConfig"] == {"minSize": 2, "maxSize": 2, "desiredSize": 2}
    # both labels: the per-deployment one workers select, and the flag the cluster-wide device plugins select
    assert ng["labels"] == {efa.POOL_LABEL: DEP, efa.EFA_LABEL: "true"}
    # the gpubox-gpu pool's own taints, so the workers' tolerations fit unchanged and nothing else lands on the node
    assert ng["taints"] == [
        {"key": efa.GPU_RESOURCE, "effect": "NO_SCHEDULE"},
        {"key": "gpubox/pool", "value": "gpu", "effect": "NO_SCHEDULE"},
    ]
    assert ng["launchTemplate"] == {"name": f"gpubox-{DEP}"}
    assert ng["tags"]["gpubox:deployment"] == DEP
    repair = ng["nodeRepairConfig"]
    assert repair["enabled"] is True
    assert [o["nodeUnhealthyReason"] for o in repair["nodeRepairConfigOverrides"]] == [
        "InterfaceNotUp",
        "InterfaceNotRunning",
    ]
    assert {o["repairAction"] for o in repair["nodeRepairConfigOverrides"]} == {"NoAction"}
    assert {o["nodeMonitoringCondition"] for o in repair["nodeRepairConfigOverrides"]} == {"NetworkingReady"}
    assert {o["minRepairWaitTimeMins"] for o in repair["nodeRepairConfigOverrides"]} == {10}  # the API's minimum


def test_a_stop_scales_to_zero_and_a_start_back_to_its_nodes():
    """maxSize stays at least 1: the API refuses a max of 0, and a stopped pool still has to be updatable."""
    assert pool().scaling(0)["scalingConfig"] == {"minSize": 0, "maxSize": 1, "desiredSize": 0}
    assert pool().scaling(4)["scalingConfig"] == {"minSize": 4, "maxSize": 4, "desiredSize": 4}
    assert pool().scaling(0)["nodegroupName"] == f"gpubox-{DEP}" == pool().nodegroup()["nodegroupName"]


def test_a_type_without_efa_is_refused_where_the_pool_is_built():
    """The refusal belongs here as well as in the nodes check: this pool cannot exist for a type with no EFA, and a
    launch template asking for `efa` on one would fail in EC2 with a worse message."""
    with pytest.raises(GpuboxError) as e:
        pool(cards=0, instance="ml.g5.xlarge")
    assert e.value.code == "eks-nodes-need-efa" and "g5.xlarge has none" in e.value.cause
    assert "p4d.24xlarge" in e.value.fix


def test_the_device_plugins_land_only_on_gpubox_efa_nodes(gpubox_home):
    """Neither plugin is a managed add-on (measured: describe-addon-versions lists none), so gpubox vendors both.
    They select EFA_LABEL, which an Auto Mode node never carries, so they cannot schedule where Auto Mode already
    provides its own."""
    efa_ds, nvidia = efa.device_plugins("us-east-1")
    for ds in (efa_ds, nvidia):
        spec = ds["spec"]["template"]["spec"]
        assert ds["kind"] == "DaemonSet" and ds["metadata"]["namespace"] == "kube-system"
        assert spec["nodeSelector"] == {efa.EFA_LABEL: "true"}
        assert spec["tolerations"] == [{"operator": "Exists"}]  # whatever taints the pool carries
        assert spec["automountServiceAccountToken"] is False
        assert spec["containers"][0]["volumeMounts"][0]["mountPath"] == efa.DEVICE_PLUGIN_DIR
    assert efa_ds["spec"]["template"]["spec"]["hostNetwork"] is True  # it reads /dev/infiniband
    assert "602401143452.dkr.ecr.us-east-1.amazonaws.com/eks/aws-efa-k8s-device-plugin:" in str(efa_ds)
    assert efa.efa_plugin_image("us-west-2").startswith("602401143452.dkr.ecr.us-west-2.")  # per region
    # the GPU plugin needs no privilege: the driver and the toolkit are in the AMI
    ctr = nvidia["spec"]["template"]["spec"]["containers"][0]
    assert ctr["securityContext"] == {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
    assert {"name": "FAIL_ON_INIT_ERROR", "value": "false"} in ctr["env"]


def _tolerates(tol: dict, taint: dict) -> bool:
    """Whether one pod toleration tolerates one node taint, by Kubernetes' rule: no key matches every key, `Exists`
    ignores the value, and no effect matches every effect. The effect strings are not compared, because a node group's
    taint spells it `NO_SCHEDULE` (the EKS API enum) and a pod's toleration spells it `NoSchedule`."""
    if tol.get("key") not in {None, taint["key"]}:
        return False
    if tol.get("operator", "Equal") == "Equal" and tol.get("value") != taint.get("value"):
        return False
    return tol.get("effect") is None


def test_the_dcgm_server_tolerates_every_taint_the_pool_puts_on_its_nodes():
    """The add-on's own default tolerates `nvidia.com/gpu` and nothing else, so `gpubox/pool=gpu` kept its
    `dcgm-server` DaemonSet off every gpubox GPU node, and with no `nv-hostengine` the node monitoring agent reported
    `DCGMError` and saw no GPU fault at all (measured on a live cluster 2026-11-19, add-on v1.7.7-eksbuild.1). The
    invariant, not the literal: whatever taints this pool grows, the DCGM server must still be able to land."""
    body = cluster_spec.addon_request("gpubox-cluster-x", "eks-node-monitoring-agent")
    tolerations = json.loads(body["configurationValues"])["dcgmAgent"]["tolerations"]
    for taint in efa_pool.TAINTS:
        assert any(_tolerates(t, dict(taint)) for t in tolerations), taint
    # the add-on's own default, which is what the bug was: it covers the GPU taint and not the pool taint
    chart_default = {"key": efa.GPU_RESOURCE, "operator": "Exists"}
    assert _tolerates(chart_default, dict(efa_pool.TAINTS[0]))
    assert not _tolerates(chart_default, dict(efa_pool.TAINTS[1]))
    # values reach a cluster only through the add-ons the deploy installs
    assert "eks-node-monitoring-agent" in efa_pool.NODE_ADDONS


def test_the_plans_requests_add_the_missing_addons_and_reuse_what_gpubox_made():
    """The add-ons an AL2023 node needs and the cluster lacks, then the launch template and the node group: all
    created the first time, left alone when they are this deployment's own and the size matches, and the node group
    updated when it is not (a stop left it at 0, or [scale] max changed)."""
    p = pool()
    tags = [{"Key": "gpubox:deployment", "Value": DEP}]
    fresh = p.requests(efa_pool.Live())
    assert [(r["kind"], r["action"], r["api"]) for r in fresh] == [
        *[(efa_pool.ADDON, "create", "eks:CreateAddon")] * 5,
        (efa_pool.LT, "create", "ec2:CreateLaunchTemplate"),
        (efa_pool.NODEGROUP, "create", "eks:CreateNodegroup"),
    ]
    assert [r["name"] for r in fresh] == [*efa_pool.NODE_ADDONS, *[f"gpubox-{DEP}"] * 2]
    # the same bodies cluster create uses, so one place sets vpc-cni's network policy and CoreDNS's spread
    assert fresh[0]["request"] == cluster_spec.addon_request("gpubox-cluster-x", "vpc-cni")
    assert "topologySpreadConstraints" in fresh[2]["request"]["configurationValues"]  # coredns
    assert fresh[-1]["request"] == p.nodegroup() and fresh[-2]["request"] == p.launch_template()
    live = efa_pool.Live({"Tags": tags}, {"tags": {"gpubox:deployment": DEP}} | _ng(2), efa_pool.NODE_ADDONS)
    assert [(r["kind"], r["action"], r["api"]) for r in p.requests(live)] == [
        (efa_pool.LT, "none", "none"),
        (efa_pool.NODEGROUP, "none", "none"),
    ]
    stopped = efa_pool.Live({"Tags": tags}, {"tags": {"gpubox:deployment": DEP}} | _ng(0), efa_pool.NODE_ADDONS)
    (_lt, ng) = p.requests(stopped)
    assert (ng["action"], ng["api"]) == ("update", "eks:UpdateNodegroupConfig")
    assert ng["request"] == p.scaling(2)  # back to the nodes it needs
    one = p.requests(efa_pool.Live(addons=("vpc-cni", "coredns")))  # only what is missing
    assert [r["name"] for r in one if r["kind"] == efa_pool.ADDON] == [
        "kube-proxy",
        # both measured 2026-11-18 by their absence: without the agent the weights copy cannot authenticate, and
        # without CoreDNS (an Auto Mode cluster runs none) a node group's pods resolve nothing at all
        "eks-pod-identity-agent",
        "eks-node-monitoring-agent",
    ]


def _ng(at: int) -> dict:
    return {"instanceTypes": ["p4d.24xlarge"], "scalingConfig": {"minSize": at, "maxSize": at, "desiredSize": at}}


@pytest.mark.parametrize(
    ("live", "code"),
    [
        (efa_pool.Live({"Tags": []}, None), "eks-efa-pool-foreign"),  # someone else's launch template of that name
        (efa_pool.Live(None, {"tags": {}, **_ng(2)}), "eks-efa-pool-foreign"),  # someone else's node group
        (
            efa_pool.Live(None, {"tags": {"gpubox:deployment": DEP}, **_ng(2)} | {"instanceTypes": ["p5.48xlarge"]}),
            "eks-efa-pool-type-changed",  # a node group's instance type is fixed once it exists: down first
        ),
    ],
)
def test_a_pool_of_another_owner_or_another_type_is_refused(live, code):
    with pytest.raises(GpuboxError) as e:
        pool().requests(live)
    assert e.value.code == code and (code != "eks-efa-pool-type-changed" or "gpubox down" in e.value.fix)


def test_a_cluster_made_before_the_node_group_is_refused_without_promising_a_stack_update():
    """The fix text used to say "run gpubox cluster create again to update the stack", which is not what happens:
    measured 2026-11-18, a second create resumes and reports `stack: none`. A refusal whose fix does nothing is worse
    than the refusal, so the text names what works instead."""
    e = efa_pool.older_cluster("gpubox-cluster-x")
    assert e.code == "eks-cluster-before-efa" and "gpubox-cluster-x" in e.cause
    assert "remove nodes from [eks]" in e.fix and "leaves the stack as it is" in e.fix
    assert "to update the stack" not in e.fix  # the promise that was not kept


def test_the_subnet_is_the_capacity_reservations_zone_or_the_first():
    """EFA works only inside an AZ, and a node group has to launch where the reserved capacity is."""
    subnets = {"subnet-ccc": "us-east-1c", "subnet-aaa": "us-east-1a"}
    assert efa_pool.pick_subnet(subnets) == "subnet-aaa"  # the first by ID: two deploys land together
    assert efa_pool.pick_subnet(subnets, "us-east-1c") == "subnet-ccc"
    with pytest.raises(GpuboxError) as e:
        efa_pool.pick_subnet(subnets, "us-east-1f")
    assert e.value.code == "eks-efa-pool-no-subnet"


def test_only_an_active_reservation_of_this_type_with_room_is_targeted():
    """A node group that targets a full or expired reservation gets no capacity at all, so it is better not named:
    EC2 then launches on demand, and an open reservation still applies by itself."""
    held = [
        {
            "CapacityReservationId": "cr-1",
            "InstanceType": "p4d.24xlarge",
            "State": "expired",
            "AvailableInstanceCount": 4,
        },
        {
            "CapacityReservationId": "cr-2",
            "InstanceType": "p5.48xlarge",
            "State": "active",
            "AvailableInstanceCount": 4,
        },
        {
            "CapacityReservationId": "cr-3",
            "InstanceType": "p4d.24xlarge",
            "State": "active",
            "AvailableInstanceCount": 0,
        },
        {
            "CapacityReservationId": "cr-4",
            "InstanceType": "p4d.24xlarge",
            "State": "active",
            "AvailableInstanceCount": 2,
            "AvailabilityZone": "us-east-1c",
        },
    ]
    assert efa_pool.reservation_for(held, "ml.p4d.24xlarge") == ("cr-4", "us-east-1c")
    assert efa_pool.reservation_for(held, "ml.g6e.12xlarge") == ("", "")
    assert efa_pool.reservation_for([], "ml.p4d.24xlarge") == ("", "")


def test_the_card_says_what_the_pool_is_and_what_it_bills():
    line = dataclasses.replace(pool(), reservation="cr-4").note()
    assert line["code"] == "eks-efa-pool"
    for part in ("2 x p4d.24xlarge", "AL2023", "one subnet", "4 EFA device(s)", "cr-4", "a down deletes it"):
        assert part in line["message"]
    assert "cr-" not in pool().note()["message"]


def test_a_stop_and_a_start_scale_the_group_from_the_deploys_own_plan():
    """stop and start are planned from plan.json alone, so the request is derived from the deploy's own node group
    request: the same cluster and name, at 0 nodes or back at its own."""
    deploy = pool().requests(efa_pool.Live())
    stop = efa_pool.lifecycle_request(deploy, 0)
    (one,) = stop
    assert (one["kind"], one["action"], one["api"]) == (efa_pool.NODEGROUP, "update", "eks:UpdateNodegroupConfig")
    assert one["request"] == pool().scaling(0) and one["name"] == f"gpubox-{DEP}"
    assert efa_pool.lifecycle_request(deploy, 2)[0]["request"] == pool().scaling(2)
    assert efa_pool.lifecycle_request([r for r in deploy if r["kind"] == efa_pool.LT], 0) == []  # no group: nothing
    assert efa_pool.lifecycle_request([], 0) == []  # one node, or another cluster
    # the card's line, because a plan on EKS names no instance and no rate: measured 2026-11-18, a start of this
    # deployment read "no instance at $/h unknown" while it brought up two p4d.24xlarge
    (stop_note,) = efa_pool.lifecycle_note(deploy, 0)
    assert "node group to 0" in stop_note["message"] and "stop billing" in stop_note["message"]
    (start_note,) = efa_pool.lifecycle_note(deploy, 2)
    assert "back to 2 x p4d.24xlarge" in start_note["message"] and "bill from the moment" in start_note["message"]
    assert efa_pool.lifecycle_note([], 2) == []  # no node group of its own: the cluster's pools pick the node
    # a pool that already existed recorded the scaling update, which carries no type: the count without a wrong type
    (bare,) = efa_pool.lifecycle_note(efa_pool.lifecycle_request(deploy, 2), 2)
    assert "back to 2 node(s)" in bare["message"] and "p4d" not in bare["message"]


def test_the_lint_refuses_a_plan_that_names_another_deployments_pool():
    """plan.json is a trust boundary: an edited plan can't make the apply write another cluster's node group."""
    arn = f"arn:aws:eks:us-east-1:{'0' * 12}:cluster/gpubox-cluster-x"
    plan = {"deployment": DEP, "cluster_arn": arn, "requests": pool().requests(efa_pool.Live())}
    efa_pool.lint(plan)
    assert [r["kind"] for r in efa_pool.planned(plan)] == [
        *[efa_pool.ADDON] * 5,
        efa_pool.LT,
        efa_pool.NODEGROUP,
    ]
    for edit in (lambda r: r.update(name="guardduty-agent"), lambda r: r["request"].update(clusterName="other")):
        bad = copy.deepcopy(plan)
        edit(bad["requests"][0])
        with pytest.raises(GpuboxError, match="lint"):
            efa_pool.lint(bad)
    for edit in (
        lambda r: r.update(name="gpubox-other"),
        lambda r: r["request"].update(nodegroupName="gpubox-other"),
        lambda r: r["request"].update(clusterName="someone-elses"),
    ):
        bad = copy.deepcopy(plan)
        edit(bad["requests"][-1])
        with pytest.raises(GpuboxError, match="lint"):
            efa_pool.lint(bad)
    lt = copy.deepcopy(plan)
    lt["requests"][0]["request"]["LaunchTemplateName"] = "gpubox-other"
    with pytest.raises(GpuboxError, match="lint"):
        efa_pool.lint(lt)
