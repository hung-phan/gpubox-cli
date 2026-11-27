"""The M4e spike probe's pure parts (tests/spike/m4e_probe.py, plan Task 2): $0, no AWS or Kubernetes call."""

import json
import re

import pytest

from tests.spike import m4e_probe

AUTO = {
    "metadata": {
        "name": "i-a",
        "labels": {"eks.amazonaws.com/compute-type": "auto", "node.kubernetes.io/instance-type": "c6a.large"},
    },
    "spec": {"providerID": "aws:///us-east-1a/i-0123456789abcdef0"},
}
HP = {
    "metadata": {
        "name": "hyperpod-i-b",
        "labels": {
            "sagemaker.amazonaws.com/compute-type": "hyperpod",
            "node.kubernetes.io/instance-type": "ml.m5.xlarge",
        },
    },
    "spec": {"providerID": "aws:///usw2-az2/sagemaker/cluster/hyperpod-x-i-0aaaaaaaaaaaaaaaa"},
}
OTHER = {"metadata": {"name": "n", "labels": {}}, "spec": {}}


def _pod(name: str, node: str, labels: dict, owner: str | None = None) -> dict:
    meta: dict = {"name": name, "namespace": "kube-system", "labels": labels}
    if owner:
        meta["ownerReferences"] = [{"kind": "DaemonSet", "name": owner}]
    return {"metadata": meta, "spec": {"nodeName": node}}


AWS_NODE = _pod("aws-node-x", "hyperpod-i-b", {"k8s-app": "aws-node"}, "aws-node")
INSTANCE = {
    "InstanceId": "i-0123456789abcdef0",
    "SubnetId": "subnet-a",
    "State": {"Name": "running"},
    "Tags": [{"Key": "eks:eks-cluster-name", "Value": "x"}, {"Key": "aws:eks:cluster-name", "Value": "x"}],
}


def test_summary_names_where_the_cni_runs():
    s = m4e_probe.summary([AUTO, HP], [AWS_NODE], [])
    assert [n["kind"] for n in s["nodes"]] == ["auto", "hyperpod"] and s["aws_node_on"] == ["hyperpod"]


def test_summary_places_each_node_and_pod():
    pods = [
        AWS_NODE,
        _pod("kube-proxy-1", "i-a", {"k8s-app": "kube-proxy"}, "kube-proxy"),
        _pod("coredns-1", "i-a", {"k8s-app": "kube-dns"}),
        _pod("coredns-2", "hyperpod-i-b", {"k8s-app": "kube-dns"}),
        _pod("hp-patch-1", "i-a", {}, "hyperpod-patching"),
        _pod("hm-1", "hyperpod-i-b", {}, "health-agent"),
        {"metadata": {"name": "pending", "labels": {"k8s-app": "kube-dns"}}, "spec": {}},
    ]
    s = m4e_probe.summary(
        [AUTO, HP, OTHER], pods, [INSTANCE, {**INSTANCE, "InstanceId": "i-other", "Tags": []}], subnets={"subnet-a"}
    )
    assert s["nodes"] == [
        {"kind": "auto", "type": "c6a.large", "subnet_private": True, "public_ip": False},
        {"kind": "hyperpod", "type": "ml.m5.xlarge", "subnet_private": None, "public_ip": None},  # not in our EC2
        {"kind": "other", "type": None, "subnet_private": None, "public_ip": None},
    ]
    assert s["kube_proxy_on"] == ["auto"] and s["coredns_on"] == ["auto", "hyperpod"]
    assert s["chart_ds_on_auto"] == ["hyperpod-patching", "kube-proxy"]
    assert s["instance_tags"] == ["aws:eks:cluster-name", "eks:eks-cluster-name"]
    public = {**INSTANCE, "SubnetId": "subnet-z", "PublicIpAddress": "1.2.3.4"}
    assert m4e_probe.summary([AUTO], [], [public], subnets={"subnet-a"})["nodes"][0] == {
        "kind": "auto",
        "type": "c6a.large",
        "subnet_private": False,
        "public_ip": True,
    }


def test_probe_manifests_are_in_cluster_only():
    docs = m4e_probe.probe_manifests("ab12cd34", "img@sha256:0")
    pods = {d["metadata"]["name"]: d for d in docs if d["kind"] == "Pod"}
    svcs = [d for d in docs if d["kind"] == "Service"]
    assert pods["m4e-probe-hp"]["spec"]["nodeSelector"] == {"node.kubernetes.io/instance-type": "ml.m5.xlarge"}
    assert pods["m4e-probe-auto"]["spec"]["nodeSelector"] == {"eks.amazonaws.com/compute-type": "auto"}
    assert all(d["metadata"]["labels"][m4e_probe.RUN_LABEL] == "ab12cd34" for d in docs) and len(svcs) == 2
    assert all(s["spec"]["type"] == "ClusterIP" for s in svcs)
    for p in pods.values():
        assert "hostNetwork" not in p["spec"] and p["spec"]["containers"][0]["image"] == "img@sha256:0"
        assert p["spec"]["containers"][0]["command"] == ["python", "-m", "http.server", "8080", "--bind", "0.0.0.0"]


def test_version_at_least():
    assert m4e_probe.version_at_least("v1.18.3-eksbuild.1", (1, 18, 3))
    assert m4e_probe.version_at_least("v1.20.0-eksbuild.2", (1, 18, 3))
    assert not m4e_probe.version_at_least("v1.18.2-eksbuild.9", (1, 18, 3))


def test_scrub_hides_ids_and_arns():
    text = m4e_probe.scrub(
        {
            "m": "i-0123456789abcdef0 in subnet-0123456789abcdef0 arn:aws:eks:us-east-1:123456789012:x/y",
            "k": ["vpce-0abcdef1234567890"],
        }
    )
    assert text == {"m": "<id> in <id> <arn>", "k": ["<id>"]}
    assert not re.search(r"\d{12}|arn:", str(text))


@pytest.mark.parametrize(
    ("arn", "kind"),
    [
        ("arn:aws:ec2:us-east-1:123456789012:instance/i-1", "ec2:instance"),
        ("arn:aws:elasticloadbalancing:r:1:loadbalancer/net/x/y", "elasticloadbalancing:loadbalancer"),
        ("arn:aws:ec2:r:1:security-group/sg-1", "ec2:security-group"),
    ],
)
def test_resource_kind(arn, kind):
    assert m4e_probe.resource_kind(arn) == kind


def test_frame_names_match_only_the_run():
    pat = m4e_probe.frame_re("ab12cd34")
    assert pat.fullmatch("gpubox-test-ab12cd34-3f9a1c") and not pat.fullmatch("gpubox-test-ab12cd35-3f9a1c")
    assert not pat.fullmatch("gpubox-test-ab12cd34-3f9a1c-x")


def test_instance_ids_are_the_auto_nodes_own():
    hp_ec2_like = {**HP, "spec": {"providerID": "aws:///us-east-1a/i-0bbbbbbbbbbbbbbbb"}}  # never ours to describe
    assert m4e_probe.instance_ids([AUTO, HP, OTHER, hp_ec2_like]) == ["i-0123456789abcdef0"]
    assert m4e_probe.instance_ids([{**AUTO, "spec": {"providerID": "aws:///us-east-1a/not-an-id"}}]) == []


def test_pod_facts_say_why_a_pod_waits_without_names():
    pod = {
        "metadata": {"name": "m4e-probe-auto", "uid": "u1", "labels": {}},
        "spec": {"nodeSelector": {"eks.amazonaws.com/compute-type": "auto"}},
        "status": {
            "phase": "Pending",
            "conditions": [
                {"type": "PodScheduled", "status": "True"},
                {
                    "type": "Ready",
                    "status": "False",
                    "reason": "ContainersNotReady",
                    "message": "containers with unready status: [probe]",
                },
            ],
            "containerStatuses": [
                {"state": {"waiting": {"reason": "ImagePullBackOff", "message": "pull access denied"}}}
            ],
        },
    }
    events = [
        {"involvedObject": {"uid": "u1"}, "type": "Warning", "reason": "Failed", "message": "ErrImagePull", "count": 3},
        {"involvedObject": {"uid": "other"}, "type": "Normal", "reason": "Pulled", "message": "x"},
    ]
    (f,) = m4e_probe.pod_facts([pod], events)
    last: dict = {"terminated": {"reason": "OOMKilled", "exitCode": 137}}
    restarted = {
        "metadata": {"uid": "u2"},
        "status": {"containerStatuses": [{"name": "ray-head", "restartCount": 5, "lastState": last}]},
    }
    (r,) = m4e_probe.pod_facts([restarted], [])
    assert r["restarts"] == [{"name": "ray-head", "count": 5, "reason": "OOMKilled", "exitCode": 137, "message": None}]
    assert f == {
        "selector": {"eks.amazonaws.com/compute-type": "auto"},
        "phase": "Pending",
        "conditions": [
            {"type": "Ready", "reason": "ContainersNotReady", "message": "containers with unready status: [probe]"}
        ],
        "waiting": [{"reason": "ImagePullBackOff", "message": "pull access denied"}],
        "restarts": [],
        "events": [{"type": "Warning", "reason": "Failed", "message": "ErrImagePull", "count": 3}],
    }


def test_node_facts_say_where_a_pod_landed_and_how_full_it_is():
    pod = {"metadata": {"name": "h", "labels": {"ray.io/node-type": "head"}}, "spec": {"nodeName": "i-1"}}
    waiting = {"metadata": {"name": "w", "labels": {"ray.io/node-type": "worker"}}, "spec": {}}
    node = {
        "metadata": {
            "name": "i-1",
            "uid": "n1",
            "creationTimestamp": "2026-10-26T22:31:00Z",
            "labels": {
                "node.kubernetes.io/instance-type": "c6a.large",
                "karpenter.sh/nodepool": "general-purpose",
                "eks.amazonaws.com/compute-type": "auto",
            },
        },
        "status": {
            "allocatable": {"pods": "29"},
            "conditions": [
                {"type": "Ready", "status": "True"},
                {"type": "MemoryPressure", "status": "False"},
                {"type": "NetworkingReady", "status": "True", "reason": "x"},
                {"type": "DiskPressure", "status": "True", "reason": "x"},
            ],
        },
    }
    events = [
        {"involvedObject": {"uid": "n1"}, "type": "Warning", "reason": "NodeNotReady", "message": "m", "count": 1}
    ]
    head, worker = m4e_probe.node_facts([pod, waiting], [node], [pod, pod | {"metadata": {"name": "x"}}], events)
    assert head == {
        "role": "head",
        "node": True,
        "type": "c6a.large",
        "pool": "general-purpose",
        "compute_type": "auto",
        "created": "2026-10-26T22:31:00Z",
        "allocatable_pods": "29",
        "pods_on_node": 2,
        "unhealthy": [{"type": "DiskPressure", "status": "True", "reason": "x", "message": None}],
        "events": [{"type": "Warning", "reason": "NodeNotReady", "message": "m", "count": 1}],
    }
    assert worker["node"] is False and worker["pods_on_node"] == 0 and worker["events"] == []


def test_karpenter_facts_read_pools_claims_and_the_nodeclass():
    pool = {
        "kind": "NodePool",
        "metadata": {"uid": "p"},
        "spec": {
            "template": {"spec": {"requirements": [{"key": "k", "operator": "In", "values": ["v"]}]}},
            "limits": {"nvidia.com/gpu": 1},
        },
        "status": {
            "conditions": [{"type": "Ready", "status": "False", "reason": "NodeClassNotReady"}],
            "resources": {"nodes": "0"},
        },
    }
    claim = {
        "kind": "NodeClaim",
        "metadata": {"uid": "c", "labels": {"karpenter.sh/nodepool": "gpubox-gpu"}},
        "spec": {"requirements": [{"key": "a"}]},
    }
    nodeclass = {"kind": "NodeClass", "metadata": {}, "spec": {"networkPolicy": "DefaultAllow"}}
    events = [
        {"involvedObject": {"uid": "c"}, "type": "Warning", "reason": "InsufficientCapacityError", "message": "m"}
    ]
    p, c, n = m4e_probe.karpenter_facts([pool, claim, nodeclass], events)
    assert p["requirements"] == [{"key": "k", "operator": "In", "values": ["v"]}] and p["limits"] == {
        "nvidia.com/gpu": 1
    }
    assert p["conditions"] == [{"type": "Ready", "status": "False", "reason": "NodeClassNotReady", "message": None}]
    assert p["resources"] == {"nodes": "0"} and p["events"] == []
    assert (
        c["pool"] == "gpubox-gpu"
        and c["requirements"] == [{"key": "a"}]
        and c["events"][0]["reason"] == "InsufficientCapacityError"
    )
    assert n["networkPolicy"] == "DefaultAllow" and n["events"] == [] and "networkPolicy" not in p


def test_daemonset_facts_name_who_made_it_and_what_it_tolerates():
    ds = {
        "metadata": {
            "name": "aws-guardduty-agent",
            "namespace": "amazon-guardduty",
            "labels": {"app.kubernetes.io/managed-by": "EKS"},
            "ownerReferences": [],
        },
        "spec": {
            "template": {
                "spec": {"tolerations": [{"operator": "Exists"}], "nodeSelector": {"kubernetes.io/os": "linux"}}
            }
        },
    }
    other = {**ds, "metadata": {**ds["metadata"], "name": "kube-proxy"}}
    assert m4e_probe.daemonset_facts([ds, other], ["aws-guardduty-agent"], ["aws-guardduty-agent", "vpc-cni"]) == [
        {
            "name": "aws-guardduty-agent",
            "namespace": "amazon-guardduty",
            "managed_by": "EKS",
            "owners": [],
            "eks_addon": True,
            "tolerations": [{"key": None, "operator": "Exists", "effect": None}],
            "node_selector": {"kubernetes.io/os": "linux"},
        }
    ]


def test_scrub_hides_home_and_repo_paths():
    home = str(m4e_probe.Path.home())
    got = m4e_probe.scrub({"e": f"{home}/.local/bin/kubectl --kubeconfig={m4e_probe.REPO}/.scratch/runs/k"})
    assert got == {"e": "~/.local/bin/kubectl --kubeconfig=<repo>/.scratch/runs/k"}
    assert m4e_probe.scrub(["kubernetes.io/cluster/gpubox-test-2726b9b6-f5061b", "dial tcp 10.42.10.104:443"]) == [
        "kubernetes.io/cluster/<cluster>",
        "dial tcp <private-ip>:443",
    ]  # spike try 2's evidence


def test_the_ladder_reads_node_readiness_and_needs_every_answer_yes():
    from tests.integration.hyperpod import test_ladder as ladder

    not_ready = {
        **HP,
        "status": {
            "conditions": [
                {
                    "type": "Ready",
                    "status": "False",
                    "reason": "KubeletNotReady",
                    "message": "container runtime network not ready: cni",
                }
            ]
        },
    }
    ready = {**HP, "status": {"conditions": [{"type": "Ready", "status": "True"}]}}
    assert ladder.hp_nodes([not_ready, AUTO]) == [
        {"ready": False, "reason": "KubeletNotReady", "message": "container runtime network not ready: cni"}
    ]
    yes = {
        "dns_kubernetes": True,
        "dns_peer_service": True,
        "tcp_peer_pod": True,
        "tcp_peer_service": True,
        "pod_identity": True,
    }
    rung = {"hp_nodes": ladder.hp_nodes([ready]), "hp_pod": {"ip": True}, "m4e-probe-hp": yes, "m4e-probe-auto": yes}
    assert ladder.ok(rung)
    assert not ladder.ok({**rung, "m4e-probe-hp": {**yes, "pod_identity": "not injected"}})
    assert not ladder.ok({**rung, "m4e-probe-hp": "not running"}) and not ladder.ok({**rung, "hp_nodes": []})
    compile(ladder.CHECK, "check", "exec")  # the in-pod script parses


def test_scrub_hides_a_twelve_digit_run_stuck_to_a_word():
    """What record() refuses (any 12-digit run), scrub hides: try 1's ladder evidence had one no \\b bounded."""
    got = json.dumps(m4e_probe.scrub({"why": "pull x111111111111.dkr and 1111111111112"}))
    assert not re.search(r"\d{12}", got), got
