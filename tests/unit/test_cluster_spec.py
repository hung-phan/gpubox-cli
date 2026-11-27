"""A gpubox-made HyperPod cluster's template and pure parts (gpubox.targets.cluster.spec, M4d Task 1), and the M4c
test frame's test-only pure parts (tests/harness/hyperpod_frame.py): $0, no AWS call."""

import copy
import json
import tempfile
from pathlib import Path

import pytest
import yaml

from gpubox.errors import GpuboxError, UsageError
from gpubox.targets.cluster import spec, synth
from tests.harness import hyperpod_frame as hf
from tests.harness.private_template import private_problems

# The real synth (infra/'s CDK app on this machine's Node.js), with placeholders: an account, a region, three zones
ACCOUNT, ZONES = "123456789012", ["us-east-1a", "us-east-1b", "us-east-1c"]
SYNTH_DOC = {"region": "us-east-1", "zones": ZONES, "vpc": None}


def _body(doc: dict) -> str:
    """synth.body at import, in a temp HOME: the session's own temp HOME isn't set yet, and the real ~/.gpubox stays."""
    with tempfile.TemporaryDirectory() as home, pytest.MonkeyPatch.context() as mp:
        mp.setenv("HOME", home)
        return synth.body(doc, ACCOUNT)


BODY = _body(SYNTH_DOC)
TEMPLATE = yaml.safe_load(BODY)  # long-form intrinsics only, so plain YAML reads it
RES = TEMPLATE["Resources"]
# --vpc's: the person's VPC and two subnets, their zones
VPC_DOC = {
    "region": "us-east-1",
    "zones": ["us-east-1a", "us-east-1b"],
    "vpc": {"id": "vpc-0123456789abcdef0", "subnets": ["subnet-0aaaaaaaaaaaaaaa1", "subnet-0bbbbbbbbbbbbbbb1"]},
    "log_retention_days": 7,  # --log-retention-days 7: all four Container Insights groups
}
VPC_BODY = _body(VPC_DOC)
# the private subnets by zone, A to C (CDK names every logical ID)
SUB = dict(
    zip(
        "ABC",
        sorted(
            (
                k
                for k, r in RES.items()
                if r["Type"] == "AWS::EC2::Subnet" and r["Properties"]["MapPublicIpOnLaunch"] is False
            ),
            key=lambda k: RES[k]["Properties"]["AvailabilityZone"],
        ),
        strict=True,
    )
)
RUN = "r1"
FRAME = "gpubox-${Id}"


def _of(kind: str) -> dict:
    return {k: r for k, r in RES.items() if r["Type"] == kind}


def _only(kind: str) -> str:
    (k,) = _of(kind)
    return k


def _role(suffix: str) -> str:
    """The logical ID of the role named gpubox-<id><suffix> (CDK names the roles' logical IDs)."""
    return next(
        k for k, r in _of("AWS::IAM::Role").items() if r["Properties"].get("RoleName") == {"Fn::Sub": FRAME + suffix}
    )


def _managed(role: dict) -> list[str]:
    """A role's AWS-managed policy names, in order."""
    return [a["Fn::Join"][1][-1].removeprefix(":iam::aws:policy/") for a in role["ManagedPolicyArns"]]


def _arn_of(x: dict) -> str:
    """The logical ID a `Fn::GetAtt [ID, Arn]` names."""
    return x["Fn::GetAtt"][0]


EKS, IGW = _only("AWS::EKS::Cluster"), _only("AWS::EC2::InternetGateway")
SSM, CACHE, BUCKET = _only("AWS::EC2::Instance"), _only("AWS::ElastiCache::ServerlessCache"), _only("AWS::S3::Bucket")
FRAME_SG = RES[EKS]["Properties"]["ResourcesVpcConfig"]["SecurityGroupIds"][0]["Fn::GetAtt"][0]
CACHE_SG = RES[CACHE]["Properties"]["SecurityGroupIds"][0]["Fn::GetAtt"][0]
GROUP = {k: {"Fn::GetAtt": [k, "GroupId"]} for k in (FRAME_SG, CACHE_SG)}
CLUSTER_SG = {"Fn::GetAtt": [EKS, "ClusterSecurityGroupId"]}  # EKS's own group for this cluster (M4e Task 7)
ASSOC = {r["Properties"]["SubnetId"]["Ref"]: k for k, r in _of("AWS::EC2::SubnetRouteTableAssociation").items()}
TABLE_OF = {s: RES[a]["Properties"]["RouteTableId"]["Ref"] for s, a in ASSOC.items()}  # each subnet's route table
TABLE = {k: TABLE_OF[SUB[k]] for k in "ABC"}  # the private subnets' own tables
NATGW = {
    k: next(
        n
        for n, r in _of("AWS::EC2::NatGateway").items()
        if RES[r["Properties"]["SubnetId"]["Ref"]]["Properties"]["AvailabilityZone"]
        == RES[SUB[k]]["Properties"]["AvailabilityZone"]
    )
    for k in "ABC"
}
PUBLIC = {k: RES[NATGW[k]]["Properties"]["SubnetId"]["Ref"] for k in "ABC"}  # the NAT-only subnets
NAT_IP = {k: RES[NATGW[k]]["Properties"]["AllocationId"]["Fn::GetAtt"][0] for k in "ABC"}
NAT_ROUTE = {
    k: next(r for r, x in _of("AWS::EC2::Route").items() if x["Properties"]["RouteTableId"] == {"Ref": TABLE[k]})
    for k in "ABC"
}


def test_frame_template_is_private():
    assert private_problems(TEMPLATE) == []


def test_private_problems_finds_every_way_to_go_public():
    bad = copy.deepcopy(TEMPLATE)
    res = bad["Resources"]
    res[SUB["A"]]["Properties"]["MapPublicIpOnLaunch"] = True
    res[EKS]["Properties"]["ResourcesVpcConfig"]["EndpointPrivateAccess"] = False
    res[FRAME_SG]["Properties"]["SecurityGroupIngress"] = [{"IpProtocol": "-1", "CidrIp": "0.0.0.0/0"}]
    # the public subnet's own MapPublicIpOnLaunch (CDK's default, true) is no problem: it holds the NAT alone
    assert len(private_problems(bad)) == 3, private_problems(bad)


def test_the_nat_only_subnets_hold_nothing_but_their_nat():
    """The NAT network: the internet gateway's route only in the public subnets' tables; an instance, an endpoint, the
    cache or the EKS cluster there, a private subnet joined to such a table, or an Elastic IP no NAT holds is refused."""
    for move in (
        lambda r: r[SSM]["Properties"].update(SubnetId={"Ref": PUBLIC["A"]}),
        lambda r: r[CACHE]["Properties"]["SubnetIds"].append({"Ref": PUBLIC["B"]}),
        lambda r: r.update(
            Ep={
                "Type": "AWS::EC2::VPCEndpoint",
                "Properties": {"VpcEndpointType": "Interface", "SubnetIds": [{"Ref": PUBLIC["B"]}]},
            }
        ),
        lambda r: r[EKS]["Properties"]["ResourcesVpcConfig"]["SubnetIds"].append({"Ref": PUBLIC["A"]}),
        lambda r: r[ASSOC[SUB["A"]]]["Properties"].update(RouteTableId={"Ref": TABLE_OF[PUBLIC["A"]]}),
        lambda r: r.update(Stray={"Type": "AWS::EC2::EIP", "Properties": {"Domain": "vpc"}}),
        lambda r: r[NAT_IP["A"]]["Properties"].update(InstanceId={"Ref": SSM}),
    ):
        bad = copy.deepcopy(TEMPLATE)
        move(bad["Resources"])
        assert private_problems(bad), move  # the joined association names each of SUB['A']'s residents


def test_the_network_is_a_nat_per_az():
    nats = _of("AWS::EC2::NatGateway")
    assert sorted(nats) == sorted(NATGW.values()) and len(_of("AWS::EC2::EIP")) == spec.AZS == 3
    assert set(ASSOC) == {*SUB.values(), *PUBLIC.values()} and len(set(TABLE_OF.values())) == 6
    routes = [r["Properties"] for r in _of("AWS::EC2::Route").values()]
    for k in "ABC":  # each private table's one route is its own AZ's NAT; each NAT-only table's the internet gateway
        assert [r for r in routes if r["RouteTableId"] == {"Ref": TABLE[k]}] == [
            {"RouteTableId": {"Ref": TABLE[k]}, "DestinationCidrBlock": "0.0.0.0/0", "NatGatewayId": {"Ref": NATGW[k]}}
        ]
        assert [r for r in routes if r["RouteTableId"] == {"Ref": TABLE_OF[PUBLIC[k]]}] == [
            {
                "RouteTableId": {"Ref": TABLE_OF[PUBLIC[k]]},
                "DestinationCidrBlock": "0.0.0.0/0",
                "GatewayId": {"Ref": IGW},
            }
        ]
        # CDK's default blueprint: a /19 each, public subnets mapping public IPs (they hold the NATs alone)
        assert RES[PUBLIC[k]]["Properties"]["MapPublicIpOnLaunch"] is True
        assert RES[SUB[k]]["Properties"]["MapPublicIpOnLaunch"] is False
    assert {s["Properties"]["CidrBlock"] for s in _of("AWS::EC2::Subnet").values()} == {
        f"10.0.{n}.0/19" for n in range(0, 192, 32)
    }
    assert NAT_ROUTE["A"] in RES[SSM]["DependsOn"]  # CDK writes DependsOn as a list


def test_private_problems_finds_the_other_public_paths():
    bad = copy.deepcopy(TEMPLATE)
    res = bad["Resources"]
    res["Eip"] = {"Type": "AWS::EC2::EIP"}
    res["Attach"] = {"Type": "AWS::EC2::VPCGatewayAttachment", "Properties": {"InternetGatewayId": "igw-1"}}
    res["Lb"] = {"Type": "AWS::ElasticLoadBalancingV2::LoadBalancer"}
    res["Lt"] = {
        "Type": "AWS::EC2::LaunchTemplate",
        "Properties": {"LaunchTemplateData": {"NetworkInterfaces": [{"AssociatePublicIpAddress": True}]}},
    }
    res["Open6"] = {
        "Type": "AWS::EC2::SecurityGroupIngress",
        "Properties": {"GroupId": GROUP[FRAME_SG], "CidrIpv6": "::/0"},
    }
    res[EKS]["Properties"]["ResourcesVpcConfig"].pop("EndpointPrivateAccess")  # EKS's own default: no private one
    found = private_problems(bad)
    assert len(found) == 6, found


def test_the_s3_gateway_has_no_policy_so_registry_pulls_through_it_work():
    (gw,) = [
        r["Properties"]
        for r in _of("AWS::EC2::VPCEndpoint").values()
        if r["Properties"].get("VpcEndpointType") == "Gateway"
    ]
    assert gw["ServiceName"] == {"Fn::Join": ["", ["com.amazonaws.", {"Ref": "AWS::Region"}, ".s3"]]}
    assert (
        "PolicyDocument" not in gw
        and {"Ref": TABLE["A"]} in gw["RouteTableIds"]
        and {"Ref": TABLE["B"]} in gw["RouteTableIds"]
    )


def test_the_ssm_instance_is_private_and_needs_imdsv2():
    inst = RES[SSM]["Properties"]
    assert inst["InstanceType"] == "t3.nano" and inst["MetadataOptions"]["HttpTokens"] == "required"
    assert inst["SubnetId"] == {"Ref": SUB["A"]} and inst["SecurityGroupIds"] == [GROUP[FRAME_SG]]
    assert inst["AvailabilityZone"] == "us-east-1a"  # its subnet's (ec2.Instance's default placement)
    ami = TEMPLATE["Parameters"][inst["ImageId"]["Ref"]]
    assert ami["Default"].startswith(
        "/aws/service/ami-amazon-linux-latest/al2023-ami-"
    )  # a default: gpubox passes none
    (profile,) = RES[inst["IamInstanceProfile"]["Ref"]]["Properties"]["Roles"]
    role = RES[profile["Ref"]]["Properties"]
    assert _managed(role) == ["AmazonSSMManagedInstanceCore"] and "Policies" not in role


def test_the_only_ingress_is_from_the_stacks_own_groups():
    rules = [r["Properties"] for r in _of("AWS::EC2::SecurityGroupIngress").values()]
    rules += [x for k in GROUP for x in RES[k]["Properties"].get("SecurityGroupIngress", [])]
    assert rules and all(r["SourceSecurityGroupId"] in (GROUP[FRAME_SG], CLUSTER_SG) for r in rules)
    assert set(_of("AWS::EC2::SecurityGroup")) == set(GROUP)
    assert "SecurityGroupIngress" not in RES[FRAME_SG]["Properties"]


def test_the_node_role_holds_aws_hyperpod_eks_policy():
    node = RES[_role("-node")]["Properties"]
    assert node["AssumeRolePolicyDocument"]["Statement"][0]["Principal"] == {"Service": "sagemaker.amazonaws.com"}
    assert _managed(node) == ["AmazonSageMakerClusterInstanceRolePolicy"]
    stmts = [s for p in node["Policies"] for s in p["PolicyDocument"]["Statement"]]
    star = [s for s in stmts if s["Resource"] == "*"]
    assert len(star) == 1 and sorted(star[0]["Action"]) == sorted(hf.NODE_ACTIONS)
    assert "eks-auth:AssumeRoleForPodIdentity" in hf.NODE_ACTIONS and len(hf.NODE_ACTIONS) == 22
    assert {"Effect": "Allow", "Action": "ec2:CreateTags", "Resource": "arn:aws:ec2:*:*:network-interface/*"} in stmts
    bucket = {"Fn::GetAtt": [BUCKET, "Arn"]}
    assert {"Effect": "Allow", "Action": "s3:GetObject", "Resource": {"Fn::Join": ["", [bucket, "/*"]]}} in stmts
    assert {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": bucket} in stmts
    assert "${Bucket}" not in json.dumps(stmts)  # the node role reads the lifecycle bucket only
    assert len(stmts) == 4


def test_the_eks_cluster_is_eks_v2_s_defaults_in_the_private_subnets():
    """eks-v2's defaults (human 2026-10-28): API auth, creator admin left to EKS (unset, default true), the endpoint
    public and private; no self-managed add-ons (gpubox's managed ones for HyperPod would conflict)."""
    eks = RES[EKS]["Properties"]
    assert eks["Version"] == hf.EKS_MINOR and eks["BootstrapSelfManagedAddons"] is False
    assert eks["AccessConfig"] == {"AuthenticationMode": "API"}
    vpc = eks["ResourcesVpcConfig"]
    assert vpc["EndpointPublicAccess"] is True and vpc["EndpointPrivateAccess"] is True
    assert sorted(x["Ref"] for x in vpc["SubnetIds"]) == sorted(SUB.values())
    assert vpc["SecurityGroupIds"] == [GROUP[FRAME_SG]] and "Logging" not in eks
    role = RES[_arn_of(eks["RoleArn"])]["Properties"]  # eks-v2's own
    assert {s["Principal"]["Service"] for s in role["AssumeRolePolicyDocument"]["Statement"]} == {"eks.amazonaws.com"}


def test_eks_is_auto_mode_with_both_built_in_pools():
    """Human 2026-10-28: "remember to not touch or config it. Only add new pool on top": Auto Mode as eks-v2 and EKS
    default it, both built-in pools on, eks-v2's own node role."""
    p = RES[EKS]["Properties"]
    assert p["ComputeConfig"]["Enabled"] is True and {"general-purpose", "system"} <= set(
        p["ComputeConfig"]["NodePools"]
    )
    node = RES[_arn_of(p["ComputeConfig"]["NodeRoleArn"])]["Properties"]
    assert node["AssumeRolePolicyDocument"]["Statement"][0]["Principal"] == {"Service": "ec2.amazonaws.com"}
    assert p["StorageConfig"] == {"BlockStorage": {"Enabled": True}}
    assert p["KubernetesNetworkConfig"] == {"ElasticLoadBalancing": {"Enabled": True}, "IpFamily": "ipv4"}
    assert p["BootstrapSelfManagedAddons"] is False and p["Version"] == hf.EKS_MINOR


def test_cluster_role_carries_auto_mode_policies():
    role = RES[_arn_of(RES[EKS]["Properties"]["RoleArn"])]["Properties"]
    assert {
        "AmazonEKSClusterPolicy",
        "AmazonEKSComputePolicy",
        "AmazonEKSLoadBalancingPolicy",
        "AmazonEKSNetworkingPolicy",
    } <= set(_managed(role))
    actions = {a for st in role["AssumeRolePolicyDocument"]["Statement"] for a in [st["Action"]] if isinstance(a, str)}
    assert {"sts:AssumeRole", "sts:TagSession"} <= actions


def test_every_name_is_the_frames_and_the_outputs_are_the_drivers():
    names = [
        r["Properties"][k]
        for r in RES.values()
        for k in ("Name", "RoleName", "InstanceProfileName", "GroupName")
        if k in r.get("Properties", {})
    ]
    assert len(names) >= 6 and all(n["Fn::Sub"].startswith(FRAME) for n in names), names
    assert {"gpubox-${Id}-node", "gpubox-${Id}-cw", "gpubox-${Id}-obs", "gpubox-${Id}-efa-node"} <= {
        n["Fn::Sub"] for n in names
    }
    ami = {k for k, p in TEMPLATE["Parameters"].items() if p["Type"].startswith("AWS::SSM::Parameter::Value")}
    assert set(TEMPLATE["Parameters"]) - ami == {"Id", "Bucket", "Observability"} and len(ami) == 1
    assert set(TEMPLATE["Outputs"]) == {
        "EksName",
        "EksEndpointHost",
        "PrivateSubnets",
        "FrameSg",
        "NodeRoleArn",
        "EfaNodeRoleArn",
        "ClusterSg",
        "SsmInstanceId",
        "VpcId",
        "AmpWorkspaceArn",
        "AmpEndpoint",
        "ObservabilityRoleArn",
        "CacheAddress",
        "CachePort",
    }
    assert ACCOUNT not in BODY and "arn:aws:iam::" not in BODY  # the account stays a pseudo parameter
    assert TEMPLATE["Outputs"]["PrivateSubnets"] == {"Value": {"Fn::Join": [",", [{"Ref": SUB[k]} for k in "ABC"]]}}


def test_subnets_are_private_in_the_three_zones_the_synth_was_given():
    assert [RES[SUB[k]]["Properties"]["AvailabilityZone"] for k in "ABC"] == ZONES  # ec2.Vpc's default three
    assert all(RES[SUB[k]]["Properties"]["MapPublicIpOnLaunch"] is False for k in "ABC")
    # each private table: the VPC's local route, the S3 gateway's, and its own AZ's NAT (test_the_network_is_a_nat_per_az)
    assert {k for k, r in _of("AWS::EC2::Route").items() if r["Properties"].get("NatGatewayId")} == set(
        NAT_ROUTE.values()
    )


def test_kubeconfig_points_at_loopback_with_the_endpoints_name():
    doc = spec.kubeconfig(
        arn="arn:aws:eks:us-east-1:123456789012:cluster/gpubox-test-hp-r1",
        host="ABCD.gr7.us-east-1.eks.amazonaws.com",
        port=40443,
        ca="Q0E=",
        profile="p",
        region="us-east-1",
        env={"AWS_CONFIG_FILE": "/x/config"},
    )
    (c,) = doc["clusters"]
    assert c["cluster"]["server"] == "https://127.0.0.1:40443"
    assert c["cluster"]["tls-server-name"] == "ABCD.gr7.us-east-1.eks.amazonaws.com"
    assert c["cluster"]["certificate-authority-data"] == "Q0E="
    assert c["name"].startswith("arn:aws:eks:")  # so gpubox's pin and S3 mode read the account and region
    (ctx,) = doc["contexts"]
    assert doc["current-context"] == ctx["name"] == c["name"] and ctx["context"]["cluster"] == c["name"]
    ex = doc["users"][0]["user"]["exec"]
    assert ex["command"] == "aws" and ex["args"] == [
        "eks",
        "get-token",
        "--cluster-name",
        "gpubox-test-hp-r1",
        "--region",
        "us-east-1",
        "--output",
        "json",
    ]
    assert {"name": "AWS_PROFILE", "value": "p"} in ex["env"] and {
        "name": "AWS_CONFIG_FILE",
        "value": "/x/config",
    } in ex["env"]


def test_the_post_renderer_pins_each_image_off_ecr_and_nothing_else():
    rendered = (
        "image: 123456789012.dkr.ecr.us-east-1.amazonaws.com/x:1\n"
        '  image: "nvcr.io/nvidia/k8s-device-plugin:v0.16.1"\n'
        "        - image: quay.io/kuberay/operator:v1.7.0\n#  image: commented/out:1\nname: x\n"
    )
    assert spec.pin_images(rendered) == (
        "image: 123456789012.dkr.ecr.us-east-1.amazonaws.com/x:1\n"  # ECR's, any region: kept as named
        f'  image: "nvcr.io/nvidia/k8s-device-plugin:v0.16.1@{spec.IMAGE_DIGESTS[spec.DEVICE_PLUGIN]}"\n'
        f"        - image: quay.io/kuberay/operator:v1.7.0@{spec.IMAGE_DIGESTS[spec.OPERATOR]}\n"
        "#  image: commented/out:1\nname: x\n"
    )
    assert spec.pin_images("image: 123456789012.dkr.ecr.eu-west-1.amazonaws.com/x:1\n").endswith("x:1\n")
    with pytest.raises(GpuboxError, match="hasn't pinned"):
        spec.pin_images("image: quay.io/other:1\n")


def test_inventory_stops_name_each_short_item():
    ok: dict = {
        "vpcs": 3,
        "quotas": {
            "VPCs per Region": 5,
            "Clusters": 100,
            "ml.m5.2xlarge for cluster usage": 20,
            "ml.p4d.24xlarge for cluster usage": 0,
            "Total number of instances allowed across SageMaker HyperPod clusters": 30,
            hf.P_QUOTA: 0,
            hf.EIP_QUOTA: 5,
            hf.NAT_QUOTA: 5,
            hf.IGW_QUOTA: 5,
        },
        "eks_clusters": 1,
        "hyperpod_clusters": 2,
        "leftover_hyperpod": False,
        "leftover_eks": False,
        "leftover_stacks": 0,
        "tools": dict.fromkeys(hf.TOOLS, "v"),
        "eips": 2,
        "nat_gateways_max_az": 4,
        "internet_gateways": 4,
    }
    assert hf.stops(ok, gpu=True) == []
    nat = {**ok, "eips": 4, "nat_gateways_max_az": 5, "internet_gateways": 5}  # the NAT network's three quotas
    assert hf.stops(nat, gpu=True) == [
        "EC2-VPC Elastic IPs: 4 of 5 used, the frame needs at least 2 more",
        "NAT gateways per Availability Zone: an AZ has 5 of 5, the frame needs one more",
        "Internet gateways per Region: 5 of 5 used, the frame needs one more",
    ]
    assert (
        hf.nat_max_az([{"SubnetId": "a"}, {"SubnetId": "b"}, {"SubnetId": "c"}], {"a": "z1", "b": "z1", "c": "z2"}) == 2
    )
    assert hf.nat_max_az([], {}) == 0
    bad = copy.deepcopy(ok)
    bad["vpcs"] = 5
    bad["quotas"]["Total number of instances allowed across SageMaker HyperPod clusters"] = 1
    bad["leftover_stacks"] = 1
    bad["leftover_hyperpod"] = True
    bad["tools"]["session-manager-plugin"] = None
    got = hf.stops(bad, gpu=True)
    assert len(got) == 4, got  # the GPU group quota (0) is not pre-checked (human 2026-11-02)
    assert any("session-manager-plugin" in g for g in got) and any("VPCs per Region" in g for g in got)
    assert len(hf.stops(bad, gpu=False)) == 4  # two instances for the room fallback
    fallback = copy.deepcopy(ok)
    fallback["quotas"]["ml.m5.2xlarge for cluster usage"] = 1  # review M5: run 1's fallback is 2 x ml.m5.2xlarge
    assert hf.stops(fallback, gpu=False) == ["ml.m5.2xlarge for cluster usage: 1 < 2"] and hf.stops(
        fallback, gpu=True
    ) == ["ml.m5.2xlarge for cluster usage: 1 < 2"]
    missing = copy.deepcopy(ok)
    del missing["quotas"]["Clusters"]
    assert hf.stops(missing, gpu=False) == ["quota 'Clusters' not found by name"]
    total = copy.deepcopy(ok)  # one cluster: up to 2 x ml.m5.xlarge and the g5 at once
    total["quotas"]["Total number of instances allowed across SageMaker HyperPod clusters"] = 2
    assert hf.stops(total, gpu=False) == []
    assert hf.stops(total, gpu=True) == ["Total number of instances allowed across SageMaker HyperPod clusters: 2 < 3"]
    # make test-cluster (M4e Task 11): no HyperPod quota, the p4d.24xlarge's 96 vCPUs of EC2's P quota
    assert hf.stops(total, gpu=False, hyperpod=False) == []
    assert hf.stops(total, gpu=True, hyperpod=False) == [f"{hf.P_QUOTA}: 0 < 96"]
    total["quotas"][hf.P_QUOTA] = 96
    assert hf.stops(total, gpu=True, hyperpod=False) == []


def test_compute_quota_is_gpubox_tests_team_on_the_runs_groups():
    q = hf.compute_quota_request(RUN, "arn:aws:sagemaker:us-east-1:123456789012:cluster/abc", gpu=True)
    assert q["ComputeQuotaTarget"] == {"TeamName": "gpubox-test"} and q["ActivationState"] == "Enabled"
    assert q["Name"] == "gpubox-test-r1-gpubox-test"
    assert q["ComputeQuotaConfig"]["ComputeQuotaResources"] == [
        {"InstanceType": "ml.m5.2xlarge", "Count": 1},
        {"InstanceType": "ml.p4d.24xlarge", "Count": 1},
    ]
    assert {"Key": "gpubox:app", "Value": "test-r1"} in q["Tags"]
    assert spec.TASK_GOVERNANCE == "amazon-sagemaker-hyperpod-taskgovernance"


def test_room_is_allocatable_less_what_is_already_asked():
    node = {"status": {"allocatable": {"cpu": "3920m", "memory": "15Gi", "pods": "58", "nvidia.com/gpu": "1"}}}
    pods = [
        {
            "status": {"phase": "Running"},
            "spec": {"containers": [{"resources": {"requests": {"cpu": "100m", "memory": "1Gi"}}}, {"resources": {}}]},
        },
        {"status": {"phase": "Succeeded"}, "spec": {"containers": [{"resources": {"requests": {"cpu": "2"}}}]}},
    ]
    left = hf.room(node, pods)
    assert left == {"cpu": 3.82, "memory_gib": 14.0, "pods": 57, "gpus": 1}
    # the head's 2 CPUs (Ray 2.59's raylet wait): a head and a worker no longer share one ml.m5.xlarge, so the frame's
    # two cpu nodes hold them apart (Frame._room checks a worker per node)
    assert hf.fits(left, hf.HEAD_PLUS_WORKER) == ["cpu: 3.82 left, 4.5 needed"]
    assert hf.fits({**left, "cpu": 4.5}, hf.HEAD_PLUS_WORKER) == [] and hf.fits(left, hf.NEEDS["worker"]) == []


def test_the_clusters_zones_are_the_regions_usable_ones_by_name_at_most_three():
    """What the plan passes the synth as the availability-zones context: zones EKS can use that offer every type."""
    zones = {
        "us-east-1c": "use1-az1",
        "us-east-1a": "use1-az6",
        "us-east-1b": "use1-az3",
        "us-east-1d": "use1-az2",
        "us-east-1e": "use1-az4",
        "us-east-1f": "use1-az5",
    }
    every = {z: {"m5.2xlarge", "p4d.24xlarge", "t3.nano"} for z in zones}
    assert spec.cluster_zones(zones, every, hf.ZONE_TYPES) == ["us-east-1a", "us-east-1c", "us-east-1d"]  # not az3
    offered = {**every, "us-east-1a": {"m5.2xlarge", "t3.nano"}}
    assert spec.cluster_zones(zones, offered, hf.ZONE_TYPES) == ["us-east-1c", "us-east-1d", "us-east-1e"]
    assert spec.cluster_zones(zones, {"us-east-1c": {"g5.xlarge"}, "us-east-1f": {"g5.xlarge"}}, ("g5.xlarge",)) == [
        "us-east-1c",
        "us-east-1f",
    ]
    with pytest.raises(GpuboxError) as e:
        spec.cluster_zones(zones, {"us-east-1c": {"g5.xlarge"}, "us-east-1f": {"g5.2xlarge"}}, ("g5.xlarge",))
    assert e.value.code == "no-zone" and "--vpc" in e.value.fix and "1 zone(s)" in e.value.cause


def test_frame_cluster_is_owned_and_takes_only_a_private_kubeconfig_of_the_session(tmp_path):
    from tests.harness import kube_harness as kh

    path = tmp_path / "kubeconfig"
    path.write_text("{}")
    path.chmod(0o600)
    arn = "arn:aws:eks:us-east-1:123456789012:cluster/gpubox-test-hp-r1"
    c = kh.frame_cluster(tmp_path, path, arn, env={"AWS_PROFILE": "p"})
    assert c.owned and c.cluster_name == "gpubox-test-hp-r1" and c.admin_context == arn and c.protected == ()
    path.chmod(0o644)
    with pytest.raises(kh.Refused, match="0600"):
        kh.frame_cluster(tmp_path, path, arn)


def test_the_post_renderer_quotes_its_paths(tmp_path):
    """Review M10: the script helm runs quotes every path it names (now the product's, gpubox.targets.cluster)."""
    odd = tmp_path / "a b;c"
    script = spec.post_render_script(str(odd / "python"))
    assert script == f"#!/bin/sh\nexec '{odd}/python' -m gpubox.targets.cluster.pin\n"


def test_retry_tries_then_reports_failure():
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("throttled")

    assert hf.retry(flaky, tries=3, wait_s=5, sleep=waits.append) and waits == [5, 5]

    def never():
        raise RuntimeError("conflict")

    assert not hf.retry(never, tries=2, wait_s=1, sleep=waits.append) and waits == [5, 5, 1]


def test_the_watchdog_sleeps_past_the_session_then_reaps_the_run():
    argv = hf.watchdog_argv(Path("/r e"), "/py", "r1", 100)
    assert (
        argv[:2] == ["/bin/sh", "-c"]
        and argv[2] == "sleep 100 && cd '/r e' && exec /py -m tests.reaper.reap --run r1 --apply"
    )
    assert hf.WATCHDOG_S >= hf.HP_SESSION_S + hf.DELETE_S + 1800  # never racing a long delete (review item 11)
    gpu = hf.watchdog_argv(Path("/r e"), "/py", "r1", hf.GPU_WATCHDOG_S, gpu=True)
    assert gpu[2] == f"sleep {hf.GPU_WATCHDOG_S} && cd '/r e' && exec /py -m tests.harness.hyperpod_frame --drop-gpu r1"
    assert hf.HP_GPU_S < hf.GPU_WATCHDOG_S < hf.HP_GPU_S + 3600


def test_tunnel_failure_helpers():
    """m4h test-cluster try 1's kubectl errors are connection failures; a log tail masks each SSM session ID."""
    for err in ("Unable to connect to the server: EOF", "net/http: TLS handshake timeout", "get nodes exited 1: EOF"):
        assert hf.CONNECT_ERROR.search(err), err
    assert not hf.CONNECT_ERROR.search('Error from server (NotFound): pods "x" not found')
    log = "\n".join([f"line {i}" for i in range(30)] + ["Starting session with SessionId: someone-0a1b2c3d4e5f"])
    tail = hf.log_tail(log)
    assert len(tail) == 20 and tail[0] == "line 11" and tail[-1] == "Starting session with SessionId: <session>"
    assert hf.log_tail("") == []


def test_private_problems_finds_routes_out_and_other_ways_into_the_vpc():
    """Review M6: a route to another internet gateway, the private subnets' own table to the internet gateway (so
    they'd be public), VPC peering, a transit gateway or a VPN gateway."""
    bad = copy.deepcopy(TEMPLATE)
    res = bad["Resources"]
    res["ToIgw"] = {
        "Type": "AWS::EC2::Route",
        "Properties": {"RouteTableId": {"Ref": TABLE["A"]}, "GatewayId": {"Ref": IGW}},
    }
    res["ToOther"] = {
        "Type": "AWS::EC2::Route",
        "Properties": {"RouteTableId": {"Ref": TABLE["B"]}, "GatewayId": "igw-1"},
    }
    res["Peer"] = {"Type": "AWS::EC2::VPCPeeringConnection"}
    res["Tgw"] = {"Type": "AWS::EC2::TransitGateway"}
    res["TgwAttach"] = {"Type": "AWS::EC2::TransitGatewayAttachment"}
    res["Vgw"] = {"Type": "AWS::EC2::VPNGateway"}
    found = private_problems(bad)
    # ToIgw makes SUB["A"] public: the EKS cluster, the SSM instance and the GCS cache are then in it, and it maps no
    # public IP, which a public subnet may
    assert len(found) == 8 and sum(f"NAT-only public subnet {SUB['A']}" in x for x in found) == 3, found
    ok = copy.deepcopy(TEMPLATE)  # a route to a local target (here a gateway endpoint by ID) is no route out
    ok["Resources"]["Local"] = {
        "Type": "AWS::EC2::Route",
        "Properties": {"RouteTableId": {"Ref": TABLE["A"]}, "GatewayId": "vpce-1"},
    }
    assert private_problems(ok) == []


def test_the_lifecycle_bucket_is_the_runs_private_sagemaker_bucket():
    """Run 1 try 2: CreateCluster refuses a SourceS3Uri outside s3://sagemaker-*, so the frame makes its own."""
    b = RES[BUCKET]["Properties"]
    assert b["BucketName"] == {"Fn::Sub": "sagemaker-gpubox-${Id}"} == {"Fn::Sub": spec.names("${Id}")["bucket"]}
    assert b["PublicAccessBlockConfiguration"] == dict.fromkeys(
        ("BlockPublicAcls", "BlockPublicPolicy", "IgnorePublicAcls", "RestrictPublicBuckets"), True
    )
    assert b["OwnershipControls"] == {"Rules": [{"ObjectOwnership": "BucketOwnerEnforced"}]}
    assert "VersioningConfiguration" not in b and RES[BUCKET]["DeletionPolicy"] == "Delete"
    assert "Tags" not in b  # the stack's ids.aws_tags propagate
    (policy,) = _of("AWS::S3::BucketPolicy").values()
    (deny,) = policy["Properties"]["PolicyDocument"]["Statement"]
    assert deny["Effect"] == "Deny" and deny["Condition"] == {"Bool": {"aws:SecureTransport": "false"}}


def test_private_problems_finds_a_public_lifecycle_bucket():
    bad = copy.deepcopy(TEMPLATE)
    bad["Resources"][BUCKET]["Properties"]["PublicAccessBlockConfiguration"]["BlockPublicPolicy"] = False
    bad["Resources"]["Open"] = {"Type": "AWS::S3::Bucket", "Properties": {"AccessControl": "PublicRead"}}
    assert len(private_problems(bad)) == 2, private_problems(bad)


def test_inventory_counts_buckets_and_a_leftover_lifecycle_bucket():
    base: dict = {
        "vpcs": 1,
        "eks_clusters": 0,
        "leftover_hyperpod": False,
        "leftover_eks": False,
        "leftover_stacks": 0,
        "tools": dict.fromkeys(hf.TOOLS, "v"),
        "eips": 0,
        "nat_gateways_max_az": 0,
        "internet_gateways": 0,
        "quotas": {
            "VPCs per Region": 5,
            "Clusters": 100,
            "ml.m5.2xlarge for cluster usage": 20,
            "ml.p4d.24xlarge for cluster usage": 0,
            "Total number of instances allowed across SageMaker HyperPod clusters": 30,
            hf.P_QUOTA: 8,
            hf.EIP_QUOTA: 5,
            hf.NAT_QUOTA: 5,
            hf.IGW_QUOTA: 5,
        },
    }
    assert hf.stops({**base, "buckets": 9, "leftover_buckets": 0}, gpu=False) == []  # no bucket quota read: not tight
    full = {**base, "buckets": 100, "leftover_buckets": 0, "quotas": {**base["quotas"], "General purpose buckets": 100}}
    assert hf.stops(full, gpu=False) == ["General purpose buckets: 100 of 100 used, the frame needs one more"]
    left = hf.stops({**base, "buckets": 9, "leftover_buckets": 1}, gpu=False)
    assert len(left) == 1 and "buckets 1" in left[0]


class _Down(hf.Frame):
    """down()'s own control flow, with no AWS: its steps are this run's, and the reaper's call is recorded."""

    def __init__(self, work: Path):  # no super(): no session, no AWS
        import threading

        self.work, self.run, self.timers, self.watchdogs, self.times = work, "r1", [], [], {}
        self.stopping, self.reaped, self.gpu = threading.Event(), [], False
        self.hyperpod, self.ladder, self.gpu_added, self.mig = True, False, False, ""

    def _drop_namespace(self) -> None:
        assert self.stopping.is_set()  # set first: a drop_gpu still waiting no longer interrupts the teardown
        raise KeyboardInterrupt  # drop_gpu's SIGINT, landing in a pre-step (final review M6)

    def _reap(self) -> int:
        self.reaped.append(self.run)
        return 0


def test_a_ctrl_c_in_downs_pre_steps_still_reaps_and_a_stopping_frame_never_interrupts_itself(tmp_path):
    f = _Down(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        f.down()
    assert f.reaped == ["r1"]
    f._interrupt()  # stopping is set: no SIGINT, so this test process lives on


def test_names_follow_the_deployment():
    n = spec.names("hyperpod-3f9a1c")
    assert n == {
        "stack": "gpubox-hyperpod-3f9a1c",
        "eks": "gpubox-hyperpod-3f9a1c",
        "hyperpod": "gpubox-hyperpod-3f9a1c",
        "bucket": "sagemaker-gpubox-hyperpod-3f9a1c",
        "node_role": "gpubox-hyperpod-3f9a1c-node",
    }


def test_shipped_template_is_private():
    assert private_problems(TEMPLATE) == []


def test_template_names_are_the_ids():
    text = BODY
    assert "gpubox-test-hp-" not in text and "${Id}" in text and "Run:" not in text


def test_the_id_pattern_is_the_deployment_ids():
    from gpubox import ids

    assert TEMPLATE["Parameters"]["Id"]["AllowedPattern"] == ids.ID_RE.pattern.removeprefix("^").removesuffix("\\Z")


# --- M4d Task 2: the cluster spec --------------------------------------------------------------------------------


def test_hp_group_parses():
    assert spec.hp_group("ml.m5.xlarge:2") == ("ml.m5.xlarge", 2)
    assert spec.hp_group("ml.g5.xlarge") == ("ml.g5.xlarge", 1)
    assert spec.hp_group("ml.g5.xlarge:64") == ("ml.g5.xlarge", 64)  # no cap: the account's quotas bound it


@pytest.mark.parametrize("text", ["ml.nope.xlarge:1", "ml.m5.xlarge:0", "ml.m5.xlarge:-1", "ml.m5.xlarge:x"])
def test_bad_hp_groups(text):
    from gpubox.errors import UsageError

    with pytest.raises(UsageError, match="--hyperpod"):
        spec.hp_group(text)


def test_bad_hyperpod_flags():
    from gpubox.errors import UsageError

    with pytest.raises(UsageError, match="--task-governance"):
        spec.doc_of("c", "us-east-1", True, [], True)
    with pytest.raises(UsageError, match="--hyperpod"):
        spec.doc_of("c", "us-east-1", False, [("ml.g5.xlarge", 1), ("ml.g5.xlarge", 2)], False)


def test_groups_are_named_by_type():
    doc = spec.doc_of("c", "us-east-1", False, [("ml.g5.xlarge", 1)], False)
    assert spec.groups_of(doc) == [("ml-g5-xlarge", "ml.g5.xlarge", 1)]
    assert spec.group_name("ml.m5.xlarge") == "ml-m5-xlarge"


def test_gpu_groups_are_the_hyperpod_groups_with_gpus():
    doc = spec.doc_of("c", "us-east-1", False, [("ml.m5.xlarge", 2), ("ml.g5.xlarge", 1)], False)
    assert spec.gpu_groups(doc) == [("ml.g5.xlarge", 1)]


def test_any_region_aws_offers_eks_in_is_kept_and_others_are_refused_with_awss_reason():
    for region in ("us-west-2", "eu-central-1", "ap-southeast-4"):
        assert spec.doc_of("c", region, True, [], False)["region"] == region
    with pytest.raises(GpuboxError) as e:
        spec.doc_of("c", "mars-north-1", True, [], False)
    assert e.value.code == "region-unsupported" and "isn't a commercial AWS region" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        spec.doc_of("c", "", True, [], False)
    assert e.value.code == "no-region"


def test_the_zones_eks_cant_use_are_the_eks_guides_in_every_region():
    assert frozenset({"use1-az3", "usw1-az2", "cac1-az3"}) == spec.EKS_UNSUPPORTED_ZONES
    zones = {"us-west-1a": "usw1-az1", "us-west-1b": "usw1-az2", "us-west-1c": "usw1-az3"}
    every = {z: {"t3.nano"} for z in zones}
    assert spec.cluster_zones(zones, every, ("t3.nano",)) == ["us-west-1a", "us-west-1c"]  # not usw1-az2
    ca = {
        "ca-central-1a": "cac1-az1",
        "ca-central-1b": "cac1-az2",
        "ca-central-1d": "cac1-az4",
        "ca-central-1c": "cac1-az3",
    }
    assert spec.cluster_zones(ca, {z: {"t3.nano"} for z in ca}, ("t3.nano",)) == [
        "ca-central-1a",
        "ca-central-1b",
        "ca-central-1d",
    ]


def _cache(home, region: str, doc: dict) -> None:
    """A region's Price List read as allowlist.ensure_rates writes it (a real file in the test's HOME)."""
    path = home / ".gpubox" / "cache" / "rates"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{region}.json").write_text(json.dumps(doc))


FIXED = {
    k: {"usd": v, "as_of": "2026-10-29"}
    for k, v in {
        "eks": 0.1,
        "nat": 0.048,
        "eip": 0.005,
        "nat-gb": 0.048,
        "cache": 0.103,
        "ecpu": 0.0025,
        "t3.nano": 0.0057,
    }.items()
}


def test_a_cluster_in_another_region_bills_at_its_price_list_rates(gpubox_home):
    doc = spec.doc_of("c", "eu-west-1", True, [("ml.g5.xlarge", 1)], False)
    with pytest.raises(GpuboxError) as e:  # nothing read on this machine for it yet
        spec.price_of(doc)
    assert e.value.code == "hyperpod-not-in-region"  # no HyperPod rate at all there
    _cache(
        gpubox_home,
        "eu-west-1",
        {"as_of": "2026-10-29", "cluster": {"ml.g5.xlarge": {"usd": 1.57, "as_of": "2026-10-29"}}},
    )
    with pytest.raises(GpuboxError) as e:
        spec.price_of(doc)
    assert e.value.code == "rates-unknown" and "eks, t3.nano, nat, eip, cache, nat-gb, ecpu" in e.value.cause
    _cache(
        gpubox_home,
        "eu-west-1",
        {"as_of": "2026-10-29", "fixed": FIXED, "cluster": {"ml.g5.xlarge": {"usd": 1.57, "as_of": "2026-10-29"}}},
    )
    lines, total = spec.rate_lines(doc)
    assert {x["what"]: x["usd_per_hour"] for x in lines}["EKS control plane"] == 0.1
    assert total == pytest.approx(
        1.57 + 0.1 + 3 * (0.048 + 0.005) + 0.0057 + 0.103 + 0.10
    )  # operator-node: the estimate
    price = spec.price_of(doc)
    assert (
        price["source"] == "AWS Price List eu-west-1 rates, every part of the cluster"
        and price["as_of"] == "2026-10-26"
    )
    assert "EKS control plane $0.10; " in price["parts"] and price["parts"].count(" $") == len(lines)  # trial 15
    with pytest.raises(GpuboxError) as e:  # a type HyperPod doesn't offer there
        spec.price_of(spec.doc_of("c", "eu-west-1", True, [("ml.m5.xlarge", 1)], False))
    assert e.value.code == "bad-config" and "no HyperPod rate for ml.m5.xlarge in eu-west-1" in e.value.cause
    card = spec.card_lines(
        {"command": "deploy", "deployment": "c-000000", "requests": [{"kind": "cluster-spec", "request": doc}]}
    )
    assert spec.card_nat_data(spec.fixed_rates("eu-west-1")) in card and "$0.048/GB" in spec.card_nat_data(
        spec.fixed_rates("eu-west-1")
    )
    assert "$0.103/h for its reserved floor (1 GB, 1,000 ECPU/s), $0.0025 per million" in spec.card_cache(
        spec.fixed_rates("eu-west-1")
    )
    assert spec.fixed_rates("us-east-1") is spec.FIXED_RATES


def test_spec_round_trips(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    doc = spec.doc_of("c", "us-east-1", True, [("ml.g5.xlarge", 1)], True)
    assert doc == {
        "v": 2,
        "name": "c",
        "region": "us-east-1",
        "gpu": True,
        "hyperpod": [["ml.g5.xlarge", 1]],
        "task_governance": True,
        "vpc": None,
        "zones": None,
    }
    spec.save("cluster-3f9a1c", doc)
    assert spec.load("cluster-3f9a1c") == doc
    old = {k: v for k, v in doc.items() if k != "vpc"}  # a cluster.json from before --vpc reads as gpubox's own VPC
    spec.save("cluster-3f9a1c", old, approved=True)
    assert spec.load("cluster-3f9a1c") == doc
    assert (tmp_path / ".gpubox/deployments/cluster-3f9a1c/cluster.json").stat().st_mode & 0o777 == 0o600
    # a cluster.json from the cap's days (human 2026-10-28: no cap): its gpu {"max"} or {"types", "max"} is simply on
    for gpu in ({"max": 4}, {"types": ["g6"], "max": 2}):
        spec.save("cluster-3f9a1c", {**doc, "gpu": gpu}, approved=True)
        assert spec.load("cluster-3f9a1c")["gpu"] is True
    spec.save("cluster-3f9a1c", {**doc, "gpu": None}, approved=True)
    assert spec.load("cluster-3f9a1c")["gpu"] is False


def test_v1_spec_refused(tmp_path, monkeypatch):
    from gpubox import state
    from gpubox.errors import GpuboxError

    monkeypatch.setenv("HOME", str(tmp_path))
    p = state.cluster_spec_path("cluster-3f9a1c")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        '{"v":1,"name":"hyperpod","region":"us-east-1","cpu":["ml.m5.xlarge",2],"gpu":null,"task_governance":false}'
    )
    with pytest.raises(GpuboxError, match="bad-config") as e:
        spec.load("cluster-3f9a1c")
    assert e.value.fix == "gpubox cluster delete -d cluster-3f9a1c, then gpubox cluster create again"


def test_log_retention_days_is_a_cloudwatch_value_and_kept_only_when_not_the_default():
    assert "log_retention_days" not in spec.doc_of("c", "us-east-1", True, [], False)
    assert spec.doc_of("c", "us-east-1", True, [], False, log_retention_days=7)["log_retention_days"] == 7
    with pytest.raises(UsageError, match="--log-retention-days 8: CloudWatch keeps logs one of 1, 3"):
        spec.doc_of("c", "us-east-1", True, [], False, log_retention_days=8)
    saved = spec.doc_of("c", "us-east-1", True, [], False, log_retention_days=7)
    kw = {"no_gpu": False, "hyperpod": [], "task_governance": None, "region": None}
    assert spec.resumed(saved, **kw)["log_retention_days"] == 7
    assert spec.resumed(saved, **kw, log_retention_days=90)["log_retention_days"] == 90


def test_resumed_replaces_only_the_given_flags():
    saved = spec.doc_of("c", "us-east-1", True, [("ml.g5.xlarge", 1)], True)
    assert spec.resumed(saved, no_gpu=False, hyperpod=[], task_governance=None, region=None) == saved
    got = spec.resumed(saved, no_gpu=True, hyperpod=[("ml.m5.xlarge", 2)], task_governance=False, region="us-east-1")
    assert (got["gpu"], got["hyperpod"], got["task_governance"]) == (False, [["ml.m5.xlarge", 2]], False)
    # the GPU pools follow --no-gpu as a create's do: a resume without it turns them on
    assert spec.resumed(got, no_gpu=False, hyperpod=[], task_governance=None, region=None)["gpu"] is True


def test_missing_tools_needs_git_only_with_hyperpod():
    which = {"git": None}.get
    assert spec.missing_tools(which, hyperpod=True) == list(spec.TOOLS)
    assert "git" not in spec.missing_tools(which, hyperpod=False)


def test_a_missing_or_bad_spec_is_bad_config(tmp_path, monkeypatch):
    from gpubox import state
    from gpubox.errors import GpuboxError

    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(GpuboxError, match="bad-config"):
        spec.load("hyperpod-3f9a1c")
    state.cluster_spec_path("hyperpod-3f9a1c").write_text('{"v": 2, "name": "hyperpod"}')
    with pytest.raises(GpuboxError, match="bad-config"):
        spec.load("hyperpod-3f9a1c")


# --- M4d Task 5: ~/.gpubox/kubeconfig -----------------------------------------------------------------------------


def test_entries_merge_and_drop(tmp_path):
    p = tmp_path / "kubeconfig"
    a = spec.kubeconfig(
        arn="arn:aws:eks:us-east-1:123456789012:cluster/gpubox-a-111111",
        host="h",
        port=1,
        ca="Y2E=",
        profile="p",
        region="us-east-1",
    )
    b = spec.kubeconfig(
        arn="arn:aws:eks:us-east-1:123456789012:cluster/gpubox-b-222222",
        host="h",
        port=2,
        ca="Y2E=",
        profile="p",
        region="us-east-1",
    )
    spec.add_entry(p, a)
    spec.add_entry(p, b)
    spec.add_entry(p, a)
    doc = yaml.safe_load(p.read_text())
    assert len(doc["contexts"]) == len(doc["clusters"]) == len(doc["users"]) == 2
    assert "current-context" not in doc and p.stat().st_mode & 0o777 == 0o600
    spec.drop_entry(p, a["current-context"])
    assert [c["name"] for c in yaml.safe_load(p.read_text())["contexts"]] == [b["current-context"]]
    spec.drop_entry(tmp_path / "none", "x")  # no file: nothing to drop
    assert not (tmp_path / "none").exists()


def test_a_kubeconfig_rewrite_waits_for_the_directory_lock(tmp_path):
    """Audit 2026-11-17: the file holds one entry per cluster, so two cluster commands at once read-modify-write it.
    Each rewrite takes state.dir_lock on its directory, as the pending records do, and waits for the other's."""
    import threading
    import time

    from gpubox import state

    p = tmp_path / "kubeconfig"
    a, b = (
        spec.kubeconfig(
            arn=f"arn:aws:eks:us-east-1:123456789012:cluster/gpubox-{n}-111111",
            host="h",
            port=port,
            ca="Y2E=",
            profile="p",
            region="us-east-1",
        )
        for n, port in (("a", 1), ("b", 2))
    )
    spec.add_entry(p, a)
    for rewrite in (lambda: spec.add_entry(p, b), lambda: spec.drop_entry(p, a["current-context"])):
        before = p.read_text()
        with state.dir_lock(tmp_path):  # as another gpubox process holds it
            t = threading.Thread(target=rewrite)
            t.start()
            time.sleep(0.5)
            assert t.is_alive() and p.read_text() == before  # waiting on the lock, nothing written
        t.join(10)
        assert not t.is_alive() and p.read_text() != before
    assert [c["name"] for c in yaml.safe_load(p.read_text())["contexts"]] == [b["current-context"]]


def test_kube_env_puts_gpubox_first(tmp_path, monkeypatch):
    from gpubox import state
    from gpubox.targets.eks import kube

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("KUBECONFIG", raising=False)
    assert "KUBECONFIG" not in kube.kube_env()  # no file: kubectl's own default, unchanged
    spec.add_entry(
        state.kubeconfig_path(),
        spec.kubeconfig(
            arn="arn:aws:eks:us-east-1:123456789012:cluster/c", host="h", port=1, ca="", profile="p", region="us-east-1"
        ),
    )
    assert kube.kube_env()["KUBECONFIG"] == f"{tmp_path}/.gpubox/kubeconfig:{tmp_path}/.kube/config"
    monkeypatch.setenv("KUBECONFIG", "/a:/b")
    assert kube.kube_env()["KUBECONFIG"] == f"{tmp_path}/.gpubox/kubeconfig:/a:/b"
    assert not (tmp_path / ".kube").exists()  # never written


def test_the_tier_asks_the_product_for_its_cluster(tmp_path, monkeypatch):
    """M4d Task 11: the create the tier files (2 x ml.m5.2xlarge, the g5 only in the GPU session, task governance), and
    the cluster's deployment read from the test HOME's index."""
    import json

    monkeypatch.delenv("GPUBOX_TEST_CAPACITY_RESERVATION", raising=False)  # the .env's own, if any: tested apart
    f = _Down(tmp_path)
    assert f.create_args() == [
        "cluster",
        "create",
        "--name",
        "test-r1",
        "--no-gpu",
        "--hyperpod",
        "ml.m5.2xlarge:2",
        "--task-governance",
    ]
    f.gpu = True
    assert f.create_args()[7:9] == ["--hyperpod", "ml.p4d.24xlarge:1"]
    f.mig = "all-3g.20gb"  # test_mig.py's session (GPUBOX_TEST_HYPERPOD_MIG)
    assert f.create_args()[9:11] == ["--mig", "all-3g.20gb"]
    f.mig = ""
    f.hyperpod = False  # make test-cluster's plain Auto Mode cluster (M4e Task 11)
    assert f.create_args() == ["cluster", "create", "--name", "test-r1"]  # the GPU pools: on, no cap
    f.gpu = False
    assert f.create_args() == ["cluster", "create", "--name", "test-r1", "--no-gpu"]
    assert hf.ladder_role("r1") == "gpubox-test-r1-ladder"
    f.hyperpod, f.gpu, f.ladder = True, True, True  # the ladder's session: no g5 until add_gpu
    assert "ml.p4d.24xlarge:1" not in f.create_args() and not f.gpu_group
    f.gpu_added = True
    assert f.gpu_group
    f.g = type("G", (), {"home": tmp_path})()
    assert f._deployment() is None
    (tmp_path / ".gpubox").mkdir()
    (tmp_path / ".gpubox" / "index.json").write_text(
        json.dumps({"deployments": {"web-aaaaaa": {"target": "eks"}, "test-r1-0a1b2c": {"target": "cluster"}}})
    )
    assert f._deployment() == "test-r1-0a1b2c"
    assert hf.FRAME_RE.fullmatch("gpubox-test-0a1b2c3d-0a1b2c") and not hf.FRAME_RE.fullmatch("gpubox-test-perf-0a1b2c")


def test_the_gpu_watchdog_drops_only_the_runs_own_gpu_group():
    """Review item 11: the detached GPU watchdog deletes group `gpu` of the run's own cluster only (name plus both tags,
    the reaper's frame_owned), and only when the group is still there."""
    tags = {"gpubox:app": "test-r1", "gpubox:deployment": "test-r1-0a1b2c"}
    cpu, gpu = "ml-m5-xlarge", hf.GPU_GROUP
    found = [
        ("gpubox-test-r1-0a1b2c", tags, [cpu, gpu]),
        ("gpubox-test-r1-0a1b2c", tags, [cpu]),  # dropped already
        ("gpubox-test-r1-ffffff", tags, [cpu, gpu]),  # name and tags disagree
        ("team-prod", tags, [gpu]),
    ]
    assert hf.gpu_drop_targets(found) == ["gpubox-test-r1-0a1b2c"]


def test_a_second_reaper_on_the_run_waits_for_the_first(tmp_path):
    """Review item 11: the watchdog's reaper and Frame.down's never run at once on one run (a per-run lock): the
    second waits, then finds nothing left."""
    import fcntl

    from tests.reaper import reap

    with reap.run_lock(tmp_path, "r1"), (tmp_path / "reap-r1.lock").open("a") as other, pytest.raises(BlockingIOError):
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with (tmp_path / "reap-r1.lock").open("a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # released once the first is done


# --- M4e Task 5: EC2 rates and the card's money -------------------------------------------------------------------


def test_rate_lines_default_cluster():
    doc = spec.doc_of("c", "us-east-1", True, [], False)
    lines, total = spec.rate_lines(doc)
    assert [x["what"] for x in lines] == [
        "EKS control plane",
        "3 NAT gateways (1 per AZ), each with its Elastic IP",
        "SSM instance t3.nano",
        "GCS cache (ElastiCache Serverless Valkey), its reserved floor",
        "an on-demand gpubox-cpu node for the KubeRay operator (Auto Mode picks it)",
    ]
    assert round(total, 4) == round(0.10 + 3 * (0.045 + 0.005) + 0.0052 + 0.0923 + 0.10, 4)
    two = spec.rate_lines({**doc, "zones": ["us-east-1a", "us-east-1b"]})[0]  # the plan's zones, where only two serve
    assert two[1]["what"].startswith("2 NAT gateways") and two[1]["count"] == 2
    vpc = spec.rate_lines({**doc, "vpc": {"id": "vpc-0123456789abcdef0", "subnets": None}})  # theirs: no NAT
    assert [x["what"] for x in vpc[0]][:2] == ["EKS control plane", "SSM instance t3.nano"]


def test_the_nat_line_says_why_the_plan_took_fewer_than_three_zones():
    """Trial 17: the cheap plan took 2 zones and did not say why. No reason with all three; else too few usable
    zones, or too few free Elastic IPs; the reason rides the cluster spec and its NAT line."""
    zones = {f"us-east-1{c}": f"use1-az{i}" for i, c in enumerate("abcd", 4)}
    types = ("t3.nano",)
    every = {z: {"t3.nano"} for z in zones}
    usable = spec.usable_zones(zones, every, types)
    assert len(usable) == 4
    assert spec.zones_why(spec.cluster_zones(zones, every, types, 9), usable, 9, "us-east-1") == ""
    two = spec.cluster_zones(zones, every, types, 2)
    assert len(two) == 2
    assert spec.zones_why(two, usable, 2, "us-east-1") == "Elastic IPs are short in us-east-1"
    few = spec.usable_zones(zones, {"us-east-1a": {"t3.nano"}, "us-east-1b": {"t3.nano"}}, types)
    assert (
        spec.zones_why(few, few, None, "us-east-1") == "only 2 zones in us-east-1 can run this cluster's instance types"
    )
    doc = spec.doc_of("c", "us-east-1", True, [], False, zones=two, zones_why="Elastic IPs are short in us-east-1")
    line = spec.rate_lines(doc)[0][1]["what"]
    assert line == (
        "2 NAT gateways (1 per AZ, only 2 zones: Elastic IPs are short in us-east-1), each with its Elastic IP"
    )
    assert "zones_why" not in spec.doc_of("c", "us-east-1", True, [], False, zones=usable[:3])


def test_card_lines_say_what_bills():
    p = {
        "command": "deploy",
        "deployment": "cluster-3f9a1c",
        "requests": [{"kind": "cluster-spec", "request": spec.doc_of("c", "us-east-1", True, [], False)}],
    }
    lines = spec.card_lines(p)
    assert lines[0].startswith(
        "bills until gpubox cluster delete -d cluster-3f9a1c, whether or not anything runs on it: about $0.45/h"
    )
    assert spec.CARD_NAT_DATA in lines and spec.CARD_PRIVATE in lines and spec.CARD_POOLS in lines
    assert (
        spec.CARD_CACHE in lines
        and "$0.0923/h for its reserved floor (1 GB, 1,000 ECPU/s), $0.0023 per million ECPUs above it"
        in spec.CARD_CACHE
    )
    assert spec.CARD_GPU_POOLS in lines and "$/h" not in spec.CARD_GPU_POOLS  # no cap, so no ceiling to price
    assert spec.CARD_GPU_POOLS == (
        "GPU pools gpubox-gpu and gpubox-gpu-mixed (any g or p type): $0 until a "
        "GPU worker runs, then each node launched bills its EC2 rate plus Auto Mode's fee; "
        "no cap: your account's EC2 quotas bound them"
    )
    assert any("Auto Mode adds 12% to each node's EC2 rate" in x for x in lines)
    assert spec.CARD_FETCH_AUTO in lines and spec.CARD_TIME in lines
    hp = {
        **p,
        "requests": [
            {"kind": "cluster-spec", "request": spec.doc_of("c", "us-east-1", False, [("ml.g5.xlarge", 1)], False)}
        ],
    }
    lines = spec.card_lines(hp)
    assert "HyperPod group ml-g5-xlarge: 1 x ml.g5.xlarge: $1.408/h" in lines and spec.CARD_FETCH in lines
    assert spec.CARD_TIME_HYPERPOD in lines and not any(x.startswith("GPU pool") for x in lines)


# --- M4e Task 6: the plan's requests, quotas and the GPU NodePool ------------------------------------------------

DEFAULT = spec.doc_of("c", "us-east-1", True, [], False)
HP = spec.doc_of("c", "us-east-1", True, [("ml.g5.xlarge", 1)], False)


def test_default_cluster_requests_no_hyperpod_parts():
    reqs = spec.requests_for("cluster-3f9a1c", DEFAULT, {}, bucket="b", body=BODY)
    assert [r["kind"] for r in reqs] == [
        "stack",
        "configmap",
        *["priority-class"] * 2,
        *["daemonset"] * 2,  # the EFA and GPU device plugins: no node matches them until a multi-node deploy
        *["nodepool"] * 4,
        "helm-release",
        "eks-addon",
        "kubeconfig-entry",
        "cluster-spec",
    ]
    assert [r["name"] for r in reqs if r["kind"] == "daemonset"] == [
        "aws-efa-k8s-device-plugin",
        "nvidia-device-plugin",
    ]
    assert reqs[10]["request"]["images"] == [f"quay.io/kuberay/operator:v1.7.0@{spec.IMAGE_DIGESTS[spec.OPERATOR]}"]
    dep = "cluster-3f9a1c"
    assert reqs[6:10] == [
        {"kind": "nodepool", "name": name, "action": "create", "request": request}
        for name, request in (
            ("gpubox-cpu", spec.cpu_nodepool(dep)),
            ("gpubox-cpu-mixed", spec.cpu_nodepool(dep, mixed=True)),
            ("gpubox-gpu", spec.gpu_nodepool(dep)),
            ("gpubox-gpu-mixed", spec.gpu_nodepool(dep, mixed=True)),
        )
    ]
    assert reqs[10]["request"]["values"] == spec.KUBERAY_VALUES
    assert reqs[1]["request"] == spec.NETWORK_POLICY_CONFIGMAP  # Auto Mode: EKS's network-policy controller on
    no_pool = spec.requests_for("cluster-3f9a1c", {**DEFAULT, "gpu": False}, {}, bucket="b", body=BODY)
    assert [r["name"] for r in no_pool if r["kind"] == "nodepool"] == ["gpubox-cpu", "gpubox-cpu-mixed"]


def test_hyperpod_adds_its_parts_in_order():
    reqs = spec.requests_for("cluster-3f9a1c", {**HP, "task_governance": True}, {}, bucket="b", body=BODY)
    assert [r["kind"] for r in reqs] == [
        "stack",
        "lifecycle-script",
        *["eks-addon"] * 4,
        "helm-release",
        "hyperpod-cluster",
        "eks-addon",
        *["priority-class"] * 2,
        *["nodepool"] * 4,
        "helm-release",
        "eks-addon",
        "eks-addon",
        "kubeconfig-entry",
        "cluster-spec",
    ]
    assert reqs[2]["request"]["configurationValues"] == '{"enableNetworkPolicy": "true"}'  # vpc-cni
    assert "configurationValues" not in reqs[3]["request"]  # kube-proxy takes its own defaults
    # CoreDNS: measured 2026-11-18, both replicas on the one Auto Mode system node, because it tolerated nothing else
    dns = json.loads(reqs[4]["request"]["configurationValues"])
    assert {t.get("key") for t in dns["tolerations"]} == {
        "CriticalAddonsOnly",
        "node-role.kubernetes.io/control-plane",
        spec.POOL_TAINT,  # the CPU pool only: a stop takes a deployment's GPU nodes away
    }
    assert [t["value"] for t in dns["tolerations"] if t["key"] == spec.POOL_TAINT] == ["cpu"]
    (sp,) = dns["topologySpreadConstraints"]
    assert (sp["topologyKey"], sp["maxSkew"]) == ("kubernetes.io/hostname", 1)
    # never DoNotSchedule: one eligible node must still hold both replicas rather than leave one Pending
    assert sp["whenUnsatisfiable"] == "ScheduleAnyway"
    assert sp["labelSelector"] == {"matchLabels": {"k8s-app": "kube-dns"}}
    assert reqs[6]["request"]["chart"] == list(spec.HP_CHART)
    assert reqs[6]["request"]["images"] == [spec.pinned(spec.DEVICE_PLUGIN)]


def test_application_signals_discovery_is_asked_for_only_when_the_plan_read_finds_it_off(monkeypatch):
    """[eks] tracing's services need Application Signals on in the account (StartDiscovery, once per account and
    region): the plan asks for it, on its card, only when its read found the service-linked role missing; a read that
    found it, or none (a delete's plan), asks nothing. The card always says what tracing bills."""
    monkeypatch.delenv(spec.ADDONS_SWITCH, raising=False)
    off = spec.requests_for("cluster-3f9a1c", DEFAULT, {"app-signals": False}, bucket="b", body=BODY)
    asked = [r for r in off if r["kind"] == "app-signals"]
    assert asked == [
        {
            "kind": "app-signals",
            "name": "us-east-1",
            "action": "create",
            "request": {"api": "application-signals:StartDiscovery"},
        }
    ]
    kinds = [r["kind"] for r in off]
    assert kinds.index("app-signals") == kinds.index("eks-addon") + 1  # after the CloudWatch add-on
    for found in ({"app-signals": True}, {}):
        assert not [
            r
            for r in spec.requests_for("cluster-3f9a1c", DEFAULT, found, bucket="b", body=BODY)
            if r["kind"] == "app-signals"
        ]
    p = {"command": "deploy", "deployment": "cluster-3f9a1c", "requests": off}
    lines = spec.card_lines(p)
    assert spec.CARD_APP_SIGNALS in lines and spec.CARD_TRACING in lines
    assert "gpubox cluster delete never turns it off (it is account-wide)" in spec.CARD_APP_SIGNALS
    assert "$1.50 per million requests" in spec.CARD_TRACING and "$5 per million traces" in spec.CARD_TRACING
    on = spec.card_lines({**p, "requests": [r for r in off if r["kind"] != "app-signals"]})
    assert spec.CARD_APP_SIGNALS not in on and spec.CARD_TRACING in on


def test_priority_classes_never_preempt_and_the_head_ranks_first():
    head, worker = spec.priority_classes("cluster-3f9a1c")
    assert (head["metadata"]["name"], head["value"], worker["metadata"]["name"], worker["value"]) == (
        "gpubox-head",
        200000,
        "gpubox-worker",
        50000,
    )
    for pc in (head, worker):
        assert (pc["apiVersion"], pc["kind"]) == ("scheduling.k8s.io/v1", "PriorityClass")
        assert (pc["preemptionPolicy"], pc["globalDefault"]) == ("Never", False)
        assert pc["metadata"]["labels"]["app.kubernetes.io/managed-by"] == "gpubox"


def test_gpu_nodepool_shape():
    np = spec.gpu_nodepool("cluster-3f9a1c")
    t = np["spec"]["template"]["spec"]
    assert np["apiVersion"] == "karpenter.sh/v1" and np["kind"] == "NodePool"
    # no limits (human 2026-10-28: "don't do gpu cap. it is up to the account to do that")
    assert np["metadata"]["name"] == "gpubox-gpu" and "limits" not in np["spec"]
    assert t["taints"] == [
        {"key": "nvidia.com/gpu", "effect": "NoSchedule"},
        {"key": "gpubox/pool", "value": "gpu", "effect": "NoSchedule"},
    ]
    assert t["nodeClassRef"] == {"group": "eks.amazonaws.com", "kind": "NodeClass", "name": "default"}
    assert {"key": "karpenter.sh/capacity-type", "operator": "In", "values": ["on-demand"]} in t["requirements"]
    assert {"key": "kubernetes.io/arch", "operator": "In", "values": ["amd64", "arm64"]} in t["requirements"]
    assert t["terminationGracePeriod"] == "1h"
    # the g and p categories (human 2026-10-29): the app's node_selector or requests pick the node
    assert t["requirements"][2:] == [
        {"key": "eks.amazonaws.com/instance-category", "operator": "In", "values": ["g", "p"]}
    ]
    assert np["spec"]["disruption"] == {"consolidationPolicy": "WhenEmpty", "consolidateAfter": "5m"}
    assert np["metadata"]["labels"]["gpubox/deployment"] == "cluster-3f9a1c" and "expireAfter" not in t
    # gpubox-gpu-mixed: the same pool but spot or on-demand, no limits either, the kind's taints (the selector picks it)
    mixed = spec.gpu_nodepool("cluster-3f9a1c", mixed=True)
    assert mixed["metadata"]["name"] == "gpubox-gpu-mixed" and "limits" not in mixed["spec"]
    m = mixed["spec"]["template"]["spec"]
    assert m["taints"] == t["taints"] and mixed["spec"]["disruption"] == np["spec"]["disruption"]
    assert [r for r in m["requirements"] if r["key"] != "karpenter.sh/capacity-type"] == [
        r for r in t["requirements"] if r["key"] != "karpenter.sh/capacity-type"
    ]
    assert {"key": "karpenter.sh/capacity-type", "operator": "In", "values": ["on-demand", "spot"]} in m["requirements"]


def test_quotas_follow_the_pool_and_groups():
    g, p = "Running On-Demand G and VT instances", "Running On-Demand P instances"
    assert spec.quota_names(DEFAULT) == [g, p]  # the catalog's NVIDIA families start with g or p
    assert spec.quota_names({**DEFAULT, "gpu": False}) == []
    assert spec.quota_names(HP) == [g, p, "ml.g5.xlarge for cluster usage", spec.TOTAL_QUOTA]


def test_quota_checks_ask_the_smallest_pool_node_in_vcpus():
    rows = spec.pool_rows()
    g, p = (min(r.vcpu for n, r in rows.items() if n[0] == x) for x in "gp")
    quotas = {
        "Running On-Demand G and VT instances": ("L-DB2E81BA", 0.0),
        "Running On-Demand P instances": ("L-417A185B", 0.0),
    }
    gq, pq = spec.quota_checks(DEFAULT, quotas, "us-east-1")
    assert (gq["ok"], gq["needed"], pq["ok"], pq["needed"]) == (False, g, False, p) and "/services/ec2/" in gq[
        "request_url"
    ]
    assert g == 4  # g4dn.xlarge: the cheapest g node
    (ok,) = spec.quota_checks(DEFAULT, {"Running On-Demand G and VT instances": ("L-DB2E81BA", 64.0)}, "us-east-1")
    assert ok["ok"] is True  # an unread quota (P here) is left out


def test_a_new_stack_needs_an_elastic_ip_per_zone():
    """test-stack 2026-10-28: 3 of the region's 5 Elastic IPs were in use elsewhere, and 3 NATs need 3 more."""
    eip = {spec.EIP_QUOTA: ("L-0263D0A3", 5.0)}
    doc = {**DEFAULT, "gpu": False, "zones": ["us-east-1a", "us-east-1b", "us-east-1c"]}
    (short,) = spec.quota_checks(doc, eip, "us-east-1", eips_used=3)
    assert (short["ok"], short["needed"], short["available"], short["raise_to"]) == (False, 3, 2, 6)
    assert "/services/ec2/quotas/L-0263D0A3" in short["request_url"]
    assert spec.quota_checks(doc, eip, "us-east-1", eips_used=2)[0]["ok"] is True
    assert spec.quota_checks(doc, eip, "us-east-1") == []  # the stack exists: its NATs have their IPs
    assert spec.quota_checks({**doc, "vpc": {"id": "vpc-1"}}, eip, "us-east-1", eips_used=3) == []  # --vpc: no NAT


def test_the_zones_fit_the_elastic_ips_left():
    zones = {f"us-east-1{c}": f"use1-az{n}" for c, n in zip("abcd", (1, 2, 4, 5), strict=True)}
    offered = {z: {"m5.xlarge"} for z in zones}
    take = [spec.cluster_zones(zones, offered, ("m5.xlarge",), free) for free in (None, 9, 3, 2, 1, 0)]
    assert [len(z) for z in take] == [3, 3, 3, 2, 2, 2]  # under two left: still two, and the quota check refuses


def test_hyperpod_and_auto_mode_nodes_share_eks_s_cluster_group():
    """No FrameSg rule for EKS's cluster group: that group (EKS's own, not in the template) admits itself, Auto Mode's
    nodes and the control plane's ENIs carry it, and the HyperPod nodes carry it as their second group."""
    into_frame = [
        r["Properties"]
        for r in _of("AWS::EC2::SecurityGroupIngress").values()
        if r["Properties"]["GroupId"] == GROUP[FRAME_SG]
    ]
    assert [r["SourceSecurityGroupId"] for r in into_frame] == [GROUP[FRAME_SG]]  # itself alone
    assert TEMPLATE["Outputs"]["ClusterSg"] == {"Value": CLUSTER_SG} and CLUSTER_SG["Fn::GetAtt"][0] == EKS
    out = {"NodeRoleArn": "r", "FrameSg": "sg", "ClusterSg": "csg", "PrivateSubnets": "s1,s2,s3", "EksArn": "e"}
    doc = spec.doc_of("c", "us-east-1", False, [("ml.m5.xlarge", 1)], False)
    assert spec.create_cluster_request("c", doc, out)["VpcConfig"]["SecurityGroupIds"] == ["sg", "csg"]


# --- M4e Task 9: EKS plans on a gpubox cluster --------------------------------------------------------------------


def test_gpu_pool_excludes():
    doc = spec.doc_of("c", "us-east-1", True, [], False)
    for fits in (
        {"node.kubernetes.io/instance-type": "g6.xlarge"},
        {"node.kubernetes.io/instance-type": "g6.12xlarge"},  # 4 GPUs: no cap, the account's quotas bound it
        {"node.kubernetes.io/instance-type": "p4d.24xlarge"},
        {"eks.amazonaws.com/instance-family": "g6e"},
        {},
    ):  # {}: Karpenter picks the cheapest that fits
        assert spec.pool_excludes(doc, fits, 1) is None, fits
        assert spec.pool_excludes(doc, fits, 8) is None, fits
    assert spec.pool_excludes(doc, {}, 0) is None
    assert spec.pool_excludes(doc, {"node.kubernetes.io/instance-type": "ml.g5.xlarge"}, 1) is None  # a HyperPod group
    none = spec.pool_excludes({**doc, "gpu": False}, {"node.kubernetes.io/instance-type": "g6.xlarge"}, 1, dep="c-1")
    assert none is not None and "no GPU pool" in none["message"]
    assert "gpubox cluster create -d c-1 without --no-gpu" in none["message"]


def test_an_old_cluster_json_with_types_is_read_and_its_types_ignored():
    old = {**DEFAULT, "gpu": {"types": ["g6", "g6e"], "max": 2}}
    reqs = spec.requests_for("c", old, {}, bucket="b", body=BODY)
    assert [r["request"] for r in reqs if r["name"] == spec.POOL] == [spec.gpu_nodepool("c")]
    assert spec.zone_types(old) == ("t3.nano",)


def test_cluster_of_context(tmp_path, monkeypatch):
    from gpubox import state
    from gpubox.ledger import Ledger

    monkeypatch.setenv("HOME", str(tmp_path))
    arn = "arn:aws:eks:us-east-1:123456789012:cluster/gpubox-c-3f9a1c"
    state.put_deployment("c-3f9a1c", {"target": "cluster", "app": "c", "state": "ready"})
    state.put_deployment("gone-111111", {"target": "cluster", "app": "gone", "state": "deleted"})
    state.put_deployment("web-aaaaaa", {"target": "eks", "app": "web", "state": "serving"})
    led = Ledger(state.ledger_path("c-3f9a1c"))
    led.append(
        "header",
        deployment="c-3f9a1c",
        target="cluster",
        plan_hash="0" * 64,
        account="123456789012",
        region="us-east-1",
    )
    led.append("setting", key="eks_arn", value=arn)
    assert spec.cluster_of_context(state.load_index(), arn) == "c-3f9a1c"
    assert spec.cluster_of_context(state.load_index(), arn + "x") is None


def test_add_gpus_request_is_the_products_group_shape():
    out = {"NodeRoleArn": "r", "FrameSg": "sg", "ClusterSg": "csg", "PrivateSubnets": "s1,s2,s3", "EksArn": "e"}
    doc = spec.doc_of("test-r1", "us-east-1", False, [("ml.m5.xlarge", 2)], True)
    req = hf.gpu_group_request("test-r1-0a1b2c", doc, out)
    assert req["ClusterName"] == "gpubox-test-r1-0a1b2c" and set(req) == {"ClusterName", "InstanceGroups"}
    (g,) = req["InstanceGroups"]
    assert (g["InstanceGroupName"], g["InstanceType"], g["InstanceCount"]) == (hf.GPU_GROUP, "ml.p4d.24xlarge", 1)
    assert g["ExecutionRole"] == "r" and g["LifeCycleConfig"]["OnCreate"] == "on_create.sh"


def test_the_observability_parts_come_only_with_hyperpod_and_stay_private():
    """M4e (human 2026-10-27): the add-on's Prometheus workspace and its Pod Identity role exist only when the
    Observability parameter is "true" (a --hyperpod create), and nothing of them is public (the remote write goes out
    through the NAT)."""
    assert TEMPLATE["Parameters"]["Observability"] == {
        "Type": "String",
        "AllowedValues": ["true", "false"],
        "Default": "false",
    }
    assert TEMPLATE["Conditions"]["Hp"] == {"Fn::Equals": [{"Ref": "Observability"}, "true"]}
    amp_id = _only("AWS::APS::Workspace")
    assert {k for k, r in RES.items() if r.get("Condition") == "Hp"} == {amp_id, _role("-obs")}
    assert {k for k, o in TEMPLATE["Outputs"].items() if o.get("Condition") == "Hp"} == {
        "AmpWorkspaceArn",
        "AmpEndpoint",
        "ObservabilityRoleArn",
    }
    amp = RES[amp_id]
    assert amp["Properties"]["Alias"] == {"Fn::Sub": FRAME}
    assert not _of("AWS::Grafana::Workspace")  # its URL is internet-reachable: no Grafana
    role = RES[_role("-obs")]["Properties"]
    (st,) = role["AssumeRolePolicyDocument"]["Statement"]
    assert st["Principal"] == {"Service": "pods.eks.amazonaws.com"}
    assert st["Condition"]["StringEquals"] == {
        "aws:RequestTag/eks-cluster-arn": {"Fn::GetAtt": [EKS, "Arn"]},
        "aws:RequestTag/kubernetes-service-account": spec.OBSERVABILITY_SA,
    }
    assert st["Action"] == ["sts:AssumeRole", "sts:TagSession"]
    assert _managed(role) == ["AmazonPrometheusRemoteWriteAccess", "CloudWatchAgentServerPolicy"]
    assert role["RoleName"] == {"Fn::Sub": "gpubox-${Id}-obs"}
    assert private_problems(TEMPLATE) == []


def test_the_cloudwatch_parts_are_in_every_stack_and_its_log_groups_outlive_the_cluster():
    """Human 2026-10-27 (the maintainer's production setup): the agent's role trusts Pod Identity for this cluster's
    amazon-cloudwatch/cloudwatch-agent alone, its association is the stack's (so it exists before the add-on), and the
    stack owns the add-on's log groups with their retention; the EKS cluster depends on them, so a delete takes them
    after it. The --vpc variant keeps them all."""
    role = RES[_role("-cw")]
    assert "Condition" not in role and role["Properties"]["RoleName"] == {"Fn::Sub": "gpubox-${Id}-cw"}
    (st,) = role["Properties"]["AssumeRolePolicyDocument"]["Statement"]
    assert st["Principal"] == {"Service": "pods.eks.amazonaws.com"} and st["Action"] == [
        "sts:AssumeRole",
        "sts:TagSession",
    ]
    assert st["Condition"]["StringEquals"] == {
        "aws:RequestTag/eks-cluster-arn": {"Fn::GetAtt": [EKS, "Arn"]},
        "aws:RequestTag/kubernetes-namespace": "amazon-cloudwatch",
        "aws:RequestTag/kubernetes-service-account": "cloudwatch-agent",
    }
    assert _managed(role["Properties"]) == ["CloudWatchAgentServerPolicy"]
    assoc = _only("AWS::EKS::PodIdentityAssociation")
    assert RES[assoc]["Properties"] == {
        "ClusterName": {"Ref": EKS},
        "Namespace": "amazon-cloudwatch",
        "ServiceAccount": "cloudwatch-agent",
        "RoleArn": {"Fn::GetAtt": [_role("-cw"), "Arn"]},
    }
    cw = _of("AWS::Logs::LogGroup")
    groups = {g["Properties"]["LogGroupName"]["Fn::Sub"]: g["Properties"]["RetentionInDays"] for g in cw.values()}
    assert groups == {
        g.replace("gpubox-x", FRAME): days
        for g, days in zip(spec.cw_log_groups("gpubox-x"), (30, 30, 30, 30), strict=True)
    }
    assert set(cw) <= set(RES[EKS]["DependsOn"])
    vpc = yaml.safe_load(VPC_BODY)["Resources"]
    assert {vpc[k]["Properties"]["RetentionInDays"] for k in cw} == {7}  # --log-retention-days 7
    assert {_role("-cw"), assoc, *cw} <= set(vpc) and set(cw) <= set(vpc[EKS]["DependsOn"])
    assert private_problems(TEMPLATE) == []


# --- the NAT network change: --vpc, the pools, the operator's values --------------------------------------------------

VPC = {"id": "vpc-0123456789abcdef0", "subnets": None}
NAT = {"DestinationCidrBlock": "0.0.0.0/0", "NatGatewayId": "nat-0123456789abcdef0"}


def _subnet(ident: str, zone: str, free: int = 4000, public: bool = False) -> dict:
    return {"SubnetId": ident, "AvailabilityZone": zone, "AvailableIpAddressCount": free, "MapPublicIpOnLaunch": public}


def _pick(subnets, tables, *, vpc=VPC, attrs=None, offered=None, zone_ids=None):
    return spec.vpc_subnets(
        vpc,
        attrs or {"enableDnsSupport": True, "enableDnsHostnames": True},
        subnets,
        tables,
        zone_ids or {"us-east-1a": "use1-az1", "us-east-1b": "use1-az2", "us-east-1c": "use1-az3"},
        offered or {z: {"g6.xlarge", "t3.nano"} for z in ("us-east-1a", "us-east-1b")},
        ("g6.xlarge", "t3.nano"),
    )


def test_vpc_subnets_picks_a_private_subnet_per_zone_in_two_zones_or_more():
    from gpubox.errors import UsageError

    main = {"Associations": [{"Main": True}], "Routes": [NAT]}
    pub = {
        "Associations": [{"SubnetId": "subnet-pub"}],
        "Routes": [{"DestinationCidrBlock": "0.0.0.0/0", "GatewayId": "igw-0123456789abcdef0"}],
    }
    nat_b = {"Associations": [{"SubnetId": "subnet-b"}], "Routes": [NAT]}
    subnets = [
        _subnet("subnet-b", "us-east-1b"),
        _subnet("subnet-a", "us-east-1a"),
        _subnet("subnet-pub", "us-east-1a", public=True),
        _subnet("subnet-c", "us-east-1c"),
    ]
    both = {"subnet-a": "us-east-1a", "subnet-b": "us-east-1b"}
    assert _pick(subnets, [main, pub, nat_b]) == both  # c: a zone EKS can't use
    more = [*subnets, _subnet("subnet-a2", "us-east-1a")]  # one per zone: the first by ID
    assert _pick(more, [main]) == both
    with pytest.raises(UsageError, match="subnet-b is in a zone that offers no g6"):  # every subnet: every type
        _pick(
            subnets,
            [main],
            vpc={**VPC, "subnets": ["subnet-a", "subnet-b"]},
            offered={"us-east-1a": {"g6.xlarge", "t3.nano"}, "us-east-1b": {"t3.nano"}},
        )
    with pytest.raises(UsageError) as e:  # named, each reason given
        _pick(subnets, [main, pub, nat_b], vpc={**VPC, "subnets": ["subnet-pub", "subnet-gone"]})
    assert "subnet-gone isn't a subnet of" in str(e.value)
    assert "subnet-pub assigns public IPs on launch, routes 0.0.0.0/0 to an internet gateway" in str(e.value)
    with pytest.raises(UsageError, match="has 8 free IPs, under 32"):
        _pick(
            [_subnet("subnet-a", "us-east-1a", free=8), _subnet("subnet-b", "us-east-1b")],
            [main],
            vpc={**VPC, "subnets": ["subnet-a", "subnet-b"]},
        )
    with pytest.raises(
        UsageError, match=r"no private subnets .* in two zones .* subnet-x has no default route to a NAT"
    ):
        _pick(
            [_subnet("subnet-a", "us-east-1a"), _subnet("subnet-x", "us-east-1b")],
            [nat_b, {"Associations": [{"SubnetId": "subnet-a"}], "Routes": [NAT]}],
        )
    with pytest.raises(UsageError, match="enableDnsHostnames is off"):
        _pick(subnets, [main], attrs={"enableDnsSupport": True})
    assert _pick(subnets, [main], vpc={**VPC, "subnets": ["subnet-a", "subnet-b"]}) == both
    assert _pick(more, [main], vpc={**VPC, "subnets": ["subnet-a2", "subnet-a", "subnet-b"]}) == {
        "subnet-a2": "us-east-1a",
        **both,
    }  # named: all of them, in their order
    with pytest.raises(UsageError, match="in two zones"):  # named, but all in one zone
        _pick(more, [main], vpc={**VPC, "subnets": ["subnet-a2", "subnet-a"]})


def test_the_vpc_template_makes_no_network_and_stays_private():
    """--vpc's synth (the gpubox:vpc context): the person's VPC and subnets by ID, none of gpubox's network."""
    doc = spec.doc_of("c", "us-east-1", True, [], False, VPC_DOC["vpc"], VPC_DOC["zones"])
    t = yaml.safe_load(VPC_BODY)
    kinds = {r["Type"] for r in t["Resources"].values()}
    assert (
        not {
            k
            for k in kinds
            if k.startswith("AWS::EC2::")
            and k
            not in {
                "AWS::EC2::SecurityGroup",
                "AWS::EC2::SecurityGroupIngress",
                "AWS::EC2::SecurityGroupEgress",
                "AWS::EC2::Instance",
            }
        }
        and "AWS::EKS::Cluster" in kinds
    )
    # the one egress rule is EFA's, and it names the group itself: a rule with a CIDR here would be a way out
    assert [
        (r["Properties"]["IpProtocol"], "CidrIp" in r["Properties"])
        for r in t["Resources"].values()
        if r["Type"] == "AWS::EC2::SecurityGroupEgress"
    ] == [("-1", False)]
    assert all(d in t["Resources"] for r in t["Resources"].values() for d in r.get("DependsOn", []))
    assert set(t["Parameters"]) == set(TEMPLATE["Parameters"])  # nothing new to pass
    assert t["Resources"][FRAME_SG]["Properties"]["VpcId"] == VPC_DOC["vpc"]["id"]
    ssm = t["Resources"][SSM]["Properties"]
    assert (ssm["SubnetId"], ssm["AvailabilityZone"]) == ("subnet-0aaaaaaaaaaaaaaa1", "us-east-1a")
    assert t["Resources"][EKS]["Properties"]["ResourcesVpcConfig"]["SubnetIds"] == VPC_DOC["vpc"]["subnets"]
    assert t["Outputs"]["PrivateSubnets"] == {"Value": ",".join(VPC_DOC["vpc"]["subnets"])}
    assert private_problems(t) == [] and t["Description"].startswith("gpubox private EKS cluster in your VPC")
    (stack,) = [r for r in spec.requests_for("c-3f9a1c", doc, {}, body=VPC_BODY, bucket="b") if r["kind"] == "stack"]
    assert stack["request"]["Parameters"] == {"Id": "c-3f9a1c", "Bucket": "b", "Observability": "false"}
    import hashlib

    assert stack["request"]["TemplateSha256"] == hashlib.sha256(VPC_BODY.encode()).hexdigest()
    lines = spec.card_lines(
        {"command": "deploy", "deployment": "c-3f9a1c", "requests": [{"kind": "cluster-spec", "request": doc}]}
    )
    assert spec.vpc_card(doc["vpc"]) in lines and spec.CARD_PRIVATE not in lines and spec.CARD_NAT_DATA not in lines
    assert "never changes or deletes your VPC, subnets, NAT gateways or routes" in spec.vpc_card(doc["vpc"])


def test_the_cpu_pool_and_the_operators_values():
    np = spec.cpu_nodepool("cluster-3f9a1c")
    t = np["spec"]["template"]["spec"]
    assert np["metadata"]["name"] == "gpubox-cpu" and "limits" not in np["spec"]
    assert t["taints"] == [{"key": "gpubox/pool", "value": "cpu", "effect": "NoSchedule"}]
    assert {"key": "eks.amazonaws.com/instance-category", "operator": "In", "values": ["c", "m", "r"]} in t[
        "requirements"
    ]
    assert {"key": "eks.amazonaws.com/instance-generation", "operator": "Gt", "values": ["4"]} in t["requirements"]
    assert {"key": "karpenter.sh/capacity-type", "operator": "In", "values": ["on-demand"]} in t["requirements"]
    assert {"key": "kubernetes.io/arch", "operator": "In", "values": ["amd64", "arm64"]} in t["requirements"]
    assert np["spec"]["disruption"] == {"consolidationPolicy": "WhenEmptyOrUnderutilized", "consolidateAfter": "5m"}
    mixed = spec.cpu_nodepool("cluster-3f9a1c", mixed=True)  # gpubox-cpu-mixed: spot workers only, the same taint
    m = mixed["spec"]["template"]["spec"]
    assert mixed["metadata"]["name"] == "gpubox-cpu-mixed" and "limits" not in mixed["spec"]
    assert m["taints"] == t["taints"] and mixed["spec"]["disruption"] == np["spec"]["disruption"]
    assert {"key": "karpenter.sh/capacity-type", "operator": "In", "values": ["on-demand", "spot"]} in m["requirements"]
    assert len(m["requirements"]) == len(t["requirements"]) == 4
    assert spec.KUBERAY_VALUES == {
        "nodeSelector": {
            "karpenter.sh/nodepool": "gpubox-cpu",
            "karpenter.sh/capacity-type": "on-demand",
            "kubernetes.io/arch": "amd64",
        },
        "tolerations": [{"key": "gpubox/pool", "operator": "Equal", "value": "cpu", "effect": "NoSchedule"}],
        "priorityClassName": "gpubox-head",
        "annotations": {"karpenter.sh/do-not-disrupt": "true"},
    }


def test_the_prestep_in_a_persons_vpc_takes_only_its_own_groups_enis():
    seen, done = [], []
    resources = [{"ResourceType": "AWS::EC2::SecurityGroup", "PhysicalResourceId": "sg-1"}]

    def enis(by):
        seen.append(by)
        return [{"NetworkInterfaceId": "eni-1", "Status": "available"}]

    assert spec.stack_prestep(resources, lambda _c: [], enis, lambda *a: done.append(a), seen.append) == []
    assert seen == [[{"Name": "group-id", "Values": ["sg-1"]}]] and done == [("network-interface", "sg-1", "eni-1")]


def test_a_deleting_nat_gateway_is_not_left_over():
    arn = "arn:aws:ec2:us-east-1:123456789012:natgateway/nat-0123456789abcdef0"
    assert spec.describe_of(arn) == ("ec2", "natgateway", "nat-0123456789abcdef0")
    assert not spec.still_there(arn, {"State": "deleted"}) and spec.still_there(arn, {"State": "available"})
    eip = "arn:aws:ec2:us-east-1:123456789012:elastic-ip/eipalloc-0123456789abcdef0"
    assert spec.describe_of(eip)[:2] == ("ec2", "elastic-ip") and spec.still_there(eip, {})


def test_a_gpubox_made_eks_cluster_is_known_by_its_own_tags():
    tags = {"gpubox:app": "c", "gpubox:deployment": "c-3f9a1c"}
    assert spec.made_by_gpubox(tags, "gpubox-c-3f9a1c")
    assert not spec.made_by_gpubox(tags, "theirs") and not spec.made_by_gpubox({}, "gpubox-None")
    assert not spec.made_by_gpubox({"gpubox:deployment": "c-3f9a1c"}, "gpubox-c-3f9a1c")


def test_the_gcs_cache_is_private_and_reachable_only_from_the_clusters_groups():
    """M4g (human 2026-10-27/28: "GCS is necessary", "i use serverless elasticache", "we would need cdk to config gcs
    too"): Valkey Serverless in the private subnets (the person's with --vpc), its own group open on 6379-6380 only
    from EKS's cluster group and FrameSg, capped and with no floor; its endpoint is the stack's output."""
    cache = RES[CACHE]["Properties"]
    assert cache["Engine"] == "valkey" and cache["SubnetIds"] == [{"Ref": SUB[k]} for k in "ABC"]
    assert cache["SecurityGroupIds"] == [GROUP[CACHE_SG]] and cache["ServerlessCacheName"] == {"Fn::Sub": FRAME}
    assert cache["CacheUsageLimits"] == {
        "DataStorage": {"Minimum": 1, "Maximum": 5000, "Unit": "GB"},
        "ECPUPerSecond": {"Minimum": 1000, "Maximum": 15000000},
    }
    rules = [
        r["Properties"]
        for r in _of("AWS::EC2::SecurityGroupIngress").values()
        if r["Properties"]["GroupId"] == GROUP[CACHE_SG]
    ] + RES[CACHE_SG]["Properties"]["SecurityGroupIngress"]
    assert sorted(
        (r["IpProtocol"], r["FromPort"], r["ToPort"], json.dumps(r["SourceSecurityGroupId"])) for r in rules
    ) == sorted([("tcp", 6379, 6380, json.dumps(CLUSTER_SG)), ("tcp", 6379, 6380, json.dumps(GROUP[FRAME_SG]))])
    assert TEMPLATE["Outputs"]["CacheAddress"] == {"Value": {"Fn::GetAtt": [CACHE, "Endpoint.Address"]}}
    vpc = yaml.safe_load(VPC_BODY)["Resources"]
    assert vpc[CACHE]["Properties"]["SubnetIds"] == VPC_DOC["vpc"]["subnets"]
    assert vpc[CACHE_SG]["Properties"]["VpcId"] == VPC_DOC["vpc"]["id"]
    bad = copy.deepcopy(TEMPLATE)
    bad["Resources"][CACHE]["Properties"]["SubnetIds"] = [{"Ref": PUBLIC["A"]}]
    assert private_problems(bad) == [
        (f"{CACHE}: puts a AWS::ElastiCache::ServerlessCache in the NAT-only public subnet {PUBLIC['A']}")
    ]
    bad = copy.deepcopy(TEMPLATE)
    bad["Resources"][CACHE_SG]["Properties"]["SecurityGroupIngress"][0] = {"IpProtocol": "tcp", "CidrIp": "10.0.0.0/16"}
    assert private_problems(bad) == [
        (f"{CACHE_SG}: ingress from other than the stack's own security groups or its EKS cluster's")
    ]


def test_gcs_address_is_tls_from_the_stacks_outputs_and_a_deleting_cache_is_going():
    out = {"CacheAddress": "gpubox-c-3f9a1c-abc123.serverless.use1.cache.amazonaws.com", "CachePort": "6379"}
    assert spec.gcs_address(out) == "rediss://gpubox-c-3f9a1c-abc123.serverless.use1.cache.amazonaws.com:6379"
    assert spec.gcs_address({"EksName": "gpubox-c-3f9a1c"}) is None  # a stack from before the cache
    arn = "arn:aws:elasticache:us-east-1:123456789012:serverlesscache:gpubox-c-3f9a1c"
    assert spec.describe_of(arn) == ("elasticache", "serverlesscache", "gpubox-c-3f9a1c")
    assert not spec.still_there(arn, {"Status": "deleting"}) and spec.still_there(arn, {"Status": "available"})
    assert spec.left_over([{"ResourceARN": arn}]) == ["elasticache serverlesscache"]
