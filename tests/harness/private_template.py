"""The check that a cluster template keeps everything private, for the tests (moved from gpubox.targets.cluster.spec,
which never called it): each way the synthesized stack could make something public or reachable from outside the VPC."""

from __future__ import annotations

PRIVATE_BUCKET = dict.fromkeys(
    ("BlockPublicAcls", "BlockPublicPolicy", "IgnorePublicAcls", "RestrictPublicBuckets"), True
)


def _refs(node) -> set[str]:
    """Every resource a template node names by Ref or Fn::GetAtt (pure)."""
    if isinstance(node, list):
        return set().union(*map(_refs, node))
    if not isinstance(node, dict):
        return set()
    own = {node["Ref"]} if isinstance(node.get("Ref"), str) else set()
    if isinstance(at := node.get("Fn::GetAtt"), list) and at:
        own.add(at[0])
    return own.union(*map(_refs, node.values()))


def private_problems(template: dict) -> list[str]:
    """Each way the CloudFormation template could make something public or reachable from outside the VPC (pure). The
    one way out is a NAT gateway per AZ: the internet gateway's route only in the public subnets' tables, and those
    subnets hold nothing but NAT gateways (and their Elastic IPs); every other subnet assigns no public IP on launch."""
    found = []
    resources = template.get("Resources", {})
    sg_ingress = [(k, r["Properties"]) for k, r in resources.items() if r["Type"] == "AWS::EC2::SecurityGroupIngress"]
    props = {k: r.get("Properties") or {} for k, r in resources.items()}
    public_tables = {
        next(iter(_refs(p.get("RouteTableId"))), None)
        for k, p in props.items()
        if resources[k]["Type"] == "AWS::EC2::Route" and _to_igw(p.get("GatewayId"), resources)
    }
    public_subnets = {
        next(iter(_refs(p.get("SubnetId"))), None)
        for k, p in props.items()
        if resources[k]["Type"] == "AWS::EC2::SubnetRouteTableAssociation"
        and _refs(p.get("RouteTableId")) & public_tables
    } - {None}
    nat_ips = set().union(
        *(_refs(p.get("AllocationId")) for k, p in props.items() if resources[k]["Type"] == "AWS::EC2::NatGateway")
    )
    for k, r in resources.items():
        kind, p = r["Type"], props[k]
        if kind in {"AWS::EC2::EgressOnlyInternetGateway", "AWS::EC2::EIPAssociation"} or kind.startswith(
            ("AWS::ElasticLoadBalancingV2::", "AWS::ElasticLoadBalancing::")
        ):
            found.append(f"{k}: {kind}")
        if (
            kind == "AWS::EC2::VPCGatewayAttachment"
            and "InternetGatewayId" in p
            and not _to_igw(p["InternetGatewayId"], resources, own=True)
        ):
            found.append(f"{k}: attaches an internet gateway this template doesn't make")
        if kind == "AWS::EC2::EIP" and (k not in nat_ips or p.get("Domain") != "vpc" or "InstanceId" in p):
            found.append(f"{k}: an Elastic IP that isn't a NAT gateway's (Domain vpc, on no instance)")
        if kind in {
            "AWS::EC2::VPCPeeringConnection",
            "AWS::EC2::TransitGateway",
            "AWS::EC2::VPNGateway",
            "AWS::EC2::TransitGatewayAttachment",
            "AWS::EC2::TransitGatewayVpcAttachment",
            "AWS::EC2::VPNGatewayRoutePropagation",
            "AWS::EC2::CustomerGateway",
        }:
            found.append(f"{k}: {kind}, a way into the VPC from outside it")
        if kind == "AWS::EC2::Route" and (
            (_to_igw(p.get("GatewayId"), resources) and not _to_igw(p.get("GatewayId"), resources, own=True))
            or p.get("EgressOnlyInternetGatewayId")
            or p.get("TransitGatewayId")
            or p.get("VpcPeeringConnectionId")
        ):
            found.append(f"{k}: a route out of the VPC other than an internet gateway of its own or a NAT")
        if kind not in {"AWS::EC2::NatGateway", "AWS::EC2::SubnetRouteTableAssociation"} and (
            hit := _refs(p) & public_subnets
        ):
            found.append(f"{k}: puts a {kind} in the NAT-only public subnet {', '.join(sorted(hit))}")
        if kind == "AWS::S3::Bucket" and (
            p.get("AccessControl") not in {None, "Private", "BucketOwnerFullControl"}
            or p.get("PublicAccessBlockConfiguration") != PRIVATE_BUCKET
        ):
            found.append(f"{k}: an S3 bucket that isn't private (all four public access blocks on, no public ACL)")
        if kind == "AWS::EC2::Subnet" and k not in public_subnets and p.get("MapPublicIpOnLaunch") is not False:
            found.append(f"{k}: MapPublicIpOnLaunch isn't false")
        # public + private is eks-v2's default (human 2026-10-28); private access keeps the nodes' API calls in the VPC
        if kind == "AWS::EKS::Cluster" and (p.get("ResourcesVpcConfig") or {}).get("EndpointPrivateAccess") is not True:
            found.append(f"{k}: the EKS API has no private endpoint (EndpointPrivateAccess must be true)")
        if kind == "AWS::EC2::SecurityGroup":
            sg_ingress += [(k, rule) for rule in p.get("SecurityGroupIngress", [])]
        nics = p.get("NetworkInterfaces", []) + (p.get("LaunchTemplateData") or {}).get("NetworkInterfaces", [])
        if any(n.get("AssociatePublicIpAddress") for n in nics):
            found.append(f"{k}: a network interface with a public IP")
    # in-VPC sources only: a security group of this template, or the one EKS made for its own EKS cluster
    inside = [
        x
        for k, r in resources.items()
        if r["Type"] == "AWS::EC2::SecurityGroup"
        for x in ({"Ref": k}, {"Fn::GetAtt": [k, "GroupId"]})
    ]
    inside += [
        {"Fn::GetAtt": [k, "ClusterSecurityGroupId"]} for k, r in resources.items() if r["Type"] == "AWS::EKS::Cluster"
    ]
    for k, rule in sg_ingress:
        if rule.get("SourceSecurityGroupId") not in inside or "CidrIp" in rule or "CidrIpv6" in rule:
            found.append(f"{k}: ingress from other than the stack's own security groups or its EKS cluster's")
    return found


def _to_igw(target, resources: dict, *, own: bool = False) -> bool:
    """Whether a route's GatewayId is an internet gateway: a Ref to one in the template, or (not `own`) an igw- ID
    (pure)."""
    if isinstance(target, dict) and "Ref" in target:
        return (resources.get(target["Ref"]) or {}).get("Type") == "AWS::EC2::InternetGateway"
    return not own and isinstance(target, str) and target.startswith("igw-")
