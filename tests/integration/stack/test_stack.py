"""The cluster stack deployed alone (conftest.py), checked read-only against the live resources: what the template's unit
and jest checks say about its shape, true in AWS too."""

from __future__ import annotations

import json

import pytest
import yaml

from gpubox.config import LOG_RETENTION_DEFAULT
from gpubox.targets.cluster import spec
from tests.harness import hyperpod_frame as hf

pytestmark = pytest.mark.network  # the offline guard leaves this tier's AWS files alone
# One setting for all four groups (`--log-retention-days`, default LOG_RETENTION_DEFAULT): the per-group split
# this held (30/7/7/7) went when the flag did, and the stack gives every group the same value
RETENTION = dict.fromkeys(("application", "dataplane", "performance", "host"), LOG_RETENTION_DEFAULT)


def _private(stack) -> list[str]:
    return stack["outputs"]["PrivateSubnets"].split(",")


def test_every_output_is_there(stack):
    assert set(stack["outputs"]) == set(yaml.safe_load(stack["body"])["Outputs"])  # Observability "true": every one
    assert stack["outputs"]["EksName"] == stack["name"] and stack["outputs"]["VpcId"] in stack["phys"].values()


def _network(stack) -> tuple:
    """The stack's VPC as EC2 reports it: its subnets, available NAT gateways and each subnet's route table, by ID
    (ec2.Vpc names the network's logical IDs, so the stack's own resource list isn't read for them)."""
    ec2, vpc = stack["s"].client("ec2"), [{"Name": "vpc-id", "Values": [stack["outputs"]["VpcId"]]}]
    subnets = {s["SubnetId"]: s for s in ec2.describe_subnets(Filters=vpc)["Subnets"]}
    nats = {
        n["NatGatewayId"]: n
        for n in hf._count(ec2, "describe_nat_gateways", "NatGateways", Filter=vpc)
        if n["State"] == "available"
    }
    tables = {
        a["SubnetId"]: t
        for t in ec2.describe_route_tables(Filters=vpc)["RouteTables"]
        for a in t["Associations"]
        if a.get("SubnetId")
    }
    return subnets, nats, tables


def test_private_subnets_go_out_through_their_own_azs_nat(stack):
    private = _private(stack)
    subnets, nats, tables = _network(stack)
    # the plan's zones: ec2.Vpc's default three, or two when the Elastic IP quota has only two left (spec.cluster_zones)
    azs = len(stack["doc"]["zones"])
    assert azs in {2, 3} and len(subnets) == 2 * azs and len(nats) == azs and len(private) == azs
    assert len({subnets[n]["AvailabilityZone"] for n in private}) == azs
    assert not [n for n in private if subnets[n]["MapPublicIpOnLaunch"]]  # the public ones hold the NATs alone
    for n in private:
        table = tables[n]
        assert [a["SubnetId"] for a in table["Associations"]] == [n]
        out = [r for r in table["Routes"] if r.get("DestinationCidrBlock") == "0.0.0.0/0"]
        (nat,) = [nats[r["NatGatewayId"]] for r in out]
        assert not [r for r in table["Routes"] if str(r.get("GatewayId", "")).startswith("igw-")]
        assert nat["SubnetId"] not in private
        assert subnets[nat["SubnetId"]]["AvailabilityZone"] == subnets[n]["AvailabilityZone"]
    assert len({n["SubnetId"] for n in nats.values()}) == azs


def test_nat_subnets_hold_nat_gateways_only_and_no_other_public_ip(stack):
    ec2 = stack["s"].client("ec2")
    _, nats, tables = _network(stack)
    nat_subnets = {n["SubnetId"] for n in nats.values()}
    for s in nat_subnets:  # each NAT-only subnet's table: out through the internet gateway
        assert [r["GatewayId"][:4] for r in tables[s]["Routes"] if r.get("DestinationCidrBlock") == "0.0.0.0/0"] == [
            "igw-"
        ]
    enis = hf._count(
        ec2,
        "describe_network_interfaces",
        "NetworkInterfaces",
        Filters=[{"Name": "vpc-id", "Values": [stack["outputs"]["VpcId"]]}],
    )
    in_nat = [e for e in enis if e["SubnetId"] in nat_subnets]
    azs = len(stack["doc"]["zones"])
    assert len(in_nat) == azs and {e["InterfaceType"] for e in in_nat} == {"nat_gateway"}  # nothing else of ours there
    tag = [{"Name": "tag:gpubox:app", "Values": [stack["app"]]}]
    nat_ips = {a["PublicIp"] for a in ec2.describe_addresses(Filters=tag)["Addresses"]}
    public = {e["Association"]["PublicIp"] for e in enis if e.get("Association", {}).get("PublicIp")}
    assert len(nat_ips) == azs and public == nat_ips


def test_s3_gateway_has_aws_default_policy(stack):
    ec2 = stack["s"].client("ec2")
    _, _, tables = _network(stack)
    # the VPC holds other endpoints too (ElastiCache Serverless makes its own interface ones): the S3 gateway alone here
    (gw,) = ec2.describe_vpc_endpoints(
        Filters=[
            {"Name": "vpc-id", "Values": [stack["outputs"]["VpcId"]]},
            {"Name": "vpc-endpoint-type", "Values": ["Gateway"]},
        ]
    )["VpcEndpoints"]
    assert gw["VpcEndpointType"] == "Gateway" and {tables[n]["RouteTableId"] for n in _private(stack)} <= set(
        gw["RouteTableIds"]
    )
    (st,) = json.loads(gw["PolicyDocument"])["Statement"]  # what AWS sets when the template gives none: allow all
    assert (st["Effect"], st["Principal"], st["Action"], st["Resource"]) == ("Allow", "*", "*", "*")


def test_eks_api_public_and_private_and_auto_modes_built_in_pools(stack):
    c = stack["s"].client("eks").describe_cluster(name=stack["name"])["cluster"]
    vpc = c["resourcesVpcConfig"]
    assert (vpc["endpointPublicAccess"], vpc["endpointPrivateAccess"]) == (True, True)  # eks-v2's default
    assert vpc["subnetIds"] and set(vpc["subnetIds"]) == set(_private(stack))
    assert c["computeConfig"]["enabled"] is True and sorted(c["computeConfig"]["nodePools"]) == [
        "general-purpose",
        "system",
    ]


def test_log_groups_with_their_retention(stack):
    prefix = f"/aws/containerinsights/{stack['name']}/"
    groups = stack["s"].client("logs").describe_log_groups(logGroupNamePrefix=prefix)["logGroups"]
    assert {g["logGroupName"].removeprefix(prefix): g.get("retentionInDays") for g in groups} == RETENTION


def test_gcs_cache_is_available_in_the_private_subnets_and_open_only_to_the_clusters_groups(stack):
    out = stack["outputs"]
    (c,) = (
        stack["s"]
        .client("elasticache")
        .describe_serverless_caches(ServerlessCacheName=stack["name"])["ServerlessCaches"]
    )
    (cache_sg,) = c["SecurityGroupIds"]
    assert (c["Status"], c["Engine"]) == ("available", "valkey")
    assert set(c["SubnetIds"]) == set(_private(stack))
    assert spec.gcs_address(out) == f"rediss://{c['Endpoint']['Address']}:{c['Endpoint']['Port']}"
    limits = c["CacheUsageLimits"]
    assert (limits["DataStorage"], limits["ECPUPerSecond"]) == (
        {"Minimum": 1, "Maximum": 5000, "Unit": "GB"},
        {"Minimum": 1000, "Maximum": 15000000},
    )
    (sg,) = stack["s"].client("ec2").describe_security_groups(GroupIds=[cache_sg])["SecurityGroups"]
    rules = {
        (
            r["IpProtocol"],
            r["FromPort"],
            r["ToPort"],
            tuple(sorted(g["GroupId"] for g in r["UserIdGroupPairs"])),
            bool(r["IpRanges"] or r["Ipv6Ranges"] or r["PrefixListIds"]),
        )
        for r in sg["IpPermissions"]
    }
    assert sg["GroupName"] == f"{stack['name']}-cache"
    assert rules == {("tcp", 6379, 6380, tuple(sorted([out["ClusterSg"], out["FrameSg"]])), False)}
