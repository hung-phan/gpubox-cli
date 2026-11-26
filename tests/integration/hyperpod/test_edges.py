"""The paths a happy run never takes (M4e: `targets/cluster` to 95% from the real tier), on the session's one cluster,
either mode, after the rungs and before the GPU module adds the g5 group: a resumed `gpubox cluster create -d <id>`
on the ready cluster (every step finds its resource made: the ledger's records, the ECR repositories, the add-ons, the
HyperPod cluster, the charts, the NodePool, the forward reused), and a second `gpubox cluster tunnel` refused
`port-in-use` while the session's tunnel holds the port. The frame's teardown deletes twice and reads status after.
Evidence: docs/spikes/hp/frame.json ("edges")."""

from __future__ import annotations

import json

import pytest

from tests.integration.hyperpod.conftest import record

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def found():
    out: dict = {}
    yield out
    record("edges", out)


def test_a_resumed_create_on_the_ready_cluster_changes_nothing(frame, found):
    if frame.gpu_added:
        pytest.skip("the g5 group was added outside cluster.json: a resume is refused hyperpod-groups-changed")
    before = frame._settings()
    code, out = frame.g.pty("cluster", "create", "-d", str(frame.dep), timeout=3600)
    (frame.work / "resume.out").write_text(out, encoding="utf-8")
    assert code == 0, f"the resumed create exited {code} (its output: {frame.work / 'resume.out'})"
    assert frame._settings() == before  # the same cluster, port, ARNs
    st = json.loads(frame.g.cli("status", "-d", str(frame.dep), "--json", timeout=300).stdout)
    assert st["state"] == "ready", st
    found["resume"] = {"status": st["state"]}


def test_a_second_tunnel_is_refused_port_in_use(frame, found):
    r = frame.g.cli("cluster", "tunnel", "-d", str(frame.dep), "--json", timeout=120)
    assert r.returncode != 0 and "port-in-use" in r.stdout.decode() + r.stderr.decode(), r.stderr.decode()[-2000:]
    found["second_tunnel"] = "port-in-use"


def test_every_resource_the_cluster_tags_is_described_by_its_kind(frame, found):
    """Delete's after-delete check (steps.Delete._described) on the live cluster, read-only: each resource the tagging
    API lists for the deployment is read by its own Describe, so none counts as gone while it stands."""
    from gpubox.ledger import Ledger
    from gpubox.targets.cluster import spec, steps

    dep = str(frame.dep)
    ledger = Ledger(frame.g.home / ".gpubox" / "deployments" / dep / "ledger.ndjson")
    d = steps.Delete(frame.s, dep, "", ledger, None)
    tagging = frame.s.client("resourcegroupstaggingapi")
    arns = [
        r["ResourceARN"]
        for p in tagging.get_paginator("get_resources").paginate(
            TagFilters=[{"Key": "gpubox:deployment", "Values": [dep]}]
        )
        for r in p["ResourceTagMappingList"]
    ]
    gone = [a for a in arns if d._described(a) is None]
    # the tagging API can list a subnet no Describe knows (seen twice, HyperPod frame only): fail only on the stack's own
    cfn = frame.s.client("cloudformation").get_paginator("list_stack_resources")
    stack = spec.names(dep)["stack"]
    own = {r.get("PhysicalResourceId") for p in cfn.paginate(StackName=stack) for r in p["StackResourceSummaries"]}
    real = [a for a in gone if spec.describe_of(a)[2] in own]
    assert arns and not real, real
    # listed by the tagging API, not in the stack, no Describe: recorded, not failed. Kinds, never the ARNs,
    # because the recorder refuses an ARN and lost the whole section with it (hyperpod run 1, 2026-11-26)
    found["phantom_tagged"] = sorted({"/".join(spec.describe_of(a)[:2]) for a in gone})
    found["described"] = sorted({"/".join(spec.describe_of(a)[:2]) for a in arns})


def test_a_plan_in_the_clusters_own_vpc_reads_its_subnets(frame, found):
    """`--vpc` (the person's own VPC), plan only: gpubox reads the VPC's DNS attributes, subnets and route tables and
    picks its private subnets with a NAT route, here the cluster's own. Nothing is made: the plan waits for approval."""
    from gpubox.targets.cluster import spec

    vpc = frame.s.client("eks").describe_cluster(name=spec.names(str(frame.dep))["eks"])["cluster"][
        "resourcesVpcConfig"
    ]["vpcId"]
    r = frame.g.cli("cluster", "create", "--name", "vpcplan", "--vpc", vpc, "--no-gpu", "--json", timeout=1800)
    out = r.stdout.decode() + r.stderr.decode()
    assert r.returncode == 3 and "needs-approval" in out, out[-3000:]
    dep = next(json.loads(x)["deployment"] for x in out.splitlines() if x.startswith("{"))
    pending = "".join(f.read_text() for f in (frame.g.home / ".gpubox" / "deployments" / dep / "pending").iterdir())
    assert vpc in pending, "the filed plan doesn't name the VPC it was given"  # --json shows the outcome, not the plan
    found["vpc_plan"] = "filed"


def test_an_unknown_capacity_reservation_is_named_at_plan(frame, found):
    """`--capacity-reservation` with an ID this account doesn't have: describe_capacity_reservations' NotFound is left
    out, and the plan names the ID instead of guessing a zone."""
    bad = "cr-0123456789abcdef0"
    r = frame.g.cli("cluster", "create", "--name", "crplan", "--capacity-reservation", bad, "--json", timeout=1800)
    out = r.stdout.decode() + r.stderr.decode()
    assert r.returncode not in {0, 3} and bad in out, out[-3000:]
    found["unknown_reservation"] = "refused"
