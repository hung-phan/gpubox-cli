"""gpubox cluster create --capacity-reservation (2026-10-29): the ID check, the plan's check of
describe_capacity_reservations' answer, the zones, the GPU pools' NodeClass and the card. Pure, $0, no AWS call."""

import pytest
from typer.testing import CliRunner

from gpubox import plan
from gpubox.card import view as card_view
from gpubox.cli import app
from gpubox.config import AppConfig, TargetName
from gpubox.errors import GpuboxError, UsageError
from gpubox.targets.base import TargetPlan
from gpubox.targets.cluster import spec
from tests.harness import hyperpod_frame as hf

DEP, CR, CR2 = "cluster-3f9a1c", "cr-0123456789abcdef0", "cr-0fedcba9876543210"
DOC = spec.doc_of("cluster", "us-east-1", True, [], False, capacity_reservations=[CR])
# describe_capacity_reservations' shape, the fields gpubox reads
HELD = {
    "CapacityReservationId": CR,
    "InstanceType": "p4d.24xlarge",
    "InstancePlatform": "Linux/UNIX",
    "AvailabilityZone": "us-east-1d",
    "AvailabilityZoneId": "use1-az2",
    "State": "active",
    "AvailableInstanceCount": 1,
    "TotalInstanceCount": 2,
}
FACTS = [{"id": CR, "type": "p4d.24xlarge", "zone": "us-east-1d", "total": 2}]


def test_the_ids_are_checked_and_kept_only_when_given():
    assert DOC["capacity_reservations"] == [CR]
    assert "capacity_reservations" not in spec.doc_of("cluster", "us-east-1", True, [], False)
    with pytest.raises(UsageError, match="cr- and 17 hex digits"):
        spec.doc_of("cluster", "us-east-1", True, [], False, capacity_reservations=["cr-xyz"])
    with pytest.raises(UsageError, match="drop --no-gpu"):
        spec.doc_of("cluster", "us-east-1", False, [], False, capacity_reservations=[CR])
    with pytest.raises(UsageError, match="each reservation once"):
        spec.doc_of("cluster", "us-east-1", True, [], False, capacity_reservations=[CR, CR])


def test_a_resume_keeps_them_and_a_given_one_replaces_them():
    kw = {"no_gpu": False, "hyperpod": [], "task_governance": None, "region": None}
    assert spec.resumed(DOC, **kw)["capacity_reservations"] == [CR]
    assert spec.resumed(DOC, **kw, capacity_reservations=[CR2])["capacity_reservations"] == [CR2]


def test_the_cli_refuses_a_bad_id_and_no_gpu(gpubox_home):
    def run(*args):
        return CliRunner().invoke(
            app, ["cluster", "create", "--region", "us-east-1", *args], env={"HOME": str(gpubox_home), "COLUMNS": "400"}
        )

    r = run("--capacity-reservation", "cr-1")
    assert r.exit_code == 2 and "cr- and 17 hex digits" in r.stderr
    r = run("--no-gpu", "--capacity-reservation", CR)
    assert r.exit_code == 2 and "drop --no-gpu" in r.stderr


def test_the_plan_takes_an_active_linux_gpu_reservation():
    assert spec.reservation_facts([CR], [HELD], "us-east-1") == FACTS
    assert spec.reservation_facts([CR], [HELD], "us-east-1", ["us-east-1a", "us-east-1d"]) == FACTS


def test_the_plan_refuses_every_other_reservation():
    with pytest.raises(UsageError, match=f"{CR2} isn't a capacity reservation of this account in us-east-1"):
        spec.reservation_facts([CR, CR2], [HELD], "us-east-1")
    bad = {
        **HELD,
        "State": "expired",
        "InstancePlatform": "Windows",
        "InstanceType": "m5.xlarge",
        "AvailabilityZoneId": "use1-az3",
    }
    with pytest.raises(UsageError) as e:
        spec.reservation_facts([CR], [bad], "us-east-1", ["us-east-1a", "us-east-1b"])
    for why in (
        "is expired, not active",
        "is for Windows, not Linux/UNIX",
        "is for m5.xlarge, not a g or p GPU type",
        "is in us-east-1d, a zone EKS can't use",
        "not one of the cluster's zones us-east-1a, us-east-1b",
    ):
        assert why in str(e.value), why


def test_the_reservation_zone_is_always_one_of_the_clusters():
    zones = {
        "us-east-1a": "use1-az6",
        "us-east-1b": "use1-az3",
        "us-east-1c": "use1-az1",
        "us-east-1d": "use1-az2",
        "us-east-1e": "use1-az4",
        "us-east-1f": "use1-az5",
    }
    every = {z: {"t3.nano"} for z in zones}
    assert spec.cluster_zones(zones, every, ("t3.nano",)) == ["us-east-1a", "us-east-1c", "us-east-1d"]
    assert spec.cluster_zones(zones, every, ("t3.nano",), None, ["us-east-1f"]) == [
        "us-east-1a",
        "us-east-1c",
        "us-east-1f",
    ]
    assert spec.cluster_zones(zones, every, ("t3.nano",), 2, ["us-east-1f"]) == ["us-east-1a", "us-east-1f"]
    with pytest.raises(GpuboxError) as e:  # az3: a zone EKS can't use
        spec.cluster_zones(zones, every, ("t3.nano",), None, ["us-east-1b"])
    assert e.value.code == "no-zone" and "us-east-1b" in e.value.cause and "--vpc" in e.value.fix


def _subnet(ident: str, zone: str) -> dict:
    return {"SubnetId": ident, "AvailabilityZone": zone, "AvailableIpAddressCount": 4000, "MapPublicIpOnLaunch": False}


def test_in_a_vpc_the_reservation_zone_gets_a_subnet():
    vpc = {"id": "vpc-0123456789abcdef0", "subnets": None}
    main = {
        "Associations": [{"Main": True}],
        "Routes": [{"DestinationCidrBlock": "0.0.0.0/0", "NatGatewayId": "nat-0123456789abcdef0"}],
    }
    subnets = [_subnet(f"subnet-{z}", f"us-east-1{z}") for z in "abcd"]
    ids = {f"us-east-1{z}": f"use1-az{i}" for i, z in zip((1, 2, 4, 5), "abcd", strict=True)}
    offered = {z: {"t3.nano"} for z in ids}

    def pick(v=vpc, reserved=None):
        return spec.vpc_subnets(
            v,
            {"enableDnsSupport": True, "enableDnsHostnames": True},
            subnets,
            [main],
            ids,
            offered,
            ("t3.nano",),
            reserved,
        )

    assert list(pick().values()) == ["us-east-1a", "us-east-1b", "us-east-1c"]
    assert list(pick(reserved=["us-east-1d"]).values()) == ["us-east-1d", "us-east-1a", "us-east-1b"]
    with pytest.raises(UsageError, match="no private subnet picked in us-east-1d, your capacity reservation's zone"):
        pick({**vpc, "subnets": ["subnet-a", "subnet-b"]}, ["us-east-1d"])


def test_the_gpu_nodeclass_is_the_default_one_plus_the_reservations():
    default = {
        "apiVersion": "eks.amazonaws.com/v1",
        "kind": "NodeClass",
        "metadata": {"name": "default"},
        "spec": {
            "role": "node-role",
            "subnetSelectorTerms": [{"id": "subnet-a"}],
            "snatPolicy": "Random",
            "securityGroupSelectorTerms": [{"id": "sg-a"}],
            "ephemeralStorage": {"size": "80Gi"},
        },
        "status": {"conditions": []},
    }
    nc = spec.gpu_nodeclass(DEP, default, [CR, CR2])
    assert nc["metadata"]["name"] == spec.NODECLASS and nc["apiVersion"] == "eks.amazonaws.com/v1"
    assert nc["spec"] == {**default["spec"], "capacityReservationSelectorTerms": [{"id": CR}, {"id": CR2}]}
    assert "status" not in nc


def _capacity(pool: dict) -> list[str]:
    return next(r["values"] for r in pool["spec"]["template"]["spec"]["requirements"] if r["key"] == spec.CAPACITY)


def test_the_gpu_pools_take_reserved_first_only_with_reservations():
    assert _capacity(spec.gpu_nodepool(DEP)) == ["on-demand"]
    assert _capacity(spec.gpu_nodepool(DEP, mixed=True)) == ["on-demand", "spot"]
    assert _capacity(spec.gpu_nodepool(DEP, reserved=True)) == ["reserved", "on-demand"]
    assert _capacity(spec.gpu_nodepool(DEP, mixed=True, reserved=True)) == ["reserved", "on-demand", "spot"]
    ref = spec.gpu_nodepool(DEP, reserved=True)["spec"]["template"]["spec"]["nodeClassRef"]
    assert ref == {"group": "eks.amazonaws.com", "kind": "NodeClass", "name": spec.NODECLASS}
    assert spec.gpu_nodepool(DEP)["spec"]["template"]["spec"]["nodeClassRef"]["name"] == "default"


def test_the_plan_asks_for_the_nodeclass_before_the_gpu_pools():
    reqs = spec.requests_for(DEP, DOC, found={}, body="", reservations=FACTS)
    kinds = [(r["kind"], r["name"]) for r in reqs]
    nc = kinds.index(("nodeclass", spec.NODECLASS))
    assert kinds[nc + 1 : nc + 3] == [("nodepool", spec.POOL), ("nodepool", spec.GPU_MIXED)]
    assert reqs[nc]["request"] == {
        "copies": "default",
        "capacityReservationSelectorTerms": [{"id": CR}],
        "reservations": FACTS,
    }
    assert _capacity(reqs[nc + 2]["request"]) == ["reserved", "on-demand", "spot"]
    cpu = next(r["request"] for r in reqs if r["name"] == spec.CPU_POOL)
    assert cpu == spec.cpu_nodepool(DEP)  # the CPU pools never change
    plain = spec.requests_for(DEP, {**DOC, "capacity_reservations": None}, found={}, body="")
    assert not any(r["kind"] == "nodeclass" for r in plain)
    assert next(r["request"] for r in plain if r["name"] == spec.POOL) == spec.gpu_nodepool(DEP)


def test_the_card_says_what_the_reservation_bills_and_the_open_odcr_warning():
    reqs = spec.requests_for(DEP, DOC, found={}, body="", reservations=FACTS)
    app_ = AppConfig(
        deployment=DEP,
        app="cluster",
        model="",
        revision="",
        template="",
        target=TargetName.CLUSTER,
        region="us-east-1",
        cluster=DOC,
    )
    tp = TargetPlan(
        target_fields={"account": "123456789012", "region": "us-east-1"},
        requests=reqs,
        instance_type=None,
        price_per_hour=spec.price_of(DOC),
        idle_tail="unknown",
    )
    lines, _ = card_view.card_lines(plan.build_plan(command="deploy", app=app_, revision_sha="", tp=tp), None)
    text = "\n".join(lines)
    assert spec.card_reservations(FACTS) in text
    assert f"{CR} (2 x p4d.24xlarge in us-east-1d)" in text
    assert "you already pay for a reservation whether or not a node uses it" in text
    assert "Auto Mode no longer uses open reservations on its own for any NodeClass in this cluster" in text


def test_the_tier_names_the_envs_reservation_on_the_gpu_cluster(monkeypatch):
    f = object.__new__(hf.Frame)
    f.run, f.hyperpod, f.gpu = "r1", False, True
    monkeypatch.setenv("GPUBOX_TEST_CAPACITY_RESERVATION", CR)
    assert f.create_args() == ["cluster", "create", "--name", "test-r1", "--capacity-reservation", CR]
    f.gpu = False  # --no-gpu: no reservation (the CLI refuses one)
    assert f.create_args() == ["cluster", "create", "--name", "test-r1", "--no-gpu"]
    monkeypatch.setenv("GPUBOX_TEST_CAPACITY_RESERVATION", "")
    f.gpu = True
    assert f.create_args() == ["cluster", "create", "--name", "test-r1"]
