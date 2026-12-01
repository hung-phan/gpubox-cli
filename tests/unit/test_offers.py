"""targets.offers: what each target offers gpubox ui and the playground links, by the registry and never by name."""

from gpubox import state
from gpubox.config import TargetName
from gpubox.targets import offers
from tests.harness.helpers import DEP, PRICE, deployed


def test_every_target_has_an_entry():
    assert set(offers.OFFERS) == set(TargetName)


def test_each_target_offers_what_its_cli_takes():
    assert offers.of("eks").playground and offers.of("eks").logs
    assert [c.split()[1] for c in offers.of("eks").commands] == ["status", "logs", "stop", "start", "down"]
    assert (
        not offers.of("eks-training").playground and "gpubox start -d {dep}" not in offers.of("eks-training").commands
    )
    assert offers.of("bedrock").billing == "token" and not offers.of("bedrock").logs
    assert offers.of("sagemaker-training").billing == offers.of("eks-training").billing == "run"
    assert offers.of("cluster").commands[-1] == "gpubox cluster delete -d {dep}"


def test_an_unknown_or_unhashable_target_offers_nothing():
    for odd in ("nope", None, ["eks"], {"a": 1}, 3):
        assert offers.of(odd) == offers.NOTHING


def test_only_sagemaker_and_a_cluster_count_a_cost_so_far(gpubox_home):
    """A training run's cost is in its status lines, Bedrock's tokens only down reads, and an EKS deployment's nodes
    are the cluster's: no cost so far, and no file read."""
    for name in ("sagemaker-training", "bedrock", "eks", "eks-training", "nope"):
        assert offers.of(name).cost(DEP, {"state": "serving"}) is None
    assert offers.of("eks-training").estimate and not offers.of("sagemaker-training").estimate


def test_a_sagemaker_endpoints_cost_so_far_is_the_receipts_upper_bound_now(gpubox_home):
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker import receipt

    deployed(DEP)
    got = offers.of("sagemaker").cost(DEP, {})
    want = receipt.compute(DEP, Ledger(state.ledger_path(DEP)).records(), PRICE, instance_type="ml.c6i.xlarge")
    assert got == offers.Cost(want["usd_upper_bound"], want["endpoint_hours"], offers.CostBasis.UPPER_BOUND)
    assert got is not None and got.usd is not None and 0 < got.usd <= 0.01


def test_a_clusters_cost_so_far_is_its_own_parts_since_its_create(gpubox_home):
    from gpubox.ledger import Ledger

    assert offers.of("cluster").cost(DEP, {"state": "creating"}) is None  # no create's header yet
    Ledger(state.ledger_path(DEP)).append(
        "header",
        deployment=DEP,
        target="cluster",
        command="deploy",
        plan_hash="0" * 64,
        account="1",
        region="us-east-1",
    )
    state.atomic_write_json(state.plan_path(DEP), {"price_per_hour": {"usd": 0.3975}})
    got = offers.of("cluster").cost(DEP, {"state": "ready"})
    assert got == offers.Cost(0.0, None, offers.CostBasis.OWN_PARTS)  # created just now
    assert offers.of("cluster").cost(DEP, {"state": "deleted"}) is None
