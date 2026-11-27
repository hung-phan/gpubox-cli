"""Any region (human 2026-10-29): the shipped regions (M2c's us-east-1 and us-west-2) have a rate of each kind for every
type and every pinned image (the same digest, from its registry), and a plan there prices and labels every number at
its own rates (Review Focus 1); any other region prices from its AWS Price List read (allowlist.ensure_rates' cache)."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from gpubox import instances
from gpubox.engines import images
from gpubox.targets.sagemaker import allowlist, aws, recommend, render, target, train
from gpubox.targets.sagemaker.instance_walk import copy_fit
from gpubox.targets.sagemaker.plan_warnings import billed_whole_warning
from gpubox.targets.sagemaker.update import update_facts
from tests.harness.helpers import BLANK
from tests.unit.test_multi_gpu import P4D, cfg
from tests.unit.test_recommend_plan import planned
from tests.unit.test_rolling_render import ic_of


def test_every_shipped_region_has_its_rates_and_images():
    assert instances.shipped() == ("us-east-1", "us-west-2")
    assert set(instances.shipped()) <= set(images.lock()["checked"]) <= set(images.lock()["regions"])
    for region in instances.shipped():
        assert aws.check_region(region) == region


def _cache(home, region: str, doc: dict) -> None:
    path = home / ".gpubox" / "cache" / "rates"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{region}.json").write_text(json.dumps(doc))


def test_a_region_gpubox_ships_no_rates_for_prices_from_its_price_list_read(gpubox_home):
    assert not instances.offered("ml.c6i.xlarge", "eu-west-1") and instances.hint_region("eu-west-1") == "us-east-1"
    rate = {"usd": 0.2288, "as_of": "2026-10-29"}
    _cache(
        gpubox_home,
        "eu-west-1",
        {
            "as_of": "2026-10-29",
            "hosting": {"ml.c6i.xlarge": rate},
            "training": {"ml.c5.xlarge": rate},
            "cluster": {"ml.g5.xlarge": rate},
            "ec2": {"g6.xlarge": rate},
        },
    )
    assert instances.hint_region("eu-west-1") == "eu-west-1" and instances.rates("eu-west-1") == {
        "ml.c6i.xlarge": 0.2288
    }
    assert instances.price("ml.c6i.xlarge", "eu-west-1") == {**rate, "source": "AWS Price List eu-west-1 rate"}
    assert (
        instances.price("ml.c5.xlarge", "eu-west-1", training=True)["source"]
        == "AWS Price List eu-west-1 training rate"
    )
    hp, ec2 = instances.cluster_rate("ml.g5.xlarge", "eu-west-1"), instances.ec2_rate("g6.xlarge", "eu-west-1")
    assert hp is not None and hp["source"] == "AWS Price List eu-west-1 HyperPod rate"
    assert ec2 is not None and ec2["source"] == "AWS Price List eu-west-1 EC2 On-Demand rate"
    assert _job_record("eu-west-1")["source"] == "AWS Price List eu-west-1 training rate"  # a recorded job there
    assert instances.price("ml.c6i.xlarge", "us-west-2")["source"] == "static us-west-2 rate"  # shipped wins


def test_ensure_rates_reads_only_a_region_without_fresh_rates(gpubox_home):
    """No session is touched (None would fail) for a shipped region, us-east-1's fixed rates (shipped too), or a
    read under CACHE_DAYS old; an older read is read again (the Price List call itself is test_t2_regions')."""
    allowlist.ensure_rates(None, "us-west-2")
    allowlist.ensure_rates(None, "us-east-1", fixed=True)
    today = datetime.now(timezone.utc).date()
    _cache(gpubox_home, "eu-west-1", {"as_of": (today - timedelta(days=allowlist.CACHE_DAYS)).isoformat()})
    allowlist.ensure_rates(None, "eu-west-1")
    _cache(gpubox_home, "eu-west-1", {"as_of": (today - timedelta(days=allowlist.CACHE_DAYS + 1)).isoformat()})
    with pytest.raises(AttributeError):  # stale: it asks the session for a pricing client
        allowlist.ensure_rates(None, "eu-west-1")
    with pytest.raises(AttributeError):  # us-west-2 ships no fixed cluster rates
        allowlist.ensure_rates(None, "us-west-2", fixed=True)


def _priced(usage: str, usd: str, unit: str = "Hrs") -> dict:
    dim = {"unit": unit, "pricePerUnit": {"USD": usd}}
    return {
        "product": {"attributes": {"usagetype": usage}},
        "terms": {"OnDemand": {"T": {"priceDimensions": {"D": dim}}}},
    }


def test_fixed_rates_are_each_parts_one_price_past_the_region_code():
    reads = {
        "eks": [
            _priced("EU-AmazonEKS-Hours:perCluster", "0.10", "Hours"),
            _priced("EU-AmazonEKS-Hours:extendedSupport", "0.50", "Hours"),
        ],
        "nat": [_priced("EU-NatGateway-Hours", "0.048"), _priced("EU-RegionalNatGateway-Hours", "0.048")],
        "nat-gb": [_priced("EU-NatGateway-Bytes", "0.048", "GB")],
        "eip": [_priced("EU-PublicIPv4:InUseAddress", "0.005")],
        "cache-gb": [_priced("EU-CachedData:Valkey", "0.0915", "GB-Hours")],
        "cache-ecpu": [_priced("EU-ElastiCacheProcessingUnits:Valkey", "0.0000000025", "ElastiCacheProcessingUnit")],
    }
    assert allowlist.fixed_of(reads, 0.0057) == {
        "eks": 0.1,
        "nat": 0.048,
        "eip": 0.005,
        "nat-gb": 0.048,
        "cache": 0.1005,
        "ecpu": 0.0025,
        "t3.nano": 0.0057,
    }
    # us-east-1's EC2 usagetypes carry no region code; two prices for one part, or none, leave it out
    assert allowlist.fixed_of({"nat": [_priced("NatGateway-Hours", "0.045")]}, None) == {"nat": 0.045}
    assert allowlist.fixed_of({"nat": [_priced("EU-NatGateway-Hours", "0.04")] * 2, "eks": []}, None) == {}


def test_a_us_west_2_plan_prices_and_labels_every_number_at_its_own_rates(tmp_path):
    tp, doc = planned(tmp_path, region="us-west-2")
    assert doc["region"] == "us-west-2"
    assert doc["price_per_hour"] == instances.price("ml.c6i.xlarge", "us-west-2")
    assert doc["price_per_hour"]["source"] == "static us-west-2 rate"
    assert tp.recommendation is not None and tp.recommendation["price_source"] == "static us-west-2 rate"


def _update_facts(region):
    ic = ic_of(render.deploy_requests(BLANK))
    return update_facts({"mode": "rolling"}, instance="ml.c6i.xlarge", region=region, ic_req=ic, max_copies=1)


def _billed_whole(region):
    from tests.unit.test_image_render import PINNED
    from tests.unit.test_multi_gpu import AMI

    out = target.image_render(PINNED, cfg(gpus=3, gpu_ami=AMI), instance=P4D, isolated=True)  # 2 copies, 2 GPUs idle
    return billed_whole_warning(P4D, out, region)


def _job_record(region):
    d = {"TrainingJobStatus": "Completed", "ResourceConfig": {"InstanceType": "ml.c5.xlarge"}}
    return train.job_record(d, region)["price"]


def _rank(region):
    rows = recommend.rank(
        goal="balanced",
        region=region,
        accelerator_hint="cpu",
        run_bytes_of=lambda _t: 1 << 30,
        fit_of=lambda t: copy_fit(t, 1 << 30, cpu_size=1 << 30),
        measured=recommend.MEASURED,
        engine="tei",
    )
    return [r.price_source for r in rows]


@pytest.mark.parametrize("surface", [_update_facts, _billed_whole, _job_record, _rank])
def test_every_price_surface_reads_the_region_it_is_given(surface):
    # every rate is equal across regions today, so a number can't show which region a surface read; a region
    # the table lacks can: the lookup raises (a job and the recommender, which guard with `offered`, answer
    # "unknown" and no row), where a fall back to us-east-1 would not
    assert surface("us-west-2")
    if surface is _job_record:  # a recorded job in a region the table lacks is priced "unknown", never a crash
        assert surface("eu-west-1") == "unknown"
    elif surface is _rank:  # the recommender offers no row for a type the region has no rate for
        assert surface("eu-west-1") == []
    else:
        with pytest.raises(KeyError):
            surface("eu-west-1")
    out = surface("us-west-2")
    if surface in {_job_record, _rank}:
        assert "us-west-2" in str(out)


def test_the_cache_holds_the_catalogs_types_each_dated():
    got = {
        "hosting": {"ml.c6i.xlarge": 0.2288, "ml.nope.xlarge": 1.0},
        "training": {"ml.c5.xlarge": 0.23},
        "cluster": {"ml.g5.xlarge": 1.57},
        "ec2": {"g6.xlarge": 0.9, "t3.nano": 0.0057},
    }
    doc = allowlist.rates_doc(got, {"eks": 0.1}, "2026-10-29")
    at = {"as_of": "2026-10-29"}
    assert doc == {
        "hosting": {"ml.c6i.xlarge": {"usd": 0.2288, **at}},
        "training": {"ml.c5.xlarge": {"usd": 0.23, **at}},
        "cluster": {"ml.g5.xlarge": {"usd": 1.57, **at}},
        "ec2": {"g6.xlarge": {"usd": 0.9, **at}},
        "fixed": {"eks": {"usd": 0.1, **at}},
        **at,
    }
