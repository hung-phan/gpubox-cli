"""T2, $0: what gpubox ships about each region still matches AWS (M2c). Every value instances.json holds, its rates' dates
aside, is what AWS lists now (scripts/sagemaker_rates.py differences: bulk GetProducts in us-east-1, the API's own
region, and each region's DescribeInstanceTypes and ListAWSDefaultServiceQuotas), and every pinned image
is in every `checked` region's registry by its digest (images.in_region; ECR BatchGetImage on AWS's own registries); a
region gpubox ships no rates for is priced from the Price List, and the account answers which regions are enabled
(any region, human 2026-10-29). Its own calls
are reads and it takes no instance slot (the t2 fixture still makes the session stack, as every T2 does). Run it in
any region's session; it checks every region."""

import pytest

from gpubox import instances
from gpubox.config import ECR_URI
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.targets.cluster import spec
from gpubox.targets.sagemaker import allowlist, aws
from tests.harness.helpers import sagemaker_rates

pytestmark = [pytest.mark.aws, pytest.mark.aws_instances(0)]


def test_every_shipped_catalog_value_is_awss(t2):
    assert sagemaker_rates().differences(t2.admin, instances.data()) == []


def test_every_pinned_image_is_in_every_regions_registry(t2):
    missing = []
    for region in images.lock()["checked"]:
        ecr = t2.admin.client("ecr", region_name=region)
        for key in images.lock()["sagemaker"]:
            m = ECR_URI.match(images.in_region(images.engine(key), region).uri)
            assert m is not None
            got = ecr.batch_get_image(
                registryId=m["account"], repositoryName=m["repo"], imageIds=[{"imageDigest": m["digest"]}]
            )
            if not got["images"]:
                missing.append(f"{region} {key}: {[f['failureCode'] for f in got['failures']]}")
    assert missing == []


def test_a_region_gpubox_ships_no_rates_for_reads_them_from_the_price_list(t2, tmp_path, monkeypatch):
    """allowlist.ensure_rates under a scratch HOME (the tier keeps the real one): eu-west-1's SageMaker and EC2 rates
    of the catalog's types, and a gpubox-made cluster's fixed parts (bulk GetProducts in us-east-1), cached in
    ~/.gpubox/cache/rates; a second call keeps the fresh read."""
    assert "eu-west-1" not in instances.shipped()
    t2.admin.get_credentials().get_frozen_credentials()  # before HOME moves: the credential helper may read it
    monkeypatch.setenv("HOME", str(tmp_path))
    allowlist.ensure_rates(t2.admin, "eu-west-1")
    doc = instances.cached("eu-west-1")
    assert instances.cached_path("eu-west-1").is_relative_to(tmp_path)
    assert doc["hosting"] and doc["training"] and doc["ec2"]
    assert all(r["usd"] > 0 for k in ("hosting", "training", "ec2") for r in doc[k].values())
    assert set(doc["fixed"]) == set(spec.FIXED_RATES) - {"operator-node"}
    before = instances.cached_path("eu-west-1").stat().st_mtime_ns
    allowlist.ensure_rates(t2.admin, "eu-west-1")
    assert instances.cached_path("eu-west-1").stat().st_mtime_ns == before


def test_the_account_says_which_regions_are_enabled(t2):
    aws.region_enabled(t2.admin, "us-east-1")
    off = [
        r["RegionName"]
        for r in t2.admin.client("ec2", region_name="us-east-1").describe_regions(AllRegions=True)["Regions"]
        if r["OptInStatus"] == "not-opted-in"
    ]
    if not off:
        pytest.skip("the test account has every region enabled")
    with pytest.raises(GpuboxError) as e:
        aws.region_enabled(t2.admin, off[0])
    assert e.value.code == "region-not-enabled"
    with pytest.raises(
        GpuboxError
    ) as e:  # outside `checked` plan reads the digest back; a disabled region can't answer
        images.served(t2.admin, images.engine("ray-cpu"), off[0])
    assert e.value.cls == "preflight"
