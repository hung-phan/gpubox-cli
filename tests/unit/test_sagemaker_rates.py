"""scripts/sagemaker_rates.py's pure parts (M2c Task 1; the catalog, instance-catalog Task 8) and the catalog it writes:
the one OnDemand hourly rate of a type and kind in a GetProducts answer, the rows `build` makes from the reads, the
file format `write` keeps, and the committed table's invariants (research 2026-10-22-instance-types 7.1). The live
reads are tests/integration/aws/test_t2_regions.py's."""

import json
import math
import re
from pathlib import Path

import pytest

from gpubox import instances
from gpubox.engines import images
from tests.harness.helpers import sagemaker_rates

rates = sagemaker_rates()
C6I = "ml.c6i.xlarge"


def product(usage: str, usd: str = "0.204", unit: str = "Hrs") -> dict:
    """One PriceList document in the Price List API's shape (a value, not a stub)."""
    dim = {"unit": unit, "pricePerUnit": {"USD": usd}, "description": "rate"}
    term = {"effectiveDate": "2026-10-01T00:00:00Z", "priceDimensions": {"SKU.T.D": dim}}
    return {
        "product": {"attributes": {"usagetype": usage, "instanceName": C6I}},
        "terms": {"OnDemand": {"SKU.T": term}},
    }


def test_the_rate_is_the_one_hourly_price_of_its_kind():
    docs = [
        product(f"USW2-Host:{C6I}"),
        product(f"USW2-Train:{C6I}", "0.2"),
        product(f"USW2-Processing:{C6I}", "9"),
        product(f"USW2-Host-Spot:{C6I}", "8"),
    ]
    assert rates.rate_of(docs, "hosting", C6I) == 0.204
    assert rates.rate_of(docs, "training", C6I) == 0.2
    assert rates.rate_of([product(f"Host:{C6I}")], "hosting", C6I) == 0.204  # a usagetype with no region prefix
    assert rates.rate_of([product(f"USE1-Host:{C6I}", "25.2512883")], "hosting", C6I) == 25.2513  # 4 places


@pytest.mark.parametrize(
    "docs",
    [
        [product(f"USW2-Host:{C6I}")] * 2,
        [product(f"USW2-Host:{C6I}", "0.0000000000")],
        [product(f"USW2-Host:{C6I}", unit="Hours")],
        [product(f"USW2-Host:{C6I}", "nan")],
    ],
)
def test_anything_but_one_positive_hourly_price_is_refused(docs):
    with pytest.raises(ValueError):
        rates.rate_of(docs, "hosting", C6I)


def test_a_type_the_region_does_not_list_has_no_rate_and_is_left_out_of_the_read():
    assert rates.rate_of([], "hosting", C6I) is None
    assert rates.rate_of([product(f"USW2-Train:{C6I}")], "hosting", C6I) is None  # only the other kind


@pytest.mark.parametrize("argv", [[], ["bogus"], ["write", "us-west-2"], ["check", "x"]])
def test_a_usage_error_exits_2_before_any_session(argv):
    assert rates.main(argv) == 2  # no .env, no AWS call: main returns before tests.spike.sm


def test_the_table_is_in_the_format_write_keeps():
    text = rates.TABLE.read_text(encoding="utf-8")
    assert text == json.dumps(json.loads(text), indent=1) + "\n"


def test_every_rate_is_a_rows_positive_and_dated_and_a_row_may_lack_one_in_a_region():
    table = instances.data()["rates"]
    assert tuple(table) == rates.REGIONS == instances.shipped()
    rows = {"hosting": list(instances.load()), "training": list(instances.training())}
    for region, kinds in table.items():
        for kind, types in kinds.items():
            if kind in {"cluster", "ec2"}:  # HyperPod's and EC2's rates: no row table of their own (tests below)
                continue
            assert list(types) == [t for t in rows[kind] if t in types], (region, kind)  # rows' order, some left out
            for t in types:
                p = instances.price(t, region, training=kind == "training")
                assert p["usd"] > 0 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p["as_of"]), (region, kind, t)
                assert p["source"].startswith(f"static {region} "), p
    for kind, types in rows.items():  # a type no region prices is no row
        assert all(any(t in table[r][kind] for r in table) for t in types), kind


def test_us_east_1_has_the_default_training_types_rate():
    p = instances.price(instances.DEFAULT_TRAINING, "us-east-1", training=True)
    assert (p["usd"], p["source"]) == (0.204, "static us-east-1 training rate")


DATA = instances.data()
ROWS = [("hosting", r) for r in DATA["instances"]] + [("training", r) for r in DATA["training"]]


def test_every_type_is_one_botocore_lists_for_its_kind():
    enums = rates.enums()
    assert [r["type"] for kind, r in ROWS if r["type"] not in enums[kind]] == []


def test_no_excluded_family_is_a_row_and_every_arm64_row_is_a_graviton_3_or_later_cpu():
    excluded = DATA["excluded"]
    assert {rates.NO_ENGINE, rates.VOLTA, rates.GRAVITON_2} <= set(excluded.values())
    assert [r["type"] for r in DATA["instances"] if {r["type"], rates.family(r["type"])} & set(excluded)] == []
    training = DATA["excluded_training"]  # training's own reasons: c7i trains, and a job has no CPU copy shape
    assert "c7i" not in training and not [k for k in training if k.startswith("ml.")]
    families = {k for k in excluded if not k.startswith("ml.")}  # the hosting map also holds the floor's types
    hosting_only = {"c7i", "t2", *(f for f in families if excluded[f] == rates.GRAVITON_2)}  # no training types
    assert {training[f] for f in ("p2", "p3", "p3dn")} == {rates.OLD_GPU} and set(training) == families - hosting_only
    assert [r["type"] for r in DATA["training"] if rates.family(r["type"]) in training] == []
    arm = [r for _, r in ROWS if r["arch"] == "arm64"]
    assert arm and {r["arch"] for _, r in ROWS} == {"amd64", "arm64"}
    assert all(r["gpu"] is None and re.fullmatch(r"[cmr][7-9]gd?", rates.family(r["type"])) for r in arm), arm


def test_every_row_has_its_hardware_and_every_gpu_row_its_five_gpu_facts():
    for _, r in ROWS:
        assert r["vcpu"] > 0 and 0 < r["cores"] <= r["vcpu"] and r["memory_gib"] > 0, r["type"]
        if r["gpu"] is not None:
            assert set(r["gpu"]) == {"count", "model", "memory_gb", "bandwidth_gbs", "compute_capability"}, r
            assert r["gpu"]["count"] > 0 and r["gpu"]["memory_gb"] > 0 and r["gpu"]["bandwidth_gbs"] > 0, r
            assert r["gpu"]["model"] in rates.GPUS and re.fullmatch(r"\d+\.\d", r["gpu"]["compute_capability"]), r
    assert all(images.version_tuple(cc) >= (7, 5) for cc, _ in rates.GPUS.values())  # Volta is left out


def test_quota_codes_are_unique_service_quotas_codes_and_every_row_has_its_own():
    fields = {"hosting": ("endpoint_quota_code",), "training": ("quota_code", "spot_quota_code")}
    codes = [r[f] for kind, r in ROWS for f in fields[kind]]
    assert len(codes) == len(set(codes)) and all(re.fullmatch(r"L-[0-9A-F]{8}", c) for c in codes)
    assert all(r["default_quota"] > 0 for r in DATA["instances"] if "default_quota" in r)  # where it isn't 0


def test_rows_run_cheapest_first_by_us_east_1_then_us_west_2_then_a_family_gpubox_ran():
    for kind, key in (("hosting", "instances"), ("training", "training")):
        keys = [
            (
                *(DATA["rates"][g][kind].get(r["type"], {}).get("usd", math.inf) for g in rates.REGIONS),
                not r.get("tested"),
                r["type"],
            )
            for r in DATA[key]
        ]
        assert keys == sorted(keys), kind


def test_tested_is_the_hand_tables_engine_keys_for_the_family():
    assert {k for keys in rates.TESTED.values() for k in keys} <= set(images.lock()["sagemaker"])
    for r in DATA["instances"]:
        assert r.get("tested", []) == rates.TESTED.get(rates.family(r["type"]), []), r["type"]
    assert instances.load()["ml.g6.2xlarge"].tested == ("ray-cuda", "tei-cuda", "vllm")  # every size of the family


def ec2(name: str, vcpu: int, gib: float, gpu: tuple | None = None, arch: str = "x86_64", **more) -> dict:
    """One EC2 DescribeInstanceTypes item in the API's shape (a value, not a stub): `gpu` is (name, count, MiB)."""
    item = {
        "InstanceType": name,
        "ProcessorInfo": {"SupportedArchitectures": [arch]},
        "VCpuInfo": {"DefaultVCpus": vcpu, "DefaultCores": vcpu // 2},
        "MemoryInfo": {"SizeInMiB": int(gib * 1024)},
        **more,
    }
    if gpu:
        item["GpuInfo"] = {
            "Gpus": [{"Name": gpu[0], "Manufacturer": "NVIDIA", "Count": gpu[1], "MemoryInfo": {"SizeInMiB": gpu[2]}}]
        }
    return item


ENUMS = {
    "hosting": [
        "ml.c6i.xlarge",
        "ml.c6i.large",
        "ml.c5.xlarge",
        "ml.c7i.xlarge",
        "ml.c7g.xlarge",
        "ml.inf2.xlarge",
        "ml.g6.xlarge",
        "ml.p5.4xlarge",
        "ml.p5e.48xlarge",
    ],
    "training": ["ml.c5.xlarge", "ml.c7i.xlarge", "ml.g6.xlarge"],
}
EC2 = [
    ec2("c6i.xlarge", 4, 8),
    ec2("c6i.large", 2, 4),
    ec2("c5.xlarge", 4, 8),
    ec2("c7i.xlarge", 4, 8),
    ec2("c7g.xlarge", 4, 8, arch="arm64"),
    ec2("inf2.xlarge", 4, 16, NeuronInfo={"NeuronDevices": []}),
    ec2("g6.xlarge", 4, 16, ("L4", 1, 22888)),
    ec2("p5.4xlarge", 16, 256, ("H100", 8, 81920)),
    ec2("p5e.48xlarge", 192, 2048, ("NVIDIA", 8, 144384)),
]


def raw(**over) -> dict:
    """The reads build takes: rates by region and kind, EC2 items by region and name, quotas by region and name."""
    hosting = {
        "ml.c6i.xlarge": 0.204,
        "ml.c6i.large": 0.102,
        "ml.c5.xlarge": 0.204,
        "ml.c7i.xlarge": 0.214,
        "ml.c7g.xlarge": 0.174,
        "ml.inf2.xlarge": 0.99,
        "ml.g6.xlarge": 1.1267,
        "ml.p5.4xlarge": 7.912,
        "ml.p5e.48xlarge": 70.0,
        "ml.eia2.medium": 0.1,
    }
    training = {"ml.c5.xlarge": 0.204, "ml.c7i.xlarge": 0.214, "ml.g6.xlarge": 1.127}
    codes = iter(f"L-{n:08X}" for n in range(1, 99))
    quotas = {
        f"{t} {s}": [next(codes), 2.0 if t == "ml.c6i.xlarge" else 0.0]
        for t in ENUMS["hosting"]
        for s in ("for endpoint usage", "for training job usage", "for spot training job usage")
    }
    base = {
        "rates": {
            "us-east-1": {"hosting": hosting, "training": training},
            "us-west-2": {"hosting": {"ml.g6.xlarge": 1.1267}, "training": {}},
        },
        "ec2": {"us-east-1": {i["InstanceType"]: i for i in EC2}, "us-west-2": {}},
        "quotas": {"us-east-1": quotas, "us-west-2": {}},
    }
    return {**base, **over}


def test_build_leaves_out_the_excluded_families_and_small_cpus_and_keeps_graviton_3():
    t = rates.build(raw(), ENUMS, "2026-10-22", {"a": "L-1"})
    hosting = [r["type"] for r in t["instances"]]
    # cheapest first, ties to a family gpubox ran (c6i before c5); eia isn't botocore's, inf2 is Neuron, c7i is
    # refused for ICs, c6i.large is below the copy's shape, and p5e has no GPU row: SkyPilot's H200 fix names it
    assert hosting == [
        "ml.c7g.xlarge",
        "ml.c6i.xlarge",
        "ml.c5.xlarge",
        "ml.g6.xlarge",
        "ml.p5.4xlarge",
        "ml.p5e.48xlarge",
    ]
    assert t["excluded"]["ml.c6i.large"] == rates.FLOOR and t["excluded"]["inf2"] == rates.NO_ENGINE
    assert t["excluded_training"] == dict(sorted(rates.EXCLUDED_TRAINING.items()))
    assert [r["type"] for r in t["training"]] == ["ml.c5.xlarge", "ml.c7i.xlarge", "ml.g6.xlarge"]  # c7i trains
    rows = {r["type"]: r for r in t["instances"]}
    assert rows["ml.c6i.xlarge"] == {
        "type": "ml.c6i.xlarge",
        "arch": "amd64",
        "vcpu": 4,
        "cores": 2,
        "memory_gib": 8,
        "gpu": None,
        "efa": 0,
        "endpoint_quota_code": rows["ml.c6i.xlarge"]["endpoint_quota_code"],
        "default_quota": 2,
        "tested": ["ray-cpu", "tei-cpu"],
    }
    assert rows["ml.g6.xlarge"]["gpu"] == {
        "count": 1,
        "model": "L4",
        "memory_gb": 22888 * 2**20 / 1e9,
        "bandwidth_gbs": 300,
        "compute_capability": "8.9",
    }
    assert rows["ml.p5.4xlarge"]["gpu"]["count"] == 1 and rows["ml.p5e.48xlarge"]["gpu"]["model"] == "H200"
    assert rows["ml.c7g.xlarge"]["arch"] == "arm64" and "tested" not in rows["ml.c7g.xlarge"]
    assert set(t["rates"]["us-west-2"]["hosting"]) == {"ml.g6.xlarge"}  # a region that lacks a type has no rate
    assert t["rates"]["us-east-1"]["hosting"]["ml.g6.xlarge"] == {"usd": 1.1267, "as_of": "2026-10-22"}
    assert t["account_quotas"] == {"a": "L-1"} and t["excluded"] == dict(sorted(t["excluded"].items()))


def test_build_names_every_type_it_cannot_describe_and_a_code_regions_disagree_on():
    rtx = ec2("g7.2xlarge", 8, 32, ("RTX PRO 9000", 1, 32768))
    bare = raw(ec2={"us-east-1": {i["InstanceType"]: i for i in [*EC2, rtx] if i["InstanceType"] != "c5.xlarge"}})
    bare["rates"]["us-east-1"]["hosting"]["ml.g7.2xlarge"] = 3.15
    with pytest.raises(ValueError) as e:
        rates.build(bare, {**ENUMS, "hosting": [*ENUMS["hosting"], "ml.g7.2xlarge"]}, "d", {})
    assert "RTX PRO 9000 has no row in GPUS" in str(e.value) and "ml.c5.xlarge is priced" in str(e.value)
    odd = raw()
    odd["quotas"]["us-west-2"] = {"ml.g6.xlarge for endpoint usage": ["L-FFFFFFFF", 0.0]}
    with pytest.raises(ValueError, match=r"'ml\.g6\.xlarge for endpoint usage' differs between regions"):
        rates.build(odd, ENUMS, "d", {})
    other = dict(EC2[6], VCpuInfo={"DefaultVCpus": 8, "DefaultCores": 4})  # us-west-2 describes it otherwise
    with pytest.raises(ValueError, match=r"ml\.g6\.xlarge is priced, and EC2"):
        rates.build(
            raw(ec2={"us-east-1": {i["InstanceType"]: i for i in EC2}, "us-west-2": {"g6.xlarge": other}}),
            ENUMS,
            "d",
            {},
        )
    with pytest.raises(ValueError, match="accelerator gpubox has no rule for"):
        rates.hardware("ml.inf2.xlarge", EC2[5])


def test_check_compares_values_not_dates():
    a = rates.build(raw(), ENUMS, "2026-10-22", {})
    b = rates.build(raw(), ENUMS, "2026-11-01", {})
    assert rates.flat(a) == rates.flat(b) and a != b
    moved = raw()
    moved["rates"]["us-east-1"]["hosting"]["ml.g6.xlarge"] = 1.2
    diff = {
        k
        for k in rates.flat(a).keys() | rates.flat(rates.build(moved, ENUMS, "d", {})).keys()
        if rates.flat(a).get(k) != rates.flat(rates.build(moved, ENUMS, "d", {})).get(k)
    }
    assert diff == {"/rates/us-east-1/hosting/ml.g6.xlarge/usd"}


def test_the_hints_rate_is_the_apps_regions():
    """W8: init's hint and select's cheaper-TEI note price with the app's region, not HINT_REGION: a region with no
    rate for the type has no hint, where the default region's still prices it."""
    from gpubox.scaffold.lines import hint

    doc = {"task": "chat", "engine": "vllm", "accelerator": "gpu", "instance_type": "ml.g6.xlarge"}
    assert "/h while a copy runs" in hint(doc) and hint(doc) == hint(doc, instances.HINT_REGION)
    assert hint(doc, "eu-west-1") == hint(doc)  # no rate table for it: plan refuses the region, the hint doesn't crash
    assert instances.hint_region("us-west-2") == "us-west-2" and instances.hint_region(None) == instances.HINT_REGION


def test_a_hint_for_a_type_with_no_rate_says_so_not_a_keyerror():
    from gpubox.scaffold.lines import rate

    assert rate("ml.made-up.xlarge", "us-east-1") == "an unknown rate"
    assert rate("ml.c6i.xlarge", "us-east-1") == "$0.204/h"


def test_nvlink_is_the_family_table_and_every_multi_gpu_family_is_classified():
    multi = {images.instance_family(t) for t, i in instances.load().items() if i.gpu and int(i.gpu["count"]) > 1}
    assert multi <= images.NVLINK | images.PCIE and not images.NVLINK & images.PCIE
    assert images.nvlink("ml.p4d.24xlarge") and images.nvlink("ml.p5.48xlarge")
    assert not any(images.nvlink(t) for t in ("ml.p5.4xlarge", "ml.g6e.48xlarge", "ml.g6.xlarge", "ml.c6i.xlarge"))


def test_cluster_rates_read_the_cluster_usage_type():
    got = rates.rates_in(
        [product("USE1-Cluster:ml.g5.xlarge", "1.408"), product("USE1-Host:ml.g5.xlarge", "1.5")], "cluster"
    )
    assert got == {"ml.g5.xlarge": 1.408}


def test_build_writes_cluster_rates_for_cluster_types_only():
    reads = raw()
    reads["rates"]["us-east-1"]["cluster"] = {"ml.g6.xlarge": 1.408, "ml.eia2.medium": 0.1}
    t = rates.build(reads, ENUMS, "2026-10-25", {}, cluster_types=["ml.g6.xlarge"])
    assert t["rates"]["us-east-1"]["cluster"] == {"ml.g6.xlarge": {"usd": 1.408, "as_of": "2026-10-25"}}
    assert t["rates"]["us-west-2"]["cluster"] == {}  # a region that read none
    assert t == {**rates.build(raw(), ENUMS, "2026-10-25", {}), "rates": t["rates"]}  # rates only: no row table


def test_the_tables_cluster_rates_are_botocores_cluster_types_positive_and_dated():
    types = set(rates.cluster_types())
    for region, kinds in DATA["rates"].items():
        assert set(kinds["cluster"]) <= types, region
    p = instances.cluster_rate("ml.g5.xlarge", "us-east-1")
    assert p is not None and p["usd"] > 0 and p["source"] == "static us-east-1 HyperPod rate"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", p["as_of"])
    assert instances.cluster_rate("ml.nope", "us-east-1") is None
    assert instances.cluster_rate("ml.g5.xlarge", "eu-west-1") is None


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_ec2_rates_read_the_box_usage_of_a_real_price_item():
    # one real AmazonEC2 GetProducts item (us-east-1, Linux, shared tenancy, no pre-installed software), read 2026-10-27
    item = json.loads((FIXTURES / "pricing" / "ec2-g6-xlarge.json").read_text(encoding="utf-8"))
    assert rates.rate_of([item], "ec2", "g6.xlarge") == 0.8048
    assert rates.rate_of([product("USW2-BoxUsage:g6.xlarge", "0.9")], "ec2", "g6.xlarge") == 0.9
    assert rates.rate_of([item], "ec2", "g6e.xlarge") is None


def test_build_keeps_ec2_rates_of_catalog_types():
    reads = raw()
    reads["rates"]["us-east-1"]["ec2"] = {"g6.xlarge": 0.8048, "c6i.large": 0.085, "x9.huge": 1.0}
    t = rates.build(reads, ENUMS, "2026-10-27", {})
    assert t["rates"]["us-east-1"]["ec2"] == {"g6.xlarge": {"usd": 0.8048, "as_of": "2026-10-27"}}  # hosting rows only
    assert t["rates"]["us-west-2"]["ec2"] == {}
    assert t == {**rates.build(raw(), ENUMS, "2026-10-27", {}), "rates": t["rates"]}  # rates only: no row table


def test_the_tables_ec2_rates_are_catalog_types_positive_and_dated():
    names = {k.removeprefix("ml.") for k in instances.load()}
    for region, kinds in DATA["rates"].items():
        assert set(kinds["ec2"]) <= names and kinds["ec2"], region
    p = instances.ec2_rate("g6.xlarge", "us-east-1")
    assert p is not None and p["usd"] > 0 and p["source"] == "static us-east-1 EC2 On-Demand rate"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", p["as_of"])
    assert instances.ec2_rate("g6.nope", "us-east-1") is None and instances.ec2_rate("g6.xlarge", "eu-west-1") is None
