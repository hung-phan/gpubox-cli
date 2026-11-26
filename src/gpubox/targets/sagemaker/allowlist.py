"""SageMaker's side of the instance catalog (gpubox/instances.py): the account-wide quota codes, the stack caps'
instance-type check, and the AWS Price List reads, scripts/sagemaker_rates.py's for the shipped table and ensure_rates'
for any other region, cached under ~/.gpubox/cache/rates."""

from __future__ import annotations

import fnmatch
import json
import math
from datetime import datetime, timedelta, timezone

from gpubox import instances


def account_quotas() -> dict[str, str]:
    """The two account-wide SageMaker quota codes (read-only from Service Quotas, Task 17): instances across active
    endpoints, and instances per endpoint. Public names, not account data."""
    return dict(instances.data()["account_quotas"])


def stack_allows(cap: str, instance_type: str, *, like: bool = True) -> bool:
    """Whether a stack cap (AllowedInstanceTypes or TrainInstanceTypes: comma-separated, each item trimmed as
    CloudFormation does) allows the type as IAM's StringLike does: only `*` and `?` are wildcards, so `[` is literal.
    `like=False`: as a pre-0.14.0-draft stack's StringEquals does, every item exact (aws.LIKE_MIN_VERSION)."""
    items = [p.strip() for p in cap.split(",")]
    if not like:
        return instance_type in items
    return any(fnmatch.fnmatchcase(instance_type, p.replace("[", "[[]")) for p in items)


CACHE_DAYS = 30  # a region's Price List read is read again after this many days


# --- the AWS Price List reads (scripts/sagemaker_rates.py's for the shipped table, ensure_rates' for any other region)

# usagetype "<region code>-<Host|Train|Cluster>:<type>"
USAGE = {"hosting": "Host", "training": "Train", "cluster": "Cluster"}
# EC2's own Linux On-Demand rate, "<region code>-BoxUsage:<type>": the Auto Mode nodes' (M4e ruling 68)
USAGE_OF = {**USAGE, "ec2": "BoxUsage"}
EC2_FILTERS = (
    ("operatingSystem", "Linux"),
    ("tenancy", "Shared"),
    ("preInstalledSw", "NA"),
    ("capacitystatus", "Used"),
    ("marketoption", "OnDemand"),
)  # not Capacity Blocks (p4d lists one at $0)
EC2_CHUNK = 50  # instance types per ANY_OF filter
# A gpubox-made cluster's fixed parts (cluster.spec.FIXED_RATES' keys): (Price List service code, usagetype past
# the region code). us-east-1's are the shipped FIXED_RATES; its EC2 usagetypes carry no region code.
FIXED_USAGE = {
    "eks": ("AmazonEKS", "AmazonEKS-Hours:perCluster"),
    "nat": ("AmazonEC2", "NatGateway-Hours"),
    "nat-gb": ("AmazonEC2", "NatGateway-Bytes"),
    "eip": ("AmazonVPC", "PublicIPv4:InUseAddress"),
    "cache-gb": ("AmazonElastiCache", "CachedData:Valkey"),
    "cache-ecpu": ("AmazonElastiCache", "ElastiCacheProcessingUnits:Valkey"),
}
SSM_HOST = "t3.nano"  # the cluster's SSM instance (infra/lib/ssm-host.ts)
CACHE_FLOOR_GB, CACHE_FLOOR_ECPU_H = 1, 3.6e6  # the GCS cache's reserved floor: 1 GB and 1,000 ECPU/s


def _dimensions(products: list[dict], want: str) -> list[dict]:
    """The OnDemand price dimensions of the products whose usagetype is `want`, with or without its region code."""
    usage = [p.get("product", {}).get("attributes", {}).get("usagetype", "") for p in products]
    return [
        d
        for p, u in zip(products, usage, strict=True)
        if want in {u, u.split("-", 1)[-1]}
        for t in p.get("terms", {}).get("OnDemand", {}).values()
        for d in t.get("priceDimensions", {}).values()
    ]


def rate_of(products: list[dict], kind: str, itype: str) -> float | None:
    """The one OnDemand hourly USD rate of `itype` for `kind` (pure): the price dimension of the product whose
    usagetype is <Host|Train|Cluster>:<itype> after its region code. No product at all is None (the region does not offer
    the type). Anything else but one dimension in Hrs above 0 raises, so a changed price list never writes a wrong rate."""
    found = _dimensions(products, f"{USAGE_OF[kind]}:{itype}")
    if not found:
        return None
    if len(found) != 1 or found[0].get("unit") != "Hrs":
        raise ValueError(f"{len(found)} OnDemand {kind} prices for {itype}, want one in Hrs")
    usd = float(found[0]["pricePerUnit"]["USD"])
    if not (math.isfinite(usd) and usd > 0):
        raise ValueError(f"{itype}'s {kind} rate is {usd}")
    return round(usd, 4)  # the table's precision: a change under $0.0001/h is not drift


def rates_in(products: list[dict], kind: str) -> dict[str, float]:
    """The rate of every ml. type one region's bulk read prices for `kind` (pure), by type."""
    head = f"{USAGE[kind]}:"
    usages = (p.get("product", {}).get("attributes", {}).get("usagetype", "").split("-", 1)[-1] for p in products)
    types = {u.removeprefix(head) for u in usages if u.startswith(f"{head}ml.")}
    return {t: r for t in sorted(types) if (r := rate_of(products, kind, t)) is not None}


def fixed_of(products: dict[str, list[dict]], ssm_usd: float | None) -> dict[str, float]:
    """A region's fixed cluster rates (pure) from FIXED_USAGE's reads by key: each part's one positive OnDemand price
    in $/h, the cache its reserved floor (CACHE_FLOOR_*), the SSM instance its EC2 rate; and NAT's $/GB (`nat-gb`) and
    the cache's $ per million ECPUs (`ecpu`). A part AWS doesn't list there is left out, so the cluster plan refuses it
    (cluster.spec.fixed_rates)."""
    one: dict[str, float] = {}
    for key, (_, usage) in FIXED_USAGE.items():
        found = _dimensions(products.get(key, []), usage)
        if len(found) == 1 and math.isfinite(usd := float(found[0]["pricePerUnit"]["USD"])) and usd > 0:
            one[key] = usd
    out = {k: one[k] for k in ("eks", "nat", "eip", "nat-gb") if k in one}
    if {"cache-gb", "cache-ecpu"} <= set(one):
        out["cache"] = one["cache-gb"] * CACHE_FLOOR_GB + one["cache-ecpu"] * CACHE_FLOOR_ECPU_H
        out["ecpu"] = one["cache-ecpu"] * 1e6
    return {k: round(v, 4) for k, v in out.items()} | ({SSM_HOST: ssm_usd} if ssm_usd else {})


def _products(pricing, service: str, region: str, *filters: dict) -> list[dict]:
    pages = pricing.get_paginator("get_products").paginate(
        ServiceCode=service, Filters=[{"Type": "TERM_MATCH", "Field": "regionCode", "Value": region}, *filters]
    )
    return [json.loads(x) for page in pages for x in page["PriceList"]]


def read_region(pricing, region: str, ec2_names=None) -> dict[str, dict[str, float]]:
    """One region's SageMaker rates by kind (one bulk GetProducts query each) and EC2's Linux On-Demand rates of
    `ec2_names` (a few queries; by default the EC2 names of the hosting types it priced), from `pricing`: a client in
    us-east-1, the API's own region."""
    out = {
        kind: rates_in(
            _products(
                pricing, "AmazonSageMaker", region, {"Type": "CONTAINS", "Field": "usagetype", "Value": f"{usage}:ml."}
            ),
            kind,
        )
        for kind, usage in USAGE.items()
    }
    names = sorted({t.removeprefix("ml.") for t in out["hosting"]} if ec2_names is None else ec2_names)
    products = [
        x
        for i in range(0, len(names), EC2_CHUNK)
        for x in _products(
            pricing,
            "AmazonEC2",
            region,
            *({"Type": "TERM_MATCH", "Field": k, "Value": v} for k, v in EC2_FILTERS),
            {"Type": "ANY_OF", "Field": "instanceType", "Value": ",".join(names[i : i + EC2_CHUNK])},
        )
    ]
    out["ec2"] = {n: r for n in names if (r := rate_of(products, "ec2", n)) is not None}
    return out


def rates_doc(got: dict[str, dict[str, float]], fixed: dict[str, float], today: str) -> dict:
    """The cache file of one region's reads (pure): read_region's rates of the catalog's types only, and fixed_of's
    parts, each dated `today`."""
    keep = {
        "hosting": set(instances.load()),
        "training": set(instances.training()),
        "cluster": set(instances.load()),
        "ec2": {t.removeprefix("ml.") for t in instances.load()},
    }
    doc = {
        kind: {t: {"usd": r, "as_of": today} for t, r in got.get(kind, {}).items() if t in keep[kind]} for kind in keep
    }
    return doc | {"as_of": today, "fixed": {k: {"usd": v, "as_of": today} for k, v in fixed.items()}}


def ensure_rates(session, region: str, *, fixed: bool = False) -> None:
    """Read `region`'s rates from the AWS Price List (pricing:GetProducts, read-only) into ~/.gpubox/cache/rates when
    gpubox ships none for it, or when `fixed` (a cluster plan: its NAT, EKS, cache and SSM rates) and the region isn't
    HINT_REGION, whose fixed rates ship; a read under CACHE_DAYS old is kept. Restricted to the catalog's types."""
    from gpubox import state

    if (region in instances.shipped() and not fixed) or (fixed and region == instances.HINT_REGION):
        return
    have = instances.cached(region)
    now = datetime.now(timezone.utc).date()
    if have.get("as_of", "") >= (now - timedelta(days=CACHE_DAYS)).isoformat():
        return
    pricing = session.client("pricing", region_name="us-east-1")  # the API's own region
    got = read_region(pricing, region, {t.removeprefix("ml.") for t in instances.load()} | {SSM_HOST})
    reads = {
        k: _products(pricing, svc, region, {"Type": "CONTAINS", "Field": "usagetype", "Value": usage})
        for k, (svc, usage) in FIXED_USAGE.items()
    }
    doc = rates_doc(got, fixed_of(reads, got["ec2"].get(SSM_HOST)), now.isoformat())
    state.rates_cache_dir()
    state.atomic_write_json(instances.cached_path(region), doc)
