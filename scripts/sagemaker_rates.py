"""SageMaker's instance catalog, src/gpubox/instances.json: every hosting and training type gpubox can
run, with its hardware, quota codes and rates (docs/research/2026-10-22-instance-types.md 3.3, 5 step 1,
6.1, 6.2). $0 and read-only, with the identity-pinned read-only session (tests.spike.sm: GPUBOX_AWS_RO_PROFILE from
.env, through tests.harness.testenv's AWS config files). Its only AWS reads: one bulk pricing:GetProducts query per region and
kind (in us-east-1, the API's own region), EC2's Linux On-Demand rates of the catalog's types (a few queries per region), and ec2:DescribeInstanceTypes and servicequotas:ListAWSDefaultServiceQuotas
in each region. It never creates, tags or deletes anything; on an AWS error it prints only the error code.

  uv run --group dev --group spike python scripts/sagemaker_rates.py check
  uv run --group dev --group spike python scripts/sagemaker_rates.py write

`write` writes the table from today's reads, each rate dated today. `check` exits 1 naming each value the table holds
that AWS now lists otherwise, dates aside (tests/integration/aws/test_t2_regions.py runs it as a T2).

A row is a type in botocore's list (ProductionVariantInstanceType, TrainingInstanceType) that a region prices for its
kind, minus EXCLUDED's families (training: EXCLUDED_TRAINING's) and, for hosting, CPU types below the CPU copy's
shape (FLOOR). Its hardware is EC2's, with SkyPilot's fixes (oss-study/skypilot
sky/catalog/data_fetchers/fetch_aws.py:88-97, :350-370) and GPUS' compute capability and bandwidth. Rows run
cheapest first by the us-east-1 rate, then the us-west-2 rate, then a family gpubox has run (TESTED) first.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from gpubox.targets.sagemaker.allowlist import rate_of, rates_in, read_region  # noqa: F401  the unit test's

# The regions the shipped table prices (any other region's rates are read at plan time: allowlist.ensure_rates)
REGIONS = ("us-east-1", "us-west-2")
REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "src/gpubox/instances.json"
ENUMS = {"hosting": "ProductionVariantInstanceType", "training": "TrainingInstanceType"}
CLUSTER_ENUM = "ClusterInstanceType"  # HyperPod's: rates only, no row table (M4c ruling 44)
QUOTAS = {
    "hosting": {"endpoint_quota_code": "for endpoint usage"},
    "training": {"quota_code": "for training job usage", "spot_quota_code": "for spot training job usage"},
}
# Each GPU by its model name (EC2's GpuInfo name, after GPU_NAMES): compute capability (NVIDIA,
# https://developer.nvidia.com/cuda-gpus) and memory bandwidth in GB/s, each from the vendor datasheet named.
GPUS = {
    "T4": ("7.5", 320),  # NVIDIA T4 datasheet, https://www.nvidia.com/en-us/data-center/tesla-t4/
    # NVIDIA A10 datasheet (AWS's A10G is its A10), https://www.nvidia.com/en-us/data-center/products/a10-gpu/
    "A10G": ("8.6", 600),
    "L4": ("8.9", 300),  # NVIDIA L4 datasheet, https://www.nvidia.com/en-us/data-center/l4/
    "L40S": ("8.9", 864),  # NVIDIA L40S datasheet, https://www.nvidia.com/en-us/data-center/l40s/
    # NVIDIA's Ampere in-depth blog, A100 40GB ("1555 GB/sec"), https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/
    "A100": ("8.0", 1555),
    "A100 80GB": ("8.0", 2039),  # NVIDIA A100 datasheet, 80GB SXM, https://www.nvidia.com/en-us/data-center/a100/
    "H100": ("9.0", 3350),  # NVIDIA H100 datasheet, SXM, https://www.nvidia.com/en-us/data-center/h100/
    "H200": ("9.0", 4800),  # NVIDIA H200 datasheet, SXM, https://www.nvidia.com/en-us/data-center/h200/
    # NVIDIA DGX B200 ("1,440 GB total, 64 TB/s" over 8 GPUs), https://www.nvidia.com/en-us/data-center/dgx-b200/
    "B200": ("10.0", 8000),
    # NVIDIA's HGX AI Factory reference architecture, B300 ("GPU Bandwidth: Up to 8TB/s"),
    # https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html
    "B300": ("10.3", 8000),
    # NVIDIA RTX PRO 4500 Blackwell Server Edition, g7's (32 GB GDDR7, 800 GB/s),
    # https://www.nvidia.com/en-us/data-center/rtx-pro-4500-blackwell-server-edition/
    "RTX PRO 4500": ("12.0", 800),
    # NVIDIA RTX PRO 6000 Blackwell Server Edition datasheet, https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/
    "RTX PRO Server 6000": ("12.0", 1597),
}
# SkyPilot's: EC2 names p5e's and p5en's GPU "NVIDIA"; and EC2 names both A100s "A100", whose bandwidths differ
GPU_NAMES = {"p5e": "H200", "p5en": "H200", "p4de": "A100 80GB"}
GPU_COUNTS = {"ml.p5.4xlarge": 1}  # SkyPilot's
NO_ENGINE = "gpubox has no Neuron or Habana engine"
VOLTA = "no SageMaker GPU AMI, and CUDA 13 dropped Volta"
GRAVITON_2 = "AWS's arm64 vLLM image builds its bf16 kernels for Graviton 3 and later"  # a worker's ruling, untested
EXCLUDED = {
    **dict.fromkeys(("inf1", "inf2", "trn1", "trn1n", "trn2", "dl1"), NO_ENGINE),
    "p6e-gb200": "arm64 Grace host: gpubox has no arm64 GPU image",
    **dict.fromkeys(("c6g", "c6gd", "c6gn", "m6g", "m6gd", "r6g", "r6gd"), GRAVITON_2),
    **dict.fromkeys(("p2", "p3", "p3dn"), VOLTA),
    "c7i": "SageMaker refuses it for inference components",  # docs/progress.md:114
    "t2": "burstable",  # an opinion; t2 has no training types, and training's t3 stays (a run is bounded)
}
# Training's own reasons: c7i's and the CPU floor's are about inference, so a training job may use those types;
# Graviton 2 and t2 have no training types, so no training reason; the K80 and V100 hosts are left out by GPU, since a
# training job takes no AMI and runs the CUDA 12 Ray image
OLD_GPU = "an older GPU (K80 or V100) that gpubox's GPU table has no row for"
EXCLUDED_TRAINING = {f: r for f, r in EXCLUDED.items() if f not in {"c7i", "t2"} and r != GRAVITON_2} | dict.fromkeys(
    ("p2", "p3", "p3dn"), OLD_GPU
)
FLOOR = "below the measured CPU copy shape"  # render.CPU_IC, measured on 4 vCPU and 8 GiB; for hosting only (opinion)
# The engine keys gpubox has run on each family (its T2s): plan's tie-break, and the "not run by gpubox" label
TESTED = {
    "c6i": ["ray-cpu", "tei-cpu"],
    "g5": ["ray-cuda"],
    "g6": ["ray-cuda", "tei-cuda", "vllm"],
    "p4d": ["ray-cuda", "sglang", "tei-cuda", "vllm"],
}
SOURCE = (
    "SageMaker's OnDemand hosting and training rates per region, each with the date it was read from the AWS "
    "Pricing API, and each type's hardware from EC2 and quota codes from Service Quotas "
    "(scripts/sagemaker_rates.py check and write)"
)
PAGES: Counter[str] = Counter()  # the pages each read took, printed by main


def family(itype: str) -> str:
    """The part between "ml." and the size: ml.p6-b300.48xlarge's is p6-b300 (images.instance_family)."""
    return itype.removeprefix("ml.").rsplit(".", 1)[0]


def hardware(itype: str, info: dict) -> dict:
    """A row's hardware (pure), from EC2's DescribeInstanceTypes item for the name without ml.: arch, vCPU, cores,
    memory in GiB, and the GPU with SkyPilot's fixes and GPUS' facts; its memory_gb is EC2's SizeInMiB in decimal GB,
    exactly (the L4's 22,888 MiB: 24.0 GB, the vendor's figure). An accelerator gpubox has no rule for raises."""
    archs = info["ProcessorInfo"]["SupportedArchitectures"]
    mib = info["MemoryInfo"]["SizeInMiB"]
    gpus = info.get("GpuInfo", {}).get("Gpus", [])
    if (
        info.get("NeuronInfo")
        or info.get("InferenceAcceleratorInfo")
        or len(gpus) > 1
        or any(g.get("Manufacturer") != "NVIDIA" for g in gpus)
    ):
        raise ValueError(f"{itype} has an accelerator gpubox has no rule for: add its family to EXCLUDED")
    gpu = None
    if gpus:
        name = GPU_NAMES.get(family(itype), gpus[0]["Name"])
        if name not in GPUS:
            raise ValueError(f"{itype}'s GPU {name} has no row in GPUS: add its datasheet's facts")
        cc, bandwidth = GPUS[name]
        gpu = {
            "count": GPU_COUNTS.get(itype, gpus[0]["Count"]),
            "model": name,
            "memory_gb": gpus[0]["MemoryInfo"]["SizeInMiB"] * 2**20 / 1e9,
            "bandwidth_gbs": bandwidth,
            "compute_capability": cc,
        }
    return {
        "type": itype,
        "arch": "arm64" if "arm64" in archs else "amd64",
        "vcpu": info["VCpuInfo"]["DefaultVCpus"],
        "cores": info["VCpuInfo"]["DefaultCores"],
        "memory_gib": mib // 1024 if mib % 1024 == 0 else mib / 1024,
        "gpu": gpu,
        "efa": (info.get("NetworkInfo", {}).get("EfaInfo") or {}).get("MaximumEfaInterfaces", 0),
    }


def quota(quotas: dict[str, dict[str, list]], name: str) -> tuple[str, float]:
    """(code, default) of the quota `name` in each region's ListAWSDefaultServiceQuotas that lists it (pure); ("", 0)
    where none does. A code or default that differs between regions raises: the table holds one of each per type."""
    found = {tuple(by_name[name]) for by_name in quotas.values() if name in by_name}
    if len(found) > 1:
        raise ValueError(f"'{name}' differs between regions: {sorted(found)}")
    return next(iter(found), ("", 0))


def described(itype: str, ec2: dict[str, dict[str, dict]]) -> dict:
    """`itype`'s hardware (pure), the same from every region's EC2 that describes it; none, or two that differ,
    raises."""
    rows = [hardware(itype, items[name]) for items in ec2.values() if (name := itype.removeprefix("ml.")) in items]
    if not rows or any(r != rows[0] for r in rows):
        raise ValueError(f"{itype} is priced, and EC2 in {REGIONS} describes it {len(rows)} times, not once alike")
    return rows[0]


def build(raw: dict, enums: dict[str, list[str]], today: str, account_quotas: dict, cluster_types=()) -> dict:
    """The table (pure) from `raw`: the reads (rates by region and kind, EC2 items by region and name, quotas by
    region and name), botocore's type lists (`enums`), the date the rates carry and the two account-wide quota codes;
    HyperPod's `cluster` rates of `cluster_types` only (botocore's ClusterInstanceType), with no rows; EC2's `ec2`
    rates of the hosting rows' EC2 names only (the Auto Mode nodes', M4e ruling 68).
    Every type it can't build a row for is named in one ValueError."""
    excluded, tables, problems = dict(EXCLUDED), {}, []
    left_out = {"hosting": EXCLUDED, "training": EXCLUDED_TRAINING}
    for kind, enum in enums.items():
        priced = {t for by_kind in raw["rates"].values() for t in by_kind[kind]} & set(enum)
        rows = []
        for t in sorted(priced):
            if family(t) in left_out[kind]:
                continue
            try:
                row = described(t, raw["ec2"])
                codes = {field: quota(raw["quotas"], f"{t} {suffix}") for field, suffix in QUOTAS[kind].items()}
            except ValueError as e:
                problems.append(str(e))
                continue
            if kind == "hosting" and row["gpu"] is None and (row["vcpu"] < 4 or row["memory_gib"] < 8):
                excluded[t] = FLOOR
                continue
            row |= {field: code for field, (code, _) in codes.items() if code}
            default = codes.get("endpoint_quota_code", ("", 0))[1]
            row |= {"default_quota": int(default)} if default else {}
            rows.append(row | ({"tested": TESTED[family(t)]} if kind == "hosting" and family(t) in TESTED else {}))
        # ties go to a family gpubox has run, as plan's walk breaks them (instance_walk.InstanceWalk.ranked)
        rows.sort(
            key=lambda r: (
                *(raw["rates"][g][kind].get(r["type"], math.inf) for g in REGIONS),
                not r.get("tested"),
                r["type"],
            )
        )
        tables[kind] = rows
    if problems:
        raise ValueError("\n".join(problems))
    rates = {
        region: {
            kind: {
                r["type"]: {"usd": by_kind[kind][r["type"]], "as_of": today} for r in rows if r["type"] in by_kind[kind]
            }
            for kind, rows in tables.items()
        }
        for region, by_kind in raw["rates"].items()
    }
    for region, by_kind in raw["rates"].items():
        rates[region]["cluster"] = {
            t: {"usd": r, "as_of": today} for t, r in sorted(by_kind.get("cluster", {}).items()) if t in cluster_types
        }
        ec2 = by_kind.get("ec2", {})
        rates[region]["ec2"] = {
            n: {"usd": ec2[n], "as_of": today} for r in tables["hosting"] if (n := r["type"].removeprefix("ml.")) in ec2
        }
    return {
        "v": 3,
        "rates_source": SOURCE,
        "rates": rates,
        "training": tables["training"],
        "account_quotas": account_quotas,
        "excluded": dict(sorted(excluded.items())),
        "excluded_training": dict(sorted(EXCLUDED_TRAINING.items())),
        "instances": tables["hosting"],
    }


def _pages(client, operation: str, **kwargs) -> list[dict]:
    pages = list(client.get_paginator(operation).paginate(**kwargs))
    PAGES[operation] += len(pages)
    return pages


def read(session) -> dict:
    """Every read build needs, in REGIONS: one bulk GetProducts query per region and kind (allowlist.read_region), then
    each region's EC2 instance types and SageMaker default quotas."""
    from botocore.config import Config

    retry = Config(retries={"mode": "adaptive", "max_attempts": 10})  # Service Quotas throttles a fast walk
    pricing = session.client("pricing", region_name="us-east-1", config=retry)  # the API's own region
    raw: dict = {"rates": {}, "ec2": {}, "quotas": {}}
    for region in REGIONS:
        raw["rates"][region] = read_region(pricing, region)
        ec2 = session.client("ec2", region_name=region, config=retry)
        sq = session.client("service-quotas", region_name=region, config=retry)
        raw["ec2"][region] = {
            i["InstanceType"]: i for p in _pages(ec2, "describe_instance_types") for i in p["InstanceTypes"]
        }
        raw["quotas"][region] = {
            q["QuotaName"]: [q["QuotaCode"], q["Value"]]
            for p in _pages(
                sq, "list_aws_default_service_quotas", ServiceCode="sagemaker", PaginationConfig={"PageSize": 100}
            )
            for q in p["Quotas"]
        }
    return raw


def enums() -> dict[str, list[str]]:
    import botocore.session

    model = botocore.session.get_session().get_service_model("sagemaker")
    return {kind: list(model.shape_for(shape).enum) for kind, shape in ENUMS.items()}


def cluster_types() -> list[str]:
    import botocore.session

    return list(botocore.session.get_session().get_service_model("sagemaker").shape_for(CLUSTER_ENUM).enum)


def flat(x, path: str = "") -> dict:
    """`x` as {path: leaf}, rows keyed by their type and dates left out: what check compares."""
    if isinstance(x, list) and x and all(isinstance(i, dict) and "type" in i for i in x):
        x = {i["type"]: i for i in x}
    if not isinstance(x, dict):
        return {path: x}
    return {k: v for key, value in x.items() if key != "as_of" for k, v in flat(value, f"{path}/{key}").items()}


def differences(session, table: dict) -> list[str]:
    """Each value the table holds that AWS now lists otherwise, dates aside (empty: none)."""
    have, now = flat(table), flat(build(read(session), enums(), "", table["account_quotas"], cluster_types()))
    return [
        f"{k}: the table has {have.get(k)}, AWS {now.get(k)}"
        for k in sorted(have.keys() | now.keys())
        if have.get(k) != now.get(k)
    ]


def main(argv: list[str]) -> int:
    if argv not in (["check"], ["write"]):  # before the session: no AWS call, no .env
        print(__doc__, file=sys.stderr)
        return 2
    sys.path.insert(0, str(REPO))  # tests.spike.sm and tests.harness.testenv (a worktree searches up for .env)
    from botocore.exceptions import BotoCoreError, ClientError
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True), override=False)  # GPUBOX_AWS_* before tests.spike.sm reads them
    from tests.spike import sm

    table = json.loads(TABLE.read_text(encoding="utf-8"))
    try:
        session = sm.session(read_only=True)
        if argv == ["check"]:
            diffs = differences(session, table)
            print("\n".join(diffs) or "every value matches AWS")
        else:
            new = build(
                read(session),
                enums(),
                datetime.now(timezone.utc).date().isoformat(),
                table["account_quotas"],
                cluster_types(),
            )
            TABLE.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")
            diffs = []
    except ClientError as e:
        print(f"AWS error: {e.response.get('Error', {}).get('Code', 'ClientError')}", file=sys.stderr)  # the code only
        return 1
    except (BotoCoreError, RuntimeError) as e:  # RuntimeError: the identity pin, whose text names the account
        print(f"AWS error: {type(e).__name__}", file=sys.stderr)
        return 1
    print(f"reads: {dict(PAGES)} pages", file=sys.stderr)
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
