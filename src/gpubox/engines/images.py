"""Pinned SageMaker DLC images (`engines.lock.json` v2, deployment spec 3.1). A family (ray, tei, vllm, sglang) has one
variant per accelerator (sglang only a GPU one), and vLLM one more for Graviton CPUs; plan picks the family by task and
goal (contracts/select/) and the variant by the instance."""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import resources

from gpubox import instances
from gpubox.errors import GpuboxError

DIGEST_URI = re.compile(r"^\d{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com/[a-z0-9._/-]+@sha256:[0-9a-f]{64}\Z")
FAMILIES = {
    "ray": {"cpu": "ray-cpu", "gpu": "ray-cuda"},
    "tei": {"cpu": "tei-cpu", "gpu": "tei-cuda"},
    "vllm": {"gpu": "vllm", "cpu-arm64": "vllm-cpu"},  # vllm-cpu: AWS's arm64 vLLM image, Graviton 3 and later
    "sglang": {"gpu": "sglang"},  # AWS's SGLang DLC, for the diffusion pipelines it runs natively
}
VLLM_FLOOR = (0, 14, 1)  # CVE-2026-24779, the MediaConnector SSRF allowlist bypass, is fixed in 0.14.1
GPU_3_1, GPU_4_1 = "al2-ami-sagemaker-inference-gpu-3-1", "al2023-ami-sagemaker-inference-gpu-4-1"
_GPU_2 = frozenset({"p4d", "p4de", "g4dn", "g5", "p5", "g6", "g6e"})
_GPU_3_1 = _GPU_2 | {"p5e", "p5en"}
# Each InferenceAmiVersion and the families AWS lists for it, https://docs.aws.amazon.com/sagemaker/latest/dg/inference-gpu-drivers.html
# ("Current versions and supported instance families"); its "ml.p6.*" read as p6-b200 and p6-b300 (unverified: research
# 2026-10-22-instance-types section 10). tests/unit/test_hardware_rules.py holds each name to botocore's enum.
AMI_FAMILIES = {
    "al2-ami-sagemaker-inference-gpu-2": _GPU_2,
    "al2-ami-sagemaker-inference-gpu-2-1": _GPU_2,
    GPU_3_1: _GPU_3_1,
    GPU_4_1: _GPU_3_1 | {"p6-b200", "p6-b300", "g7", "g7e"},
}
# Instance families by how their GPUs connect (a copy's tensor parallel all-reduces over it). NVLINK: NVSwitch/NVLink,
# AWS's family pages (https://aws.amazon.com/ec2/instance-types/p4/, /p5/, /p6/). PCIE: GPU to GPU over PCIe, no NVLink
# on the card: T4 https://www.nvidia.com/en-us/data-center/tesla-t4/,
# A10G https://www.nvidia.com/en-us/data-center/products/a10-gpu/, L4 https://www.nvidia.com/en-us/data-center/l4/,
# L40S https://www.nvidia.com/en-us/data-center/l40s/, RTX PRO 4500 and
# 6000 Blackwell Server Edition https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/
NVLINK = frozenset({"p4d", "p4de", "p5", "p5e", "p5en", "p6-b200", "p6-b300"})
PCIE = frozenset({"g4dn", "g5", "g6", "g6e", "g7", "g7e"})


@dataclass(frozen=True)
class Engine:
    key: str
    uri: str
    tag: str
    accelerator: str  # cpu | gpu
    ami: str | None  # InferenceAmiVersion; every GPU image records one (spec section 4)
    family: str = "ray"
    version: str = ""
    fallback: bool = False
    freeze: str = (
        ""  # the pinned image's pip freeze (a Ray image: engines/freeze/<key>.txt), what vendoring resolves against
    )
    python: str = ""  # the freeze's Python (major.minor) and platform: what vendored wheels are resolved for
    platform: str = ""
    thirdparty: tuple[str, ...] = ()  # name==version of what Ray's thirdparty_files hold (they run first)
    cc: tuple[str, ...] = ()  # the GPU compute capabilities the image runs; none: no such rule (Ray CUDA: its AMI's)
    arch: str = "amd64"  # the image's CPU arch (linux/<arch>): amd64, or arm64 for vllm-cpu


@lru_cache(maxsize=1)
def lock() -> dict:
    return json.loads(resources.files("gpubox").joinpath("engines.lock.json").read_text())


def in_region(e: Engine, region: str) -> Engine:
    """The pinned image as `region`'s registry serves it (pure): the same repository and digest, from that region's
    registry account (the lock's `regions`, AWS's region availability list). Refused where AWS lists no registry
    for the image's account: AWS publishes no such image there."""
    account, rest = e.uri.split(".", 1)
    path = rest.split("/", 1)[1]
    there = lock()["regions"].get(region, {}).get(account)
    if there is None:
        repo = path.split("@", 1)[0]
        raise GpuboxError(
            "preflight",
            "image-not-in-region",
            f"AWS publishes no {repo} image ({e.key}) in {region}: "
            "its Deep Learning Containers region list has no registry for it there",
            "deploy in another region, or pick another engine",
        )
    return replace(e, uri=f"{there}.dkr.ecr.{region}.amazonaws.com/{path}")


def uris() -> dict[str, str]:
    """Every pinned image's URI in every region whose registry serves it, to its lock key (pure)."""
    out = {}
    for key in lock()["sagemaker"]:
        for region in lock()["regions"]:
            with contextlib.suppress(GpuboxError):
                out[in_region(engine(key), region).uri] = key
    return out


def served(session, e: Engine, region: str) -> Engine:
    """in_region's image, read back by its digest with ECR BatchGetImage (read-only; `session`: the person's own, as
    the operator role reads only this account's gpubox/* repos) unless the lock's `checked` regions hold it: AWS replicates its DLC images across regions, and this proves the digest is there before an
    approval. A missing digest is refused with ECR's failure code."""
    e = in_region(e, region)
    if region in lock()["checked"]:
        return e
    from gpubox.config import ECR_URI
    from gpubox.targets.aws_session import CONFIG, reads

    m = ECR_URI.match(e.uri)
    if m is None:
        raise ValueError(f"{e.key}'s lock URI isn't an ECR digest URI")
    with reads(f"read the pinned {e.key} image in {region}"):
        got = session.client("ecr", region_name=region, config=CONFIG).batch_get_image(
            registryId=m["account"], repositoryName=m["repo"], imageIds=[{"imageDigest": m["digest"]}]
        )
    if not got["images"]:
        codes = ", ".join(f["failureCode"] for f in got.get("failures", [])) or "no image"
        raise GpuboxError(
            "preflight",
            "image-not-in-region",
            f"AWS's {m['repo']} registry in {region} doesn't hold gpubox's pinned {e.key} image ({codes})",
            "deploy in another region, or pick another engine",
        )
    return e


def engine(key: str) -> Engine:
    e = lock()["sagemaker"][key]
    return Engine(
        key=key,
        uri=e["uri"],
        tag=e["tag"],
        accelerator=e["accelerator"],
        ami=e["ami"],
        family=e["family"],
        version=e["version"],
        fallback=bool(e.get("fallback")),
        freeze=e.get("freeze", ""),
        python=e.get("python", ""),
        platform=e.get("platform", ""),
        thirdparty=tuple(e.get("thirdparty", ())),
        cc=tuple(e.get("cc", ())),
        arch=e.get("arch", "amd64"),
    )


def version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", v)[:3])


def variant(family: str, accelerator: str) -> Engine:
    """The pinned image of a family for an accelerator ("gpu", "cpu" or vLLM's "cpu-arm64"). vLLM has no x86 CPU
    image: on an x86 CPU type it is refused with engine-needs-gpu (decision D5, docs/product-decisions.md, "D1 to D7
    (worker's rulings)"); its CPU image is AWS's arm64 one, for Graviton (decision C)."""
    key = FAMILIES.get(family, {}).get(accelerator)
    if key is None:
        raise GpuboxError(
            "preflight",
            "engine-needs-gpu" if family == "vllm" else "engine-unavailable",
            f"engine {family} has no {accelerator.upper()} image in gpubox's lock",
            "remove instance_type (plan picks a GPU type that fits) or set it to a GPU type, or a Graviton type for a "
            "small LLM"
            if family == "vllm"
            else "pick another engine or instance type",
        )
    return engine(key)


def for_instance(instance_type: str, family: str = "ray") -> Engine:
    """The family's variant for an allowlisted instance type's host, "gpu", "cpu" (x86) or "cpu-arm64" (Graviton),
    refused where it can't run (hardware_problem). A family with no arm64 variant takes its x86 one, which
    hardware_problem refuses on a Graviton host."""
    row = instances.load()[instance_type]
    accelerator = "gpu" if row.gpu is not None else "cpu"
    arm = f"{accelerator}-{row.arch}"
    return on_host(variant(family, arm if arm in FAMILIES.get(family, {}) else accelerator), row)


def vllm_key(instance_type: str) -> str:
    """The lock key, and so the contract file (engines.VllmCaps.load), of the vLLM image `instance_type`'s host takes: vllm-cpu
    on a Graviton CPU type, else vllm (also with no type named)."""
    row = instances.load().get(instance_type)
    return FAMILIES["vllm"]["cpu-arm64"] if row and row.gpu is None and row.arch == "arm64" else "vllm"


def instance_family(instance_type: str) -> str:
    """The part between "ml." and the size: ml.p6-b300.48xlarge's is p6-b300."""
    return instance_type.removeprefix("ml.").rsplit(".", 1)[0]


def nvlink(instance_type: str) -> bool:
    """Whether the type's GPUs share NVLink: an NVLINK family with more than one GPU."""
    return instance_family(instance_type) in NVLINK and instances.gpu_count(instance_type) > 1


def amis_for(family: str) -> list[str]:
    """The AMIs AWS lists for an instance family, in AMI_FAMILIES' order (oldest driver first)."""
    return [a for a, families in AMI_FAMILIES.items() if family in families]


def _named(e: Engine) -> str:
    return "your image" if e.key == "image" else e.key


def ami_for(e: Engine, instance_type: str) -> tuple[str | None, bool]:
    """(the InferenceAmiVersion `e` runs with on `instance_type`, whether it is the image's own) (pure): none for a CPU
    image; the image's own AMI where AWS lists the family for it (AMI_FAMILIES); else, for a pinned CUDA 12 image
    (gpu-3-1's: Ray CUDA), gpu-4-1 where AWS lists the family for that, which gpubox hasn't run (a newer driver runs
    CUDA 12 code: the AWS page above; decision D, product-decisions 2026-10-22). Else refused. An own image's AMI is
    the one own_image.engine_for resolved and checked for the family."""
    if e.ami is None:
        return None, True
    family = instance_family(instance_type)
    if family in AMI_FAMILIES.get(e.ami, ()):
        return e.ami, True
    if e.ami == GPU_3_1 and e.key != "image" and family in AMI_FAMILIES[GPU_4_1]:
        return GPU_4_1, False
    listed = amis_for(family)
    raise GpuboxError(
        "preflight",
        "instance-not-allowed",
        f"no SageMaker AMI for {family} runs {_named(e)}"
        + (f": AWS lists {family} for {', '.join(listed)} only" if listed else ""),
        "set instance_type in gpubox.toml (or pass --instance-type) to another GPU type",
    )


def arch_problem(name: str, row: instances.Instance, arch: str = "amd64") -> GpuboxError | None:
    """hardware_problem's first rule, which an own image meets before plan has read it: the image's CPU arch is the
    host's. Every pinned image but vllm-cpu (arm64) is linux/amd64, and so is an own image (own_image.resolve)."""
    if row.arch == arch:
        return None
    what = "your image is" if name == "your image" else f"{name}'s pinned image is"
    kind, a = ("x86", "an") if arch == "amd64" else ("Graviton", "a")
    return GpuboxError(
        "preflight",
        "engine-unavailable",
        f"{what} {kind} only (linux/{arch}); {row.type} has an {row.arch} host",
        f"pick {a} {kind} {'GPU' if row.gpu else 'CPU'} type: set instance_type in "
        "gpubox.toml (or pass --instance-type) to one",
    )


def hardware_problem(e: Engine, row: instances.Instance) -> GpuboxError | None:
    """Why `e` can't run on `row`'s host (pure; research 2026-10-22-instance-types section 4), or None: the first of the
    image's CPU arch, the GPU's compute capability in the image's `cc`, and an AMI for the family (ami_for)."""
    host = arch_problem(_named(e), row, e.arch)
    if host is not None:
        return host
    cc = str((row.gpu or {}).get("compute_capability") or "")
    if e.cc and version_tuple(cc) not in {version_tuple(c) for c in e.cc}:
        return GpuboxError(
            "preflight",
            "instance-not-allowed",
            f"{e.key} {e.version} doesn't run on {row.type}'s GPU "
            f"(compute capability {cc or 'unknown'}): it runs {', '.join(e.cc)}",
            "set instance_type in gpubox.toml (or pass --instance-type) to another GPU type",
        )
    try:
        ami_for(e, row.type)
    except GpuboxError as err:
        return err
    return None


def on_host(e: Engine, row: instances.Instance) -> Engine:
    """`e`, or hardware_problem's refusal where it can't run on `row`."""
    problem = hardware_problem(e, row)
    if problem is not None:
        raise problem
    return e
