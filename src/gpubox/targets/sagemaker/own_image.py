"""Own images (deployment spec 3.3-3.7, decisions-2026-10-16): same-account, same-region gpubox/* ECR repositories,
pinned to a digest at plan; the image config read best effort for the contract checks and the GPU AMI. gpubox never
pushes or deletes images. Every own image runs as gpubox-runtime, the one runtime role (residual: plan warns)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
from botocore.exceptions import BotoCoreError, ClientError

from gpubox import instances
from gpubox.config import ECR_URI, GPU_AMIS
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.targets.aws_session import scrub
from gpubox.targets.sagemaker.aws import IMAGE_MIN_VERSION, Stack, version_tuple

# AWS's DLC and TEI registries in every region (engines.lock.json's `regions`; bootstrap PullDlcImages)
DLC_ACCOUNTS = frozenset(a for m in images.lock()["regions"].values() for a in m.values() if a)
OWN_PREFIX = "gpubox/"
MEDIA = [
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.docker.distribution.manifest.v2+json",
]
INDEX_MEDIA = {MEDIA[0], MEDIA[2]}
CONFIG_CAP = 1 << 20
# Each AMI as its (driver branch, CUDA) pair (spec 3.7), in the order plan tries them.
AMIS = (("al2-ami-sagemaker-inference-gpu-3-1", 550, (12, 4)), ("al2023-ami-sagemaker-inference-gpu-4-1", 580, (13, 0)))
LARGE_BYTES = 10 * 10**9  # spec 3.3: warn above 10 GB compressed (opinion)
SHARED_ROLE = {  # the one runtime role's reach, whole: ReadArtifacts, PullOwnImages (Task 12), Logs (bootstrap.yaml)
    "code": "image-shared-role",
    "message": "your image runs as gpubox-runtime, the one runtime role: its code can read every gpubox app's "
    "weights, bundles and deps in this account's bucket, pull every gpubox/* image (other apps' code), and, with "
    "network open, write to any SageMaker log group in the account, so it could forge lines in another deployment's "
    "logs, which gpubox logs relays. Isolated, it has no egress, but it could return what it reads in a reply. Deploy "
    "only images you trust (decided 2026-10-16: one runtime role)",
}
UNSUPPORTED = {
    "code": "image-unsupported",
    "message": "an AWS Deep Learning Container outside gpubox's lock: unsupported. gpubox pinned the digest you gave and "
    "read nothing else (its config checks didn't run); it pulls with the runtime role's existing DLC grant",
}
KEEP_DIGEST = {
    "code": "image-keep-digest",
    "message": "the deployment runs the digest plan pinned, and every copy that starts pulls it again, a wake from 0 "
    "copies too: keep that digest in ECR while the deployment exists. An ECR lifecycle rule that expires untagged "
    "images deletes it once the tag moves to a new push, and the next start then fails to pull. After a push, plan "
    "and deploy again",
}


@dataclass(frozen=True)
class ImageRef:
    account: str
    region: str
    repo: str
    tag: str | None
    digest: str | None

    @property
    def dlc(self) -> bool:
        return self.account in DLC_ACCOUNTS

    @property
    def registry(self) -> str:
        return f"{self.account}.dkr.ecr.{self.region}.amazonaws.com"


def parse(uri: str) -> ImageRef:
    m = ECR_URI.match(uri)
    if not m:
        raise GpuboxError("preflight", "bad-config", f"{shown(uri)} isn't an ECR image URI", "see gpubox.toml `image`")
    return ImageRef(m["account"], m["region"], m["repo"], m["tag"], m["digest"])


def check_location(ref: ImageRef, *, account: str, region: str) -> None:
    """Same region for every image; then an AWS DLC by digest only (decisions-2026-10-16: unchecked, no new IAM),
    else this account's gpubox/* repositories (bootstrap 0.10's grants)."""
    if ref.region != region:
        raise GpuboxError(
            "preflight",
            "image-wrong-region",
            f"the image is in {ref.region}; this deployment is in {region}, and SageMaker pulls from its own region",
            f"push it to {region}",
        )
    if ref.dlc:
        if not ref.digest:
            raise GpuboxError(
                "preflight",
                "image-needs-digest",
                "an AWS DLC outside gpubox's lock is accepted by digest only",
                "write the image as <repo>@sha256:<digest>",
            )
        key = locked_engine(ref)
        if key is not None:  # gpubox's own: engine = runs it with its lint, image = would skip that
            family = images.lock()["sagemaker"][key]["family"]
            fix = (
                f'remove image = and set engine = "{family}"'
                if family != "ray"
                else 'remove image =: gpubox runs its own Ray image for your [code] (task = "custom")'
            )
            raise GpuboxError(
                "preflight",
                "image-is-an-engine",
                f"{shown(ref.repo)}@{ref.digest[:19]} is gpubox's "
                f"own {key} image (engines.lock.json); as image = it would skip the checks engine = "
                "runs (isolation, the engine env allowlist, the vLLM floor)",
                fix,
            )
        return
    if ref.account != account or not ref.repo.startswith(OWN_PREFIX):
        raise GpuboxError(
            "preflight",
            "image-foreign-repo",
            f"{shown(ref.repo)} isn't one of this account's gpubox/* "
            "repositories, the only ones gpubox-runtime may pull (bootstrap 0.10)",
            f"push the image to {account}.dkr.ecr.{region}.amazonaws.com/gpubox/<name>",
        )


def locked_engine(ref: ImageRef) -> str | None:
    """The engines.lock.json key whose image `ref` is (pure): the same account, repo and digest as the lock's image in
    ref's region (images.in_region); None for any other image, and in a region the lock doesn't map."""
    for uri, key in images.uris().items():
        m = ECR_URI.match(uri)
        if m and (m["account"], m["region"], m["repo"], m["digest"]) == (ref.account, ref.region, ref.repo, ref.digest):
            return key
    return None


@dataclass(frozen=True)
class Pinned:
    ref: ImageRef
    digest: str
    size: int | None
    pushed_at: str | None
    config: dict | None  # None: not read (denied, or an AWS DLC: Task 14)
    warnings: tuple[dict, ...] = ()

    @property
    def uri(self) -> str:
        return f"{self.ref.registry}/{self.ref.repo}@{self.digest}"


def amd64_child(manifest: dict) -> str | None:
    for m in manifest.get("manifests", []):
        p = m.get("platform", {})
        if (p.get("os"), p.get("architecture")) == ("linux", "amd64"):
            return m.get("digest")
    return None


def resolve(manifest: dict, media_type: str | None) -> str | None:
    """Spec 3.4's index step (pure): an index (OCI, or a Docker manifest list; ECR's imageManifestMediaType, else the
    body's mediaType) to its linux/amd64 child's digest; None for a plain manifest. An index with no such child stops
    before any create (Review Focus 5)."""
    if (media_type or manifest.get("mediaType")) not in INDEX_MEDIA:
        return None
    child = amd64_child(manifest)
    if child is None:
        raise GpuboxError(
            "preflight",
            "image-not-amd64",
            "the image's index has no linux/amd64 image",
            "build for linux/amd64 (docker buildx --platform linux/amd64)",
        )
    return child


def require_bootstrap(stack: Stack, ref: ImageRef) -> None:
    """An own image needs bootstrap 0.10.0-draft's PullOwnImages and ReadOwnImages (Task 12); an AWS DLC only 0.9.1's
    PullDlcImages (ruling R11: no stack update for what doesn't use the new rights). Pure. A version gpubox can't read
    is refused, never compared (version_tuple gives None)."""
    if ref.dlc:
        return
    v = version_tuple(stack.version)
    if v is None or v < IMAGE_MIN_VERSION:
        raise GpuboxError(
            "preflight",
            "image-needs-bootstrap",
            f"bootstrap {shown(stack.version)} has no own-image rights: image = from gpubox/* needs 0.10.0-draft",
            f"an admin updates the stack with the command gpubox bootstrap print --region {stack.region} gives",
        )


def own_models(reqs: list[dict]) -> list[tuple[dict, str]]:
    """The Model requests of a deploy that run an image of the user's (pure): any whose image gpubox's lock doesn't
    name, with that image. The apply records each from DescribeModel (receipt.images)."""
    ours = images.uris()
    return [
        (r, r["request"]["PrimaryContainer"]["Image"])
        for r in reqs
        if r["kind"] == "model"
        and r["action"] in {"create", "none"}
        and r["request"]["PrimaryContainer"]["Image"] not in ours
    ]


def plan_warnings(p: Pinned) -> list[dict]:
    """What plan says about an image (pure): the one runtime role's reach, keeping the pinned digest (own images; AWS
    keeps its DLCs' digests), then pin's own warnings (the contract checks, or Task 14's image-unsupported)."""
    return [dict(SHARED_ROLE), *([] if p.ref.dlc else [dict(KEEP_DIGEST)]), *p.warnings]


def fetch_blob(url: str, digest: str) -> bytes:
    """The config blob from ECR's presigned URL (https on amazonaws.com only), capped, checked against its digest."""
    host = urlparse(url).hostname or ""
    if urlparse(url).scheme != "https" or not host.endswith(".amazonaws.com"):
        raise ValueError("unexpected config URL")
    with httpx.stream("GET", url, timeout=60, follow_redirects=False) as r:
        r.raise_for_status()
        data = b""
        for chunk in r.iter_bytes():
            data += chunk
            if len(data) > CONFIG_CAP:
                raise ValueError("config blob over the cap")
    if "sha256:" + hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("config blob digest mismatch")
    return data


REPO_FIX = (
    "the repository does not exist: create it in the deployment's region (aws ecr create-repository "
    "--repository-name {repo}), push the image to it, then plan again"
)
DENIED_FIX = (
    "bootstrap 0.10 grants the read, so look at what else can refuse it: a repository policy, an SCP, "
    "a permissions boundary on the gpubox role, or the repository's KMS key"
)


def _ecr_error(e: Exception, what: str, repo: str) -> GpuboxError:
    code = str(getattr(e, "response", {}).get("Error", {}).get("Code", ""))
    if code == "RepositoryNotFoundException":  # gpubox never makes the repository (trial 21)
        return GpuboxError("preflight", "image-not-found", f"{what}: {code}", REPO_FIX.format(repo=repo))
    if code == "ImageNotFoundException":
        return GpuboxError("preflight", "image-not-found", f"{what}: {code}", "push the image, then plan again")
    if code == "AccessDeniedException":
        return GpuboxError("preflight", "image-denied", f"{what}: the gpubox role can't read it", DENIED_FIX)
    return GpuboxError("preflight", "image-read", f"{what}: {scrub(shown(str(e)))[:300]}", "plan again")


def manifest_of(got: dict) -> tuple[dict, str | None]:
    """A BatchGetImage answer's first image (pure): its manifest and ECR's media type. An empty answer (the image is
    in `failures`) or a manifest that isn't JSON is image-not-found."""
    try:
        image = got["images"][0]
        return json.loads(image["imageManifest"]), image.get("imageManifestMediaType")
    except (IndexError, KeyError, ValueError, TypeError) as e:
        raise GpuboxError(
            "preflight",
            "image-not-found",
            f"ECR returned no readable manifest for the image ({type(e).__name__})",
            "push the image, then plan again",
        ) from e


def config_unread(e: Exception) -> dict:
    return {
        "code": "image-config-unread",
        "message": f"gpubox couldn't read the image config ({type(e).__name__}), so "
        "its contract checks didn't run; a GPU image then needs gpu_ami",
    }


def summarize(ref: ImageRef, detail: dict, digest: str, manifest: dict, config: dict | None, warnings) -> Pinned:
    """What pin reports once ECR has answered (pure): size from the layers (else DescribeImages'), the push time, the
    contract checks on a config read, and the large-image warning."""
    size = sum(int(layer.get("size", 0)) for layer in manifest.get("layers", [])) or detail.get("imageSizeInBytes")
    pushed = str(detail["imagePushedAt"]) if detail.get("imagePushedAt") else None
    out = list(warnings)
    if config is not None and not isinstance(config, dict):  # audit 2026-11-17: a readable blob that isn't an object
        config, out = None, [*out, config_unread(TypeError("the image config isn't a JSON object"))]
    if config is not None:
        out += checks(config)
    if size and size > LARGE_BYTES:
        out.append(
            {
                "code": "image-large",
                "message": f"the image is {size // 10**9} GB compressed: every "
                "instance pulls it before the first copy starts",
            }
        )
    return Pinned(ref, digest, size, pushed, config, tuple(out))


def pin(ecr, ref: ImageRef, *, fetch=fetch_blob) -> Pinned:
    """Spec 3.4: a tag to its digest (DescribeImages), an index to its linux/amd64 child (BatchGetImage), then the
    config blob (GetDownloadUrlForLayer), best effort: a refused or failed read skips the checks with a warning. The
    replies are read by manifest_of, resolve and summarize (pure)."""
    if ref.dlc:  # no ECR read: the operator has none on AWS's accounts (spike D), and gets none (no new IAM)
        return Pinned(ref, ref.digest or "", None, None, None, (dict(UNSUPPORTED),))
    ids = [{"imageDigest": ref.digest}] if ref.digest else [{"imageTag": ref.tag}]
    try:
        detail = ecr.describe_images(repositoryName=ref.repo, imageIds=ids)["imageDetails"][0]
        digest = detail["imageDigest"]
        got = ecr.batch_get_image(repositoryName=ref.repo, imageIds=[{"imageDigest": digest}], acceptedMediaTypes=MEDIA)
        manifest, media = manifest_of(got)
        child = resolve(manifest, media)  # raises image-not-amd64
        if child is not None:
            digest = child
            got = ecr.batch_get_image(
                repositoryName=ref.repo, imageIds=[{"imageDigest": child}], acceptedMediaTypes=MEDIA
            )
            manifest, _ = manifest_of(got)
    except (ClientError, BotoCoreError) as e:
        raise _ecr_error(e, f"read {ref.repo}", ref.repo) from e
    except (IndexError, KeyError) as e:  # DescribeImages found nothing
        raise GpuboxError(
            "preflight",
            "image-not-found",
            f"read {shown(ref.repo)}: ECR has no such image ({type(e).__name__})",
            "push the image, then plan again",
        ) from e
    warnings, config = [], None
    try:
        cfg_digest = manifest["config"]["digest"]
        url = ecr.get_download_url_for_layer(repositoryName=ref.repo, layerDigest=cfg_digest)["downloadUrl"]
        config = json.loads(fetch(url, cfg_digest))
    except (ClientError, BotoCoreError, KeyError, ValueError, httpx.HTTPError) as e:
        warnings.append(config_unread(e))
    return summarize(ref, detail, digest, manifest, config, warnings)


def checks(config: dict) -> list[dict]:
    """Spec 3.3's static checks (pure): amd64 stops; entrypoint, port, user and tini warn."""
    if (config.get("architecture"), config.get("os")) != ("amd64", "linux"):
        raise GpuboxError(
            "preflight",
            "image-not-amd64",
            f"the image is {config.get('os')}/{config.get('architecture')}"
            "; gpubox runs an own image on x86 (linux/amd64) types only",
            "build for linux/amd64",
        )
    c = config.get("config", {}) or {}
    entry, ports = c.get("Entrypoint") or [], set((c.get("ExposedPorts") or {}).keys())
    user = (c.get("User") or "").split(":", 1)[0]
    out = []
    if not entry:
        out.append(
            {
                "code": "image-no-entrypoint",
                "message": "the image has no ENTRYPOINT: SageMaker runs "
                "`docker run <image> serve`, so `serve` must be a command on its PATH",
            }
        )
    if ports and "8080/tcp" not in ports:
        out.append(
            {
                "code": "image-port",
                "message": f"the image exposes {', '.join(sorted(ports))}; SageMaker calls "
                "port 8080 (/ping and /invocations)",
            }
        )
    if user not in {"", "root", "0"}:
        out.append(
            {
                "code": "image-non-root",
                "message": f"the image runs as user {shown(user)}; SageMaker expects root "
                "(spike C: a uid 1000 server still served)",
            }
        )
    if entry and str(entry[0]).rsplit("/", 1)[-1].startswith("tini"):
        out.append({"code": "image-tini", "message": "tini as the entrypoint isn't supported by SageMaker"})
    return out


_CLAUSE = re.compile(r"(cuda|driver|brand)(>=|<=|==|<|>|=)([A-Za-z0-9.]+)")


def _version(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:2])


def _holds(clause: str, driver: int, cuda: tuple[int, int]) -> bool:
    found = _CLAUSE.findall(clause)
    if not found:
        return False  # nothing readable: not a match, so plan asks for gpu_ami
    for key, op, val in found:
        if key == "brand":
            if val != "tesla":  # the allowlist's GPUs are data-center parts (NVIDIA's brand=tesla)
                return False
            continue
        digits = _version(val)
        if not digits:
            return False
        have, want = (cuda, digits) if key == "cuda" else ((driver,), (digits[0],))
        ok = {
            ">=": have >= want,
            "<=": have <= want,
            "==": have == want,
            "=": have == want,
            ">": have > want,
            "<": have < want,
        }[op]
        if not ok:
            return False
    return True


def cuda_ami(env: list[str], instance_type: str) -> str | None:
    """Spec 3.7: NVIDIA_REQUIRE_CUDA's space-separated clauses are ORed, a clause's comma-separated constraints are
    ANDed; the first AMI (gpu-3-1, then gpu-4-1) AWS lists for the instance's family (images.AMI_FAMILIES: gpu-3-1
    isn't on p6, g7 or g7e) that one clause holds on wins. CUDA_VERSION only as a fallback; neither is None (plan asks
    for gpu_ami)."""
    vals = dict(x.split("=", 1) for x in env if "=" in x)
    family = images.instance_family(instance_type)
    amis = [a for a in AMIS if family in images.AMI_FAMILIES[a[0]]]
    req = vals.get("NVIDIA_REQUIRE_CUDA", "").split()
    if req:
        for ami, driver, cuda in amis:
            if any(_holds(clause, driver, cuda) for clause in req):
                return ami
        return None
    if "CUDA_VERSION" in vals:
        want = _version(vals["CUDA_VERSION"])
        if not want:
            return None
        return next((ami for ami, _, cuda in amis if cuda >= want), None)
    return None


def engine_for(p: Pinned, instance_type: str, gpu_ami: str) -> images.Engine:
    """The image's Engine on `instance_type`, refused where it can't run (images.hardware_problem: an x86 host, an AMI
    AWS lists for the family). A gpu_ami AWS doesn't list for the family is refused, never swapped: the fix names the
    AMI the image's CUDA needs there (cuda_ami), else the ones AWS lists."""
    row = instances.load()[instance_type]
    ami = None
    if row.gpu is not None:
        env = ((p.config or {}).get("config") or {}).get("Env") or []
        fit, family = cuda_ami(env, instance_type), images.instance_family(instance_type)
        listed = images.amis_for(family)
        if gpu_ami and listed and gpu_ami not in listed:
            raise GpuboxError(
                "preflight",
                "instance-not-allowed",
                f"gpu_ami {gpu_ami} isn't one AWS lists for {family}: it lists {', '.join(listed)}",
                f"set gpu_ami in gpubox.toml to {fit}, the one the image's CUDA needs there"
                if fit
                else f"set gpu_ami in gpubox.toml to one of {', '.join(listed)}",
            )
        ami = gpu_ami or fit
        if ami is None:
            raise GpuboxError(
                "preflight",
                "image-needs-gpu-ami",
                "gpubox can't tell which GPU driver the image needs "
                "(no NVIDIA_REQUIRE_CUDA or CUDA_VERSION it can match)",
                f"set gpu_ami in gpubox.toml to one of {', '.join(GPU_AMIS)}",
            )
    tag = p.ref.tag or p.digest[:19]
    accelerator = "gpu" if row.gpu is not None else "cpu"
    return images.on_host(images.Engine("image", p.uri, tag, accelerator, ami, family="image"), row)
