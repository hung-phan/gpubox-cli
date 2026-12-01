"""Own images (deployment spec 3.3-3.7): URI, location, digest pinning, config checks, CUDA to AMI. Review Focus 5."""

import dataclasses
import json

import pytest

from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker import own_image as oi
from gpubox.targets.sagemaker.aws import Stack

URI = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/my-server:v3"
D1, D2 = "sha256:" + "1" * 64, "sha256:" + "2" * 64
DJL = "763104351884.dkr.ecr.us-east-1.amazonaws.com/djl-inference@sha256:" + "3" * 64  # an AWS DLC outside the lock
G6 = "ml.g6.xlarge"  # AWS lists both AMIs for g6, so cuda_ami reads the clauses alone


def test_parse_and_location():
    ref = oi.parse(URI)
    assert (ref.account, ref.region, ref.repo, ref.tag, ref.digest, ref.dlc) == (
        "123456789012",
        "us-east-1",
        "gpubox/my-server",
        "v3",
        None,
        False,
    )
    oi.check_location(ref, account="123456789012", region="us-east-1")


@pytest.mark.parametrize(
    ("uri", "code"),
    [
        ("123456789012.dkr.ecr.us-east-1.amazonaws.com/other/my-server:v3", "image-foreign-repo"),
        ("222222222222.dkr.ecr.us-east-1.amazonaws.com/gpubox/my-server:v3", "image-foreign-repo"),
        ("123456789012.dkr.ecr.us-west-2.amazonaws.com/gpubox/my-server:v3", "image-wrong-region"),
    ],
)
def test_a_repo_outside_gpubox_in_this_account_and_region_is_refused(uri, code):
    with pytest.raises(GpuboxError) as e:  # Review Focus 5: refused before any create
        oi.check_location(oi.parse(uri), account="123456789012", region="us-east-1")
    assert e.value.code == code


def test_an_index_pins_its_linux_amd64_child():
    index = {
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {"digest": D1, "platform": {"os": "linux", "architecture": "arm64"}},
            {"digest": D2, "platform": {"os": "linux", "architecture": "amd64"}},
        ],
    }
    assert oi.amd64_child(index) == D2
    arm_only = {**index, "manifests": index["manifests"][:1]}
    assert oi.amd64_child(arm_only) is None  # Review Focus 5: pin() stops with image-not-amd64


OCI_INDEX = "application/vnd.oci.image.index.v1+json"
DOCKER_LIST = "application/vnd.docker.distribution.manifest.list.v2+json"
PLATFORMS = [
    {"digest": D1, "platform": {"os": "linux", "architecture": "arm64"}},
    {"digest": D2, "platform": {"os": "linux", "architecture": "amd64"}},
]


@pytest.mark.parametrize("kind", [OCI_INDEX, DOCKER_LIST])
def test_resolve_takes_an_index_to_its_amd64_child_and_stops_without_one(kind):
    # Review Focus 5 through pin's own step (pin calls resolve on BatchGetImage's reply), with no ECR needed
    assert oi.resolve({"mediaType": kind, "manifests": PLATFORMS}, None) == D2  # the body's media type
    assert oi.resolve({"manifests": PLATFORMS}, kind) == D2  # ECR's imageManifestMediaType when the body has none
    with pytest.raises(GpuboxError) as e:
        oi.resolve({"mediaType": kind, "manifests": PLATFORMS[:1]}, None)
    assert e.value.code == "image-not-amd64" and "linux/amd64" in e.value.fix


def test_resolve_leaves_a_plain_manifest_as_it_is():
    plain = {"mediaType": "application/vnd.oci.image.manifest.v1+json", "config": {"digest": D1}, "layers": []}
    assert oi.resolve(plain, None) is None
    assert oi.resolve({"config": {"digest": D1}}, "application/vnd.docker.distribution.manifest.v2+json") is None


def stack(version):
    return Stack(
        "gpubox",
        "arn:aws:iam::123456789012:role/gpubox",
        "arn:aws:iam::123456789012:role/gpubox-runtime",
        "gpubox-123456789012-us-east-1",
        version,
    )


@pytest.mark.parametrize("version", ["0.9.1-draft", "0.9-draft", "garbage", ""])
def test_an_own_image_needs_bootstrap_0_10_and_an_unreadable_version_is_refused(version):
    with pytest.raises(GpuboxError) as e:  # a classified refusal, never None < (0, 10, 0)'s TypeError
        oi.require_bootstrap(dataclasses.replace(stack(version), region="us-west-2"), oi.parse(URI))
    assert e.value.code == "image-needs-bootstrap" and "gpubox bootstrap print --region us-west-2" in e.value.fix


def test_a_0_10_stack_takes_an_own_image_and_an_aws_dlc_needs_no_update():
    for version in ("0.10.0-draft", "0.11-draft"):
        oi.require_bootstrap(stack(version), oi.parse(URI))
    oi.require_bootstrap(stack("0.9.1-draft"), oi.parse(DJL))  # R11: PullDlcImages is 0.9.1's; no new right


def test_the_shared_role_warning_names_everything_the_one_role_reaches():
    says = oi.SHARED_ROLE["message"]  # decided 2026-10-16: one runtime role, its residual said whole
    assert "weights, bundles and deps" in says and "gpubox/* image" in says and "SageMaker log group" in says


def test_plan_warns_to_keep_an_own_images_pinned_digest():
    unread = {"code": "image-config-unread", "message": "x"}
    own = oi.Pinned(oi.parse(URI), D1, 1, None, None, (unread,))
    codes = [w["code"] for w in oi.plan_warnings(own)]
    assert codes == ["image-shared-role", "image-keep-digest", "image-config-unread"]
    says = oi.KEEP_DIGEST["message"]
    assert "lifecycle" in says and "wake from 0 copies" in says and "plan and deploy again" in says


def config(**c):
    return {"architecture": "amd64", "os": "linux", "config": c}


def test_the_contract_checks_warn_and_stop_as_spec_3_3_says():
    assert oi.checks(config(Entrypoint=["/serve"], ExposedPorts={"8080/tcp": {}}, User="")) == []
    codes = {w["code"] for w in oi.checks(config(Entrypoint=[], ExposedPorts={"7860/tcp": {}}, User="1000"))}
    assert codes == {"image-no-entrypoint", "image-port", "image-non-root"}
    assert {w["code"] for w in oi.checks(config(Entrypoint=["/usr/bin/tini", "--"]))} == {"image-tini"}
    with pytest.raises(GpuboxError) as e:
        oi.checks({"architecture": "arm64", "os": "linux", "config": {}})
    assert e.value.code == "image-not-amd64"


@pytest.mark.parametrize(
    ("require", "ami"),
    [
        # gpubox's own Ray CUDA image: CUDA 12.9, with a 550 alternative (spec 3.7, M0 (e))
        (
            "cuda>=12.9 brand=tesla,driver>=535,driver<536 brand=tesla,driver>=550,driver<551",
            "al2-ami-sagemaker-inference-gpu-3-1",
        ),
        ("cuda>=12.4", "al2-ami-sagemaker-inference-gpu-3-1"),
        ("cuda>=12.8", "al2023-ami-sagemaker-inference-gpu-4-1"),
        ("cuda>=13.1", None),
    ],
)
def test_cuda_to_ami_reads_nvidia_require_cuda_with_or_and_semantics(require, ami):
    assert oi.cuda_ami([f"NVIDIA_REQUIRE_CUDA={require}"], G6) == ami


def test_cuda_version_is_only_a_fallback_and_nothing_means_ask():
    assert oi.cuda_ami(["CUDA_VERSION=12.2.0"], G6) == "al2-ami-sagemaker-inference-gpu-3-1"
    assert oi.cuda_ami(["PATH=/usr/bin"], G6) is None


def test_a_gpu_image_with_no_cuda_hint_needs_gpu_ami():
    p = oi.Pinned(oi.parse(URI), D1, 1, None, config(Env=["PATH=/x"]), ())
    with pytest.raises(GpuboxError) as e:
        oi.engine_for(p, "ml.g6.xlarge", "")
    assert e.value.code == "image-needs-gpu-ami"
    assert (
        oi.engine_for(p, "ml.g6.xlarge", "al2023-ami-sagemaker-inference-gpu-4-1").ami
        == "al2023-ami-sagemaker-inference-gpu-4-1"
    )
    assert oi.engine_for(p, "ml.c6i.xlarge", "").ami is None


@pytest.mark.parametrize("url", ["http://x.s3.amazonaws.com/b", "https://evil.example.com/b", "https:///b"])
def test_the_config_blob_comes_only_from_https_on_amazonaws(url):
    with pytest.raises(ValueError, match="unexpected config URL"):
        oi.fetch_blob(url, D1)  # refused before any connection


def test_ecr_errors_are_classified_with_a_fix():
    from botocore.exceptions import ClientError

    def err(code):
        return ClientError({"Error": {"Code": code, "Message": "m"}}, "DescribeImages")

    assert oi._ecr_error(err("ImageNotFoundException"), "read r", "gpubox/r").code == "image-not-found"
    no_repo = oi._ecr_error(
        err("RepositoryNotFoundException"), "read r", "gpubox/r"
    )  # trial 21: the fix says to create it
    assert (
        no_repo.code == "image-not-found"
        and "create it" in no_repo.fix
        and "--repository-name gpubox/r)" in no_repo.fix
    )
    assert "create" not in oi._ecr_error(err("ImageNotFoundException"), "read r", "gpubox/r").fix
    denied = oi._ecr_error(err("AccessDeniedException"), "read r", "gpubox/r")
    assert denied.code == "image-denied" and "repository policy" in denied.fix
    assert oi._ecr_error(err("ThrottlingException"), "read r", "gpubox/r").code == "image-read"


def test_a_large_image_and_a_digest_pin_keep_their_uri():
    ref = oi.parse("123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/my-server@" + D1)
    p = oi.Pinned(ref, D2, 1, None, None, ())
    assert p.uri == "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/my-server@" + D2
    assert oi.engine_for(p, "ml.c6i.xlarge", "").tag == D2[:19]  # no tag: the digest's head names it


def test_a_non_ecr_uri_is_refused_and_a_non_tesla_brand_holds_nowhere():
    with pytest.raises(GpuboxError) as e:
        oi.parse("docker.io/library/python:3.13")
    assert e.value.code == "bad-config"
    assert oi.cuda_ami(["NVIDIA_REQUIRE_CUDA=brand=geforce,cuda>=12.4"], G6) is None


def test_a_fallback_ecr_error_carries_no_arn_or_account():
    from botocore.exceptions import ClientError

    msg = "User: arn:aws:sts::123456789012:assumed-role/gpubox/s is not authorized to use key 123456789012"
    e = ClientError({"Error": {"Code": "KmsException", "Message": msg}}, "BatchGetImage")
    got = oi._ecr_error(e, "read gpubox/x", "gpubox/x")
    assert got.code == "image-read" and "arn:aws" not in got.cause and "123456789012" not in got.cause


def test_a_denial_after_the_bootstrap_gate_points_at_the_repository_not_the_stack():
    from botocore.exceptions import ClientError

    e = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "DescribeImages")
    fix = oi._ecr_error(e, "read gpubox/x", "gpubox/x").fix
    for word in ("repository policy", "SCP", "permissions boundary", "KMS"):
        assert word in fix
    assert "updates the stack" not in fix


@pytest.mark.parametrize(
    "env",
    [
        ["NVIDIA_REQUIRE_CUDA=driver>=abc"],
        ["NVIDIA_REQUIRE_CUDA=foo"],
        ["NVIDIA_REQUIRE_CUDA=cuda>="],
        ["CUDA_VERSION="],
        ["CUDA_VERSION=abc"],
    ],
)
def test_an_unreadable_cuda_hint_is_none_so_plan_asks_for_gpu_ami(env):
    assert oi.cuda_ami(env, G6) is None


def reply(manifest, media="application/vnd.oci.image.manifest.v1+json"):
    """A BatchGetImage answer's shape (recorded from spike C: docs/spikes/ds/c.json)."""
    return {"images": [{"imageManifest": json.dumps(manifest), "imageManifestMediaType": media}], "failures": []}


MANIFEST = {"config": {"digest": D1, "size": 5}, "layers": [{"size": 7 * 10**9}, {"size": 4 * 10**9}]}
DETAIL = {"imageDigest": D2, "imageSizeInBytes": 9, "imagePushedAt": "2026-10-16 10:00:00+00:00"}


def test_manifest_of_reads_a_batch_get_image_answer_or_says_not_found():
    manifest, media = oi.manifest_of(reply(MANIFEST))
    assert manifest == MANIFEST and media == "application/vnd.oci.image.manifest.v1+json"
    for empty in (
        {"images": [], "failures": [{"failureCode": "ImageNotFound"}]},
        {},
        {"images": [{}]},
        {"images": [{"imageManifest": "not json"}]},
    ):
        with pytest.raises(GpuboxError) as e:
            oi.manifest_of(empty)
        assert e.value.code == "image-not-found"


def test_summary_sizes_from_layers_warns_on_a_large_image_and_runs_the_checks():
    p = oi.summarize(oi.parse(URI), DETAIL, D2, MANIFEST, config(Entrypoint=[]), ())
    assert (p.digest, p.size, p.pushed_at) == (D2, 11 * 10**9, "2026-10-16 10:00:00+00:00")
    assert [w["code"] for w in p.warnings] == ["image-no-entrypoint", "image-large"]
    bare = oi.summarize(oi.parse(URI), {"imageDigest": D2, "imageSizeInBytes": 9}, D2, {"config": {}}, None, ())
    assert (bare.size, bare.pushed_at, bare.config, bare.warnings) == (9, None, None, ())


def test_a_readable_config_blob_that_isnt_an_object_reads_as_unread():
    """audit 2026-11-17: a blob that parses but isn't an object (a list, a number, a string) used to reach checks()
    and crash plan with AttributeError; it warns like an unreadable one and never lands in Pinned.config."""
    for blob in (json.loads("[]"), json.loads("7"), json.loads('"amd64"')):
        p = oi.summarize(oi.parse(URI), DETAIL, D2, MANIFEST, blob, ())
        assert p.config is None
        assert [w["code"] for w in p.warnings] == ["image-config-unread", "image-large"]
    assert oi.summarize(oi.parse(URI), DETAIL, D2, MANIFEST, config(Entrypoint=["/serve"]), ()).config is not None


def test_config_unread_names_the_failure_type_only():
    w = oi.config_unread(KeyError("secret-token"))
    assert w["code"] == "image-config-unread" and "KeyError" in w["message"] and "secret-token" not in w["message"]


def test_an_aws_dlc_by_digest_is_unsupported_unchecked_and_needs_no_new_iam():
    ref = oi.parse(DJL)  # Task 13's constant: an AWS DLC outside engines.lock.json
    oi.check_location(ref, account="123456789012", region="us-east-1")  # allowed: PullDlcImages already covers it
    p = oi.pin(None, ref)  # no ECR call at all: the operator can't read DLC accounts (spike D), and needs no new right
    assert p.digest == ref.digest and p.config is None
    assert [w["code"] for w in p.warnings] == ["image-unsupported"]
    # no image-keep-digest: AWS keeps its DLCs' digests; the shared-role residual holds for a DLC too
    assert [w["code"] for w in oi.plan_warnings(p)] == ["image-shared-role", "image-unsupported"]


def test_an_aws_dlc_by_tag_is_refused():
    with pytest.raises(GpuboxError) as e:
        oi.check_location(
            oi.parse(DJL.split("@", maxsplit=1)[0] + ":latest"), account="123456789012", region="us-east-1"
        )
    assert e.value.code == "image-needs-digest"


@pytest.mark.parametrize("key", sorted(images.lock()["sagemaker"]))
def test_gpuboxs_own_locked_engines_are_refused_as_image(key):
    # as image =, the locked vLLM digest would skip engine ='s lint (isolation, the allowlist-only env, the CVE floor);
    # the human allowed AWS DLCs "outside engines.lock.json", never gpubox's own
    uri = images.lock()["sagemaker"][key]["uri"]
    assert oi.locked_engine(oi.parse(uri)) == key
    with pytest.raises(GpuboxError) as e:
        oi.check_location(oi.parse(uri), account="123456789012", region="us-east-1")
    assert e.value.code == "image-is-an-engine" and key in e.value.cause
    family = images.lock()["sagemaker"][key]["family"]
    assert (f'engine = "{family}"' in e.value.fix) if family != "ray" else ("[code]" in e.value.fix)
    assert oi.locked_engine(oi.parse(DJL)) is None


def test_a_gpu_dlc_needs_gpu_ami():
    p = oi.pin(None, oi.parse(DJL))
    with pytest.raises(GpuboxError) as e:
        oi.engine_for(p, "ml.g6.xlarge", "")
    assert e.value.code == "image-needs-gpu-ami"


@pytest.mark.parametrize("key", sorted(images.lock()["sagemaker"]))
def test_the_us_west_2_copy_of_an_engine_image_is_still_gpuboxs_own(key):
    uri = images.in_region(images.engine(key), "us-west-2").uri
    assert oi.locked_engine(oi.parse(uri)) == key and oi.parse(uri).dlc
    with pytest.raises(GpuboxError) as e:
        oi.check_location(oi.parse(uri), account="123456789012", region="us-west-2")
    assert e.value.code == "image-is-an-engine"
    model = {"kind": "model", "name": "gpubox-a", "action": "create", "request": {"PrimaryContainer": {"Image": uri}}}
    assert oi.own_models([model]) == []  # the receipt never records it as the person's image
    # a region the lock doesn't map is not gpubox's own engine
    unmapped = oi.parse(images.engine(key).uri.replace("us-east-1", "cn-north-1"))
    assert oi.locked_engine(unmapped) is None
