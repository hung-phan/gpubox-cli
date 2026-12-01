"""Item 1 (final review): per-deployment leases on the shared, content-addressed blobs, and `down`'s shared-blob rule.
Pure logic and request shapes only (T0); the T2 deploy test runs the rule against real S3 and a real second Model."""

from datetime import datetime, timedelta, timezone

import pytest

from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.ship import leases
from gpubox.targets.blobs import blob_request, split_blobs, still_there
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.teardown import down_requests

DEP, OTHER, THIRD = "gliner2-base-v1-3fa9c2", "gliner2-base-v1-0b0b0b", "gliner2-base-v1-0c0c0c"
BUCKET = "gpubox-123456789012-us-east-1"
SHA = "f" * 40
W = f"weights/fastino--gliner2-base-v1/{SHA}/"
B = f"bundles/{'a' * 64}.tar.gz"
NOW = datetime(2026, 10, 12, 12, 0, tzinfo=timezone.utc)
FRESH, OLD = NOW - timedelta(hours=1), NOW - timedelta(hours=25)


def _inputs(dep: str = DEP) -> render.Inputs:
    return render.Inputs(
        deployment=dep,
        app="hero",
        model="fastino/gliner2-base-v1",
        revision=SHA,
        instance_type="ml.c6i.xlarge",
        engine=images.for_instance("ml.c6i.xlarge"),
        bucket=BUCKET,
        runtime_role_arn="arn:aws:iam::123456789012:role/gpubox-runtime",
        weights_files=("model.safetensors",),
        bundle_sha256="a" * 64,
    )


def test_lease_keys_live_under_leases_never_under_the_blob():
    """The weights channel is an S3Prefix that SageMaker mounts, and delete_blob lists and deletes the whole prefix,
    so a lease under the blob would be mounted into the container and wiped by another deployment's down."""
    assert leases.lease_key(W, DEP) == f"leases/weights/fastino--gliner2-base-v1/{SHA}/{DEP}"
    assert leases.lease_key(B, DEP) == f"leases/bundles/{'a' * 64}.tar.gz/{DEP}"
    assert leases.lease_prefix(W) == f"leases/weights/fastino--gliner2-base-v1/{SHA}/"
    for key in (W, B):
        lease = leases.lease_key(key, DEP)
        assert not lease.startswith(("weights/", "bundles/", key)), lease
        assert leases.holder(lease) == DEP and lease.startswith(leases.lease_prefix(key))
    assert (
        leases.body(DEP, "0" * 64) == b'{"deployment":"gliner2-base-v1-3fa9c2","plan_hash":"' + b"0" * 64 + b'","v":1}'
    )


def test_the_deploy_requests_carry_each_blobs_lease_so_consent_covers_it():
    reqs = render.deploy_requests(_inputs())
    by = {r["kind"]: r for r in reqs}
    assert by["weights"]["request"]["Lease"] == leases.lease_key(W, DEP)
    assert by["bundle"]["request"]["Lease"] == leases.lease_key(B, DEP)
    render.validate(reqs)
    render.lint(reqs)
    other = {r["kind"]: r for r in render.deploy_requests(_inputs(OTHER))}
    assert other["weights"]["request"]["Lease"] != by["weights"]["request"]["Lease"]  # one lease per deployment


def test_down_requests_carry_this_deployments_own_lease(tmp_path):
    led = Ledger(tmp_path / "ledger.ndjson")
    led.append(
        "header", deployment=DEP, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    led.append("blob", bucket=BUCKET, prefix=W, content_hash=SHA, role="weights")
    led.append("blob", bucket=BUCKET, prefix=B, content_hash="a" * 64, role="bundle")
    reqs = {r["kind"]: r for r in down_requests(led.replay(), DEP)}
    assert reqs["weights"]["request"] == {"Bucket": BUCKET, "Prefix": W, "Lease": leases.lease_key(W, DEP)}
    assert reqs["bundle"]["request"]["Lease"] == leases.lease_key(B, DEP)


def _blobs() -> list[dict]:
    return [blob_request("weights", BUCKET, W, DEP), blob_request("bundle", BUCKET, B, DEP)]


def test_a_blob_with_no_other_holder_is_deleted_and_its_own_lease_never_counts():
    held = {f"s3://{BUCKET}/{W}": [(DEP, FRESH)], f"s3://{BUCKET}/{B}": [(DEP, OLD)]}
    drop, keep, stale = split_blobs(_blobs(), {}, held, DEP, NOW)
    assert [b["kind"] for b in drop] == ["weights", "bundle"] and keep == [] and stale == {}
    drop, keep, stale = split_blobs(_blobs(), {}, {}, DEP, NOW)  # no lease and no Model at all
    assert len(drop) == 2 and keep == [] and stale == {}


def test_another_deployments_fresh_lease_keeps_the_blob_and_names_it():
    """The data-loss case: OTHER has staged or reused the weights but has no Model yet."""
    held = {f"s3://{BUCKET}/{W}": [(DEP, FRESH), (OTHER, FRESH)]}
    drop, keep, stale = split_blobs(_blobs(), {}, held, DEP, NOW)
    assert [b["kind"] for b in drop] == ["bundle"] and [b["kind"] for b in keep] == ["weights"] and stale == {}
    assert OTHER in keep[0]["reason"] and "lease" in keep[0]["reason"]
    assert "arn:" not in keep[0]["reason"] and "123456789012" not in keep[0]["reason"]


def test_a_lease_is_stale_only_when_old_and_its_deployment_has_no_model():
    w = f"s3://{BUCKET}/{W}"
    # Older than 24 h and no gpubox-<OTHER>-* Model: stale. It's deleted, and it doesn't keep the blob.
    drop, keep, stale = split_blobs(_blobs(), {}, {w: [(OTHER, OLD)]}, DEP, NOW)
    assert len(drop) == 2 and keep == [] and stale == {w: [OTHER]}
    # Old, but its deployment still has a Model (whatever it references): live.
    models = {f"gpubox-{OTHER}-0a1b2c3d": {"s3://other-bucket/x"}}
    drop, keep, stale = split_blobs(_blobs(), models, {w: [(OTHER, OLD)]}, DEP, NOW)
    assert [b["kind"] for b in keep] == ["weights"] and stale == {}
    # A Model of a deployment whose ID only starts the same way doesn't hold OTHER's lease.
    drop, keep, stale = split_blobs(_blobs(), {f"gpubox-{OTHER}0-0a1b2c3d": set()}, {w: [(OTHER, OLD)]}, DEP, NOW)
    assert keep == [] and stale == {w: [OTHER]}
    # Fresh: live whatever its Models.
    drop, keep, stale = split_blobs(_blobs(), {}, {w: [(OTHER, FRESH), (THIRD, OLD)]}, DEP, NOW)
    assert [b["kind"] for b in keep] == ["weights"] and stale == {w: [THIRD]} and THIRD not in keep[0]["reason"]


def test_another_models_reference_keeps_the_blob_and_names_the_model():
    model = f"gpubox-{OTHER}-0a1b2c3d"
    drop, keep, _ = split_blobs(_blobs(), {model: {f"s3://{BUCKET}/{W}", "s3://other-bucket/x"}}, {}, DEP, NOW)
    assert [b["kind"] for b in drop] == ["bundle"] and [b["kind"] for b in keep] == ["weights"]
    assert model in keep[0]["reason"]
    # An S3Prefix source names a prefix: one that covers this blob reads its objects too, so the blob stays.
    cover = {model: {f"s3://{BUCKET}/weights/fastino--gliner2-base-v1/"}}
    drop, keep, _ = split_blobs(_blobs(), cover, {}, DEP, NOW)
    assert [b["kind"] for b in keep] == ["weights"] and [b["kind"] for b in drop] == ["bundle"]
    both = {model: {f"s3://{BUCKET}/{B}"}}
    drop, keep, _ = split_blobs(_blobs(), both, {f"s3://{BUCKET}/{B}": [(THIRD, FRESH)]}, DEP, NOW)
    assert [b["kind"] for b in keep] == ["bundle"] and model in keep[0]["reason"] and THIRD in keep[0]["reason"]


def test_a_reused_blob_that_vanished_after_approval_stops_before_any_model():
    """A `none` (reused) weights prefix or bundle is re-checked after its lease is written: gone means another
    deployment's down removed it after the plan's re-render, so the apply stops with plan-changed."""
    still_there("weights", True)
    still_there("bundle", True)
    for kind in ("weights", "bundle"):
        with pytest.raises(GpuboxError) as raised:
            still_there(kind, False)
        assert (raised.value.cls, raised.value.code, raised.value.exit_code) == ("preflight", "plan-changed", 10)
        assert "plan again" in raised.value.fix


def test_an_eks_lease_is_never_stale():
    """M4b ruling 36: a scaled-to-zero EKS deployment re-copies its prefix on every wake, with no Model to show for it,
    so a lease down read as an EKS one (`pinned`, from its body) stays live however old it is."""
    found = [("eks-dep", NOW - timedelta(hours=30))]
    assert leases.holders(found, [], "other", NOW, pinned=frozenset({"eks-dep"})) == (["eks-dep"], [])
    assert leases.holders(found, [], "other", NOW) == ([], ["eks-dep"])
    assert leases.body("eks-dep", "1" * 64, target="eks") == (
        b'{"deployment":"eks-dep","plan_hash":"' + b"1" * 64 + b'","target":"eks","v":1}'
    )
    assert b"target" not in leases.body("sm-dep", "1" * 64)  # a SageMaker lease's body is as before
