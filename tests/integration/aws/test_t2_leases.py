"""T2 ($0): leases.eks_held reads real lease bodies in S3 (M4b ruling 36). An EKS lease is held, a SageMaker lease and a
body that isn't gpubox's JSON are not, and a holder whose lease is gone is none. Everything lives under spike/<run>/,
which the reaper removes."""

import pytest

from gpubox.ship import leases
from tests.integration.aws import t2 as harness


@pytest.mark.aws
def test_eks_held_takes_only_eks_leases_from_their_bodies(t2):
    run = harness.run_id("t2ls")
    a = harness.operator(run)
    s3, bucket, blob = a.client("s3"), a.stack.bucket, f"spike/{run}/blobs/b.tar"
    try:
        leases.LeaseStore(s3, bucket).put(leases.lease_key(blob, "e-000001"), "e-000001", "h", target="eks")
        leases.LeaseStore(s3, bucket).put(leases.lease_key(blob, "s-000002"), "s-000002", "h")
        s3.put_object(Bucket=bucket, Key=leases.lease_key(blob, "j-000003"), Body=b"not json")
        held = leases.LeaseStore(s3, bucket).eks_held(blob, ["e-000001", "s-000002", "j-000003", "gone-000004"])
        assert held == frozenset({"e-000001"})
    finally:
        assert t2.reap(run) == []


@pytest.mark.aws
def test_a_lease_that_appears_once_the_manifest_is_gone_keeps_the_rest(t2):
    """blobs.delete_blob on a real prefix whose `still_free` says a holder came (a lease written mid-down): the
    manifest goes first, then "held" and the rest stays, so nobody reuses a half-removed prefix."""
    from gpubox.ship.weights import MANIFEST
    from gpubox.targets.blobs import delete_blob

    run = harness.run_id("t2lh")
    a = harness.operator(run)
    s3, bucket, prefix = a.client("s3"), a.stack.bucket, f"spike/{run}/weights/w/"
    try:
        for key in (prefix + MANIFEST, prefix + "model.safetensors"):
            s3.put_object(Bucket=bucket, Key=key, Body=b"x")
        req = {"kind": "weights", "request": {"Bucket": bucket, "Prefix": prefix}}
        assert delete_blob(s3, req, lambda: False) == "held"
        left = [o["Key"] for o in s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])]
        assert left == [prefix + "model.safetensors"]
    finally:
        assert t2.reap(run) == []
