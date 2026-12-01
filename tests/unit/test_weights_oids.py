"""Weights pinned by Hub oid (P6 design 5.4 step 11, G10, R185, R199): each LFS file against its sha256, each other
file against its git blob id; the plan's weights request carries them, so they are hashed."""

import hashlib
import json

import boto3
import pytest
from huggingface_hub.hf_api import BlobLfsInfo, RepoSibling

from gpubox.config import TargetName
from gpubox.detect.hub import HubMeta, oids_of
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.plan import build_plan
from gpubox.ship.weights import (
    OID_FIX,
    RESTAGE,
    REUSE,
    check_oids,
    manifest_condition,
    manifest_doc,
    parse_manifest,
    reuse_verdict,
    staged_manifest,
    verify_file,
)
from gpubox.targets.base import TargetPlan
from gpubox.targets.sagemaker import render
from tests.harness.helpers import DEP, SHA

BODY = b'{"a": 1}\n'


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324  git's object id, not a security hash


def test_sha256_and_git_blob_oids(tmp_path):
    p = tmp_path / "config.json"
    p.write_bytes(BODY)
    sha = hashlib.sha256(BODY).hexdigest()
    assert verify_file(p, f"sha256:{sha}") and verify_file(p, f"git-blob:{blob_id(BODY)}")
    assert not verify_file(p, "sha256:" + "0" * 64) and not verify_file(p, "git-blob:" + "0" * 40)
    assert not verify_file(p, f"git-blob:{sha}") and not verify_file(p, f"sha256:{blob_id(BODY)}")  # kinds don't mix
    assert not verify_file(p, "md5:abc") and not verify_file(p, sha)  # an unknown kind, or none, never matches


def test_a_large_file_is_hashed_in_chunks(tmp_path):
    data = bytes(range(256)) * 9000  # over the 1 MiB read size
    p = tmp_path / "model.safetensors"
    p.write_bytes(data)
    assert verify_file(p, f"sha256:{hashlib.sha256(data).hexdigest()}")
    assert verify_file(p, f"git-blob:{blob_id(data)}")


def test_every_staged_file_must_match_the_oid_the_plan_pinned(tmp_path):
    (tmp_path / "config.json").write_bytes(BODY)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "model.safetensors").write_bytes(b"weights")
    files = ["config.json", "sub/model.safetensors"]
    oids = {
        "config.json": f"git-blob:{blob_id(BODY)}",
        "sub/model.safetensors": f"sha256:{hashlib.sha256(b'weights').hexdigest()}",
    }
    check_oids(tmp_path, files, oids, repo="org/name", sha=SHA)
    check_oids(tmp_path, files, None, repo="org/name", sha=SHA)  # a library caller without a plan: no pins to check
    (tmp_path / "sub" / "model.safetensors").write_bytes(b"forced")  # what a force-pushed or tampered download gives
    with pytest.raises(GpuboxError) as e:
        check_oids(tmp_path, files, oids, repo="org/name", sha=SHA)
    assert (e.value.cls, e.value.code) == ("ship", "hub-mismatch")
    assert "sub/model.safetensors" in e.value.cause and SHA[:12] in e.value.cause and e.value.fix == OID_FIX
    assert OID_FIX == (  # round 1, staging-3: true on a fresh prefix and on a restage over a legacy manifest alike
        "plan again; gpubox wrote no new manifest, so a prefix it hadn't staged yet is not read as staged"
    )
    with pytest.raises(GpuboxError) as e:  # a file the plan pinned no oid for is refused, not waved through
        check_oids(tmp_path, ["config.json"], {}, repo="org/name", sha=SHA)
    assert e.value.code == "hub-mismatch" and "config.json" in e.value.cause


def test_the_hub_listing_gives_each_file_its_oid():
    lfs = BlobLfsInfo(size=7, sha256="ab" * 32, pointer_size=130)
    siblings = [
        RepoSibling("model.safetensors", size=7, blob_id="cd" * 20, lfs=lfs),
        RepoSibling("config.json", size=9, blob_id="ef" * 20),
        RepoSibling("listed-only.txt"),  # files_metadata off: no oid to pin
    ]
    assert oids_of(siblings) == (("model.safetensors", "sha256:" + "ab" * 32), ("config.json", "git-blob:" + "ef" * 20))
    assert oids_of([]) == ()
    assert HubMeta("r", SHA, None, None, (), (), False).oids == ()


def _weights(oids: tuple[tuple[str, str], ...]) -> list[dict]:
    inp = render.Inputs(
        deployment=DEP,
        app="gliner2-base-v1",
        model="fastino/gliner2-base-v1",
        revision=SHA,
        instance_type="ml.c6i.xlarge",
        engine=images.for_instance("ml.c6i.xlarge"),
        bucket="gpubox-123456789012-us-east-1",
        runtime_role_arn="arn:aws:iam::123456789012:role/gpubox-runtime",
        weights_files=("config.json", "model.safetensors"),
        bundle_sha256="ab" * 32,
        weights_oids=oids,
    )
    return render.deploy_requests(inp)


def test_the_weights_request_pins_each_file_and_the_hash_covers_it():
    pins = (("config.json", "git-blob:" + "ef" * 20), ("model.safetensors", "sha256:" + "ab" * 32))
    reqs = _weights(pins)
    q = next(r for r in reqs if r["kind"] == "weights")["request"]
    assert q["Oids"] == dict(pins) and q["Files"] == ["config.json", "model.safetensors"]
    render.validate(reqs)
    render.lint(reqs)
    from gpubox.config import AppConfig

    app = AppConfig(
        DEP, "gliner2-base-v1", "fastino/gliner2-base-v1", "main", "gliner2", TargetName.SAGEMAKER, "us-east-1"
    )

    def hashed(r):
        tp = TargetPlan({"account": "123456789012", "region": "us-east-1"}, r, "ml.c6i.xlarge", "unknown", "unknown")
        return build_plan(command="deploy", app=app, revision_sha=SHA, tp=tp)["plan_hash"]

    moved = (("config.json", "git-blob:" + "00" * 20), pins[1])
    assert hashed(reqs) != hashed(_weights(moved))
    assert next(r for r in _weights(()) if r["kind"] == "weights")["request"]["Oids"] == {}


FILES = ["config.json", "model.safetensors"]
PINS = {"config.json": "git-blob:" + "ef" * 20, "model.safetensors": "sha256:" + "ab" * 32}


def verdict(manifest, files=FILES, oids=PINS):
    return reuse_verdict(manifest, files, oids, repo="org/name", sha=SHA)


def test_a_staged_prefix_is_reused_only_when_its_manifest_records_the_plans_pins():
    """M5: a complete prefix is reused without a download, so its manifest is the evidence: it records, for every file
    the plan stages, the very oid the plan pinned. A library caller with no pins reuses any complete prefix."""
    manifest = manifest_doc("org/name", SHA, FILES, PINS)
    assert manifest == {"repo": "org/name", "sha": SHA, "files": sorted(FILES), "oids": PINS}
    assert verdict(manifest) == REUSE
    assert verdict({"repo": "org/name", "sha": SHA, "files": FILES}, oids=None) == REUSE
    assert manifest_doc("org/name", SHA, FILES, None) == {"repo": "org/name", "sha": SHA, "files": sorted(FILES)}


def test_a_prefix_staged_before_oid_pinning_is_staged_again_and_a_different_oid_is_refused():
    """The controller's M5 ruling: a manifest that records no oids (written before pinning, or by a library caller),
    or not one for every file the plan stages, was never checked, so the prefix is staged again with the pins checked
    as it downloads. A recorded oid that differs from the plan's is refused: that copy isn't the Hub's at the sha."""
    manifest = manifest_doc("org/name", SHA, FILES, PINS)
    for legacy in (
        {k: v for k, v in manifest.items() if k != "oids"},  # staged before P6
        {},  # a garbled manifest (parse_manifest's {})
        {**manifest, "oids": {"config.json": PINS["config.json"]}},  # a file the record never checked
    ):
        assert verdict(legacy) == RESTAGE, legacy
    for bad in (
        {**manifest, "oids": {**PINS, "model.safetensors": "sha256:" + "00" * 32}},  # staged from other bytes
        {**manifest, "oids": {"config.json": "git-blob:" + "00" * 20}},  # one differs, one unchecked: refused
        {**manifest, "oids": "everything"},  # a record of pins that isn't one
    ):
        with pytest.raises(GpuboxError) as e:
            verdict(bad)
        assert (e.value.cls, e.value.code) == ("ship", "hub-mismatch")
        assert "plan again" in e.value.fix and "gpubox down" in e.value.fix
    for files, oids in (([*FILES, "extra.json"], PINS), (FILES, {})):  # the plan itself pins no oid for a file
        with pytest.raises(GpuboxError) as e:
            verdict(manifest, files, oids)
        assert e.value.code == "hub-mismatch"


def test_a_legacy_manifest_is_replaced_only_if_it_is_still_the_one_read():
    """Re-staging replaces the oid-less manifest conditional on the ETag read, so a stager that replaced it meanwhile
    is never overwritten; a fresh prefix's manifest is written only if none exists (IfNoneMatch)."""
    assert manifest_condition('"0a1b"') == {"IfMatch": '"0a1b"'}
    assert manifest_condition(None) == {"IfNoneMatch": "*"}


def test_a_manifest_is_read_as_an_object_or_as_nothing_to_trust():
    """A manifest in the bucket that isn't a JSON object (garbled, a list, not UTF-8) reads as {}, which records no
    pins, so the prefix is staged again; reading it with no credentials is a classified ship error."""
    good = manifest_doc("org/name", SHA, ["config.json"], {"config.json": "git-blob:" + "ef" * 20})
    assert parse_manifest(json.dumps(good).encode()) == good
    for body in (b"not json", b"[1, 2]", b"\xff\xfe", b""):
        assert parse_manifest(body) == {}
    s3 = boto3.Session(region_name="us-east-1").client("s3")  # a real client, no credentials: fails locally
    with pytest.raises(GpuboxError) as e:
        staged_manifest(s3, "gpubox-123456789012-us-east-1", "weights/org--name/" + SHA + "/")
    assert (e.value.cls, e.value.code) == ("ship", "no-credentials") and "manifest" in e.value.cause  # not the network
