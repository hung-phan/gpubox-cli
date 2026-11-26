"""T2: staging weights and uploading a bundle as the operator role. Cost: S3 only, under spike/<run>/ (cents). The
weights are checked file by file against the Hub's own oids (P6 G10, R199), and a reused prefix against its manifest's
(M5): a wrong pin is refused before anything is uploaded, and a prefix staged before pinning is staged again."""

import json

import pytest

from gpubox.detect.hub import fetch
from gpubox.errors import GpuboxError
from gpubox.ship.bundle import build, upload
from gpubox.ship.weights import MANIFEST, select, stage
from gpubox.templates.render import render_app
from tests.integration.aws import t2 as harness

TINY = ("hf-internal-testing/tiny-random-bert", "f171d7baecaf37b5da5a3616d8833b9969753535")


@pytest.mark.aws
def test_stage_writes_the_manifest_last_and_reuses_a_complete_prefix(t2):
    run = harness.run_id("t2s")
    a = harness.operator(run)  # the operator role stages
    s3, bucket = a.client("s3"), a.stack.bucket
    prefix = f"spike/{run}/weights/hf-internal-testing--tiny-random-bert/{TINY[1]}/"
    meta = fetch(*TINY)
    files = [n for n, _ in select(meta.files)]
    oids = {f: o for f, o in meta.oids if f in files}  # the Hub's own pins, as a plan carries them
    wrong = {**oids, files[0]: "git-blob:" + "0" * 40}
    try:
        first = stage(s3, bucket=bucket, prefix=prefix, repo=TINY[0], sha=TINY[1], files=files, oids=oids)
        assert first["reused"] is False and first["files"] == len(files) == 6 and set(oids) == set(files)
        keys = sorted(o["Key"][len(prefix) :] for o in s3.list_objects_v2(Bucket=bucket, Prefix=prefix)["Contents"])
        assert keys == sorted([*files, MANIFEST])
        manifest = json.loads(s3.get_object(Bucket=bucket, Key=prefix + MANIFEST)["Body"].read())
        assert manifest == {"repo": TINY[0], "sha": TINY[1], "files": sorted(files), "oids": oids}
        again = stage(s3, bucket=bucket, prefix=prefix, repo=TINY[0], sha=TINY[1], files=files, oids=oids)
        assert again["reused"] is True  # the manifest records the very pins
        with pytest.raises(GpuboxError) as e:  # a reused prefix whose manifest doesn't carry the plan's pins
            stage(s3, bucket=bucket, prefix=prefix, repo=TINY[0], sha=TINY[1], files=files, oids=wrong)
        assert e.value.code == "hub-mismatch"
        fresh = f"spike/{run}/weights-wrong-oid/{TINY[1]}/"
        # a fresh prefix: the first file staged (staging goes file by file) doesn't match, so nothing goes up
        with pytest.raises(GpuboxError) as e:
            stage(s3, bucket=bucket, prefix=fresh, repo=TINY[0], sha=TINY[1], files=files, oids=wrong)
        assert e.value.code == "hub-mismatch" and files[0] in e.value.cause
        assert s3.list_objects_v2(Bucket=bucket, Prefix=fresh).get("KeyCount") == 0  # no file, no manifest
        # A prefix staged before oid pinning (a manifest with no oids) is staged again with the pins checked, and its
        # manifest replaced on its ETag; a wrong pin is refused on the way and leaves the old manifest as it was.
        legacy = f"spike/{run}/weights-legacy/{TINY[1]}/"

        def manifest_of(where: str) -> dict:
            return json.loads(s3.get_object(Bucket=bucket, Key=where + MANIFEST)["Body"].read())

        assert stage(s3, bucket=bucket, prefix=legacy, repo=TINY[0], sha=TINY[1], files=files)["reused"] is False
        assert "oids" not in manifest_of(legacy)
        with pytest.raises(GpuboxError) as e:
            stage(s3, bucket=bucket, prefix=legacy, repo=TINY[0], sha=TINY[1], files=files, oids=wrong)
        assert e.value.code == "hub-mismatch" and "oids" not in manifest_of(legacy)
        restaged = stage(s3, bucket=bucket, prefix=legacy, repo=TINY[0], sha=TINY[1], files=files, oids=oids)
        assert restaged["reused"] is False and manifest_of(legacy)["oids"] == oids
        assert stage(s3, bucket=bucket, prefix=legacy, repo=TINY[0], sha=TINY[1], files=files, oids=oids)["reused"]
        with pytest.raises(GpuboxError) as e:  # it records pins now: a different one is refused, not staged again
            stage(s3, bucket=bucket, prefix=legacy, repo=TINY[0], sha=TINY[1], files=files, oids=wrong)
        assert e.value.code == "hub-mismatch"
        render_app(t2.tmp)  # the generic app every model gets
        b = build(t2.tmp / "app")
        key = f"spike/{run}/{b.key}"
        assert upload(s3, bucket, b, key)["reused"] is False
        assert upload(s3, bucket, b, key)["reused"] is True  # IfNoneMatch: write-once
    finally:
        assert t2.reap(run) == []
