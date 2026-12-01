"""T2: the weights cache's failure paths and the concurrent-stager race, against real S3 and the real Hub, and the
same race for a model's one prefix (Task 15). Cost: S3 requests only (cents), no instance. Three tests write nothing:
an anonymous HEAD of the private bucket, a download that fails before any upload, and a bucket that doesn't exist
(refused at the manifest read). The weights race writes the tiny model's six files and one manifest under
spike/<run>/, which the reaper removes; the model-prefix race writes one file and a manifest under this run's own
bundles/models/<digest>/, which the test deletes."""

import json
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor

import boto3
import pytest
from botocore import UNSIGNED
from botocore.config import Config

from gpubox import state
from gpubox.detect.hub import fetch
from gpubox.errors import GpuboxError
from gpubox.events import PhaseDetail
from gpubox.ship import bundle as bundles, model_dir
from gpubox.ship.weights import MANIFEST, select, stage, staged
from gpubox.targets.sagemaker.resources import s3_object
from tests.integration.aws import t2 as harness

TINY = ("hf-internal-testing/tiny-random-bert", "f171d7baecaf37b5da5a3616d8833b9969753535")


def operator(run: str):
    """gpubox's connection as the operator role, the identity that stages weights; its stack names the bucket."""
    return harness.operator(run)


def anonymous():
    """A real S3 client that signs nothing: S3 answers it from the bucket alone, never from an IAM policy."""
    return boto3.Session(region_name=harness.REGION).client("s3", config=Config(signature_version=UNSIGNED))


def weights_prefix(run: str) -> str:
    return f"spike/{run}/weights/hf-internal-testing--tiny-random-bert/{TINY[1]}/"


def keys(s3, bucket: str, prefix: str) -> list[str]:
    listed = s3.list_objects_v2(Bucket=bucket, Prefix=prefix).get("Contents", [])
    return sorted(o["Key"][len(prefix) :] for o in listed)


@pytest.mark.aws
def test_a_manifest_check_s3_refuses_is_a_ship_error_not_a_miss(t2):
    """Only not-found means "not staged". Any other answer to the manifest HEAD (here 403: the bucket is private and the
    client anonymous) stops stage, rather than re-uploading into a prefix it can't read."""
    run = harness.run_id("t2w")
    a = operator(run)
    try:
        with pytest.raises(GpuboxError) as e:
            staged(anonymous(), a.stack.bucket, weights_prefix(run))
        assert (e.value.cls, e.value.exit_code, e.value.code) == ("ship", 17, "403")
        assert e.value.cause.startswith("check the staged weights: ")
        assert "bootstrap status" in e.value.fix
    finally:
        assert t2.reap(run) == []


@pytest.mark.aws
def test_stage_writes_nothing_when_the_download_fails_or_lacks_a_file(t2):
    """The manifest check misses (a fresh prefix), then the Hub step fails: a sha the repo doesn't have, or a planned
    file the repo doesn't hold at that sha. Both are hub-download errors, and stage writes no manifest, so nothing
    reads the prefix as staged. Staging goes file by file (2026-10-16): a bad sha fails on the first file, before any
    upload; the absent file fails after config.json, which went up before it (checked against nothing here: no oids)."""
    run = harness.run_id("t2w")
    a = operator(run)
    s3, bucket, prefix = a.client("s3"), a.stack.bucket, weights_prefix(run)
    try:
        with pytest.raises(GpuboxError) as e:
            stage(s3, bucket=bucket, prefix=prefix, repo=TINY[0], sha="0" * 40, files=["config.json"])
        assert (e.value.cls, e.value.exit_code, e.value.code) == ("ship", 17, "hub-download")
        # the Hub answers a file at a 40-hex sha it doesn't have "entry not found", not "revision not found" (the T2
        # run of 2026-10-17; test_weights_staging_hub pins it on the real Hub): plan again pins a real sha
        assert (e.value.cause, e.value.fix) == (f"{TINY[0]}@000000000000 has no 'config.json'", "plan again")
        assert keys(s3, bucket, f"spike/{run}/") == []
        with pytest.raises(GpuboxError) as e:
            stage(s3, bucket=bucket, prefix=prefix, repo=TINY[0], sha=TINY[1], files=["config.json", "absent.json"])
        assert (e.value.cls, e.value.code, e.value.fix) == ("ship", "hub-download", "plan again")
        assert e.value.cause == f"{TINY[0]}@{TINY[1][:12]} has no 'absent.json'"
        assert keys(s3, bucket, prefix) == ["config.json"]  # no manifest: never read as staged
        assert list(state.staging_dir().iterdir()) == []  # the run's directory went (the test's own HOME)
    finally:
        assert t2.reap(run) == []


@pytest.mark.aws
def test_stage_into_a_bucket_that_is_gone_is_not_bootstrapped(t2):
    """The bucket deleted under gpubox (M5): stage reads the manifest first (GetObject, which can tell), and S3
    answers NoSuchBucket, so stage refuses not-bootstrapped right there, before the download that comes after it and
    so before any upload. Both with a file to stage and with `files=[]`, which would otherwise go straight to the
    manifest PUT (the CLI never plans an empty file list: it stops on no-weights first). The plan's existence check
    (resources.s3_object, a LIST) is refused the same way. Every S3 call the client makes is recorded (botocore's
    own before-call event). The client is anonymous, so the answers are about the bucket alone: a bucket that doesn't
    exist is NoSuchBucket to every caller. A HEAD can't tell: weights.staged's bare 404 reads as not staged."""
    run = harness.run_id("t2w")
    s3 = anonymous()
    calls: list[str] = []
    s3.meta.events.register("before-call.s3", lambda model, **_: calls.append(model.name))
    gone = f"gpubox-absent-{secrets.token_hex(12)}"  # never created: random, and bucket names are global
    prefix = weights_prefix(run)
    try:
        assert staged(s3, gone, prefix) is False
        for files in (["config.json"], []):
            calls.clear()
            with pytest.raises(GpuboxError) as e:
                stage(s3, bucket=gone, prefix=prefix, repo=TINY[0], sha=TINY[1], files=files)
            assert (e.value.cls, e.value.exit_code, e.value.code) == ("preflight", 10, "not-bootstrapped"), files
            assert gone not in e.value.cause and "gpubox bootstrap print" in e.value.fix
            assert calls == ["GetObject"], calls  # the manifest read only: no download followed it, and no upload
        calls.clear()
        with pytest.raises(GpuboxError) as e:
            s3_object(s3, gone, prefix + MANIFEST)
        assert e.value.code == "not-bootstrapped" and calls == ["ListObjectsV2"], calls
    finally:
        assert t2.reap(run) == []


@pytest.mark.aws
def test_two_concurrent_stagers_write_one_manifest_and_the_loser_reuses_it(t2):
    """Two deploys of the same model at once: both find no manifest, both download and upload, and both PUT the
    manifest with IfNoneMatch. S3 takes the first; the second gets 412 and reports the prefix as reused (spec 4,
    stage-weights). A barrier starts them together, so both checks run long before either PUT."""
    run = harness.run_id("t2r")
    a = operator(run)
    clients, bucket, prefix = [a.client("s3"), a.client("s3")], a.stack.bucket, weights_prefix(run)
    files = [n for n, _ in select(fetch(*TINY).files)]
    start = threading.Barrier(len(clients))

    def stager(s3) -> PhaseDetail:
        start.wait(timeout=60)
        return stage(s3, bucket=bucket, prefix=prefix, repo=TINY[0], sha=TINY[1], files=files)

    try:
        with ThreadPoolExecutor(len(clients)) as pool:
            results = list(pool.map(stager, clients))
        assert sorted(r["reused"] for r in results) == [False, True], results
        fresh = next(r for r in results if not r["reused"])
        assert fresh["files"] == len(files) == 6 and fresh["bytes"] > 0
        assert [r["files"] for r in results] == [len(files)] * 2
        s3 = clients[0]
        assert keys(s3, bucket, prefix) == sorted([*files, MANIFEST])
        manifest = json.loads(s3.get_object(Bucket=bucket, Key=prefix + MANIFEST)["Body"].read())
        assert manifest == {"repo": TINY[0], "sha": TINY[1], "files": sorted(files)}
        assert staged(s3, bucket, prefix) is True
    finally:
        assert t2.reap(run) == []


@pytest.mark.aws
def test_two_concurrent_model_prefix_builds_write_one_manifest_and_the_others_settle(t2, tmp_path):
    """model_dir.build on real S3: two builds of one digest at once both find no manifest, both upload, and both PUT it
    with IfNoneMatch; S3 takes one, the other gets 412 and reports the prefix reused. A third finds the manifest and
    writes nothing. An anonymous client's manifest HEAD gets 403: a ship error, never a miss. The app holds the run ID,
    so the digest (and the prefix the test deletes) is this run's alone. shortcut: the 412 is met only when both PUTs
    race (a racer that starts after the first manifest takes the early HEAD instead), as the weights race; a bigger
    bundle widens it if coverage misses those lines."""
    run = harness.run_id("t2m")
    a = operator(run)
    bucket = a.stack.bucket
    app = tmp_path / "app"
    app.mkdir()
    (app / "deployment.py").write_text(f"RUN = {run!r}\n")
    b = bundles.build(app)
    d = model_dir.ModelDirSpec(b.sha256, None, None, {}).digest()
    root = model_dir.prefix(d)
    clients = [a.client("s3"), a.client("s3")]
    start = threading.Barrier(len(clients))

    def build(s3) -> PhaseDetail:
        return model_dir.ModelDir(s3, bucket, model_dir.prefix(d)).build(
            digest=d,
            bundle=b,
            deps_path=None,
            weights_prefix=None,
            files=[],
        )

    def racer(s3) -> PhaseDetail:
        start.wait(timeout=60)
        return build(s3)

    admin = t2.admin.client("s3")
    try:
        with ThreadPoolExecutor(len(clients)) as pool:
            results = list(pool.map(racer, clients))
        assert sorted(results, key=lambda r: r["reused"]) == [
            {"reused": False, "files": len(b.files)},
            {"reused": True},
        ], results
        assert keys(admin, bucket, root) == sorted([*b.files, model_dir.MANIFEST])
        assert build(clients[0]) == {"reused": True}  # the manifest is there: nothing written
        with pytest.raises(GpuboxError) as e:
            model_dir.ModelDir(anonymous(), bucket, model_dir.prefix(d)).build(
                digest=d,
                bundle=b,
                deps_path=None,
                weights_prefix=None,
                files=[],
            )
        assert (e.value.cls, e.value.code) == ("ship", "403")
        assert e.value.cause.startswith("build the model's prefix: ")
    finally:
        listed = admin.list_objects_v2(Bucket=bucket, Prefix=root).get("Contents", [])
        if listed:
            admin.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": o["Key"]} for o in listed]})
        assert keys(admin, bucket, root) == []
        assert t2.reap(run) == []


@pytest.mark.aws
def test_a_from_run_copy_of_an_output_changed_since_the_plan_is_run_changed(t2, tmp_path):
    """model_dir.build's --from-run copy on real S3: the run's object changed after the plan listed its ETag, so the
    copy's CopySourceIfMatch gets S3's 412, which build raises as run-changed before any manifest: the prefix is never
    served. The run ID starts test-, so the session sweep takes its runs/ prefix too."""
    run = harness.run_id("test-runchg")
    a = operator(run)
    bucket = a.stack.bucket
    app = tmp_path / "app"
    app.mkdir()
    (app / "deployment.py").write_text(f"RUN = {run!r}\n")
    b = bundles.build(app)
    src = f"runs/{run}/gpubox-{run}-00000000/output/model/"
    admin = t2.admin.client("s3")
    listed = admin.put_object(Bucket=bucket, Key=src + "adapter.safetensors", Body=b"listed")["ETag"]
    admin.put_object(Bucket=bucket, Key=src + "adapter.safetensors", Body=b"changed")  # after the plan read it
    d = model_dir.ModelDirSpec(
        b.sha256, None, None, {}, {"prefix": src, "etags": {"adapter.safetensors": listed}}
    ).digest()
    root = model_dir.prefix(d)
    try:
        with pytest.raises(GpuboxError) as e:
            model_dir.ModelDir(a.client("s3"), bucket, model_dir.prefix(d)).build(
                digest=d,
                bundle=b,
                deps_path=None,
                weights_prefix=None,
                files=[],
                run_prefix=src,
                run_files=[("adapter.safetensors", listed)],
            )
        assert (e.value.cls, e.value.code) == ("ship", "run-changed"), e.value
        assert model_dir.MANIFEST not in [k.removeprefix(root) for k in keys(admin, bucket, root)]
    finally:
        listed_keys = admin.list_objects_v2(Bucket=bucket, Prefix=root).get("Contents", [])
        if listed_keys:
            admin.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": o["Key"]} for o in listed_keys]})
        assert keys(admin, bucket, root) == []
        assert t2.reap(run, (f"runs/{run}/",)) == []
