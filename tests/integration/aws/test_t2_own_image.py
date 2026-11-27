"""T2 (run in Task 20): an own image through gpubox's own path, spike C's T2 (about $0.05, ECR under $0.01).

The harness builds spike C's 100 MB python:3.13-slim stdlib server (tests/spike/ds/byoc/), creates
gpubox/test-byoc-<run> tagged gpubox:app=test-<run> as admin, pushes :v1, and points a test app at it (`image` in
gpubox.toml; `init --image` is Task 14's). Then: plan pins the digest and runs the config checks, deploy serves, invoke
lists the staged files under /opt/ml/model, a second push to :v1 makes the next plan name the new digest and approving
the first pending plan fail plan-changed, and down lists the image in its receipt without deleting it. The harness
deletes the repo last; t2.reap (which sweeps test-* ECR repos) finds nothing.
"""

import json
from pathlib import Path

import pytest

from tests.integration.aws import t2 as harness
from tests.spike.ds import ds
from tests.spike.ds.byoc.server import PROBE

CTX = Path(__file__).parents[2] / "spike" / "ds" / "byoc"
MODEL = "fastino/gliner2-base-v1"  # a small Hub model: its files are staged as the image's weights


@pytest.mark.aws
@pytest.mark.aws_exclusive(
    reason="gpubox approve renders the plan again over the shared hero weights, which another test's stage or down changes",
)
@pytest.mark.skipif(not ds.docker_ok(), reason="docker is needed to build the test image")
def test_an_own_image_is_pinned_deployed_and_never_deleted_by_down(t2):
    from gpubox import state
    from gpubox.config import APP_FILE, load_app

    run = harness.run_id("byoc")
    admin = t2.admin
    repo = f"gpubox/test-{run}"
    local = f"gpubox-t2-byoc:{run}"
    ds.build(CTX, local, {})
    dep, d = t2.init_hero("own-image", MODEL, fixture=False)
    ecr = admin.client("ecr")
    try:
        uri = ds.create_repo(admin, ds.new_run("own-image"), repo)
        first = ds.push(admin, local, f"{uri}:v1")
        cfg = load_app(d / APP_FILE)
        cfg.image, cfg.v, cfg.engine, cfg.task = f"{uri}:v1", 3, "", "custom"
        harness.rewrite_app(d, cfg)

        doc = harness.plan("deploy", d)
        model = harness.model_request(doc)
        assert model["PrimaryContainer"]["Image"] == f"{uri}@{first['pushed_digest']}"  # the digest, not the tag
        assert model["EnableNetworkIsolation"] is True  # v 3: isolated by default
        codes = [w["code"] for w in doc["warnings"]]
        assert {"image-shared-role", "image-keep-digest"} <= set(codes), codes
        assert doc["engine"]["image"]["uri"] == f"{uri}@{first['pushed_digest']}" and doc["engine"]["image"]["checked"]

        # an index (what a multi-arch build pushes) pins its linux/amd64 child: pin's index path, on real ECR
        index = ds.push_index(admin, uri, first["pushed_digest"], "v1-index")
        cfg.image = f"{uri}:v1-index"
        harness.rewrite_app(d, cfg)
        via_index = harness.plan("deploy", d)
        assert harness.model_request(via_index)["PrimaryContainer"]["Image"] == f"{uri}@{first['pushed_digest']}"
        assert index["digest"] != first["pushed_digest"]  # the index has a digest of its own; the child is what runs
        cfg.image = f"{uri}:v1"
        harness.rewrite_app(d, cfg)

        pending = t2.cli("deploy", "--dir", str(d), "--json")  # files the first plan and exits 3, needs-approval
        assert pending.returncode == 3, pending.stderr.decode()

        # a second image on the same tag: the next plan names the new digest, and the first plan no longer applies
        # the second image is the same build context with a label, so it has another digest
        ds.docker("build", "--platform", "linux/amd64", "--label", f"rev={run}", "-t", f"{local}-2", str(CTX))
        # the repo is tag-immutable, so v1 must go before it is pushed again; the index goes first, since ECR refuses to
        # delete an image a manifest list references (ImageReferencedByManifestList, in `failures`, not an exception:
        # the run of 2026-10-17 then failed at the push)
        for tag in ("v1-index", "v1"):
            gone = ecr.batch_delete_image(repositoryName=repo, imageIds=[{"imageTag": tag}])
            assert gone["failures"] == [], (tag, gone["failures"])
        second = ds.push(admin, f"{local}-2", f"{uri}:v1")
        assert second["pushed_digest"] != first["pushed_digest"]
        again = harness.plan("deploy", d)
        assert harness.model_request(again)["PrimaryContainer"]["Image"] == f"{uri}@{second['pushed_digest']}"
        assert again["plan_hash"] != doc["plan_hash"]
        # the first plan, approved as the person does (approve has no --plan: -d and --command pick the oldest
        # waiting); it is refused before its card shows, and "no" refuses it if a card ever does
        rc, out = t2.on_pty("approve", "-d", dep, "--command", "deploy", answer=b"no\n")
        assert rc != 0 and "plan-changed" in out, out[-2000:]

        rc, out = t2.pty("deploy", "--dir", str(d))
        assert rc == 0, out[-2000:]
        # spike C's server lists /opt/ml/model and tries the network only for its PROBE body; it echoes any other
        r = t2.cli("invoke", "--dir", str(d), "--data", PROBE.decode(), "--json")
        assert r.returncode == 0, r.stderr.decode()
        body = json.loads(r.stdout)["body"]
        listed = {f["path"] for f in body["model_dir"]}  # the staged weights, the primary source at /opt/ml/model
        assert {"config.json", "model.safetensors"} <= listed, listed
        # v 3 is isolated: no route out and no DNS (spike C's isolated containers: "Network is unreachable")
        assert not body["network"]["tcp_1_1_1_1_443"].startswith("ok"), body["network"]
        rc, out = t2.pty("down", "--dir", str(d))
        assert rc == 0, out[-2000:]
        receipt = json.loads(state.receipt_path(dep).read_text())
        assert [i["image"] for i in receipt["images"]] == [f"{uri}@{second['pushed_digest']}"]
        left = ecr.describe_images(repositoryName=repo, imageIds=[{"imageTag": "v1"}])["imageDetails"]
        assert left  # gpubox never deletes an image
    finally:
        ecr.delete_repository(repositoryName=repo, force=True)
        assert t2.reap(dep) == []
