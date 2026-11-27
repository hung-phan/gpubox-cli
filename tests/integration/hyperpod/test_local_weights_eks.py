"""A model the person has as files (ship.sources, human 2026-11-13) on EKS for real: test_t2_local_weights.py's small
encoder, saved from the Hub to a folder, deployed on the session's gpubox-made Auto Mode cluster from that folder and,
in the second test, from an S3 copy of it in a private bucket the test makes and deletes. Both are S3 mode (ConfigMap
mode refuses a source, `source-on-configmap`): plan stages the files under weights/<name>/<digest>/, and the worker
reads them through the deployment's Pod Identity role (`gpubox bootstrap print --eks`, which grants that prefix). Each:
init, plan (the card names the source), deploy, a real embedding, a second plan with the same digest and nothing to
change, then down with no weights prefix, bundle or pod left. Runs only on purpose, alone, with the plain Auto Mode
frame (no GPU switch):

    GPUBOX_TEST_HYPERPOD=1 GPUBOX_TEST_CLUSTER=auto GPUBOX_AWS_REGION=us-east-1 AWS_REGION=us-east-1 \
        uv run --group dev --group spike pytest -n 0 -m hyperpod tests/integration/hyperpod/test_local_weights_eks.py

Cost (an estimate: on-demand EC2): a small gpubox-cpu node for each head and worker, about 30 min in all, under $1,
and the bucket's few cents; plus the frame's own cluster (its control plane, NAT gateways and Auto Mode fee) for the
session. Then python -m tests.reaper.reap --verify."""

from __future__ import annotations

import json
import secrets
import time
from typing import TYPE_CHECKING

import pytest

from gpubox.targets.sagemaker.session_policy import role_suffix
from tests.harness import hyperpod_frame as hf, kube_harness as kh, testenv
from tests.integration.aws.test_t2_local_weights import DIM, save_locally
from tests.integration.hyperpod.conftest import record, why
from tests.integration.hyperpod.steps import _deploy, _down, _left, _lines, _plan
from tests.integration.hyperpod.test_hp_cpu import codes, drop_association, init, namespace, pod_identity, refresh
from tests.integration.hyperpod.test_train_eks import outputs

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.network, pytest.mark.hyperpod]


@pytest.fixture(scope="module")
def app(auto_frame, tmp_path_factory):
    gen = namespace(auto_frame, tmp_path_factory.mktemp("local-weights-eks"), 0)
    a = next(gen)
    try:
        yield a
    finally:
        record("local_weights_eks", a.found)
        gen.close()


def plan(app, d: Path) -> tuple[dict, dict]:
    """`gpubox plan --json` (the public view: the card's lines and codes), then the full plan with its requests."""
    refresh(app)
    p = app.g.cli("plan", "--dir", str(d), "--json", timeout=900)
    assert p.returncode == 0, p.stdout.decode()[-3000:] + p.stderr.decode()[-3000:]
    return json.loads(p.stdout), _plan(app, d)


def deploy_serve_again_down(app, d: Path, dep: str, where: str, key: str) -> None:
    """Plan (S3 mode, the card names the source), deploy, a real embedding, a second plan with the same files (the
    same digest, every request `none`), then down: nothing left on the cluster or under the run's prefixes."""
    found: dict = {}
    t0 = time.monotonic()
    weights, tried = "", False
    try:
        pod_identity(app, d)  # the admin's role for the deployment: its weights/<name>/ and bundles/eks/<id>/
        view, doc = plan(app, d)
        (w,) = [r for r in doc["requests"] if r["kind"] == "weights"]
        weights = w["request"]["Prefix"]
        assert view["ship_mode"] == "s3" and w["request"]["Source"] == where, w
        assert w["request"]["Revision"] == doc["revision"] == view["revision"], (w, view.get("revision"))
        assert view["weights_source"]["where"] == where, view.get("weights_source")
        found["plan_s"] = round(time.monotonic() - t0)
        tried = True  # from the deploy on, there may be something to take down
        evs = _deploy(app, d, dep)
        assert [e for e in evs if e["status"] == "failed"] == []
        found["deploy_s"] = round(time.monotonic() - t0) - found["plan_s"]
        refresh(app)
        data = json.dumps({"inputs": ["Ada Lovelace wrote the first program"]})
        inv = app.g.cli("invoke", "--data", data, "--dir", str(d), "--json", timeout=600)
        assert inv.returncode == 0, inv.stdout.decode()[-3000:] + inv.stderr.decode()[-3000:]
        body = json.loads(inv.stdout)["body"]
        assert len(body) == 1 and len(body[0]) == DIM, str(body)[:300]
        seen, again = plan(app, d)
        acts = {(r["kind"], r["action"]) for r in again["requests"]}
        assert again["revision"] == doc["revision"] and {a for _, a in acts} == {"none"}, acts
        found.update(digest=doc["revision"][:12], replan=sorted(acts), replan_codes=codes(seen))
    except BaseException:
        found["failed"] = why(app, f"--selector=gpubox/deployment={dep}")
        raise
    finally:
        app.found[key] = found
        t1 = time.monotonic()
        rec = _down(app, d, dep) if tried else {"leftovers": []}
        drop_association(app, dep)
        found["down_s"] = round(time.monotonic() - t1)
        assert rec["leftovers"] == [] and _left(app.cluster, dep) == [], rec
        assert outputs(app, f"bundles/eks/{dep}/") == []
        assert not weights or outputs(app, weights) == [], weights


def test_a_model_folder_deploys_on_eks_serves_and_goes(app):
    folder = save_locally(app.g.tmp / "eks-encoder")
    d, dep = init(app, "local", str(folder))
    deploy_serve_again_down(app, d, dep, str(folder.resolve()), "folder")


def test_an_s3_prefix_is_copied_inside_s3_and_served_on_eks(app):
    s3 = app.frame.s.client("s3", region_name=hf.REGION)
    bucket, d = f"gpubox-test-src-{secrets.token_hex(4)}", app.g.tmp / "s3"
    s3.create_bucket(Bucket=bucket)  # private: S3's Block Public Access and owner-only ACLs are the defaults
    try:
        s3.put_bucket_tagging(Bucket=bucket, Tagging={"TagSet": [{"Key": "gpubox:app", "Value": f"test-{app.run}"}]})
        folder = save_locally(app.g.tmp / "eks-enc")
        for f in sorted(p for p in folder.rglob("*") if p.is_file() and ".cache" not in p.relative_to(folder).parts):
            s3.upload_file(str(f), bucket, f"models/eks-enc/{f.relative_to(folder).as_posix()}")
        uri = f"s3://{bucket}/models/eks-enc"
        args = ("init", uri, "--on", "eks", "--context", kh.CONFINED_CONTEXT, "-n", kh.NAMESPACE, "--json")
        refused = app.g.cli(*args, "--dir", str(app.g.tmp / "refused"), timeout=300)
        err = json.loads(refused.stdout)["error"]
        assert err["code"] == "source-unreadable" and f"bucket policy of {bucket}" in err["fix"], err
        role = f"arn:aws:iam::{testenv.get('GPUBOX_AWS_ACCOUNT')}:role/gpubox{role_suffix(hf.REGION)}"
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": role},
                    "Action": ["s3:GetObject", "s3:ListBucket"],
                    "Resource": [f"arn:aws:s3:::{bucket}", f"arn:aws:s3:::{bucket}/models/eks-enc/*"],
                }
            ],
        }
        s3.put_bucket_policy(Bucket=bucket, Policy=json.dumps(policy))
        for left in range(11, -1, -1):  # a new bucket policy takes a few seconds to apply
            r = app.g.cli(*args, "--dir", str(d), timeout=300)
            if r.returncode == 0 or not left:
                break
            time.sleep(5)
        assert r.returncode == 0, r.stdout.decode()[-3000:] + r.stderr.decode()[-3000:]
        deploy_serve_again_down(app, d, _lines(r)[-1]["deployment"], f"{uri}/", "s3")
    finally:
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
            for o in page.get("Contents") or []:
                s3.delete_object(Bucket=bucket, Key=o["Key"])
        s3.delete_bucket(Bucket=bucket)
