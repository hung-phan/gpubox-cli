"""T2 (ship.sources, human 2026-11-13): a model the person has as files, not as a Hub repo. A small encoder is saved
from the Hub to a folder on this machine (the harness's Hub token), then deployed from that folder and from S3 copies
of it in private buckets of the test account, which gpubox copies inside S3: one in the deployment's region, one
encrypted with a test-made customer-managed KMS key (SSE-KMS), and one in another region (us-west-2: a cross-region
copy). Each: init, plan, deploy (TEI on ml.c6i.xlarge), a real embedding, a second plan that stages nothing (the same
files, the same digest), then down and the reaper. The S3 tests also check the refusal before the bucket policy (and
the key policy) lets gpubox's operator role read the prefix. Each bucket is deleted in its test's finally; the KMS key
is scheduled for deletion there with KMS's minimum 7-day window (the reaper knows neither kind). Cost: four
ml.c6i.xlarge ($0.204/h) for about 20 minutes each, about $0.30, the buckets' few cents, the key's $1/month for the
minutes it is enabled, and the cross-region transfer of about 130 MB ($0.02/GB)."""

import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

import pytest

from gpubox import targets
from gpubox.config import UserConfig
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import SageMakerCaller
from gpubox.targets.sagemaker.session_policy import role_suffix
from tests.integration.aws import t2 as harness

EMBED = "BAAI/bge-small-en-v1.5"  # a test fixture: test_t2_tei.py's embedder
DIM = 384
FILES = ["*.json", "*.txt", "*.md", "model.safetensors"]  # its configs, tokenizer, card and safetensors only


def save_locally(where: Path) -> Path:
    """The model saved to a folder as a person who built it would have it: the Hub layout, no Hub repo after this."""
    from huggingface_hub import snapshot_download

    token = os.environ.get("GPUBOX_TEST_HF_TOKEN") or None
    snapshot_download(EMBED, local_dir=where, allow_patterns=FILES, token=token)
    return where


def embed(dep: str) -> list[float]:
    reply = SageMakerCaller.connect(dep, user=UserConfig.load(), region=harness.REGION, account=harness.ACCOUNT).call(
        InvokeRequest(json.dumps({"inputs": "Ada Lovelace wrote the first program"}).encode(), route=None)
    )
    assert reply.status == 200, (reply.status, reply.body[:300])
    return json.loads(reply.body)[0]


def deploy_serve_again_down(t2, approve_plan, app_dir: Path, dep: str, where: str) -> dict:
    """Plan (the card names the source), deploy, a real embedding, a second plan with the same files (no weights to
    stage, nothing to change), then down with nothing left. Returns the first plan."""
    prefixes: tuple[str, ...] = ()
    doc = harness.plan("deploy", app_dir)
    (w,) = [r for r in doc["requests"] if r["kind"] == "weights"]
    assert w["request"]["Source"] == where and w["request"]["Revision"] == doc["revision"], w
    assert doc["weights_source"]["where"] == where and doc["contract"]["engine"] == "tei", doc["weights_source"]
    prefixes = harness.blob_prefixes(doc)
    harness.deploy(doc, approve_plan)
    assert len(embed(dep)) == DIM
    again = harness.plan("deploy", app_dir)
    assert again["revision"] == doc["revision"]
    acts = {r["kind"]: r["action"] for r in again["requests"] if r["kind"] in {"weights", "model", "endpoint"}}
    assert acts == {"weights": "none", "model": "none", "endpoint": "none"}, acts
    down = harness.plan("down", app_dir)
    rec = targets.get("sagemaker").teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
    assert rec["leftovers"] == [], rec
    assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
    return doc


@pytest.mark.aws
def test_a_model_folder_deploys_serves_and_goes(t2, approve_plan):
    dep = ""
    try:
        folder = save_locally(t2.tmp / "my-encoder")
        dep = t2.init_app(t2.tmp / "app", "init", str(folder))
        deploy_serve_again_down(t2, approve_plan, t2.tmp / "app", dep, str(folder.resolve()))
    finally:
        if dep:
            assert t2.reap(dep) == []


def private_bucket(t2, region: str = harness.REGION, **create) -> tuple[Any, str]:
    """A new private bucket (S3's Block Public Access and owner-only ACLs are the defaults), tagged as a test's."""
    s3 = t2.admin.client("s3", region_name=region)
    bucket = f"gpubox-test-src-{secrets.token_hex(4)}"
    where = {} if region == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": region}}
    s3.create_bucket(Bucket=bucket, **where, **create)
    return s3, bucket


def fill(t2, s3, bucket: str, prefix: str) -> str:
    """The saved model under s3://bucket/prefix, tagged as a test's bucket; returns the prefix's URI."""
    s3.put_bucket_tagging(Bucket=bucket, Tagging={"TagSet": [{"Key": "gpubox:app", "Value": f"test-{bucket}"}]})
    folder = save_locally(t2.tmp / "my-encoder")
    for f in sorted(p for p in folder.rglob("*") if p.is_file() and ".cache" not in p.relative_to(folder).parts):
        s3.upload_file(str(f), bucket, f"{prefix}/{f.relative_to(folder).as_posix()}")
    return f"s3://{bucket}/{prefix}"


def let_gpubox_read(s3, bucket: str, prefix: str) -> None:
    """The bucket policy statement source-unreadable's fix names."""
    role = f"arn:aws:iam::{harness.ACCOUNT}:role/gpubox{role_suffix(harness.REGION)}"
    statement = {
        "Effect": "Allow",
        "Principal": {"AWS": role},
        "Action": ["s3:GetObject", "s3:ListBucket"],
        "Resource": [f"arn:aws:s3:::{bucket}", f"arn:aws:s3:::{bucket}/{prefix}/*"],
    }
    s3.put_bucket_policy(Bucket=bucket, Policy=json.dumps({"Version": "2012-10-17", "Statement": [statement]}))


def refused(t2, uri: str) -> dict:
    r = t2.cli("init", uri, "--dir", str(t2.tmp / f"refused-{secrets.token_hex(2)}"), "--json", init=True)
    return json.loads(r.stdout)["error"]


def init_when_readable(t2, uri: str) -> str:
    """init once a new bucket or key policy applies (it takes a few seconds, a key policy up to a minute)."""
    for left in range(23, -1, -1):
        try:
            return t2.init_app(t2.tmp / "app", "init", uri)  # tagged test-<id>, as every T2 app
        except AssertionError:
            if not left:
                raise
            time.sleep(5)
    raise AssertionError("unreachable")


def empty_and_delete(s3, bucket: str) -> None:
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for o in page.get("Contents") or []:
            s3.delete_object(Bucket=bucket, Key=o["Key"])
    s3.delete_bucket(Bucket=bucket)


@pytest.mark.aws
def test_an_s3_prefix_is_copied_inside_s3_once_its_bucket_lets_gpubox_read_it(t2, approve_plan):
    s3, bucket = private_bucket(t2)
    dep = ""
    try:
        uri = fill(t2, s3, bucket, "models/enc")
        err = refused(t2, uri)
        assert err["code"] == "source-unreadable" and f"bucket policy of {bucket}" in err["fix"], err
        let_gpubox_read(s3, bucket, "models/enc")
        dep = init_when_readable(t2, uri)
        doc = deploy_serve_again_down(t2, approve_plan, t2.tmp / "app", dep, f"{uri}/")
        assert set(doc["weights_source"]) - {"left_out"} == {"where", "bytes"}, doc[
            "weights_source"
        ]  # same region, no key
    finally:
        if dep:
            assert t2.reap(dep) == []
        empty_and_delete(s3, bucket)


@pytest.mark.aws
def test_an_sse_kms_prefix_is_copied_once_the_key_policy_lets_gpubox_decrypt(t2, approve_plan):
    """A bucket whose default encryption is a customer-managed key: the plan finds the key (HeadObject), refuses with
    the key policy statement until the key lets the operator role decrypt, then the apply's session may decrypt with
    that key only."""
    kms = t2.admin.client("kms", region_name=harness.REGION)
    key = kms.create_key(
        Description="gpubox T2 test_t2_local_weights: SSE-KMS source",
        Tags=[{"TagKey": "gpubox:app", "TagValue": "test-kms-src"}],
    )["KeyMetadata"]["Arn"]
    s3, bucket, dep = None, "", ""
    try:
        s3, bucket = private_bucket(t2)
        s3.put_bucket_encryption(
            Bucket=bucket,
            ServerSideEncryptionConfiguration={
                "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "aws:kms", "KMSMasterKeyID": key}}]
            },
        )
        uri = fill(t2, s3, bucket, "models/kms")
        let_gpubox_read(s3, bucket, "models/kms")
        for left in range(11, -1, -1):  # the bucket policy applies first: then the key is what stops it
            err = refused(t2, uri)
            if "key policy" in err["fix"] or not left:
                break
            time.sleep(5)
        assert err["code"] == "source-unreadable" and f"key policy of {key}" in err["fix"], err
        root = f"arn:aws:iam::{harness.ACCOUNT}:root"
        role = f"arn:aws:iam::{harness.ACCOUNT}:role/gpubox{role_suffix(harness.REGION)}"
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {"Sid": "root", "Effect": "Allow", "Principal": {"AWS": root}, "Action": "kms:*", "Resource": "*"},
                {
                    "Sid": "gpubox-decrypt",
                    "Effect": "Allow",
                    "Principal": {"AWS": role},
                    "Action": "kms:Decrypt",
                    "Resource": "*",
                },
            ],
        }
        kms.put_key_policy(KeyId=key, PolicyName="default", Policy=json.dumps(policy))
        dep = init_when_readable(t2, uri)
        doc = deploy_serve_again_down(t2, approve_plan, t2.tmp / "app", dep, f"{uri}/")
        assert doc["weights_source"]["keys"] == [key] and "region" not in doc["weights_source"], doc["weights_source"]
    finally:
        if dep:
            assert t2.reap(dep) == []
        if bucket:
            empty_and_delete(s3, bucket)
        kms.schedule_key_deletion(KeyId=key, PendingWindowInDays=7)  # KMS's minimum: the key is gone after 7 days


@pytest.mark.aws
def test_an_s3_prefix_in_another_region_is_copied_across_regions(t2, approve_plan):
    """A bucket in us-west-2 for a us-east-1 deployment: the plan names the bucket's region (and the transfer S3
    bills), and the copy runs on the destination's endpoint."""
    west = "us-west-2"
    assert west != harness.REGION
    s3, bucket = private_bucket(t2, west)
    dep = ""
    try:
        uri = fill(t2, s3, bucket, "models/west")
        let_gpubox_read(s3, bucket, "models/west")
        dep = init_when_readable(t2, uri)
        doc = deploy_serve_again_down(t2, approve_plan, t2.tmp / "app", dep, f"{uri}/")
        assert doc["weights_source"]["region"] == west and "keys" not in doc["weights_source"], doc["weights_source"]
    finally:
        if dep:
            assert t2.reap(dep) == []
        empty_and_delete(s3, bucket)
