"""M2c pre-check, read-only and $0 (docs/plans/2026-10-20-m2c-second-region.md, Task 2), in us-west-2 of the test
account: every pinned image's digest in us-west-2's registries (ECR BatchGetImage on AWS's own registries); the S3
Standard and SageMaker ML storage (gp2) rates in both regions (Pricing API); the T2 Bedrock models' availability and
the us. Llama profile's destinations from us-west-2; the quotas M2c's T2s need there; and that the names a us-west-2
stack makes are free (the stack, the bucket, the three roles). Makes no write. Writes docs/spikes/m2c/precheck.json,
redacted. The hosting and training rates are scripts/sagemaker_rates.py's (Step 3).

A plain module, never a pytest test (M2c pre-flight B1: the spike conftest's autouse aws_lock loads aws_stack, which
may create or update a stack and reaps with apply=True). Run from the worktree:
`uv run --group dev --group spike python -m tests.spike.m2c_precheck`."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("docs/spikes/m2c/precheck.json")
WEST = "us-west-2"
TEI_WEST = {"683313688378": "246618743249"}  # sagemaker-python-sdk image_uri_config/huggingface-tei.json
LLAMA = "meta.llama3-1-8b-instruct-v1:0"
MODELS = ("openai.gpt-oss-20b-1:0", "ai21.jamba-1-5-mini-v1:0", LLAMA)  # tests/integration/aws/test_t2_bedrock.py's
ROLES = ("gpubox-us-west-2", "gpubox-runtime-us-west-2", "gpubox-train-us-west-2")


def dims(pricing, service: str, filters: list[dict]) -> list[dict]:
    out = []
    for page in pricing.get_paginator("get_products").paginate(ServiceCode=service, Filters=filters):
        for x in page["PriceList"]:
            doc = json.loads(x)
            for term in doc.get("terms", {}).get("OnDemand", {}).values():
                out += [
                    {
                        "usagetype": doc["product"]["attributes"].get("usagetype"),
                        "unit": d.get("unit"),
                        "begin": d.get("beginRange"),
                        "usd": d.get("pricePerUnit", {}).get("USD"),
                        "description": d.get("description"),
                    }
                    for d in term.get("priceDimensions", {}).values()
                ]
    return out


def quota(sq, code: str) -> float | None:
    from botocore.exceptions import ClientError

    for read in (sq.get_service_quota, sq.get_aws_default_service_quota):
        try:
            return read(ServiceCode="sagemaker", QuotaCode=code)["Quota"]["Value"]
        except ClientError as e:
            if e.response["Error"]["Code"] != "NoSuchResourceException":
                raise
    return None


def absent(fn) -> bool:
    from botocore.exceptions import ClientError

    try:
        fn()
    except ClientError as e:
        return e.response["Error"]["Code"] in {"NoSuchEntity", "404", "NoSuchBucket", "ValidationError"}
    return False


def main() -> int:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True), override=False)  # GPUBOX_AWS_* before tests.spike.sm reads them
    from gpubox import instances
    from gpubox.config import ECR_URI
    from gpubox.engines import images
    from gpubox.targets.sagemaker import allowlist
    from tests.harness import testenv
    from tests.spike import sm
    from tests.spike.perf.common import redact

    s = sm.session(read_only=True)
    rec: dict = {"date": datetime.now(timezone.utc).date().isoformat(), "region": WEST, "images": {}}
    ecr = s.client("ecr", region_name=WEST)
    for key, e in images.lock()["sagemaker"].items():
        m = ECR_URI.match(e["uri"])
        assert m is not None, e["uri"]
        acct = TEI_WEST.get(m["account"], m["account"])
        got = ecr.batch_get_image(registryId=acct, repositoryName=m["repo"], imageIds=[{"imageDigest": m["digest"]}])
        row = {
            "registry": acct,
            "same_digest": bool(got["images"]),
            "failures": [f["failureCode"] for f in got["failures"]],
        }
        if not got["images"]:
            tag = ecr.batch_get_image(registryId=acct, repositoryName=m["repo"], imageIds=[{"imageTag": e["tag"]}])
            row["tag_digests"] = [i["imageId"]["imageDigest"] for i in tag["images"]]
        rec["images"][key] = row
    pricing = s.client("pricing", region_name="us-east-1")
    rec["storage"] = {
        r: {
            "s3_standard": dims(
                pricing,
                "AmazonS3",
                [
                    {"Type": "TERM_MATCH", "Field": "regionCode", "Value": r},
                    {"Type": "TERM_MATCH", "Field": "storageClass", "Value": "General Purpose"},
                    {"Type": "TERM_MATCH", "Field": "volumeType", "Value": "Standard"},
                ],
            ),
            "ml_storage_gp2": dims(
                pricing,
                "AmazonSageMaker",
                [
                    {"Type": "TERM_MATCH", "Field": "regionCode", "Value": r},
                    {"Type": "CONTAINS", "Field": "usagetype", "Value": "VolumeUsage.gp2"},
                ],
            ),
        }
        for r in ("us-east-1", WEST)
    }
    br = s.client("bedrock", region_name=WEST)
    keep = ("agreementAvailability", "authorizationStatus", "entitlementAvailability", "regionAvailability")
    rec["bedrock"] = {}
    for m in MODELS:  # a model the region doesn't list is a ValidationException: record it, read the rest
        try:
            rec["bedrock"][m] = {k: v for k, v in br.get_foundation_model_availability(modelId=m).items() if k in keep}
        except br.exceptions.ValidationException as e:
            rec["bedrock"][m] = {"error": str(e)[:200]}
    try:
        rec["bedrock"]["us_profile_models"] = sorted(
            x["modelArn"] for x in br.get_inference_profile(inferenceProfileIdentifier=f"us.{LLAMA}")["models"]
        )
    except (br.exceptions.ValidationException, br.exceptions.ResourceNotFoundException) as e:
        rec["bedrock"]["us_profile_models"] = {"error": str(e)[:200]}
    sq = s.client("service-quotas", region_name=WEST)
    codes = {f"{t} endpoint": instances.load()[t].quota_code for t in testenv.TEST_TYPES}  # the test account's
    for t in testenv.TEST_TRAIN_TYPES:
        r = instances.training()[t]
        codes |= {f"{t} training": r["quota_code"], f"{t} spot training": r["spot_quota_code"]}
    codes |= dict(allowlist.account_quotas())
    rec["quotas"] = {name: quota(sq, code) for name, code in codes.items()}
    account = s.client("sts").get_caller_identity()["Account"]
    cfn, s3, iam = s.client("cloudformation", region_name=WEST), s.client("s3", region_name=WEST), s.client("iam")
    rec["free"] = {
        "stack gpubox": absent(lambda: cfn.describe_stacks(StackName="gpubox")),
        "bucket gpubox-<account-id>-us-west-2": absent(lambda: s3.head_bucket(Bucket=f"gpubox-{account}-{WEST}")),
        **{f"role {n}": absent(lambda n=n: iam.get_role(RoleName=n)) for n in ROLES},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(redact(rec), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
