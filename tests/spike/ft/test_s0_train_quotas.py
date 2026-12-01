"""S0 (read-only): the training quotas the test account really has, before S1-S3 spend anything."""

import json
import time
from pathlib import Path

import pytest

from tests.spike import sm

OUT = Path("docs/spikes/ft/s0.json")
TYPES = ["ml.c5.xlarge", "ml.m5.xlarge", "ml.c6i.xlarge", "ml.g6.xlarge", "ml.g6.2xlarge", "ml.g6e.xlarge"]
USAGES = {
    "on_demand": "for training job usage",
    "spot": "for spot training job usage",
    "warm_pool": "for training warm pool usage",
}
SAGEMAKER_NAMED = {
    "instances_all_training_jobs": "Number of instances across all training jobs",
    "instances_all_spot_training_jobs": "Number of instances across all spot training jobs",
}
SAGEMAKER_CODES = {"longest_training_run_s": "L-33A961FD", "serverless_customization_jobs": "L-92BDBBEF"}
BEDROCK_CODES = {
    "imported_models": "L-45B04988",
    "concurrent_import_jobs": "L-5F098EFA",
    "no_commit_pt_units_base": "L-FE44174A",
    "no_commit_pt_units_custom": "L-BE77399C",
}
# What S1 and S3 need (the brief): spot or on-demand training for one of these. 0 for all of them stops the session.
NEEDED = ("ml.c5.xlarge", "ml.m5.xlarge")


def _quotas(sq, service: str) -> dict[str, dict]:
    """Every quota of a service by code: the applied value where one exists, else AWS's default."""
    out: dict[str, dict] = {}
    for op, source in (("list_aws_default_service_quotas", "default"), ("list_service_quotas", "applied")):
        for page in sq.get_paginator(op).paginate(ServiceCode=service):
            for q in page["Quotas"]:
                prev = out.get(q["QuotaCode"], {})
                out[q["QuotaCode"]] = {
                    "quota_code": q["QuotaCode"],
                    "name": q["QuotaName"],
                    "value": q["Value"],
                    "default": prev.get("default", q["Value"]) if source == "applied" else q["Value"],
                    "source": source,
                    "adjustable": q.get("Adjustable"),
                }
    return out


def _by_name(quotas: dict[str, dict], name: str) -> dict:
    return next((q for q in quotas.values() if q["name"] == name), {"quota_code": None, "name": name, "value": None})


def _in_progress(smc) -> dict[str, int]:
    """Training instances in use right now, by type (anyone's jobs: read-only Describe)."""
    use: dict[str, int] = {}
    for page in smc.get_paginator("list_training_jobs").paginate(StatusEquals="InProgress"):
        for j in page["TrainingJobSummaries"]:
            rc = smc.describe_training_job(TrainingJobName=j["TrainingJobName"]).get("ResourceConfig", {})
            t = rc.get("InstanceType") or rc.get("SelectedInstanceType") or "unknown"
            use[t] = use.get(t, 0) + int(rc.get("InstanceCount") or 0)
    return use


@pytest.mark.aws
def test_s0_training_quotas():
    s = sm.session(read_only=True)
    sq = s.client("service-quotas")
    smq, brq = _quotas(sq, "sagemaker"), _quotas(sq, "bedrock")
    result: dict = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "account": sm.ACCOUNT,
        "region": sm.REGION,
        "profile": sm.RO_PROFILE,
        "training": {t: {k: _by_name(smq, f"{t} {usage}") for k, usage in USAGES.items()} for t in TYPES},
        "sagemaker": {k: _by_name(smq, n) for k, n in SAGEMAKER_NAMED.items()}
        | {k: smq.get(c, {"quota_code": c, "value": None}) for k, c in SAGEMAKER_CODES.items()},
        "bedrock": {k: brq.get(c, {"quota_code": c, "value": None}) for k, c in BEDROCK_CODES.items()},
        "training_instances_in_use": _in_progress(s.client("sagemaker")),
    }
    usable = [t for t in NEEDED if any((result["training"][t][k]["value"] or 0) >= 1 for k in ("spot", "on_demand"))]
    result["s1_s3_unblocked"] = bool(usable)
    result["usable_cpu_training_types"] = usable
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    missing = [f"{t} {k}" for t, row in result["training"].items() for k, q in row.items() if not q["quota_code"]]
    assert not missing, missing
    assert result["s1_s3_unblocked"], f"no spot or on-demand training quota for {NEEDED}: file {result['training']}"
