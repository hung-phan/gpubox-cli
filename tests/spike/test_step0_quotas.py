import json
import time
from pathlib import Path

import pytest

from tests.spike import sm

OUT = Path("docs/spikes/m0/step0-quotas.json")
TYPES = ["ml.c7i.xlarge", "ml.c6i.xlarge", "ml.g6.xlarge"]


def _quota(sq, instance: str) -> dict:
    want = f"{instance} for endpoint usage"
    for op, source in (("list_service_quotas", "applied"), ("list_aws_default_service_quotas", "default")):
        for page in sq.get_paginator(op).paginate(ServiceCode="sagemaker"):
            for q in page["Quotas"]:
                if q["QuotaName"] == want:
                    return {"quota_code": q["QuotaCode"], "name": want, "value": q["Value"], "source": source}
    return {"quota_code": None, "name": want, "value": None, "source": None}


def _in_use(smc, instance: str) -> int:
    n = 0
    for page in smc.get_paginator("list_endpoints").paginate():
        for ep in page["Endpoints"]:
            d = smc.describe_endpoint(EndpointName=ep["EndpointName"])
            cfg = smc.describe_endpoint_config(EndpointConfigName=d["EndpointConfigName"])
            types = {pv["VariantName"]: pv.get("InstanceType") for pv in cfg["ProductionVariants"]}
            for v in d.get("ProductionVariants", []):
                if types.get(v["VariantName"]) == instance:
                    n += v.get("CurrentInstanceCount", 0)
    return n


@pytest.mark.aws
def test_step0_quotas():
    s = sm.session(read_only=True)
    sq, smc = s.client("service-quotas"), s.client("sagemaker")
    result = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "account": sm.ACCOUNT,
        "region": sm.REGION,
        "quotas": {},
    }
    for t in TYPES:
        result["quotas"][t] = {**_quota(sq, t), "in_use": _in_use(smc, t)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    assert all(q["quota_code"] for q in result["quotas"].values()), result
