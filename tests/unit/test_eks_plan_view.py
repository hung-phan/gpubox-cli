"""EksPlan: a plan document read by request kind (pure)."""

import json

import pytest

from gpubox.targets.eks.plan_view import Api, EksPlan, Kind

PLAN = {
    "deployment": "app-a1b2c3",
    "requests": [
        {"kind": "serviceaccount", "api": "kubectl:apply", "request": {"kind": "ServiceAccount"}},
        {"kind": "bundle", "api": "s3:PutObject", "request": {"FileSha256": {"a.py": "0" * 64}}},
        {"kind": "rayservice", "api": "kubectl:apply", "flow": "eks-code-redeploy", "request": {"spec": {}}},
        {"kind": "rayservice", "api": "kubectl:delete", "request": {}},
    ],
}


def test_find_and_request_take_the_first_of_a_kind():
    p = EksPlan(PLAN)
    assert p.request(Kind.RAYSERVICE)["api"] == Api.APPLY
    assert p.find(Kind.CONFIGMAP) is None
    with pytest.raises(StopIteration):
        p.request(Kind.RAYJOB)


def test_applied_keeps_the_plan_and_only_what_kubectl_applies():
    applied = EksPlan(PLAN).applied
    assert [r["kind"] for r in applied.requests] == ["serviceaccount", "rayservice"]
    assert applied.raw["deployment"] == PLAN["deployment"]


def test_flow_and_bundle_read_their_records_with_defaults():
    p = EksPlan(PLAN)
    assert p.flow == "eks-code-redeploy" and p.wanted_bundle is not None and not p.is_llm
    empty = EksPlan({})
    assert (empty.requests, empty.flow, empty.wanted_bundle, empty.is_llm) == ([], "eks-deploy", None, False)


def test_the_codes_format_as_their_bare_values():
    assert f"{Kind.RAYSERVICE}" == str(Kind.RAYSERVICE) == "rayservice"
    assert json.dumps({"api": Api.DELETE}) == '{"api": "kubectl:delete"}'
