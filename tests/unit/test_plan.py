import base64
import hashlib
import json

import pytest

from gpubox import plan, targets
from gpubox.errors import GpuboxError
from gpubox.events import SchemaError, validate_doc
from gpubox.plan import browser_view, plan_hash, public_view, smoke_summary
from tests.harness.helpers import sample_doc


def test_plan_doc_validates_and_the_hash_is_stable():
    a, b = sample_doc(), sample_doc()
    assert a["plan_hash"] == b["plan_hash"] and len(a["plan_hash"]) == 64
    assert plan_hash(a) == a["plan_hash"]
    validate_doc("plan", public_view(a))
    assert "requests" not in public_view(a) and "requests" in a


def test_hash_covers_the_request_set_instance_and_command():
    base = sample_doc()["plan_hash"]
    assert sample_doc(endpoint_request={"EndpointName": "gpubox-other-111111"})["plan_hash"] != base
    assert sample_doc(instance_type="ml.g6.xlarge")["plan_hash"] != base
    assert sample_doc(command="down")["plan_hash"] != base


def test_hash_ignores_advisory_fields():
    quota = [
        {
            "quota_code": "L-1",
            "name": "ml.c6i.xlarge for endpoint usage",
            "needed": 1,
            "available": 2,
            "ok": True,
            "request_url": "https://console.aws.amazon.com/servicequotas/",
        }
    ]
    doc = sample_doc(quota_checks=quota)
    assert doc["plan_hash"] == sample_doc()["plan_hash"]
    assert plan_hash({**doc, "warnings": [{"code": "w", "message": "m"}]}) == doc["plan_hash"]


def test_hold_and_idle_after_are_hashed_and_written_only_when_set():
    base = sample_doc()
    assert "hold_s" not in base and "idle_after_s" not in base  # an unchanged deployment's hash stays
    held = sample_doc(hold_s=3 * 3600, idle_after_s=3600)
    assert held["hold_s"] == 10800 and held["idle_after_s"] == 3600 and held["plan_hash"] != base["plan_hash"]
    assert "hold_s" in plan.HASHED and "idle_after_s" in plan.HASHED
    validate_doc("plan", public_view(held))
    with pytest.raises(SchemaError):
        validate_doc("plan", public_view({**held, "hold_s": 61}))  # whole minutes, 15m to 24h (config.SPAN_*)


def test_malformed_requests_are_a_bug():
    with pytest.raises(ValueError, match="malformed"):
        sample_doc(requests=[{"kind": "endpoint", "name": "x", "action": "replace", "request": {}}])


def test_browser_view_has_no_names_or_requests():
    v = browser_view(sample_doc())
    assert v["account"] == "123456789012" and v["region"] == "us-east-1"
    assert all(set(r) == {"kind", "action"} for r in v["resources"]) and "requests" not in v


def test_unregistered_target_is_a_preflight_error():
    with pytest.raises(GpuboxError) as e:
        targets.get("nope")
    assert e.value.code == "target-unavailable" and e.value.exit_code == 10 and "later milestone" in e.value.fix


def test_sagemaker_is_built_in_and_loads_on_first_use():
    t = targets.get("sagemaker")
    assert t.name == "sagemaker" and targets.get("sagemaker") is t


def test_the_plan_lists_what_the_bundle_left_out_and_the_hash_ignores_it():
    excluded = [{"path": "app/id_utils.py", "pattern": "id_*"}]
    doc = sample_doc(excluded=excluded)
    assert doc["excluded"] == excluded and doc["plan_hash"] == sample_doc()["plan_hash"]
    validate_doc("plan", public_view(doc))
    assert public_view(doc)["excluded"] == excluded and "excluded" not in browser_view(doc)
    assert sample_doc()["excluded"] == []


SMOKE = {"content_type": "application/json", "custom_attributes": "route=/predict", "body_base64": "e30="}


def test_the_plan_carries_the_smoke_request_and_the_hash_covers_it():
    """The one real request a deploy (or a start) sends goes into the plan, so consent covers exactly what is sent; a
    stop or down plans none. The task kind is recorded as a hint and isn't hashed."""
    doc = sample_doc(smoke=SMOKE)
    assert doc["smoke"] == SMOKE and doc["plan_hash"] != sample_doc()["plan_hash"]
    other = sample_doc(smoke={**SMOKE, "body_base64": "e30K"})
    assert other["plan_hash"] != doc["plan_hash"]
    assert "smoke" not in sample_doc()
    validate_doc("plan", public_view(doc))
    hinted = sample_doc(smoke=SMOKE, task="text-generation")
    assert hinted["task"] == "text-generation" and hinted["plan_hash"] == doc["plan_hash"]
    assert "task" not in sample_doc() and "task" not in browser_view(sample_doc())
    assert "task" not in browser_view(hinted)  # the card's task line says what kind it is (consent-3)


def test_the_plan_carries_the_contract_and_the_hash_covers_it():
    """Task 8: the deployed contract (its routes, engine and served names) is part of what consent approves: the
    proxy enforces it after deploy, and stop and start carry it. The consent page shows its routes only."""
    from gpubox.contracts import catalog
    from tests.harness.helpers import DEP

    chat = catalog.load().contract("chat", "vllm", deployment=DEP, models=(DEP,)).to_dict()
    doc = sample_doc(contract=chat)
    assert doc["contract"] == chat and doc["plan_hash"] != sample_doc()["plan_hash"]
    assert sample_doc(contract={**chat, "models": [DEP, "org/m"]})["plan_hash"] != doc["plan_hash"]
    assert "contract" not in sample_doc()
    validate_doc("plan", public_view(doc))
    with pytest.raises(SchemaError, match="contract"):
        validate_doc("plan", {**public_view(doc), "contract": {"task": "chat"}})
    view = browser_view(doc)
    # merge review consent-3: the page draws the card only (ConsentView.card, escaped), so the browser view carries none
    # of the contract, the engine, the selection or the quality risk raw: the card's engine section shows them
    assert not {"routes", "contract", "engine", "selection", "quality_risk", "task"} & set(view), sorted(view)
    assert '"models"' not in json.dumps(view)  # never the served names


def test_plan_shows_the_smoke_request_as_a_summary_and_hashes_its_body_through_its_sha256():
    """I5: `plan --json` and the consent page get the smoke's headers, size and sha256, never the body (an [invoke]
    example may be a 6 MiB image); the pending plan keeps the body, and the hash covers it through the sha256, so a
    changed body is another plan (consent.PendingRecord.intact re-hashes the pending record's)."""
    body = base64.b64decode(SMOKE["body_base64"])
    summary = {
        **{k: SMOKE[k] for k in ("content_type", "accept", "custom_attributes") if k in SMOKE},
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
    }
    doc = sample_doc(smoke=SMOKE)
    assert smoke_summary(SMOKE) == summary == smoke_summary(summary)  # a summary passes through
    assert public_view(doc)["smoke"] == summary == browser_view(doc)["smoke"]
    assert "body_base64" not in json.dumps(public_view(doc)) and "body_base64" not in json.dumps(browser_view(doc))
    assert doc["smoke"] == SMOKE  # the pending plan and plan.json keep the body the apply sends
    tampered = {**doc, "smoke": {**SMOKE, "body_base64": base64.b64encode(body + b" ").decode()}}
    assert plan_hash(tampered) != doc["plan_hash"] == plan_hash(doc)
    with pytest.raises(SchemaError, match="smoke"):
        validate_doc("plan", {**public_view(doc), "smoke": SMOKE})  # the schema refuses a body in plan --json


def test_the_hash_is_strict_over_the_smoke_body_itself():
    """N2: plan_hash reads the body's bytes, never a `bytes` or `sha256` field the record carries, so a pending plan
    whose body was replaced by its own summary can't keep its hash (it hashes as an empty body)."""
    doc = sample_doc(smoke=SMOKE)
    swapped = {**doc, "smoke": smoke_summary(SMOKE)}
    assert plan_hash(swapped) != doc["plan_hash"] == plan_hash(doc)
    lying = {**doc, "smoke": {**SMOKE, "body_base64": "", "sha256": smoke_summary(SMOKE)["sha256"]}}
    assert plan_hash(lying) != doc["plan_hash"]
    empty = sample_doc(smoke={**SMOKE, "body_base64": ""})
    assert (
        plan_hash({**empty, "smoke": {k: v for k, v in empty["smoke"].items() if k != "body_base64"}})
        == (empty["plan_hash"])
    )  # no body at all hashes as the empty body it would send


def test_a_plain_eks_plan_hashes_as_before_and_a_hyperpod_arn_changes_it():
    from tests.unit.test_eks_preflight import FIELDS

    doc = {
        "v": 1,
        "deployment": "hp-plan",
        "command": "deploy",
        "target": "eks",
        **FIELDS,
        "ship_mode": "configmap",
        "requests": [],
    }
    assert plan_hash(doc) == "8536fa49c3aa355a287355034f00cd7b9e3b1d17facd2fb1c87e3cde842620da"  # recorded before M4c
    hp = {**doc, "hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"}
    assert plan_hash(hp) != plan_hash(doc)
