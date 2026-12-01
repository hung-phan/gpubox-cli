"""targets/bedrock's plan (M2a Task 5): validate-access, the allowlist, the token price and the one request, each a
pure function on dicts shaped like the spike's answers (docs/spikes/bedrock/m.json). plan_deploy's live reads are
Task 12's."""

import base64
import dataclasses
import json
import re
from datetime import datetime, timezone

import boto3
import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from gpubox import consent, state, targets
from gpubox.config import AppConfig, TargetName, UserConfig
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, validate_doc
from gpubox.invoke import bedrock
from gpubox.ledger import Ledger, Resource
from gpubox.targets.base import PlanContext
from gpubox.targets.bedrock import target as bt
from gpubox.targets.sagemaker.aws import OperatorAws, Stack
from gpubox.targets.sagemaker.resources import named
from gpubox.targets.sagemaker.writer import LedgeredWriter

R, ACCT = "us-east-1", "123456789012"
DEST = [f"arn:aws:bedrock:{r}::foundation-model/vendor.model-a-v1:0" for r in ("us-east-1", "us-east-2", "us-west-2")]


def product(usagetype: str, usd: str, unit: str = "1K tokens", date: str = "2026-09-01T00:00:00Z") -> dict:
    return {
        "product": {"attributes": {"usagetype": usagetype}},
        "terms": {
            "OnDemand": {
                "t": {"effectiveDate": date, "priceDimensions": {"d": {"unit": unit, "pricePerUnit": {"USD": usd}}}}
            }
        },
    }


def test_a_model_off_the_allowlist_is_refused_naming_each_missing_arn():
    need = bt.needed_arns("vendor.model-a-v1:0", region=R, account=ACCT, destinations=[])
    assert need == [f"arn:aws:bedrock:{R}::foundation-model/vendor.model-a-v1:0"]
    assert bt.not_allowed(need, "") == need
    assert bt.not_allowed(need, "arn:aws:bedrock:*::foundation-model/vendor.*") == []  # IAM's wildcards
    us = bt.needed_arns("us.vendor.model-a-v1:0", region=R, account=ACCT, destinations=DEST)
    assert us == [f"arn:aws:bedrock:{R}:{ACCT}:inference-profile/us.vendor.model-a-v1:0", *DEST]  # the a2 ruling
    allowed = ",".join([us[0], *DEST[:2]])  # one destination Region missing
    assert bt.not_allowed(us, allowed) == [DEST[2]]
    # spec 6: the refusal names each missing grant in words, never an account ID or an ARN
    e = bt.refused("us.vendor.model-a-v1:0", us, "us-west-2")
    assert e.code == "bedrock-model-not-allowed"
    assert (
        "the us.vendor.model-a-v1:0 inference profile, vendor.model-a-v1:0 in us-east-1, "
        "vendor.model-a-v1:0 in us-east-2, vendor.model-a-v1:0 in us-west-2"
    ) in e.cause
    # trial 25: the same allowlist bounds the reads, so the cause says the prices are out of reach too
    assert e.cause.endswith("so gpubox may neither call the model nor read its prices")
    assert "aws.amazon.com/bedrock/pricing" in e.fix
    assert not re.search(r"[0-9]{12}|arn:", e.cause), e.cause
    assert (
        "BedrockModelArns" in e.fix
        and "gpubox bootstrap print --region us-west-2 --bedrock-model us.vendor.model-a-v1:0" in e.fix
    )
    assert bt.grant(f"arn:aws:iam::{ACCT}:role/x") == "a model ARN gpubox can't read"  # still no account


def test_a_us_profile_must_route_to_the_model_in_this_region():
    assert bt.profile_problem(DEST, "vendor.model-a-v1:0", R) is None
    assert "us-east-1" in str(bt.profile_problem(DEST[1:], "vendor.model-a-v1:0", R))
    assert bt.profile_problem([], "vendor.model-a-v1:0", R) is not None  # an empty routing is refused, never passed
    assert bt.unavailable("us.vendor.model-a-v1:0", "why").code == "bedrock-model-unavailable"
    w = bt.regions_warning("us.vendor.model-a-v1:0", DEST)
    assert (w["code"], "us-east-1, us-east-2, us-west-2" in w["message"]) == ("bedrock-cross-region", True)


def test_a_created_profile_bedrock_no_longer_has_is_created_again():
    """The ledger's `created` profile, read back by its ARN: not found plans a create, never `none`; another error
    stops the plan (plan_deploy's reads report it)."""
    created = Resource("inference-profile", "gpubox-vendor-model-a1b2c3", "created", {"arn": "x"})

    def answer(code: str) -> ClientError:
        return ClientError({"Error": {"Code": code, "Message": "m"}}, "GetInferenceProfile")

    assert bt.profile_live(created, None) is True
    assert bt.profile_live(created, answer("ResourceNotFoundException")) is False
    assert bt.profile_live(None, None) is False
    assert bt.profile_live(dataclasses.replace(created, status="deleted"), None) is False
    with pytest.raises(ClientError):
        bt.profile_live(created, answer("AccessDeniedException"))


def test_only_a_text_model_on_demand_or_through_its_profile_is_served():
    text = {"inputModalities": ["TEXT"], "outputModalities": ["TEXT"], "inferenceTypesSupported": ["ON_DEMAND"]}
    assert bt.model_problem(text, profile=False) is None
    assert "text" in str(bt.model_problem({**text, "outputModalities": ["EMBEDDING"]}, profile=False))
    only_profile = {**text, "inferenceTypesSupported": ["INFERENCE_PROFILE"]}
    assert "us." in str(bt.model_problem(only_profile, profile=False))
    assert bt.model_problem(only_profile, profile=True) is None
    assert "on demand" in str(bt.model_problem({**text, "inferenceTypesSupported": ["PROVISIONED"]}, profile=False))


def test_availability_refusals_name_their_field():
    ok = {
        "authorizationStatus": "AUTHORIZED",
        "entitlementAvailability": "AVAILABLE",
        "regionAvailability": "AVAILABLE",
        "agreementAvailability": {"status": "AVAILABLE"},
    }
    assert bt.availability_problem(ok) is None
    no = str(bt.availability_problem({**ok, "authorizationStatus": "NOT_AUTHORIZED"}))
    assert "authorizationStatus is NOT_AUTHORIZED" in no
    assert "agreementAvailability" in str(bt.availability_problem({**ok, "agreementAvailability": {"status": "x"}}))


def test_rates_are_one_input_and_one_output_per_1k_with_the_terms_date():
    got = bt.rates(
        [
            product("USE1-model-a-input-tokens", "0.00007"),
            product("USE1-model-a-output-tokens", "0.0003", date="2026-09-15T00:00:00Z"),
        ],
        "Model A",
    )
    assert got == {"input_per_1k": 0.00007, "output_per_1k": 0.0003, "source": "AWS Pricing API", "as_of": "2026-09-15"}


def test_rates_take_only_the_bare_rows_among_the_spikes():
    """Spike (g), B8's real rows: the bare -input-tokens and -output-tokens rows, never a tier's or a mantle's."""
    rows = [
        ("USE1-openai.gpt-oss-20b-mantle-output-tokens-flex", "0.0001500000"),
        ("USE1-gpt-oss-20b-input-tokens-priority", "0.0001225000"),
        ("USE1-openai.gpt-oss-20b-mantle-input-tokens-standard", "0.0000700000"),
        ("USE1-gpt-oss-20b-output-tokens", "0.0003000000"),
        ("USE1-gpt-oss-20b-output-tokens-flex", "0.0001500000"),
        ("USE1-gpt-oss-20b-input-tokens-batch", "0.0000350000"),
        ("USE1-gpt-oss-20b-input-tokens", "0.0000700000"),
        ("USE1-openai.gpt-oss-20b-mantle-input-tokens", "0.1"),  # a mantle row without a tier is no bare row either
        ("USE1-gpt-oss-20b-cache-read-input-tokens", "0.1"),
    ]
    got = bt.rates([product(u, usd, date="2026-10-01T00:00:00Z") for u, usd in rows], "gpt-oss-20b")
    assert got == {"input_per_1k": 0.00007, "output_per_1k": 0.0003, "source": "AWS Pricing API", "as_of": "2026-10-01"}


@pytest.mark.parametrize(
    "products",
    [
        [],
        [
            product("USE1-a-input-tokens", "1"),
            product("USE1-a-input-tokens", "1.5"),
            product("USE1-a-output-tokens", "2"),
        ],  # two input rates: which one is unknown
        [product("USE1-a-input-tokens", "1", unit="1M tokens"), product("USE1-a-output-tokens", "2")],  # another unit
        [product("USE1-a-input-tokens", "1")],  # no output rate
        [product("USE1-a-input-tokens", "n/a"), product("USE1-a-output-tokens", "2")],  # no number
        [product("USE1-b-input-tokens", "1"), product("USE1-b-output-tokens", "2")],  # another model's rows
        [product("USE1-a-input-tokens", "0"), product("USE1-a-output-tokens", "2")],  # never "$0.0/1K"
        [product("USE1-a-input-tokens", "1"), product("USE1-a-output-tokens", "-2")],
    ],
)
def test_rates_are_unknown_unless_one_input_and_one_output_per_1k(products):
    assert bt.rates(products, "a") == "unknown"


def test_names_match_only_when_normalized_equal():
    assert bt.norm("Model A 20B") == bt.norm("model-a-20b") == "modela20b"
    assert bt.norm("Model A 120B") != bt.norm("model-a-20b")


def cfg(**kw) -> AppConfig:
    return AppConfig(
        deployment="vendor-model-a1b2c3",
        app="vendor-model",
        model="vendor.model-a-v1:0",
        revision="",
        template="",
        target=TargetName.BEDROCK,
        region=R,
        task="chat",
        **kw,
    )


def test_the_one_request_creates_a_tagged_profile_and_a_live_one_is_reused():
    src = f"arn:aws:bedrock:{R}::foundation-model/vendor.model-a-v1:0"
    (req,) = bt.requests_for(cfg(), source=src, live=False, deployed_model="")
    assert (req["kind"], req["name"], req["action"], req["api"]) == (
        "inference-profile",
        "gpubox-vendor-model-a1b2c3",
        "create",
        "bedrock:CreateInferenceProfile",
    )
    assert req["request"]["modelSource"] == {"copyFrom": src}
    assert {t["key"] for t in req["request"]["tags"]} == {"gpubox:app", "gpubox:deployment", "gpubox:version"}
    (again,) = bt.requests_for(cfg(), source=src, live=True, deployed_model="vendor.model-a-v1:0")
    assert again["action"] == "none"
    with pytest.raises(GpuboxError, match="can't change model") as e:
        bt.requests_for(cfg(), source=src, live=True, deployed_model="vendor.model-b-v1:0")
    assert (e.value.code, e.value.fix) == (
        "bedrock-model-changed",
        "gpubox down -d vendor-model-a1b2c3, then deploy again",
    )


def test_the_smoke_is_the_catalogs_capped_chat_example():
    body = json.loads(base64.b64decode(bt.smoke()["body_base64"]))
    assert body["max_tokens"] <= 16 and body["messages"]  # B8


def test_a_plan_with_no_region_is_refused_before_any_call():
    """Task 3's carried item: the ledger header's region comes from the plan's, which connect resolves (--region,
    gpubox.toml, then config.toml) or refuses with no-region before any AWS call."""
    ctx = PlanContext(
        command="deploy", app=dataclasses.replace(cfg(), region=None), user=UserConfig(), region=None, detection=None
    )
    with pytest.raises(GpuboxError) as e:
        bt.plan_deploy(ctx)
    assert e.value.code == "no-region"


def test_not_for_bedrock_names_what_a_bedrock_deployment_takes():
    e = bt.not_for_bedrock("stop")
    assert (e.code, "`stop`" in e.cause, "invoke, status, ui and down" in e.fix) == ("not-for-bedrock", True, True)


def test_endpoint_commands_are_refused_by_the_bedrock_target():
    t = targets.get("bedrock")
    for command in ("stop", "start", "idle", "benchmark", "train"):
        with pytest.raises(GpuboxError) as e:
            t.config_for(command, "vendor-model-a1b2c3")
        assert e.value.code == "not-for-bedrock" and "gpubox invoke" in e.value.fix


def test_a_bedrock_status_with_nothing_deployed_makes_no_call(gpubox_home):
    doc = bt.status("vendor-model-a1b2c3")  # no ledger: no AWS call (offline: no credentials)
    validate_doc("status", doc)
    assert (doc["target"], doc["state"]) == ("bedrock", "not-deployed") and "fix" not in doc


def test_a_failed_bedrock_status_says_what_to_do(gpubox_home):
    """Interfaces section 3: a `failed` status has a `fix`, here one whose apply failed before any intent (no call)."""
    state.put_deployment("vendor-model-a1b2c3", {"target": "bedrock", "state": "failed", "app_dir": ""})
    doc = bt.status("vendor-model-a1b2c3")
    validate_doc("status", doc)
    assert (doc["state"], doc["fix"]) == (
        "failed",
        "deploy again: gpubox deploy -d vendor-model-a1b2c3 (nothing is left to take down)",
    )


def offline() -> tuple[OperatorAws, list[tuple[str, dict]]]:
    """A real boto3 session with no credentials (the offline tier) and every operation it tries, with its params,
    through botocore's own before-parameter-build hook: each call then stops at signing (test_idle_tail_hold's way)."""
    stack = Stack("gpubox", f"arn:aws:iam::{ACCT}:role/gpubox", f"arn:aws:iam::{ACCT}:role/r", "b", "0.12.0-draft")
    aws, sent = OperatorAws(boto3.Session(region_name=R), ACCT, R, stack, as_operator=True), []
    aws.session.events.register("before-parameter-build", lambda **kw: sent.append((kw["model"].name, kw["params"])))
    return aws, sent


def ledger_of(dep: str) -> Ledger:
    led = Ledger(state.ledger_path(dep))
    led.append("header", deployment=dep, target="bedrock", account=ACCT, region=R, plan_hash="0" * 64)
    return led


def test_a_profile_is_looked_up_by_the_listing_before_any_create(gpubox_home):
    """P12 over spike b3 (Bedrock takes a second Create of the same name): LedgeredWriter.create's intent path lists the
    APPLICATION profiles before CreateInferenceProfile, and never Gets one by name (b2, P13). Offline the listing
    can't be read: it is raised, no Create is sent, and the intent stays for down to find."""
    aws, sent = offline()
    led = ledger_of(cfg().deployment)
    (req,) = bt.requests_for(cfg(), source=bt.fm_arn("vendor.model-a-v1:0", R), live=False, deployed_model="")
    with pytest.raises(NoCredentialsError):
        LedgeredWriter(aws, led).create(req)
    assert sent == [("ListInferenceProfiles", {"typeEquals": "APPLICATION"})]
    assert led.replay().resources[req["kind"], req["name"]].status == "intent"


def test_a_bedrock_deploy_that_cant_reach_aws_fails_with_its_plan_recorded(gpubox_home):
    """deploy writes the ledger's header (target bedrock), plan.json and the index before its first call; that call is
    validate-access's availability read of the us. model's foundation model, and its failure leaves the deployment
    failed, with nothing created."""
    aws, sent = offline()
    c = dataclasses.replace(cfg(), model="us.vendor.model-a-v1:0")
    reqs = bt.requests_for(
        c, source=f"arn:aws:bedrock:{R}:{ACCT}:inference-profile/{c.model}", live=False, deployed_model=""
    )
    plan = {
        "deployment": c.deployment,
        "command": "deploy",
        "target": "bedrock",
        "account": ACCT,
        "region": R,
        "plan_hash": "0" * 64,
        "model": c.model,
        "requests": reqs,
        "smoke": bt.smoke(),
        "price_per_hour": "unknown",
    }
    em = Emitter(c.deployment, path=state.events_path(c.deployment), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        bt.deploy(plan, em, aws=aws)
    assert e.value.code == "aws-unreachable" and "validate-access" in e.value.cause
    assert sent == [("GetFoundationModelAvailability", {"modelId": "vendor.model-a-v1:0"})]
    st = Ledger(state.ledger_path(c.deployment)).replay()
    assert (st.header or {})["target"] == "bedrock" and not st.resources
    assert (state.last_plan(c.deployment) or {})["model"] == c.model
    assert (state.get_deployment(c.deployment) or {})["state"] == "failed"


PROFILE = f"arn:aws:bedrock:{R}:{ACCT}:application-inference-profile/3xajxx9vul46"  # spike b1's ID form


def test_a_recorded_profile_is_read_by_its_arn_and_namesakes_are_refused(gpubox_home):
    """b3: Bedrock keeps no name unique. LedgeredWriter.create over a `created` record reads it by the ledger's ARN, never by
    its name, so a namesake is never taken for it (offline the read can't be made: raised, nothing recorded). A
    listing with two profiles of the name is refused with their count, never one picked."""
    aws, sent = offline()
    led = ledger_of(cfg().deployment)
    (req,) = bt.requests_for(cfg(), source=bt.fm_arn("vendor.model-a-v1:0", R), live=False, deployed_model="")
    led.append("intent", resource_kind=req["kind"], name=req["name"])
    led.append("created", resource_kind=req["kind"], name=req["name"], arn=PROFILE)
    before = led.records()
    with pytest.raises(NoCredentialsError):
        LedgeredWriter(aws, led).create(req)
    assert sent == [("GetInferenceProfile", {"inferenceProfileIdentifier": PROFILE})] and led.records() == before
    mine = {"inferenceProfileName": req["name"], "inferenceProfileArn": PROFILE}
    pages = [{"inferenceProfileSummaries": [mine]}, {"inferenceProfileSummaries": [{"inferenceProfileName": "x"}]}]
    assert named(pages, req["name"]) == [mine]
    with pytest.raises(GpuboxError) as e:
        named([*pages, {"inferenceProfileSummaries": [mine]}], req["name"])
    assert e.value.code == "bedrock-profile-duplicate" and e.value.cause.startswith("2 Bedrock ")
    assert req["name"] in e.value.cause


def test_a_profile_made_for_another_model_is_never_adopted():
    """A deploy of model A killed after its Create, then model B deployed under the same name: the profile adopted by
    its name routes to A, so the deploy refuses it rather than serve B through A's profile."""
    dep = cfg().deployment
    plan = {"deployment": dep, "model": "vendor.model-b-v1:0", "region": R}
    a = {"models": [{"modelArn": bt.fm_arn("vendor.model-a-v1:0", R)}]}
    with pytest.raises(GpuboxError) as e:
        bt.check_routes(a, plan)
    assert (e.value.code, e.value.fix) == ("bedrock-model-changed", f"gpubox down -d {dep}, then deploy again")
    assert "vendor.model-b-v1:0" in e.value.cause
    bt.check_routes(a, {**plan, "model": "vendor.model-a-v1:0"})
    bt.check_routes({"models": [{"modelArn": x} for x in DEST]}, {**plan, "model": "us.vendor.model-a-v1:0"})


def test_status_is_busy_only_under_the_apply_lock_and_serves_only_a_created_profile(gpubox_home):
    """The state status reports from its describe: busy only while an apply holds the lock (SageMaker's busy_state),
    never from an index a killed apply left at deploying; and serving only for a `created` record, never for an
    intent alone (a Ctrl-C after the Create)."""
    dep, active = cfg().deployment, {"status": "ACTIVE"}
    led, name = ledger_of(dep), bedrock.profile_name(dep)
    state.put_deployment(dep, {"target": "bedrock", "state": "deploying", "app_dir": ""})
    led.append("intent", resource_kind=bt.KIND, name=name)
    st = led.replay()
    assert bt.profile_state(dep, st, st.resources[bt.KIND, name], active) == "failed"
    led.append("created", resource_kind=bt.KIND, name=name, arn=PROFILE)
    st = led.replay()
    assert bt.profile_state(dep, st, st.resources[bt.KIND, name], active) == "serving"
    Emitter(dep, path=state.events_path(dep), json_out=False, echo=False).emit("plan", "started", {"command": "deploy"})
    lock = consent.ApplyLock(dep).acquire()
    try:
        assert bt.profile_state(dep, st, st.resources[bt.KIND, name], active) == "deploying"
    finally:
        lock.release()


def test_status_keeps_a_cut_short_down_down_incomplete(gpubox_home):
    """A down that failed part way leaves the index at down-incomplete: with no apply holding the lock, status says so
    even while the profile it describes is still ACTIVE."""
    dep = cfg().deployment
    led, name = ledger_of(dep), bedrock.profile_name(dep)
    led.append("intent", resource_kind=bt.KIND, name=name)
    led.append("created", resource_kind=bt.KIND, name=name, arn=PROFILE)
    state.put_deployment(dep, {"target": "bedrock", "state": "down-incomplete", "app_dir": ""})
    st = led.replay()
    assert bt.profile_state(dep, st, st.resources[bt.KIND, name], {"status": "ACTIVE"}) == "down-incomplete"


def test_the_bedrock_target_applies_only_a_deploy():
    """Any other command's plan is refused before the operator role is assumed (no approval or emitter is touched)."""
    with pytest.raises(GpuboxError) as e:
        bt.BedrockTarget().apply({"command": "stop", "deployment": cfg().deployment}, None, None)
    assert (e.value.code, "`stop`" in e.value.cause) == ("not-for-bedrock", True)


def test_a_bedrock_status_under_the_apply_lock_before_any_intent_is_deploying(gpubox_home):
    """validate-access runs before the profile's intent: the header and the lock are there, no resource yet. status
    answers busy_state, as SageMaker's does, with no AWS call (offline: no credentials)."""
    dep = cfg().deployment
    ledger_of(dep)
    state.put_deployment(dep, {"target": "bedrock", "state": "deploying", "app_dir": ""})
    Emitter(dep, path=state.events_path(dep), json_out=False, echo=False).emit("plan", "started", {"command": "deploy"})
    assert bt.status(dep)["state"] == "not-deployed"  # no apply runs: the index's deploying is a killed one's
    lock = consent.ApplyLock(dep).acquire()
    try:
        doc = bt.status(dep)
    finally:
        lock.release()
    validate_doc("status", doc)
    assert doc["state"] == "deploying"


ARN = f"arn:aws:bedrock:{R}:{ACCT}:application-inference-profile/abc123def456"
DEP = "vendor-model-a1b2c3"


def down_plan(ident: str, **kw) -> dict:
    return {
        "deployment": DEP,
        "account": ACCT,
        "region": R,
        "requests": [
            {
                "kind": "inference-profile",
                "name": f"gpubox-{DEP}",
                "action": "delete",
                "api": "bedrock:DeleteInferenceProfile",
                "request": {"inferenceProfileIdentifier": ident},
                **kw,
            }
        ],
    }


def test_down_plans_an_intent_by_name_and_refuses_a_foreign_identifier(gpubox_home):
    led = Ledger(state.ledger_path(DEP))
    led.append("header", deployment=DEP, target="bedrock", account=ACCT, region=R, plan_hash="0" * 64)
    led.append("intent", resource_kind="inference-profile", name=f"gpubox-{DEP}")  # killed before `created`
    ctx = PlanContext(command="down", app=cfg(), user=UserConfig.load(), region=None, detection=None)
    (req,) = bt.plan_down(ctx).requests
    assert req["request"] == {"inferenceProfileIdentifier": f"gpubox-{DEP}"}
    bt.check_down_plan(down_plan(f"gpubox-{DEP}"))
    bt.check_down_plan(down_plan(ARN))
    for bad in (
        ARN.replace(ACCT, "222222222222"),
        ARN.replace("application-", ""),
        "gpubox-other-d4e5f6",
        f"arn:aws:bedrock:{R}::foundation-model/vendor.model-a-v1:0",
    ):
        with pytest.raises(GpuboxError, match="isn't this deployment's"):
            bt.check_down_plan(down_plan(bad))
    with pytest.raises(GpuboxError):
        bt.check_down_plan(down_plan(ARN, action="create"))


def test_down_deletes_the_ledgers_arn_and_nothing_once_the_profile_is_deleted(gpubox_home):
    """P17: with no ledger, or a profile the ledger records deleted, down is not-deployed (no AWS call); a `created`
    profile is deleted by the ledger's ARN (b2: Delete by name answers not found)."""
    ctx = PlanContext(command="down", app=cfg(), user=UserConfig.load(), region=None, detection=None)
    with pytest.raises(GpuboxError) as e:
        bt.plan_down(ctx)
    assert e.value.code == "not-deployed"
    led, name = ledger_of(DEP), f"gpubox-{DEP}"
    led.append("intent", resource_kind=bt.KIND, name=name)
    led.append("created", resource_kind=bt.KIND, name=name, arn=ARN)
    (req,) = bt.plan_down(ctx).requests
    assert req["request"] == {"inferenceProfileIdentifier": ARN}
    led.append("deleted", resource_kind=bt.KIND, name=name)
    with pytest.raises(GpuboxError) as e:
        bt.plan_down(ctx)
    assert e.value.code == "not-deployed"


def test_a_down_cut_short_after_the_delete_is_planned_again_by_the_arn(gpubox_home):
    """A down that recorded the profile deleted, then failed or was interrupted (the sweep, the token read, the
    receipt), left the index at down-incomplete: down plans the profile again by the ledger's ARN, so it can finish
    and write its receipt. An intent the listing never showed (deleted with no ARN) stays not-deployed."""
    ctx = PlanContext(command="down", app=cfg(), user=UserConfig.load(), region=None, detection=None)
    led, name = ledger_of(DEP), f"gpubox-{DEP}"
    led.append("intent", resource_kind=bt.KIND, name=name)
    led.append("created", resource_kind=bt.KIND, name=name, arn=ARN)
    led.append("deleted", resource_kind=bt.KIND, name=name)
    state.put_deployment(DEP, {"target": "bedrock", "state": "down-incomplete", "app_dir": ""})
    (req,) = bt.plan_down(ctx).requests
    assert req["request"] == {"inferenceProfileIdentifier": ARN}
    bt.check_down_plan({**down_plan(ARN), "requests": [req]})
    led.append("intent", resource_kind=bt.KIND, name=name)
    led.append("deleted", resource_kind=bt.KIND, name=name)  # found_arn: none listed, so no ARN
    with pytest.raises(GpuboxError) as e:
        bt.plan_down(ctx)
    assert e.value.code == "not-deployed"


def test_a_name_only_intent_is_looked_up_once_and_deleted_by_its_arn(gpubox_home):
    """b2: Delete by name answers not found, which LedgeredWriter.delete reads as gone. So the request a killed apply's intent
    left (by name) is looked up in the listing (namesakes refused), and the ARN found, checked as the plan's was, is
    recorded for the delete, the sweep and the token sums. None listed: nothing was made, and the ledger says so."""
    aws, sent = offline()
    led, name = ledger_of(DEP), f"gpubox-{DEP}"
    led.append("intent", resource_kind=bt.KIND, name=name)
    (by_arn,) = down_plan(ARN)["requests"]
    assert bt.by_arn(aws, led, down_plan(ARN), by_arn) is by_arn and sent == []  # the ledger's ARN: no lookup
    plan = down_plan(name)
    (r,) = plan["requests"]
    with pytest.raises(NoCredentialsError):
        bt.by_arn(aws, led, plan, r)
    assert sent == [("ListInferenceProfiles", {"typeEquals": "APPLICATION"})]
    with pytest.raises(GpuboxError, match="isn't this deployment's"):
        bt.found_arn(led, plan, r, {"inferenceProfileArn": ARN.replace(ACCT, "222222222222")})
    assert led.replay().resources[bt.KIND, name].status == "intent"  # a foreign one: nothing recorded
    assert bt.found_arn(led, plan, r, None) is None
    assert led.replay().resources[bt.KIND, name].status == "deleted"  # none listed: never made
    led.append("intent", resource_kind=bt.KIND, name=name)
    got = bt.found_arn(led, plan, r, {"inferenceProfileArn": ARN, "inferenceProfileName": name})
    assert got == {**r, "request": {"inferenceProfileIdentifier": ARN}}
    res = led.replay().resources[bt.KIND, name]
    assert (res.status, res.ref) == ("created", {"arn": ARN})


def test_a_bedrock_down_reads_by_the_ledgers_arn_and_a_failure_leaves_it_down_incomplete(gpubox_home):
    """Down reads and deletes by the ledger's ARN, never through the listing by name, whose namesake refusal (b3)
    would block it. A foreign plan is refused before any call. Offline the first read can't be made: down-delete
    fails, and the deployment is down-incomplete, as SageMaker's down leaves it."""
    aws, sent = offline()
    led, name = ledger_of(DEP), f"gpubox-{DEP}"
    led.append("intent", resource_kind=bt.KIND, name=name)
    led.append("created", resource_kind=bt.KIND, name=name, arn=ARN)
    state.put_deployment(DEP, {"target": "bedrock", "state": "serving", "app_dir": ""})
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    plan = {**down_plan(ARN), "command": "down", "target": "bedrock", "plan_hash": "0" * 64}
    with pytest.raises(GpuboxError, match="isn't this deployment's"):
        bt.down({**plan, **down_plan("gpubox-other-d4e5f6")}, em, aws=aws)
    assert sent == [] and led.records()[-1]["kind"] == "created"
    with pytest.raises(GpuboxError) as e:
        bt.down(plan, em, aws=aws)
    assert e.value.code == "aws-unreachable" and "down-delete" in e.value.cause
    assert sent == [("GetInferenceProfile", {"inferenceProfileIdentifier": ARN})]
    assert (state.get_deployment(DEP) or {})["state"] == "down-incomplete"
    assert led.records()[-1]["kind"] == "plan" and led.replay().resources[bt.KIND, name].status == "created"


def test_token_sums_and_the_receipt():
    results = [{"Id": "m0_0", "Values": [10.0, 5.0]}, {"Id": "m1_0", "Values": [40.0]}]
    assert bt.sums(results) == (15, 40)
    plan = {
        "model": "vendor.model-a-v1:0",
        "requests": down_plan(ARN)["requests"],
        "token_price": {
            "input_per_1k": 0.00007,
            "output_per_1k": 0.0003,
            "source": "AWS Pricing API",
            "as_of": "2026-09-15",
        },
    }
    rec = bt.receipt(
        DEP,
        plan,
        tokens=(15, 40),
        start="2026-10-20T00:00:00.000Z",
        end="2026-10-20T01:00:00.000Z",
        left=[],
        warnings=[],
    )
    assert (rec["input_tokens"], rec["output_tokens"], rec["usd"], rec["usd_upper_bound"]) == (15, 40, 0.0001, None)
    assert rec["deleted"] == [{"kind": "inference-profile", "name": f"gpubox-{DEP}"}] and rec["kept"] == []
    unknown = bt.receipt(
        DEP,
        {**plan, "token_price": "unknown"},
        tokens=(15, 40),
        start=None,
        end="2026-10-20T01:00:00.000Z",
        left=[],
        warnings=[],
    )
    assert unknown["usd"] is None and unknown["input_tokens"] == 15  # B6: tokens alone
    unread = bt.receipt(DEP, plan, tokens=None, start=None, end="x", left=[], warnings=[{"code": "c", "message": "m"}])
    assert unread["input_tokens"] is None and unread["usd"] is None


def test_the_token_query_names_the_profile_and_both_metrics():
    q = bt.token_query([ARN], datetime(2026, 10, 20, tzinfo=timezone.utc), datetime(2026, 10, 21, tzinfo=timezone.utc))
    names = [m["MetricStat"]["Metric"]["MetricName"] for m in q["MetricDataQueries"]]
    assert names == ["InputTokenCount", "OutputTokenCount"]
    assert all(
        m["MetricStat"]["Metric"]["Dimensions"] == [{"Name": bt.DIMENSION, "Value": ARN}]
        for m in q["MetricDataQueries"]
    )


def test_the_tokens_of_two_profiles_in_one_ledger_are_both_counted():
    """Audit 11: an outside delete then a redeploy puts a second profile ARN in the ledger; each gets its own pair of
    queries and the sums add up across both."""
    t0 = datetime(2026, 10, 20, tzinfo=timezone.utc)
    q = bt.token_query(["id-one", "id-two"], t0, t0)["MetricDataQueries"]
    assert [
        (m["Id"], m["MetricStat"]["Metric"]["MetricName"], m["MetricStat"]["Metric"]["Dimensions"][0]["Value"])
        for m in q
    ] == [
        ("m0_0", "InputTokenCount", "id-one"),
        ("m1_0", "OutputTokenCount", "id-one"),
        ("m0_1", "InputTokenCount", "id-two"),
        ("m1_1", "OutputTokenCount", "id-two"),
    ]
    results = [
        {"Id": "m0_0", "Values": [1000.0]},
        {"Id": "m1_0", "Values": [7.0]},
        {"Id": "m0_1", "Values": [10.0, 5.0]},
        {"Id": "m1_1", "Values": [40.0]},
    ]
    assert bt.sums(results) == (1015, 47)


def test_the_tokens_are_read_by_the_profile_id_and_an_unread_metric_only_warns(gpubox_home):
    """Spike c: the metric's ModelId is the profile's ID (the ARN's last segment), from its first intent. No profile
    recorded: no call. A read that fails is a warning: the profile is already gone, so it never fails a down."""
    aws, sent = offline()
    led, name, end = ledger_of(DEP), f"gpubox-{DEP}", datetime(2026, 10, 21, tzinfo=timezone.utc)
    assert bt._tokens(aws, led.records(), end) == (None, None, []) and sent == []
    led.append("intent", resource_kind=bt.KIND, name=name)
    led.append("created", resource_kind=bt.KIND, name=name, arn=ARN)
    first = led.records()[1]["ts"]  # the intent's
    tokens, start, warned = bt._tokens(aws, led.records(), end)
    assert (tokens, start, [w["code"] for w in warned]) == (None, first, ["bedrock-tokens-unread"])
    ((op, params),) = sent
    assert op == "GetMetricData" and params["StartTime"] == datetime.fromisoformat(first.replace("Z", "+00:00"))
    dims = [m["MetricStat"]["Metric"]["Dimensions"] for m in params["MetricDataQueries"]]
    assert dims == [[{"Name": "ModelId", "Value": "abc123def456"}]] * 2
    # a redeploy records the same ARN again (counted once), then a second profile's ARN (its own pair)
    for arn, queries in ((ARN, 2), (ARN.replace("abc123def456", "zzz"), 4)):
        for kind in ("deleted", "intent", "created"):
            led.append(kind, resource_kind=bt.KIND, name=name, **({"arn": arn} if kind == "created" else {}))
        sent.clear()
        bt._tokens(aws, led.records(), end)
        assert len(sent[0][1]["MetricDataQueries"]) == queries


def test_the_pricing_name_drops_a_trailing_instruct_only_when_no_exact_name_matches():
    """First-user trial 9: GetFoundationModel names it "Llama 3.1 8B Instruct"; the Pricing API lists "Llama 3.1 8B"."""
    names = ["Llama 3.1 405B", "Llama 3.1 70B", "Llama 3.1 8B", "Nova Lite"]
    assert bt.pricing_name(names, "Llama 3.1 8B Instruct") == "Llama 3.1 8B"
    assert bt.pricing_name(names, "Nova Lite") == "Nova Lite"
    assert bt.pricing_name([*names, "Llama 3.1 8B Instruct"], "Llama 3.1 8B Instruct") == "Llama 3.1 8B Instruct"
    assert bt.pricing_name(names, "Llama 3.2 1B Instruct") is None
