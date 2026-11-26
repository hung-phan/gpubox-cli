"""The Bedrock target (M2a; docs/research/2026-10-20-bedrock-provider.md, rulings B1-B8). A deployment whose target is
bedrock serves one Bedrock model, its ID data (B3), through one tagged application inference profile (B4) that an
approved deploy creates and an approved down deletes. It reuses SageMaker's consent path (aws.approve_operator: the
approval, the hash, the fresh render, the operator role under the Bedrock session policy, the identity pin), the
ledger, LedgeredWriter.create and LedgeredWriter.delete, and Phases."""

from __future__ import annotations

import base64
import fnmatch
import json
import re
import secrets
from datetime import datetime, timezone

from botocore.exceptions import BotoCoreError, ClientError

from gpubox import ids, state
from gpubox.config import TargetName, UserConfig
from gpubox.contracts import catalog
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.events import now_ts, parse_ts
from gpubox.invoke import bedrock
from gpubox.ledger import Ledger, LedgerState, Resource
from gpubox.phases import FIX, Phases
from gpubox.targets.aws_session import CONFIG, reads, scrub
from gpubox.targets.base import PlanContext, TargetPlan
from gpubox.targets.deployed import DeployedRecord, LedgerView
from gpubox.targets.sagemaker.aws import (
    BEDROCK_MIN_VERSION,
    OperatorAws,
    approve_operator,
    connect,
    pin,
    stack_too_old,
    version_tuple,
)
from gpubox.targets.sagemaker.receipt import _up
from gpubox.targets.sagemaker.resources import describe, is_gone
from gpubox.targets.sagemaker.status import busy_state
from gpubox.targets.sagemaker.target import SageMakerTarget
from gpubox.targets.sagemaker.writer import LedgeredWriter

KIND = bedrock.KIND
MIN_NAME = "0.12.0-draft"
UNITS = ("1K tokens",)  # spike (g): the Pricing API's unit for Bedrock's token rates
SMOKE_EXAMPLE = "chat.json"  # W5: the catalog's own, max_tokens 16 (B8)
# a foundation model's or a system profile's ARN: its Region, its kind and its ID (the account is never shown, spec 6)
MODEL_ARN = re.compile(r"arn:aws:bedrock:([a-z0-9-]+):[0-9]*:(foundation-model|inference-profile)/(.+)")


def not_for_bedrock(command: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "not-for-bedrock",
        f"`{command}` isn't for a Bedrock deployment: Bedrock serves the model, with no copies, instance "
        "or container logs",
        "a Bedrock deployment takes gpubox invoke, status, ui and down",
    )


def fm_arn(model: str, region: str) -> str:
    return f"arn:aws:bedrock:{region}::foundation-model/{model}"


def needed_arns(model: str, *, region: str, account: str, destinations: list[str]) -> list[str]:
    """The BedrockModelArns entries the operator needs for `model` (pure; B2, spike a1-a3): a foundation model's ARN,
    or a geographic profile's own ARN (not to invoke, a2, but to copy and read it, a3) plus its destination models'
    (GetInferenceProfile's `models`)."""
    if ids.bedrock_fm(model) != model:
        return [f"arn:aws:bedrock:{region}:{account}:inference-profile/{model}", *destinations]
    return [fm_arn(model, region)]


def not_allowed(needed: list[str], allowed: str) -> list[str]:
    """The needed ARNs no BedrockModelArns entry covers (pure). An entry may hold IAM's * and ?.
    shortcut: fnmatch also reads [...] as a class, which IAM doesn't; no Bedrock ARN holds a bracket."""
    pats = [p.strip() for p in allowed.split(",") if p.strip()]
    return [a for a in needed if not any(fnmatch.fnmatchcase(a, p) for p in pats)]


def grant(arn: str) -> str:
    """A BedrockModelArns entry in words, without its account (spec 6: no account ID in events or the UI)."""
    m = MODEL_ARN.fullmatch(arn)
    if m is None:
        return "a model ARN gpubox can't read"
    region, kind, model = m.groups()
    return f"the {shown(model)} inference profile" if kind == "inference-profile" else f"{shown(model)} in {region}"


def refused(model: str, missing: list[str], region: str) -> GpuboxError:
    """Trial 25: say that the plan's token prices wait on the same step. gpubox can't price the model itself here,
    because the operator's bedrock:GetFoundationModel is scoped to BedrockModelArns too, so the public price list is
    the only answer before the admin acts."""
    return GpuboxError(
        "preflight",
        "bedrock-model-not-allowed",
        f"the gpubox stack's BedrockModelArns doesn't list {', '.join(grant(a) for a in missing)}, so gpubox may "
        "neither call the model nor read its prices",
        f"an admin adds them to BedrockModelArns: gpubox bootstrap print --region {region} --bedrock-model {model} prints "
        "the exact ARNs. Add a cross-region profile (us.<model>) in the same command if you want one. For the price "
        "before then, read aws.amazon.com/bedrock/pricing",
    )


def profile_problem(models: list[str], fm: str, region: str) -> str | None:
    """Why a geographic profile's routing (GetInferenceProfile's models) can't serve plan's model (pure): it must reach `fm`
    in this Region, the model GetFoundationModel reads. An empty list is refused, never passed."""
    return None if fm_arn(fm, region) in models else f"its profile doesn't route to {shown(fm)} in {region}"


def regions_warning(model: str, models: list[str]) -> dict:
    """A geographic profile model's calls may be served in any of its profile's destination Regions (pure)."""
    regions = sorted({m[1] for a in models if (m := MODEL_ARN.fullmatch(a))})
    return {
        "code": "bedrock-cross-region",
        "message": f"Bedrock may serve {model}'s calls in any of "
        f"{', '.join(regions)} (its cross-region profile's routing)",
    }


def profile_live(cur: Resource | None, read: ClientError | None) -> bool:
    """W2 over P13 (pure): the ledger's `created` profile is live unless its read by ARN (`read`: GetInferenceProfile's
    error, or None) answered not found; deleted outside gpubox, the deploy creates it again. Any other error is
    raised, for reads to report."""
    if cur is None or cur.status != "created":
        return False
    if read is not None and not is_gone(read):
        raise read
    return read is None


def model_problem(details: dict, *, profile: bool) -> str | None:
    """Why GetFoundationModel's modelDetails can't be a chat deployment (pure): text in and out (B7), on demand, or
    through its geographic profile when that is the only way in."""
    if "TEXT" not in details.get("inputModalities", []) or "TEXT" not in details.get("outputModalities", []):
        return "it isn't a text model (a Bedrock deployment serves chat only)"
    kinds = details.get("inferenceTypesSupported", [])
    if profile or "ON_DEMAND" in kinds:
        return None
    return (
        "it is served only through a cross-region profile: use its profile ID for this Region's geography "
        "(<geo>.<provider>.<name>: us., eu., apac., jp. or au.)"
        if "INFERENCE_PROFILE" in kinds
        else "it isn't on demand in this Region"
    )


def availability_problem(a: dict) -> str | None:
    """GetFoundationModelAvailability's refusal, field by field, or None (pure; spike (d) recorded the fields)."""
    want = {
        "authorizationStatus": "AUTHORIZED",
        "entitlementAvailability": "AVAILABLE",
        "regionAvailability": "AVAILABLE",
    }
    why = [f"{k} is {shown(str(a.get(k)))}" for k, v in want.items() if a.get(k) != v]
    agreement = (a.get("agreementAvailability") or {}).get("status", "AVAILABLE")
    if agreement != "AVAILABLE":
        why.append(f"agreementAvailability is {shown(str(agreement))}")
    return "; ".join(why) or None


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def rates(products: list[dict], name: str) -> dict | str:
    """B6 and W6 (pure): model `name`'s on-demand input and output rates per 1K tokens among its Pricing API products,
    with the terms' own date. Only the bare `<region>-<name>-input-tokens` and `-output-tokens` rows count (spike g),
    never a -flex, -priority, -batch, cache or mantle row; "unknown" unless there is exactly one of each, in UNITS."""
    found: dict[str, list[tuple[dict, str]]] = {"input": [], "output": []}
    for p in products:
        _, _, usage = p.get("product", {}).get("attributes", {}).get("usagetype", "").partition("-")  # past USE1-
        kind = next(
            (
                k
                for k in found
                if usage.endswith(f"-{k}-tokens") and norm(usage.removesuffix(f"-{k}-tokens")) == norm(name)
            ),
            None,
        )
        if kind is None:
            continue
        for term in p.get("terms", {}).get("OnDemand", {}).values():
            dims = term.get("priceDimensions", {}).values()
            found[kind] += [(d, str(term.get("effectiveDate", ""))[:10]) for d in dims]
    if any(len(v) != 1 or v[0][0].get("unit") not in UNITS for v in found.values()):
        return "unknown"
    (i, di), (o, do) = found["input"][0], found["output"][0]
    try:
        usd = [float(d["pricePerUnit"]["USD"]) for d in (i, o)]
    except (KeyError, TypeError, ValueError):
        return "unknown"
    if not all(x > 0 for x in usd):  # never a "$0.0/1K" (NaN fails this too)
        return "unknown"
    return {"input_per_1k": usd[0], "output_per_1k": usd[1], "source": "AWS Pricing API", "as_of": max(di, do)}


def token_price(pricing, model_name: str, region: str) -> dict | str:
    """The Pricing API's rates for the model GetFoundationModel names, only on an exact normalized match (B6)."""
    names = [
        v["Value"]
        for page in pricing.get_paginator("get_attribute_values").paginate(
            ServiceCode="AmazonBedrock", AttributeName="model"
        )
        for v in page["AttributeValues"]
    ]
    hit = pricing_name(names, model_name)
    if hit is None:
        return "unknown"
    pages = pricing.get_paginator("get_products").paginate(
        ServiceCode="AmazonBedrock",
        Filters=[
            {"Type": "TERM_MATCH", "Field": "model", "Value": hit},
            {"Type": "TERM_MATCH", "Field": "regionCode", "Value": region},
        ],
    )
    return rates([json.loads(x) for page in pages for x in page["PriceList"]], hit)


def pricing_name(names: list[str], model_name: str) -> str | None:
    """The Pricing API's one name for the model (pure): an exact normalized match, else the name without a trailing
    "Instruct", which Bedrock's model names carry and its price list drops (first-user trial 9: an 8B instruct model was priced
    under its bare name); None unless exactly one matches."""
    for want in (model_name, re.sub(r"\s+instruct$", "", model_name, flags=re.I)):
        hits = [n for n in names if norm(n) == norm(want)]
        if len(hits) == 1:
            return hits[0]
    return None


def requests_for(cfg, *, source: str, live: bool, deployed_model: str) -> list[dict]:
    """The deploy's one request (pure; B4, W2): CreateInferenceProfile copying `source` (an ARN), tagged as every
    gpubox resource is. Over a live profile it is `none` for the same model and refused for another."""
    name = bedrock.profile_name(cfg.deployment)
    if live and deployed_model != cfg.model:
        raise GpuboxError(
            "preflight",
            "bedrock-model-changed",
            f"{cfg.deployment} serves {shown(deployed_model)}, and an inference profile can't change model",
            f"gpubox down -d {cfg.deployment}, then deploy again",
        )
    tags = [{"key": t["Key"], "value": t["Value"]} for t in ids.aws_tags(cfg.app, cfg.deployment)]
    return [
        {
            "kind": KIND,
            "name": name,
            "action": "none" if live else "create",
            "api": "bedrock:CreateInferenceProfile",
            "request": {
                "inferenceProfileName": name,
                "modelSource": {"copyFrom": source},
                "tags": tags,
                "description": f"gpubox deployment {cfg.deployment}",
            },
        }
    ]


def smoke() -> dict:
    return {
        "content_type": "application/json",
        "body_base64": base64.b64encode(catalog.load().example(SMOKE_EXAMPLE)).decode(),
    }


def unavailable(model: str, why: str) -> GpuboxError:
    return GpuboxError(
        "preflight",
        "bedrock-model-unavailable",
        f"{model} can't be served here: {why}",
        "pick another Bedrock model ID (aws bedrock list-foundation-models), or ask the admin",
    )


def plan_deploy(ctx: PlanContext) -> TargetPlan:
    """validate-access at plan time (design :157), read-only as the operator: the stack's version and allowlist
    first (no read of a model the role may not read), then the model, its availability and its price. Whether the
    profile is live is the ledger's `created` record, read back by its ARN (never a Get by name, b2/P13), or by the
    listing when it has none; a duplicate name is apply's (P12)."""
    cfg = ctx.app
    aws = connect(
        ctx.user, region=ctx.region or cfg.region, deployment=cfg.deployment, write=False, profile=ctx.profile
    )
    if (version_tuple(aws.stack.version) or (0, 0, 0)) < BEDROCK_MIN_VERSION:
        raise stack_too_old(aws.stack, need=MIN_NAME)
    allowed, br = aws.stack.parameters.get("BedrockModelArns", ""), aws.client("bedrock")
    if missing := not_allowed(needed_arns(cfg.model, region=aws.region, account=aws.account, destinations=[]), allowed):
        raise refused(cfg.model, missing, aws.region)
    fm = ids.bedrock_fm(cfg.model)  # a profile's ID is its model's with <geo>. in front (every one listed on
    # 2026-10-20); profile_problem refuses a profile whose routing doesn't hold that model in this Region
    with reads("read the Bedrock model"):
        system = br.get_inference_profile(inferenceProfileIdentifier=cfg.model) if cfg.model != fm else None
        dest = [m.get("modelArn", "") for m in (system or {}).get("models", [])]
        if system is not None and (why := profile_problem(dest, fm, aws.region)):
            raise unavailable(cfg.model, why)
        if missing := not_allowed(dest, allowed):
            raise refused(cfg.model, missing, aws.region)
        details = br.get_foundation_model(modelIdentifier=fm)["modelDetails"]
        avail = br.get_foundation_model_availability(modelId=fm)  # spike (d): the model's ID; IAM's on its ARN
    with reads("read the Bedrock token prices"):
        pricing = aws.session.client("pricing", region_name="us-east-1", config=CONFIG)  # the API's own Region
        price = token_price(pricing, details["modelName"], aws.region)
    if why := model_problem(details, profile=system is not None) or availability_problem(avail):
        raise unavailable(cfg.model, why)
    st = Ledger(state.ledger_path(cfg.deployment)).replay()
    LedgerView(st).check_identity(aws.account, aws.region)
    cur, read = st.resources.get((KIND, bedrock.profile_name(cfg.deployment))), None
    arn = cur.ref.get("arn") if cur is not None and cur.status == "created" else None
    with reads("read the deployment's inference profile"):
        if arn:
            try:  # by its ARN, which the operator may read (P13)
                br.get_inference_profile(inferenceProfileIdentifier=arn)
            except ClientError as e:
                read = e
            live = profile_live(cur, read)
        else:  # a `created` record with no ARN: the listing by name, never a Get of "" (deploy records the ARN)
            live = cur is not None and cur.status == "created" and describe(aws, KIND, cur.name) is not None
    source = system["inferenceProfileArn"] if system else details["modelArn"]
    reqs = requests_for(
        cfg, source=source, live=live, deployed_model=DeployedRecord(cfg.deployment).facts().get("model", "")
    )
    warnings = (
        []
        if isinstance(price, dict)
        else [
            {
                "code": "bedrock-price-unknown",
                "message": (
                    "the Pricing API has no one exact rate for this model: the card says per-token spend, no cap, and the "
                    "receipt gives tokens only"
                ),
            }
        ]
    )
    if system is not None:
        warnings.append(regions_warning(cfg.model, dest))
    if (details.get("modelLifecycle") or {}).get("status") == "LEGACY":
        warnings.append({"code": "bedrock-model-legacy", "message": f"{cfg.model} is LEGACY on Bedrock: it will go"})
    return TargetPlan(
        target_fields={"account": aws.account, "region": aws.region},
        requests=reqs,
        instance_type=None,
        price_per_hour="unknown",
        idle_tail="unknown",
        warnings=warnings,
        smoke=smoke(),
        contract=bedrock.contract_for(cfg.model).to_dict(),
        token_price=price,
    )


def wait_active(aws, ident: str) -> dict:
    """The profile, by the ledger's ARN or (with none) its name, read once: it is ACTIVE at its create (spike b1),
    and botocore's InferenceProfileStatus has no other value, so there is nothing to wait for."""
    if (d := describe(aws, KIND, ident)) is None or d.get("status") != "ACTIVE":
        raise GpuboxError(
            "preflight",
            "profile-not-active",
            f"the inference profile is {shown(str((d or {}).get('status')))} right after its create",
            "gpubox status shows it; gpubox down removes it",
        )
    return d


def deploy(plan: dict, emit, *, aws: OperatorAws) -> dict:
    """The approved deploy (B4): validate-access again with the apply's own session, the profile (the ledger's intent
    first), the smoke through Converse (B8's capped body), ready. Nothing bills while no call is made, so a failure
    leaves only the profile, which costs nothing and which down removes."""
    dep, req = plan["deployment"], plan["requests"][0]
    ledger, phases = Ledger(state.ledger_path(dep)), Phases(emit)
    LedgeredWriter(aws, ledger).record_plan(plan)
    state.atomic_write_json(state.plan_path(dep), plan)
    state.update_deployment(dep, account=plan["account"], region=plan["region"], state="deploying")
    try:
        with phases.run("validate-access"):
            if why := availability_problem(
                aws.client("bedrock").get_foundation_model_availability(modelId=ids.bedrock_fm(plan["model"]))
            ):
                raise GpuboxError(
                    "preflight",
                    "bedrock-model-unavailable",
                    f"{plan['model']}: {why}",
                    "plan again once the model is available",
                )
        with phases.run("create-inference-profile") as out:
            if req["action"] == "create":
                # a namesake LedgeredWriter.create would adopt: refused before it is recorded, so it stays an intent
                if (found := describe(aws, KIND, req["name"])) is not None:
                    check_routes(found, plan)
                # LedgeredWriter.create: intent, the name looked up (b3, P12), Create, created + ARN
                LedgeredWriter(aws, ledger).create(req)
            arn = ledger.replay().resources[KIND, req["name"]].ref.get("arn")
            d = wait_active(aws, arn or req["name"])  # b3: by the ledger's ARN; by name only with none
            if not arn:  # Task 5 review: a `created` record with no ARN learns it from the listing, so the smoke and
                # down never read ""
                ledger.append(
                    "created", resource_kind=KIND, name=req["name"], adopted=True, arn=d["inferenceProfileArn"]
                )
            check_routes(d, plan)
            out["reused"] = req["action"] == "none"
        with phases.run("smoke") as out:
            body = json.loads(base64.b64decode(plan["smoke"]["body_base64"]))
            reply = bedrock.converse(
                bedrock.runtime_client(aws),
                bedrock.profile_arn(dep),
                body,
                model=plan["model"],
                request_id=secrets.token_hex(8),
            )
            out.update(input_tokens=reply["usage"]["prompt_tokens"], output_tokens=reply["usage"]["completion_tokens"])
        with phases.run("ready"):
            state.update_deployment(dep, state="serving")
    except BaseException:
        state.update_deployment(dep, state="failed")
        raise
    return {
        "command": "deploy",
        "deployment": dep,
        "target": TargetName.BEDROCK,
        "model": plan["model"],
        "profile": req["name"],
    }


def check_routes(d: dict, plan: dict) -> None:
    """The profile serves the plan's model (pure): one adopted by its name (P12) may be an earlier deploy's of another
    model, killed after its Create."""
    dep, models = plan["deployment"], [m.get("modelArn", "") for m in d.get("models", [])]
    if why := profile_problem(models, ids.bedrock_fm(plan["model"]), plan["region"]):
        raise GpuboxError(
            "preflight",
            "bedrock-model-changed",
            f"{dep}'s inference profile is there already, but {why}, and an inference profile can't change model",
            f"gpubox down -d {dep}, then deploy again",
        )


def profile_state(dep: str, st: LedgerState, res: Resource, d: dict | None) -> str:
    """status's state from what it read (no AWS call): an apply holding the lock is busy (SageMaker's busy_state), a
    down cut short stays down-incomplete, and only a `created` profile that is ACTIVE serves: an intent alone (a
    Ctrl-C after the Create) reads failed."""
    if busy := busy_state(dep, st):
        return busy
    if (state.get_deployment(dep) or {}).get("state") == "down-incomplete":
        return "down-incomplete"
    return "serving" if res.status == "created" and d and d.get("status") == "ACTIVE" else "failed"


def status(dep: str, *, profile: str | None = None) -> dict:
    """`gpubox status` of a Bedrock deployment: one describe of its profile, as the ledger header's account and region
    (read-only). No ledger, no profile, or a deleted deployment: no AWS call."""
    from gpubox.targets.sagemaker.teardown import existing_receipt

    entry, st = state.get_deployment(dep) or {}, Ledger(state.ledger_path(dep)).replay()
    doc = {
        "v": 1,
        "deployment": dep,
        "target": TargetName.BEDROCK,
        "model": DeployedRecord(dep).facts().get("model", ""),
    }
    if entry.get("state") == "deleted":
        return {**doc, "state": "deleted", **({"receipt": r} if (r := existing_receipt(dep)) else {})}
    res = st.resources.get((KIND, bedrock.profile_name(dep)))
    if st.header is None or res is None or res.status == "deleted":  # an apply's validate-access has no intent yet
        indexed = entry["state"] if entry.get("state") in {"failed", "down-incomplete"} else "not-deployed"
        doc = {**doc, "state": busy_state(dep, st) or indexed}
        if doc["state"] == "failed":  # no profile: down refuses (not-deployed), a new deploy recovers
            doc["fix"] = f"deploy again: gpubox deploy -d {dep} (nothing is left to take down)"
        return doc
    aws = connect(UserConfig.load(), region=st.header["region"], deployment=dep, write=False, profile=profile)
    pin(aws, st.header["account"], st.header["region"])
    with reads("describe the Bedrock inference profile"):
        d = describe(aws, KIND, res.ref.get("arn") or res.name)  # b3: by the ledger's ARN; by name only with none
    return failed_fix(
        {
            **doc,
            "state": profile_state(dep, st, res, d),
            "account": st.header["account"],
            "region": st.header["region"],
            "profile_status": d.get("status") if d else None,
        }
    )


def failed_fix(doc: dict) -> dict:
    """status's `fix` when the state is failed (interfaces section 3), as SageMaker's status gives one."""
    return {**doc, "fix": f"gpubox down -d {doc['deployment']}, then deploy"} if doc["state"] == "failed" else doc


PROFILE_ARN = re.compile(
    r"arn:aws:bedrock:(?P<region>[a-z0-9-]+):(?P<account>\d{12}):"
    r"application-inference-profile/[a-z0-9]{1,64}"
)  # spike b1: the ID's form
METRICS = ("InputTokenCount", "OutputTokenCount")
DIMENSION = "ModelId"  # spike (c): the AWS/Bedrock dimension whose value is the application profile's ID
BASIS = (
    "the deployment's application inference profile's AWS/Bedrock InputTokenCount and OutputTokenCount, summed "
    "from its creation to this down, times the plan's Pricing API rates per 1K tokens, rounded up; the deploy's test call is "
    "among them; CloudWatch may publish them late (15-46 s when measured), so calls in the last minutes before "
    "down may be missing; with no rate, the tokens alone"
)


def plan_down(ctx: PlanContext) -> TargetPlan:
    """From the ledger alone (no AWS call, as SageMaker's plan_down): the profile's delete, by its ARN, or by its
    name for the intent a killed apply left, which down looks up (spike b2). No live profile: not-deployed (P17),
    unless a down was cut short after the profile's delete: that one is planned again by its ARN, so the down can
    finish and write its receipt (delete() reads it gone and records nothing)."""
    dep = ctx.app.deployment
    st = Ledger(state.ledger_path(dep)).replay()
    cut_short = (state.get_deployment(dep) or {}).get("state") == "down-incomplete"
    reqs = [
        {
            "kind": KIND,
            "name": r.name,
            "action": "delete",
            "api": "bedrock:DeleteInferenceProfile",
            "request": {"inferenceProfileIdentifier": r.ref.get("arn") or r.name},
        }
        for r in st.resources.values()
        if r.resource_kind == KIND and (r.status != "deleted" or (cut_short and r.ref.get("arn")))
    ]
    if st.header is None or not reqs:
        raise GpuboxError("preflight", "not-deployed", f"{dep} has nothing deployed", "nothing to take down")
    return TargetPlan(
        target_fields={"account": st.header["account"], "region": st.header["region"]},
        requests=reqs,
        instance_type=None,
        price_per_hour="unknown",
        idle_tail="unknown",
        token_price=(state.last_plan(dep) or {}).get("token_price", "unknown"),
    )


def check_down_plan(plan: dict) -> None:
    """Before the role step (pure): a Bedrock down deletes only this deployment's profile, by its name or by an
    application profile ARN in the plan's account and region."""
    name = bedrock.profile_name(plan["deployment"])
    for r in plan["requests"]:
        ident = str((r.get("request") or {}).get("inferenceProfileIdentifier", ""))
        m = PROFILE_ARN.fullmatch(ident)
        own = ident == name or (m is not None and (m["region"], m["account"]) == (plan["region"], plan["account"]))
        if (r.get("kind"), r.get("name"), r.get("action"), r.get("api")) != (
            KIND,
            name,
            "delete",
            "bedrock:DeleteInferenceProfile",
        ) or not own:
            raise GpuboxError(
                "preflight",
                "plan-changed",
                "the down plan deletes something that isn't this deployment's inference profile",
                "plan again: gpubox down",
            )


def token_query(dim_values: list[str], start: datetime, end: datetime) -> dict:
    """GetMetricData's arguments for the two token sums of each profile ID (pure; Ids m{metric}_{profile}). A day's
    period is a multiple of every retention step's (60 s, 300 s, 3600 s), so any window reads."""
    return {
        "StartTime": start,
        "EndTime": end,
        "MetricDataQueries": [
            {
                "Id": f"m{i}_{j}",
                "ReturnData": True,
                "MetricStat": {
                    "Stat": "Sum",
                    "Period": 86_400,
                    "Metric": {
                        "Namespace": "AWS/Bedrock",
                        "MetricName": n,
                        "Dimensions": [{"Name": DIMENSION, "Value": v}],
                    },
                },
            }
            for j, v in enumerate(dim_values)
            for i, n in enumerate(METRICS)
        ],
    }


def sums(results: list[dict]) -> tuple[int, int]:
    total = {"m0": 0.0, "m1": 0.0}
    for r in results:
        total[r["Id"].split("_")[0]] += sum(r.get("Values", []))
    return int(total["m0"]), int(total["m1"])


def receipt(
    dep: str,
    plan: dict,
    *,
    tokens: tuple[int, int] | None,
    start: str | None,
    end: str,
    left: list[dict],
    warnings: list[dict],
) -> dict:
    """A Bedrock down's receipt (pure; B4, B6, W7): the tokens, and their price when the plan had a rate."""
    price = plan.get("token_price", "unknown")
    tin, tout = tokens if tokens is not None else (None, None)
    usd = (
        _up(tin / 1000 * price["input_per_1k"] + tout / 1000 * price["output_per_1k"])
        if isinstance(price, dict) and tin is not None and tout is not None
        else None
    )
    return {
        "v": 1,
        "deployment": dep,
        "target": TargetName.BEDROCK,
        "model": plan.get("model", ""),
        "token_price": price,
        "input_tokens": tin,
        "output_tokens": tout,
        "usd": usd,
        "usd_upper_bound": None,
        "basis": BASIS,
        "windows": [{"from": start, "to": end}] if start else [],
        "deleted": [{"kind": KIND, "name": r["name"]} for r in plan["requests"]],
        "kept": [],
        "images": [],
        "leftovers": left,
        "warnings": warnings,
    }


def _tokens(aws, records: list[dict], end: datetime) -> tuple[tuple[int, int] | None, str | None, list[dict]]:
    """The profile's token sums from its first intent to `end`, or None with a warning (an unread metric never fails
    a down: the profile is already gone)."""
    starts = [r["ts"] for r in records if r.get("resource_kind") == KIND and r.get("kind") in {"intent", "created"}]
    arns = [r["arn"] for r in records if r.get("resource_kind") == KIND and r.get("arn")]
    if not starts or not arns:
        return None, None, []
    # spike c: ModelId is the ID; every distinct ARN (an outside delete then a redeploy makes a second profile)
    query = token_query([a.rsplit("/", 1)[1] for a in dict.fromkeys(arns)], parse_ts(min(starts)), end)
    try:
        got = aws.client("cloudwatch").get_metric_data(**query)
    except (ClientError, BotoCoreError) as e:
        return None, min(starts), [{"code": "bedrock-tokens-unread", "message": scrub(str(e))}]
    return sums(got["MetricDataResults"]), min(starts), []


def identifier(r: dict) -> str:
    return r["request"]["inferenceProfileIdentifier"]


def by_arn(aws, ledger: Ledger, plan: dict, r: dict) -> dict | None:
    """The down's request by the profile's ARN: Delete by name answers not found (b2), which LedgeredWriter.delete reads as
    gone. A killed apply's intent has none, so the listing looks its name up, once (namesakes refused)."""
    if identifier(r).startswith("arn:"):
        return r
    return found_arn(ledger, plan, r, describe(aws, KIND, identifier(r)))


def found_arn(ledger: Ledger, plan: dict, r: dict, found: dict | None) -> dict | None:
    """The listing's answer for a name-only intent (no AWS call): its ARN, checked as the plan's was, then recorded
    for the delete, the sweep, the token sums and a resumed down. None listed: nothing was made, as the ledger says."""
    if found is None:
        # a profile the listing doesn't show yet: the reaper is the backstop (gpubox:app tagged, no standing cost)
        ledger.append("deleted", resource_kind=KIND, name=r["name"])
        return None
    r = {**r, "request": {"inferenceProfileIdentifier": found["inferenceProfileArn"]}}
    check_down_plan({**plan, "requests": [r]})
    ledger.append("created", resource_kind=KIND, name=r["name"], adopted=True, arn=identifier(r))
    return r


def down(plan: dict, emit, *, aws: OperatorAws) -> dict:
    """The approved down: delete by the profile's ARN until Describe says not found, sweep, then the receipt. Any
    failure, Ctrl-C included, leaves the deployment down-incomplete, as SageMaker's down does."""
    check_down_plan(plan)
    dep = plan["deployment"]
    ledger, phases = Ledger(state.ledger_path(dep)), Phases(emit)
    writer = LedgeredWriter(aws, ledger)
    try:
        ledger.append("plan", plan_hash=plan["plan_hash"], command="down", **writer.session_record())
        state.atomic_write_json(state.plan_path(dep), plan)
        with phases.run("down-delete") as out:
            reqs = [x for r in plan["requests"] if (x := by_arn(aws, ledger, plan, r)) is not None]
            out["deleted"] = sum(writer.delete(r, ident=identifier(r)) for r in reqs)
        with phases.run("down-sweep") as out:
            left = [{"kind": KIND, "name": r["name"]} for r in reqs if describe(aws, KIND, identifier(r)) is not None]
            out["leftovers"] = len(left)
        end = datetime.now(timezone.utc)
        tokens, start, warned = _tokens(aws, ledger.records(), end)
        rec = receipt(dep, plan, tokens=tokens, start=start, end=now_ts(end), left=left, warnings=warned)
        state.atomic_write_json(state.receipt_path(dep), rec)
        with phases.run("receipt") as out:
            out["leftovers"] = len(left)
            if tokens is not None:
                out.update(input_tokens=tokens[0], output_tokens=tokens[1])
            if rec["usd"] is not None:
                out["usd"] = rec["usd"]
            if left:
                raise GpuboxError(
                    "teardown", "leftovers", "the inference profile is still there after down", FIX["teardown"]
                )
    except BaseException:
        state.update_deployment(dep, state="down-incomplete")
        raise
    state.update_deployment(dep, state="deleted")
    return {"command": "down", "deployment": dep, "target": TargetName.BEDROCK, "receipt": rec}


class BedrockTarget:
    """A Bedrock deployment (W1): deploy and down plan and apply here; invoke reads what is deployed; every endpoint
    command is not-for-bedrock (W9). Consent, the operator session and the pin are approve_operator's, as SageMaker's."""

    name = TargetName.BEDROCK

    @property
    def logs(self):
        """None to read (W9): refused when gpubox logs or gpubox ui looks the reader up, before any read."""
        raise not_for_bedrock("logs")

    def plan(self, ctx: PlanContext) -> TargetPlan:
        if ctx.command == "deploy":
            return plan_deploy(ctx)
        if ctx.command == "down":
            return plan_down(ctx)
        raise not_for_bedrock(ctx.command)

    def apply(self, plan: dict, approval, emit) -> dict:
        if plan["command"] != "deploy":  # refused before the operator role is assumed
            raise not_for_bedrock(plan["command"])
        return deploy(plan, emit, aws=approve_operator(plan, approval, emit))

    def config_for(self, command: str, deployment: str):
        if command not in {"deploy", "down", "invoke"}:
            raise not_for_bedrock(command)
        return SageMakerTarget().config_for(command, deployment)

    def status(self, deployment: str, profile: str | None = None, serving: bool = False) -> dict:
        return status(deployment, profile=profile)  # no copy to read --serving from

    def teardown(self, plan: dict, approval, emit) -> dict:
        check_down_plan(plan)  # before the operator role is assumed
        return down(plan, emit, aws=approve_operator(plan, approval, emit))
