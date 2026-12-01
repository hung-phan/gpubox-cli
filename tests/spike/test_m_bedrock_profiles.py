"""(m) M2a: Bedrock application inference profiles, for the Bedrock target (docs/research/2026-10-20-bedrock-provider.md,
B2, B4-B6, B8; the plan docs/plans/2026-10-20-m2a-bedrock.md, table a1-g).

In the test account, us-east-1, as admin unless a check says operator:
- (b) CreateInferenceProfile copies B8's foundation model and a `us.` system profile, tagged as the reaper finds them;
  what Get and Delete answer by name, and a second Create of the same name.
- (e) Converse and ConverseStream through each copy, maxTokens 16: the usage fields.
- (a, d, g) operator: a per-run role gpubox-test-<run> (tagged, trusting the admin role only), assumed with one session
  policy per candidate shape: which ARNs Converse needs, what Create and Delete are authorized on and whether the
  gpubox:app tag conditions hold (and BedrockCreateTagged's: the tag present, every tag key gpubox:*; ruling P5), what
  Get answers by ARN and by name before and after the delete (P13), the action GetFoundationModelAvailability needs,
  and the Pricing API's answer.
- (f) Whether the tagging API lists the copies.
- (c) Whether AWS/Bedrock's token metrics carry a dimension naming a copy, how late, and whether they sum to the usage.

finally: every profile made is deleted and read back ResourceNotFound; the role's policy and the role are deleted and
read back NoSuchEntity; then the reaper for this run. Writes docs/spikes/bedrock/m.json, redacted: errors keep only
their code and the IAM action an AccessDenied names. Cost: under $0.001; the profiles cost nothing."""

from __future__ import annotations

import json
import re
import secrets
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import boto3
import pytest
from botocore.exceptions import ClientError

from tests.reaper import reap as reaper
from tests.spike import sm
from tests.spike.perf.common import redact

OUT = Path("docs/spikes/bedrock/m.json")
FM = "openai.gpt-oss-20b-1:0"  # B8
US = (f"us.{FM}", "us.meta.llama3-1-8b-instruct-v1:0")  # the first that exists is the `us.` source (3.2 1B: "invalid")
PROMPT, INFER = [{"role": "user", "content": [{"text": "Say hi"}]}], {"maxTokens": 16}
METRICS = ("InputTokenCount", "OutputTokenCount")
WAIT_S, POLL_S = 900, 30
INVOKE = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
# BedrockCreateTagged's condition set (C2, P5): the gpubox:app tag present, and every requested tag key gpubox:*
CREATE_TAGGED = {
    "StringLike": {"aws:RequestTag/gpubox:app": "?*"},
    "ForAllValues:StringLike": {"aws:TagKeys": "gpubox:*"},
}
PERFORM = re.compile(r"perform: ([a-z-]+:[A-Za-z]+)")


def outcome(fn, *, message: bool = False) -> dict:
    """A call as the record keeps it: ok (with its usage when it had one), or the error code and the action an
    AccessDenied names (never the message, which names the caller; `message` keeps it, for b3 only)."""
    try:
        r = fn()
    except ClientError as e:
        err = e.response["Error"]
        m = PERFORM.search(err.get("Message", ""))
        return {
            "ok": False,
            "code": err["Code"],
            **({"action": m[1]} if m else {}),
            **({"message": err.get("Message", "")} if message else {}),
        }
    usage = r.get("usage") if isinstance(r, dict) else None
    return {"ok": True, **({"usage": usage} if usage else {})}


def fm_arn(model: str, region: str = sm.REGION) -> str:
    return f"arn:aws:bedrock:{region}::foundation-model/{model}"


def allow(actions: list[str], resources: list[str], condition: dict | None = None) -> dict:
    st = {"Effect": "Allow", "Action": actions, "Resource": resources}
    return {**st, "Condition": condition} if condition else st


def doc(*statements: dict) -> str:
    return json.dumps({"Version": "2012-10-17", "Statement": list(statements)})


def shapes(app: str, models: list[str], system: str | None) -> dict[str, str]:
    """The candidate operator policies for Converse through one application profile (pure): `app` its ARN, `models`
    the model ARNs it routes to, `system` the `us.` profile it copies (None for a foundation model)."""
    under = [*models, *([system] if system else [])]
    out = {
        "profile-only": doc(allow(INVOKE, [app])),
        "models-only": doc(allow(INVOKE, under)),
        "profile-and-models": doc(allow(INVOKE, [app, *under])),
        "profile-tagged": doc(
            allow(INVOKE, [app], {"StringLike": {"aws:ResourceTag/gpubox:app": "test-*"}}), allow(INVOKE, under)
        ),
        "profile-wrong-tag": doc(
            allow(INVOKE, [app], {"StringEquals": {"aws:ResourceTag/gpubox:app": "nope"}}), allow(INVOKE, under)
        ),
    }
    if system:
        out["no-system-profile"] = doc(allow(INVOKE, [app, *models]))
        out["one-region"] = doc(allow(INVOKE, [app, system, *(m for m in models if f":{sm.REGION}:" in m)]))
    return out


def operator(admin: boto3.Session, role: str, policy: str, name: str) -> boto3.Session:
    """The per-run role narrowed by `policy` (a session policy holds for the new session at once)."""
    sts, deadline = admin.client("sts"), time.monotonic() + 120
    while True:
        try:
            c = sts.assume_role(RoleArn=role, RoleSessionName=name[:64], Policy=policy, DurationSeconds=900)
            break
        except ClientError as e:  # a new role's trust takes seconds to reach STS
            if e.response["Error"]["Code"] != "AccessDenied" or time.monotonic() > deadline:
                raise
            time.sleep(5)
    k = c["Credentials"]
    return boto3.Session(
        aws_access_key_id=k["AccessKeyId"],
        aws_secret_access_key=k["SecretAccessKey"],
        aws_session_token=k["SessionToken"],
        region_name=sm.REGION,
    )


def norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def stream_usage(rt, model_id: str) -> dict:
    events, usage = set(), None
    for ev in rt.converse_stream(modelId=model_id, messages=PROMPT, inferenceConfig=INFER)["stream"]:
        events |= set(ev)
        usage = ev.get("metadata", {}).get("usage", usage)
    return {"events": sorted(events), "usage": usage}


def token_dimensions(cw, needles: list[str]) -> list[list[dict]]:
    """The AWS/Bedrock token metrics' dimension sets that hold one of `needles` (a copy's ARN or ID)."""
    found = []
    for name in METRICS:
        pages = cw.get_paginator("list_metrics").paginate(
            Namespace="AWS/Bedrock", MetricName=name, RecentlyActive="PT3H"
        )
        found += [
            m["Dimensions"]
            for p in pages
            for m in p["Metrics"]
            if any(n in d["Value"] for d in m["Dimensions"] for n in needles)
        ]
    return found


def token_sums(cw, dims: list[dict], start: datetime, end: datetime) -> dict[str, float]:
    q = [
        {
            "Id": f"m{i}",
            "MetricStat": {
                "Metric": {"Namespace": "AWS/Bedrock", "MetricName": n, "Dimensions": dims},
                "Period": 60,
                "Stat": "Sum",
            },
        }
        for i, n in enumerate(METRICS)
    ]
    got = cw.get_metric_data(MetricDataQueries=q, StartTime=start, EndTime=end)["MetricDataResults"]
    return {r["Label"] or r["Id"]: sum(r["Values"]) for r in got}


def test_shapes_and_outcome_are_what_the_record_says():  # offline (make test-tooling)
    s = shapes("arn:p", ["arn:m1", "arn:m2"], "arn:s")
    assert set(s) == {
        "profile-only",
        "models-only",
        "profile-and-models",
        "profile-tagged",
        "profile-wrong-tag",
        "no-system-profile",
        "one-region",
    }
    denied = ClientError(
        {
            "Error": {
                "Code": "AccessDeniedException",
                "Message": "User: arn:aws:sts::123456789012:"
                "assumed-role/r/s is not authorized to perform: bedrock:InvokeModel on resource: x",
            }
        },
        "Converse",
    )

    def refuse():
        raise denied

    assert outcome(refuse) == {"ok": False, "code": "AccessDeniedException", "action": "bedrock:InvokeModel"}
    assert "123456789012" not in redact(outcome(refuse, message=True))["message"]  # b3 keeps the message: redacted


@pytest.mark.aws
def test_bedrock_application_profiles():  # a spike: one linear script
    admin, run = sm.session(), f"bra-{secrets.token_hex(3)}"
    tags = [
        {"key": "gpubox:app", "value": f"test-{run}"},
        {"key": "gpubox:deployment", "value": run},
        {"key": "gpubox:version", "value": "spike"},
    ]
    br, rt, cw, iam = (admin.client(s) for s in ("bedrock", "bedrock-runtime", "cloudwatch", "iam"))
    role_name, made = f"gpubox-test-{run}", []
    rec: dict[str, Any] = {"run": run, "fm": FM, "passed": False}
    t0 = datetime.now(timezone.utc)
    try:
        us = next(
            (u for u in US if outcome(lambda u=u: br.get_inference_profile(inferenceProfileIdentifier=u))["ok"]), None
        )
        system = br.get_inference_profile(inferenceProfileIdentifier=us) if us else None
        rec["us_source"] = us
        profiles: dict[str, dict[str, Any]] = {}
        for key, src in (("fm", fm_arn(FM)), ("us", system and system["inferenceProfileArn"])):  # (b)
            if not src:
                continue
            name = f"gpubox-{run}-{key}"
            try:
                created = br.create_inference_profile(
                    inferenceProfileName=name, modelSource={"copyFrom": src}, tags=tags
                )
            except ClientError as e:  # a source Bedrock won't copy: recorded (b1's fallback), the rest goes on
                rec[f"b_{key}_refused"] = {
                    "code": e.response["Error"]["Code"],
                    "message": e.response["Error"]["Message"],
                }
                continue
            made.append(created["inferenceProfileArn"])
            got = br.get_inference_profile(inferenceProfileIdentifier=created["inferenceProfileArn"])
            profiles[key] = {
                "arn": got["inferenceProfileArn"],
                "id": got["inferenceProfileId"],
                "models": [m["modelArn"] for m in got["models"]],
                "system": src if key == "us" else None,
            }

            def again(n=name, s=src):  # if Bedrock takes the name twice, the copy goes in `made` too
                made.append(
                    br.create_inference_profile(inferenceProfileName=n, modelSource={"copyFrom": s}, tags=tags)[
                        "inferenceProfileArn"
                    ]
                )

            rec[f"b_{key}"] = {
                "create_keys": sorted(created),
                "status_at_create": created.get("status"),
                "type": got["type"],
                "status": got["status"],
                "id": got["inferenceProfileId"],
                "models": profiles[key]["models"],
                "tags": br.list_tags_for_resource(resourceARN=got["inferenceProfileArn"])["tags"],
                "get_by_name": outcome(lambda n=name: br.get_inference_profile(inferenceProfileIdentifier=n)),
                "again": outcome(again, message=True),
            }
        for key, p in profiles.items():  # (e), as admin
            rec[f"e_{key}"] = {
                "converse": outcome(lambda a=p["arn"]: rt.converse(modelId=a, messages=PROMPT, inferenceConfig=INFER)),
                "stream": stream_usage(rt, p["arn"]),
            }
        iam.create_role(
            RoleName=role_name,
            MaxSessionDuration=3600,
            Tags=[{"Key": t["key"], "Value": t["value"]} for t in tags],
            AssumeRolePolicyDocument=doc(
                {"Effect": "Allow", "Principal": {"AWS": sm.ADMIN_ROLE_ARN}, "Action": "sts:AssumeRole"}
            ),
        )
        iam.put_role_policy(
            RoleName=role_name,
            PolicyName=role_name,
            PolicyDocument=doc(
                allow(
                    ["bedrock:*", "pricing:GetProducts", "pricing:GetAttributeValues", "cloudwatch:GetMetricData"],
                    ["*"],
                )
            ),
        )
        role = iam.get_role(RoleName=role_name)["Role"]["Arn"]
        deadline = time.monotonic() + 120  # the role's own policy reaches IAM in seconds: wait for it once
        while not outcome(
            lambda: (
                operator(admin, role, doc(allow(["*"], ["*"])), "warm")
                .client("bedrock")
                .list_inference_profiles(maxResults=1)
            )
        )["ok"]:
            assert time.monotonic() < deadline, "the per-run role's policy never took effect"
            time.sleep(10)
        rec["a"] = {}  # (a1, a2, a4): Converse and ConverseStream per shape, as the operator
        for key, p in profiles.items():
            for shape, policy in shapes(p["arn"], p["models"], p["system"]).items():
                op_rt = operator(admin, role, policy, f"{key}-{shape}").client("bedrock-runtime")
                rec["a"][f"{key}:{shape}"] = {
                    "converse": outcome(
                        lambda c=op_rt, a=p["arn"]: c.converse(modelId=a, messages=PROMPT, inferenceConfig=INFER)
                    ),
                    "stream": outcome(
                        lambda c=op_rt, a=p["arn"]: list(
                            c.converse_stream(modelId=a, messages=PROMPT, inferenceConfig=INFER)["stream"]
                        )
                    ),
                }
        apps = f"arn:aws:bedrock:{sm.REGION}:{sm.ACCOUNT}:application-inference-profile/*"
        tagged_req = {"StringLike": {"aws:RequestTag/gpubox:app": "test-*"}}
        create = ["bedrock:CreateInferenceProfile"]
        creates = {  # (a3)
            "app-only": doc(allow([*create, "bedrock:TagResource"], [apps], tagged_req)),
            "app-and-source": doc(
                allow([*create, "bedrock:TagResource"], [apps], tagged_req), allow(create, [fm_arn(FM)])
            ),
            "no-tag-resource": doc(allow(create, [apps], tagged_req), allow(create, [fm_arn(FM)])),
            "tag-keys": doc(
                allow([*create, "bedrock:TagResource"], [apps], CREATE_TAGGED),  # P5: the template's set
                allow(create, [fm_arn(FM)]),
            ),
        }
        # the foreign-key request must be denied under tag-keys; under the shapes without aws:TagKeys it is the control
        requests = {"tagged": tags, "untagged": None, "foreign-key": [*tags, {"key": "owner", "value": "spike"}]}
        rec["a_create"], op_tagged = {}, []
        for shape, policy in creates.items():
            op_br = operator(admin, role, policy, f"create-{shape}").client("bedrock")

            def make(kind: str, req: list | None, n=f"gpubox-{run}-op-{shape}-", c=op_br):
                arn = c.create_inference_profile(
                    inferenceProfileName=n + kind,
                    modelSource={"copyFrom": fm_arn(FM)},
                    **({"tags": req} if req else {}),
                )["inferenceProfileArn"]
                made.append(arn)
                if kind == "tagged":
                    op_tagged.append((arn, n + kind))
                return {"arn": arn}

            rec["a_create"][shape] = {k: outcome(lambda k=k, r=r, m=make: m(k, r)) for k, r in requests.items()}
        deleting = doc(
            allow(
                ["bedrock:DeleteInferenceProfile", "bedrock:GetInferenceProfile"],
                [apps],
                {"StringLike": {"aws:ResourceTag/gpubox:app": "test-*"}},
            )
        )
        if op_tagged:
            (victim, vname), op_del = op_tagged[0], operator(admin, role, deleting, "delete").client("bedrock")

            def reads() -> dict:  # P13: as the operator; after the delete, AccessDenied or ResourceNotFound
                return {
                    k: outcome(lambda i=i: op_del.get_inference_profile(inferenceProfileIdentifier=i))
                    for k, i in (("by_arn", victim), ("by_name", vname))
                }

            got = reads()
            res = outcome(lambda: op_del.delete_inference_profile(inferenceProfileIdentifier=victim))
            rec["a_delete_tagged"] = {"get": got, "delete": res, "after": reads()}
            if res["ok"]:
                made.remove(victim)
        avail = {
            "get-model-only": doc(allow(["bedrock:GetFoundationModel"], [fm_arn(FM)])),  # (d)
            "availability-on-model": doc(allow(["bedrock:GetFoundationModelAvailability"], [fm_arn(FM)])),
            "availability-on-star": doc(allow(["bedrock:GetFoundationModelAvailability"], ["*"])),
        }
        rec["d"] = {
            s: outcome(
                lambda p=p, s=s: (
                    operator(admin, role, p, f"avail-{s}")
                    .client("bedrock")
                    .get_foundation_model_availability(modelId=FM)
                )
            )
            for s, p in avail.items()
        }
        rec["d_answer"] = {
            k: v for k, v in br.get_foundation_model_availability(modelId=FM).items() if k != "ResponseMetadata"
        }
        details = br.get_foundation_model(modelIdentifier=FM)["modelDetails"]
        rec["fm_details"] = details
        pricing = operator(
            admin, role, doc(allow(["pricing:GetProducts", "pricing:GetAttributeValues"], ["*"])), "pricing"
        ).client("pricing", region_name="us-east-1")  # (g)
        names = [
            v["Value"]
            for page in pricing.get_paginator("get_attribute_values").paginate(
                ServiceCode="AmazonBedrock", AttributeName="model"
            )
            for v in page["AttributeValues"]
        ]
        hits = [n for n in names if norm(n) == norm(details["modelName"])]
        products = [
            json.loads(x)
            for h in hits
            for page in pricing.get_paginator("get_products").paginate(
                ServiceCode="AmazonBedrock",
                Filters=[
                    {"Type": "TERM_MATCH", "Field": "model", "Value": h},
                    {"Type": "TERM_MATCH", "Field": "regionCode", "Value": sm.REGION},
                ],
            )
            for x in page["PriceList"]
        ]
        rec["g"] = {
            "model_name": details["modelName"],
            "hits": hits,
            "rows": [
                {
                    "usagetype": p["product"]["attributes"].get("usagetype"),
                    "unit": d.get("unit"),
                    "usd": d["pricePerUnit"].get("USD"),
                    "effective": t.get("effectiveDate"),
                }
                for p in products
                for t in p.get("terms", {}).get("OnDemand", {}).values()
                for d in t["priceDimensions"].values()
            ],
        }
        tagging, listed, t_tag = admin.client("resourcegroupstaggingapi"), [], time.monotonic()  # (f)
        while time.monotonic() - t_tag < 300:
            listed = [
                m["ResourceARN"]
                for page in tagging.get_paginator("get_resources").paginate(
                    TagFilters=[{"Key": "gpubox:app", "Values": [f"test-{run}"]}]
                )
                for m in page["ResourceTagMappingList"]
            ]
            if all(p["arn"] in listed for p in profiles.values()):
                break
            time.sleep(POLL_S)
        rec["f"] = {
            "all_listed": all(p["arn"] in listed for p in profiles.values()),
            "after_s": round(time.monotonic() - t_tag),
        }
        needles, t_calls, dims = [x for p in profiles.values() for x in (p["arn"], p["id"])], time.monotonic(), []
        while time.monotonic() - t_calls < WAIT_S and not dims:  # (c)
            dims = token_dimensions(cw, needles)
            if not dims:
                time.sleep(POLL_S)
        end = datetime.now(timezone.utc) + timedelta(minutes=5)
        rec["c"] = {
            "dimensions": dims,
            "lag_s": round(time.monotonic() - t_calls) if dims else None,
            "sums": [token_sums(cw, d, t0 - timedelta(minutes=5), end) for d in dims[:4]],
        }
        for key, p in list(profiles.items())[1:]:  # (b2): delete by name, once
            res = outcome(lambda n=f"gpubox-{run}-{key}": br.delete_inference_profile(inferenceProfileIdentifier=n))
            rec[f"b_{key}"]["delete_by_name"] = res
            if res["ok"]:
                made.remove(p["arn"])
        rec["passed"] = True
    finally:
        gone = {}
        for arn in made:
            with_code = outcome(lambda a=arn: br.delete_inference_profile(inferenceProfileIdentifier=a))
            after = outcome(lambda a=arn: br.get_inference_profile(inferenceProfileIdentifier=a))
            gone[arn] = {"delete": with_code, "after": after.get("code")}
        td: dict[str, Any] = {
            "profiles": list(gone.values()),
            "all_gone": all(v["after"] == "ResourceNotFoundException" for v in gone.values()),
        }
        rec["teardown"] = td
        for step in (
            lambda: iam.delete_role_policy(RoleName=role_name, PolicyName=role_name),
            lambda: iam.delete_role(RoleName=role_name),
        ):
            outcome(step)
        td["role_after"] = outcome(lambda: iam.get_role(RoleName=role_name)).get("code")
        left = reaper.reap(admin, reaper.find(admin, run, include_fixtures=False), apply=True)
        td["reaper_left"] = len(left)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(redact(rec), indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    assert rec["teardown"]["all_gone"] and rec["teardown"]["role_after"] == "NoSuchEntity", rec["teardown"]
