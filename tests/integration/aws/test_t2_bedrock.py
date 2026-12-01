"""T2: the Bedrock target (M2a). B8's model, openai.gpt-oss-20b-1:0, is test data only; every Converse is capped at
max_tokens 64 (the smoke at 16). Four tests:
- IAM in the simulator ($0): the operator invokes and deletes only gpubox-tagged application profiles, creates only
  tagged ones, and invokes only allowlisted models;
- the refusals ($0): a plan of a model off the allowlist, and the operator's Converse on it; and a LEGACY model's
  plan, which passes with its warning (nothing filed or made);
- end to end through the CLI: init --on bedrock, deploy (exit 3), approve on a pty (validate-access,
  create-inference-profile, smoke, ready); then, while it is up, an admin-made profile of another deployment, listed
  within 60 s, that the session of this deployment's down may neither read nor delete (the session policy is the
  backstop for down); invoke, /r/, the page, status serving, a redeploy that reuses the live profile (read by the
  ledger's ARN) and smokes it again, CloudWatch's token sums polled until they reach the replies' usage, down
  (exit 3), approve (the receipt's tokens at least the calls' usage), then the profile read back gone and nothing
  standing;
- a us. model end to end (under $0.001): its plan's cross-region warning, the allowlist bootstrap print would give
  for it already in the kept stack's, deploy and approve, one invoke, the profile deleted outside gpubox (by the
  reaper) and planned as a create again, then down at once (no CloudWatch wait), which meets it gone, and the profile
  read back gone."""

import contextlib
import json
import time
from datetime import datetime, timezone

import httpx
import pytest
from botocore.exceptions import ClientError

from gpubox import state
from gpubox.config import UserConfig
from gpubox.consent import Approval
from gpubox.events import read_events
from gpubox.invoke import bedrock
from gpubox.targets.bedrock.target import fm_arn, grant, sums, token_query
from gpubox.targets.sagemaker import aws
from gpubox.targets.sagemaker.bootstrap import bedrock_arns
from gpubox.ui.proxy_key import ProxyKey
from tests.harness.helpers import hashed
from tests.integration.aws import t2 as harness
from tests.integration.aws.test_t2_m1b_iam import decision

pytestmark = pytest.mark.aws
MODEL, OFF_LIST = "openai.gpt-oss-20b-1:0", "qwen.qwen3-32b-v1:0"  # B8, and one the kept stack doesn't allow
LEGACY = "ai21.jamba-1-5-mini-v1:0"  # LEGACY, on demand, AUTHORIZED and AVAILABLE on 2026-10-20 (the kept stack's)
US = "us.meta.llama3-1-8b-instruct-v1:0"  # a us. system profile the kept stack allows, with its 3 destinations
LAG_S = 360  # the T2s measured 15-46 s (spike c saw none); the poll gives CloudWatch up to 5 min plus a minute
LIST_S = 60  # how long an admin's new profile may take to show in the listing
CHAT = {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 64}


def usage(reply: dict) -> tuple[int, int]:
    """A chat.completion's (prompt, completion) tokens, checked: a text reply within CHAT's cap."""
    u = reply["usage"]
    assert reply["object"] == "chat.completion" and isinstance(reply["choices"][0]["message"]["content"], str), reply
    assert 0 < u["completion_tokens"] <= CHAT["max_tokens"], u
    return u["prompt_tokens"], u["completion_tokens"]


def post(srv, dep: str, body: dict) -> httpx.Response:
    return httpx.post(
        f"http://127.0.0.1:{srv.launch.port}/r/{dep}/v1/chat/completions",
        json=body,
        timeout=120,
        trust_env=False,
        headers={"authorization": f"Bearer {ProxyKey.home().get()}"},
    )


def listed(br, name: str) -> int:
    pages = br.get_paginator("list_inference_profiles").paginate(typeEquals="APPLICATION")
    return sum(p["inferenceProfileName"] == name for page in pages for p in page["inferenceProfileSummaries"])


def foreign_profile_refused(t2: harness.T2, dep: str, own: str) -> None:
    """While `dep` is up, as admin: a profile of another deployment, named and tagged for the reaper (gpubox-<dep>-other,
    gpubox:app=test-<dep>), listed exactly once within LIST_S. The operator role alone may read it; the session `dep`'s
    down would use (its session policy, as test_t2_p6_session_policy builds it) reads `dep`'s own profile but gets
    AccessDenied on the other's Get and Delete. Deleted as admin and read back gone, whatever failed."""
    br, name, foreign = t2.admin.client("bedrock"), f"{bedrock.profile_name(dep)}-other", ""
    tags = [
        {"key": "gpubox:app", "value": f"test-{dep}"},
        {"key": "gpubox:deployment", "value": harness.run_id("other")},
    ]
    source = {"copyFrom": fm_arn(MODEL, harness.REGION)}
    try:
        made = br.create_inference_profile(inferenceProfileName=name, modelSource=source, tags=tags)
        foreign, t0 = made["inferenceProfileArn"], time.monotonic()
        while (n := listed(br, name)) != 1 and time.monotonic() - t0 < LIST_S:
            time.sleep(2)
        harness.measured("bedrock-list-after-create", s=round(time.monotonic() - t0, 1), listed=n)
        assert n == 1, f"{name} listed {n} times after {LIST_S} s"
        # the role alone (gpubox's reads: no session policy) may read it, so only the session policy refuses below
        harness.reader(dep).client("bedrock").get_inference_profile(inferenceProfileIdentifier=foreign)
        plan = hashed({"deployment": dep, "region": harness.REGION, "account": harness.ACCOUNT, "target": "bedrock"})
        approval = Approval(dep, plan["plan_hash"], via="ui", at="2026-10-20T00:00:00Z")
        ob = aws.connect_operator(UserConfig.load(), plan, approval).client("bedrock")
        ob.get_inference_profile(inferenceProfileIdentifier=own)  # the session itself works
        for call in (ob.get_inference_profile, ob.delete_inference_profile):
            with pytest.raises(ClientError) as denied:
                call(inferenceProfileIdentifier=foreign)
            assert denied.value.response["Error"]["Code"] == "AccessDeniedException", denied.value
    finally:
        if foreign:
            with contextlib.suppress(br.exceptions.ResourceNotFoundException):  # a Delete that wasn't refused took it
                br.delete_inference_profile(inferenceProfileIdentifier=foreign)
            with pytest.raises(br.exceptions.ResourceNotFoundException):
                br.get_inference_profile(inferenceProfileIdentifier=foreign)


def warnings_of(r) -> list[str]:
    """A `gpubox plan --json` that passed: its warnings' codes."""
    assert r.returncode == 0, r.stderr.decode()[-2000:]
    return [w["code"] for w in json.loads(r.stdout)["warnings"]]


def approved(t2: harness.T2, dep: str, since: int = 0) -> dict:
    """`gpubox approve` of the filed deploy on a pty: no event failed from `since` (an index into the events), and
    each succeeded phase's detail."""
    code, out = t2.on_pty("approve", "-d", dep, "--command", "deploy", timeout=600)
    evs = read_events(state.events_path(dep))[since:]
    # an AccessDenied on the first read after Create (IAM's tag lag) shows here, with its cause: never retried
    failed = [(e["phase"], e.get("error")) for e in evs if e["status"] == "failed"]
    assert code == 0 and not failed, (failed, out[-3000:])
    done = {e["phase"]: e["detail"] for e in evs if e["status"] == "succeeded"}
    assert {"validate-access", "create-inference-profile", "smoke", "ready"} <= set(done), sorted(done)
    return done


def wait_tokens(t2: harness.T2, profile_id: str, start: datetime, want: tuple[int, int]) -> float | None:
    """Seconds until AWS/Bedrock's token sums for the profile (spike c: ModelId is its ID), read as admin, reach
    `want`; None once LAG_S pass without."""
    cw, t0 = t2.admin.client("cloudwatch"), time.monotonic()
    while time.monotonic() - t0 < LAG_S:
        query = token_query([profile_id], start, datetime.now(timezone.utc))
        got = sums(cw.get_metric_data(**query)["MetricDataResults"])
        if got[0] >= want[0] and got[1] >= want[1]:
            return round(time.monotonic() - t0, 1)
        time.sleep(15)
    return None


@pytest.mark.xdist_group("iam-sim")  # with the other simulator-heavy tests, on one worker: IAM throttles the simulator
def test_bedrock_iam_in_the_simulator(t2):
    sim, ids = harness.simulator(t2), harness.stack_ids(t2)
    profile = f"arn:aws:bedrock:{ids.region}:{ids.account}:application-inference-profile/abc123def456"
    fm = fm_arn(MODEL, ids.region)
    own = [
        {"ContextKeyName": "aws:ResourceTag/gpubox:app", "ContextKeyValues": ["test-sim"], "ContextKeyType": "string"}
    ]
    req = [
        {"ContextKeyName": "aws:RequestTag/gpubox:app", "ContextKeyValues": ["test-sim"], "ContextKeyType": "string"}
    ]
    for action in ("bedrock:InvokeModel", "bedrock:DeleteInferenceProfile"):
        assert decision(sim, ids.operator, action, profile, own) == "allowed"
        assert decision(sim, ids.operator, action, profile) != "allowed"
    assert decision(sim, ids.operator, "bedrock:CreateInferenceProfile", profile, req) == "allowed"
    assert decision(sim, ids.operator, "bedrock:CreateInferenceProfile", profile) != "allowed"
    assert decision(sim, ids.operator, "bedrock:InvokeModel", fm) == "allowed"
    assert decision(sim, ids.operator, "bedrock:InvokeModel", fm.replace(MODEL, OFF_LIST)) != "allowed"
    assert decision(sim, ids.operator, "bedrock:CreateProvisionedModelThroughput", "*") != "allowed"


def test_bedrock_refusals(t2):
    """$0: plan refuses a model off the allowlist by name, the operator's own Converse on it (a model Bedrock has) is
    denied, and no profile was made. A LEGACY model's plan passes, warning that it will go: nothing filed or made."""
    dep, app_dir = t2.init_model("off-list", OFF_LIST, on="bedrock")
    legacy = ""
    try:
        r = t2.cli("plan", "--dir", str(app_dir), "--json")
        err = json.loads(r.stdout)["error"]
        assert (r.returncode, err["code"]) == (10, "bedrock-model-not-allowed") and OFF_LIST in err["cause"], err
        rt = aws.connect(UserConfig.load(), region=harness.REGION, deployment=dep, write=True).client("bedrock-runtime")
        with pytest.raises(ClientError) as denied:
            rt.converse(modelId=OFF_LIST, **bedrock.converse_request(CHAT))
        said = denied.value.response["Error"]
        # IAM's refusal names the action; Bedrock's own (a bad ID, no model access) is AccessDenied too, but doesn't
        assert said["Code"] == "AccessDeniedException" and "bedrock:InvokeModel" in said["Message"], said
        assert listed(t2.admin.client("bedrock"), bedrock.profile_name(dep)) == 0
        legacy, legacy_dir = t2.init_model("legacy", LEGACY, on="bedrock")
        r = t2.cli("plan", "--dir", str(legacy_dir), "--json")
        warned = warnings_of(r)
        assert "bedrock-model-legacy" in warned, warned
        harness.measured("bedrock-legacy-plan", warnings=warned, token_price=json.loads(r.stdout).get("token_price"))
    finally:
        assert t2.reap(dep) + (t2.reap(legacy) if legacy else []) == []


def test_bedrock_end_to_end_through_the_cli(t2):
    dep = ""
    try:
        dep, app_dir = t2.init_model("e2e", MODEL, on="bedrock")
        filed = t2.cli("deploy", "--dir", str(app_dir), "--json")
        last = json.loads(filed.stdout.splitlines()[-1])
        assert filed.returncode == 3 and (last["phase"], last["status"]) == ("result", "needs-approval"), last
        start = datetime.now(timezone.utc)
        done = approved(t2, dep)
        assert done["smoke"]["output_tokens"] <= 16, done["smoke"]
        arn, price = bedrock.profile_arn(dep), (state.last_plan(dep) or {})["token_price"]
        assert isinstance(price, dict), price  # spike g: B8 has one bare input and one bare output row per 1K tokens

        foreign_profile_refused(t2, dep, arn)
        used = [(done["smoke"]["input_tokens"], done["smoke"]["output_tokens"])]
        inv = t2.cli("invoke", "-d", dep, "--data", json.dumps(CHAT), "--json")
        assert inv.returncode == 0, inv.stderr.decode()
        used.append(usage(json.loads(inv.stdout)["body"]))
        with harness.proxy() as srv:
            ok = post(srv, dep, {**CHAT, "model": MODEL})
            assert ok.status_code == 200, ok.text
            used.append(usage(ok.json()))
            tools = post(srv, dep, {**CHAT, "model": MODEL, "tools": []})  # refused before any call: no tokens
            assert tools.status_code == 400, tools.text
            page = harness.page(srv).post(
                f"/api/d/{dep}/invoke",
                content=json.dumps(CHAT),
                timeout=120,
                headers={"content-type": "application/json"},
            )
            assert page.status_code == 200, page.text
            used.append(usage(page.json()))
        st = json.loads(t2.cli("status", "-d", dep, "--json").stdout)
        assert (st["state"], st["profile_status"]) == ("serving", "ACTIVE"), st
        # W2: a redeploy over the live profile plans it by the ledger's ARN, reuses it and smokes it again
        since = len(read_events(state.events_path(dep)))
        again = t2.cli("deploy", "--dir", str(app_dir), "--json")
        assert again.returncode == 3, again.stdout.decode()[-2000:]
        t0 = time.monotonic()
        redone = approved(t2, dep, since)
        assert redone["create-inference-profile"]["reused"] is True, redone
        used.append((redone["smoke"]["input_tokens"], redone["smoke"]["output_tokens"]))
        harness.measured("bedrock-redeploy", s=round(time.monotonic() - t0, 1), smoke=used[-1])

        want = (sum(u[0] for u in used), sum(u[1] for u in used))
        lag = wait_tokens(t2, arn.rsplit("/", 1)[1], start, want)
        harness.measured("bedrock-lag", s=lag, want=want)
        downed = t2.cli("down", "-d", dep, "--json")
        assert downed.returncode == 3, downed.stdout.decode()[-2000:]
        code, out = t2.on_pty("approve", "-d", dep, "--command", "down", timeout=600)
        assert code == 0, out[-3000:]
        rec = json.loads(t2.cli("status", "-d", dep, "--json").stdout)["receipt"]
        assert isinstance(rec["input_tokens"], int) and isinstance(rec["output_tokens"], int), rec  # read, never None
        assert rec["input_tokens"] >= want[0] and rec["output_tokens"] >= want[1], (rec, want, lag)
        assert rec["usd"] is not None, rec

        br = t2.admin.client("bedrock")
        with pytest.raises(br.exceptions.ResourceNotFoundException):
            br.get_inference_profile(inferenceProfileIdentifier=arn)
        assert t2.standing(dep) == []
        tokens = {"input": rec["input_tokens"], "output": rec["output_tokens"], "calls": want}
        harness.measured(f"bedrock {dep}", tokens=tokens, usd=rec["usd"], lag_s=lag)
    finally:
        if dep:
            assert t2.reap(dep) == []


def test_bedrock_us_profile_end_to_end(t2):
    """Under $0.001: a us. model's plan warns that its calls may be served in any destination Region; deploy copies
    its system profile; one capped invoke. Bootstrap print's ARNs for it ($0, read as admin) are in the kept stack's
    BedrockModelArns. Then the profile is deleted outside gpubox (by the reaper, whose live delete path no other T2
    runs), so the plan's read by the ledger's ARN answers not found and plans a create again (W2); down at once meets
    it gone and still succeeds, its receipt's tokens read (ints, maybe short of the calls); nothing standing."""
    dep = ""
    try:
        dep, app_dir = t2.init_model("us", US, on="bedrock")
        r = t2.cli("plan", "--dir", str(app_dir), "--json")
        warned = warnings_of(r)
        assert "bedrock-cross-region" in warned, warned
        allowed = {
            a.strip()
            for a in aws.read_stack(t2.admin, "gpubox", harness.REGION).parameters["BedrockModelArns"].split(",")
        }
        printed = bedrock_arns(t2.admin, [US], account=harness.ACCOUNT, region=harness.REGION)
        assert [grant(a) for a in printed if a not in allowed] == []  # in words: no account ID in the output
        filed = t2.cli("deploy", "--dir", str(app_dir), "--json")
        assert filed.returncode == 3, filed.stdout.decode()[-2000:]
        t0 = time.monotonic()
        done = approved(t2, dep)
        deployed_s, arn = round(time.monotonic() - t0, 1), bedrock.profile_arn(dep)
        inv = t2.cli("invoke", "-d", dep, "--data", json.dumps(CHAT), "--json")
        assert inv.returncode == 0, inv.stderr.decode()
        used = [(done["smoke"]["input_tokens"], done["smoke"]["output_tokens"]), usage(json.loads(inv.stdout)["body"])]
        br = t2.admin.client("bedrock")
        assert t2.reap(dep) == []  # the reaper's live name sweep, tag read and delete of an inference profile
        with pytest.raises(br.exceptions.ResourceNotFoundException):
            br.get_inference_profile(inferenceProfileIdentifier=arn)
        again = t2.cli("plan", "--dir", str(app_dir), "--json")
        assert again.returncode == 0, again.stderr.decode()[-2000:]
        actions = [x["action"] for x in json.loads(again.stdout)["resources"]]
        assert actions == ["create"], actions
        downed = t2.cli("down", "-d", dep, "--json")
        assert downed.returncode == 3, downed.stdout.decode()[-2000:]
        code, out = t2.on_pty("approve", "-d", dep, "--command", "down", timeout=600)
        assert code == 0, out[-3000:]
        st = json.loads(t2.cli("status", "-d", dep, "--json").stdout)
        assert st["state"] == "deleted" and "receipt" in st, st
        rec = st["receipt"]
        assert isinstance(rec["input_tokens"], int) and isinstance(rec["output_tokens"], int), rec  # read, never None

        with pytest.raises(br.exceptions.ResourceNotFoundException):
            br.get_inference_profile(inferenceProfileIdentifier=arn)
        assert t2.standing(dep) == []
        harness.measured(
            f"bedrock-us {dep}",
            warnings=warned,
            token_price=json.loads(r.stdout).get("token_price"),
            deploy_s=deployed_s,
            calls=used,
            receipt=[rec["input_tokens"], rec["output_tokens"]],
            usd=rec["usd"],
        )
    finally:
        if dep:
            assert t2.reap(dep) == []
