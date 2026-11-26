"""T2: the SageMaker preflight's read paths against the real test account (preflight.quota_value and usage,
resources.describe), and target.py's refusals that only a real account reaches (model-too-large, the plan warnings,
apply given a down plan).

Where a line needs AWS to refuse a read, the test asks with the operator role under an inline session policy
(`scoped`): a real AssumeRole whose session may make only the listed calls, so IAM itself answers AccessDenied for the
rest. Nothing is created in IAM. Cost: one ml.c6i.xlarge ($0.204/h) for about 15 minutes in
test_plan_counts_another_deployments_endpoint_and_warns_when_its_config_is_gone (about $0.05); $0 for the others
(reads, AssumeRole and a Hub listing)."""

import json
import time

import boto3
import pytest
from botocore.exceptions import ClientError

from gpubox import instances, state, targets
from gpubox.config import APP_FILE, UserConfig, load_app
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker import preflight, render, resources
from gpubox.targets.sagemaker.target import SageMakerTarget
from tests.harness.helpers import cheapest_fits, fit_fix_types
from tests.integration.aws import t2 as harness

C6I = "ml.c6i.xlarge"
C6I_CODE = instances.load()[C6I].quota_code
NO_SUCH_QUOTA = "L-00000000"  # well formed, and no Service Quotas quota has it
# A model that isn't an LLM (an LLM now selects vLLM and gets engine-needs-gpu on a CPU type, Task 10): its 11.4 GB
# of staged files at this sha (the Hub listing on 2026-10-14; it has a tokenizer.json) need 17.1 GB with headroom:
# more than ml.c6i.xlarge's usable memory (and CPU_AUTO_BYTES), under one A100's 40 GB.
BIG, BIG_SHA = "google/flan-t5-xl", "7d6315df2c2fb742f0f5b556879d730926ca9001"


def scoped(admin: boto3.Session, role_arn: str, actions: list[str], name: str) -> boto3.Session:
    """The operator role assumed by the admin test profile with an inline session policy that allows only `actions`:
    the session may do what both the role and the policy allow, so every other call gets a real AccessDenied."""
    policy = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": actions, "Resource": "*"}]}
    c = admin.client("sts").assume_role(
        RoleArn=role_arn,
        RoleSessionName=f"gpubox-{name}"[:64],
        DurationSeconds=900,
        Policy=json.dumps(policy),
    )["Credentials"]
    return boto3.Session(
        aws_access_key_id=c["AccessKeyId"],
        aws_secret_access_key=c["SecretAccessKey"],
        aws_session_token=c["SessionToken"],
        region_name=harness.REGION,
    )


def free(doc: dict) -> dict[str, int]:
    return {c["quota_code"]: c["available"] for c in doc["quota_checks"]}


def actions(doc: dict) -> list[tuple[str, str]]:
    return [(r["kind"], r["action"]) for r in doc["resources"]]


def code_of(e: ClientError) -> str:
    return e.response["Error"]["Code"]


def wait_gone(admin: boto3.Session, kind: str, name: str, timeout_s: float = 120) -> None:
    deadline = time.time() + timeout_s
    while resources.describe(admin, kind, name) is not None:
        assert time.time() < deadline, f"the {kind} was still there after {timeout_s} s"
        time.sleep(5)


@pytest.mark.aws
def test_quota_and_describe_reads_take_aws_answers_as_designed(t2):
    """As the operator role: a quota code Service Quotas doesn't have reads as 0 free, any other quota error is raised
    (here a session that may not read quotas), and a Describe that AWS refuses for another reason than "not found"
    (DescribeModel on a foreign name: the operator reads gpubox-* Models only) is raised, never taken as gone."""
    dep = harness.run_id("t2-reads")
    try:
        op = harness.operator(dep)
        assert op.as_operator
        sq = op.client("service-quotas")
        assert preflight.quota_value(sq, C6I_CODE) >= 1  # the hero's type has endpoint quota here (test_t2_plan)
        with pytest.raises(ClientError) as missing:
            sq.get_service_quota(ServiceCode="sagemaker", QuotaCode=NO_SUCH_QUOTA)
        assert code_of(missing.value) == "NoSuchResourceException", missing.value.response
        assert preflight.quota_value(sq, NO_SUCH_QUOTA) == 0.0
        no_quotas = scoped(t2.admin, op.stack.role_arn, ["sagemaker:ListEndpoints"], dep)
        with pytest.raises(ClientError) as denied:
            preflight.quota_value(no_quotas.client("service-quotas"), C6I_CODE)
        assert denied.value.operation_name == "GetServiceQuota"
        assert code_of(denied.value).startswith("AccessDenied"), denied.value.response
        assert resources.describe(op, "model", f"gpubox-{dep}-00000000") is None  # an own name that isn't there
        with pytest.raises(ClientError) as foreign:
            resources.describe(op, "model", f"foreign-{dep}")
        assert foreign.value.operation_name == "DescribeModel"
        assert code_of(foreign.value).startswith("AccessDenied"), foreign.value.response
        assert not resources.is_gone(foreign.value)
    finally:
        assert t2.reap(dep) == []  # nothing was created


@pytest.mark.aws
@pytest.mark.aws_exclusive(
    reason=(
        "asserts the account's exact endpoint counts and free ml.c6i.xlarge quota, which any other test's endpoint "
        "changes"
    ),
)
def test_plan_counts_another_deployments_endpoint_and_warns_when_its_config_is_gone(t2, approve_plan):
    """One hero deployed (the existing library deploy flow), a second one only planned. The second's plan counts the
    first's instance against the quota and its own redeploy plan doesn't; a session that may list endpoints but not
    describe them (or not their configs) is refused, and the refusal is raised; and once the deployed endpoint's
    config is deleted under it (SageMaker allows that while the endpoint runs), the plan warns usage-unknown and stops
    counting that instance. `down` then still removes everything."""
    dep, app_dir = t2.init_hero("counted")
    other, other_dir = t2.init_hero("planner")  # planned only, never deployed
    sm, prefixes = targets.get("sagemaker"), ()
    try:
        doc = harness.plan("deploy", app_dir)
        prefixes = harness.blob_prefixes(doc)
        result = sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        assert (result["deployment"], result["instance_type"]) == (dep, C6I)
        op = harness.reader(other)  # the plan's reads
        smc, own_ep, other_ep = (
            op.client("sagemaker"),
            render.ResourceNames.of(dep).endpoint,
            render.ResourceNames.of(other).endpoint,
        )
        # A plan leaves its own deployment's endpoint out, and counts every other one from its config.
        mine, unread = preflight.usage(smc, own_ep)
        theirs, unread_theirs = preflight.usage(smc, other_ep)
        assert theirs.get(C6I, 0) - mine.get(C6I, 0) == 1 and unread_theirs == unread, (mine, theirs)
        planned = harness.plan("deploy", other_dir)
        quota = int(preflight.quota_value(op.client("service-quotas"), C6I_CODE))
        assert free(planned)[C6I_CODE] == quota - theirs.get(C6I, 0)
        assert ("usage-unknown" in {w["code"] for w in planned["warnings"]}) == bool(unread)
        # A code change on the deployed app makes a new bundle, so a new Model: the serving IC is updated in place
        # (Task 17A), with no outage.
        code = app_dir / "app" / "deployment.py"
        original = code.read_text()
        code.write_text(original + "\n# changed after the deploy: a new bundle, so a new Model\n")
        redeploy = harness.plan("deploy", app_dir)
        code.write_text(original)
        codes = {w["code"] for w in redeploy["warnings"]}
        assert "update-rolling" in codes and "update-downtime" not in codes, codes
        assert "redeploy-outage" not in codes
        assert ("inference-component", "update") in actions(redeploy)
        assert ("inference-component", "delete") not in actions(redeploy) and ("endpoint", "none") in actions(redeploy)
        assert free(redeploy)[C6I_CODE] == free(planned)[C6I_CODE] + 1  # its own instance isn't counted against it
        # Sessions that may list the endpoints but not describe them, or not their configs: AWS refuses, and usage
        # raises the refusal (only "not found" is skipped).
        role = op.stack.role_arn
        no_describe = scoped(t2.admin, role, ["sagemaker:ListEndpoints"], other)
        with pytest.raises(ClientError) as denied:
            preflight.usage(no_describe.client("sagemaker"), other_ep)
        assert denied.value.operation_name == "DescribeEndpoint"
        assert code_of(denied.value).startswith("AccessDenied") and not resources.is_gone(denied.value)
        no_config = scoped(t2.admin, role, ["sagemaker:ListEndpoints", "sagemaker:DescribeEndpoint"], other)
        with pytest.raises(ClientError) as denied:
            preflight.usage(no_config.client("sagemaker"), other_ep)
        assert denied.value.operation_name == "DescribeEndpointConfig"
        assert code_of(denied.value).startswith("AccessDenied") and not resources.is_gone(denied.value)
        # The deployed endpoint's config deleted under it, as admin: its endpoint still runs, its type is unknown.
        config = next(r["name"] for r in doc["requests"] if r["kind"] == "endpoint-config")
        t2.admin.client("sagemaker").delete_endpoint_config(EndpointConfigName=config)
        wait_gone(t2.admin, "endpoint-config", config)
        after, unread_after = preflight.usage(smc, other_ep)
        assert (after.get(C6I, 0), unread_after) == (theirs.get(C6I, 0) - 1, unread + 1), after
        blind = harness.plan("deploy", other_dir)
        warned = {w["code"]: w["message"] for w in blind["warnings"]}
        assert warned["usage-unknown"] == (  # a count only: the endpoints are never named
            f"{unread + 1} other endpoint(s) in this account have no endpoint config to read (it was deleted while "
            "the endpoint runs), so the quota check may count too few"
        )
        assert free(blind)[C6I_CODE] == free(planned)[C6I_CODE] + 1
        # down takes the rest; the config was gone already, so it isn't among the receipt's deletes.
        down = harness.plan("down", app_dir)
        rec = sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        deleted = {d["kind"] for d in rec["deleted"]}
        assert rec["leftovers"] == [] and {"endpoint", "inference-component", "model"} <= deleted, rec
        assert "endpoint-config" not in deleted, rec
        # The bundle and weights are content-addressed and shared: a blob another holder has stays (receipt "kept"),
        # so only the rest must be gone (as in test_t2_lifecycle and test_t2_e2e_cli).
        assert t2.standing(dep, harness.gone_prefixes(prefixes, rec)) == []
    finally:
        left = t2.reap(dep) + t2.reap(other)
        assert left == []


@pytest.mark.aws
def test_a_model_too_large_for_the_cpu_types_stops_the_plan(t2):
    """The fit check runs after the account's quota reads (it sizes against the type the quota check chose), so only
    a real plan reaches it. gpubox.toml asks for a CPU type the model doesn't fit (its task alone would plan the GPU
    type): the CLI exits preflight with model-too-large, naming the type it fits, and nothing is created or
    uploaded."""
    dep, app_dir = t2.init_hero("big", BIG)  # the GLiNER2 fixture as its code: plan stops before it matters
    try:
        cfg = load_app(app_dir / APP_FILE)
        cfg.revision, cfg.instance_type = BIG_SHA, C6I  # pinned, and on a CPU type
        harness.rewrite_app(app_dir, cfg)  # create-only write_app (R2): the edit replaces init's file
        r = t2.cli("plan", "--dir", str(app_dir), "--json")
        assert r.returncode == 10, r.stderr.decode()
        err = json.loads(r.stdout)["error"]
        assert err["code"] == "model-too-large", err
        assert err["cause"] == f"{BIG} needs about 17.1 GB, and {C6I} has 6.44 GB of instance memory"
        # the 3 cheapest catalog types that hold it, with no admin step (stack-t2-1; decision B): its float32 files
        # stage as they run, so the 17.1 GB with headroom is both the staged and the CPU size
        run = round(17.1e9 / 1.5)
        assert fit_fix_types(err["fix"]) == cheapest_fits(run, run), err["fix"]
        assert not state.ledger_path(dep).exists()
        assert t2.leftovers(dep) == []
    finally:
        assert t2.reap(dep) == []


@pytest.mark.aws
def test_apply_takes_no_down_plan_even_past_the_role_step(t2, approve_plan):
    """`down` goes through teardown. A down plan handed to apply passes every consent check (the approval, the
    re-render from the ledger, the operator role and the identity pin, all real) and is then refused before any
    write. The deployment is a ledger header in this account, with nothing recorded under it."""
    dep = harness.run_id("t2-applydown")
    try:
        ledger = Ledger(state.ledger_path(dep))
        ledger.append(
            "header",
            deployment=dep,
            target="sagemaker",
            account=harness.ACCOUNT,
            region=harness.REGION,
            plan_hash="0" * 64,
            command="deploy",
        )
        down = targets.make_plan(
            "down", SageMakerTarget().config_for("down", dep), UserConfig.load(), region=harness.REGION
        )
        assert (down["account"], down["region"], down["resources"]) == (harness.ACCOUNT, harness.REGION, [])
        before = ledger.records()
        with pytest.raises(GpuboxError) as e:
            targets.get("sagemaker").apply(down, approve_plan(down), harness.emitter(dep))
        assert (e.value.cls, e.value.code) == ("preflight", "not-implemented")
        # Raised after _approved returned (it emits a consent failure for any refusal of its own), so not emitted.
        assert e.value.cause == "SageMaker's apply doesn't run a `down` plan" and not e.value.emitted
        assert e.value.fix == "a down plan applies through teardown: run gpubox down"
        assert ledger.records() == before
    finally:
        assert t2.reap(dep) == []
