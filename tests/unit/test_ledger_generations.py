"""Final review item 5: a deployment's ledger pins one account and region. A deploy from another account is refused
while anything recorded still stands, a complete `down` ends the ledger's generation (the next deploy writes a fresh
header), and create() never records `deleted` for what lives in another account. Local files only: no AWS call."""

import boto3
import pytest

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.ledger import RELEASED, Ledger
from gpubox.targets.deployed import LedgerView
from gpubox.targets.sagemaker.aws import Aws, Stack
from gpubox.targets.sagemaker.writer import LedgeredWriter
from tests.harness.helpers import DEP

HOME_ACCOUNT, OTHER_ACCOUNT = "111111111111", "222222222222"
EP = f"gpubox-{DEP}"


def _ledger(account: str = HOME_ACCOUNT) -> Ledger:
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header",
        deployment=DEP,
        target="sagemaker",
        account=account,
        region="us-east-1",
        plan_hash="0" * 64,
        command="deploy",
    )
    led.append("blob", bucket=f"gpubox-{account}-us-east-1", prefix="bundles/x.tar.gz", content_hash="x", role="bundle")
    led.append("intent", resource_kind="endpoint", name=EP)
    led.append("created", resource_kind="endpoint", name=EP)
    return led


def _plan(account: str, command: str = "deploy") -> dict:
    return {
        "deployment": DEP,
        "target": "sagemaker",
        "account": account,
        "region": "us-east-1",
        "plan_hash": "1" * 64,
        "command": command,
        "price_per_hour": "unknown",
    }


def test_a_deploy_from_another_account_is_refused_while_its_resources_stand(gpubox_home):
    led = _ledger()
    LedgerView(led.replay()).check_identity(HOME_ACCOUNT, "us-east-1")  # the same account and region: fine
    for account, region in ((OTHER_ACCOUNT, "us-east-1"), (HOME_ACCOUNT, "us-west-2")):
        with pytest.raises(GpuboxError) as raised:
            LedgerView(led.replay()).check_identity(account, region)
        err = raised.value
        assert (err.cls, err.code, err.exit_code) == ("preflight", "identity-mismatch", 10)
        assert "the account in your profile" in err.cause and "the account this deployment lives in" in err.cause
        for text in (err.cause, err.fix):  # no raw IDs beyond what plan shows
            assert HOME_ACCOUNT not in text and OTHER_ACCOUNT not in text and "gpubox-" not in text
        assert "gpubox down --plan" in err.fix and "gpubox init" in err.fix
    led.append("deleted", resource_kind="endpoint", name=EP)  # a complete down: nothing stands any more
    LedgerView(led.replay()).check_identity(OTHER_ACCOUNT, "us-east-1")
    LedgerView(Ledger(state.ledger_path("never-deployed-0a0a0a")).replay()).check_identity(OTHER_ACCOUNT, "us-east-1")


def test_a_complete_down_ends_the_ledger_generation(gpubox_home):
    led = _ledger()
    # something still stands: the same generation, a `plan` record
    LedgeredWriter(None, led).record_plan(_plan(HOME_ACCOUNT))
    assert [r["kind"] for r in led.records()][-1] == "plan" and not state.dep_dir(DEP).joinpath(
        "ledger.1.ndjson"
    ).exists()
    led.append("deleted", resource_kind="endpoint", name=EP)
    LedgeredWriter(None, led).record_plan(_plan(HOME_ACCOUNT, "stop"))  # only a deploy starts a generation
    assert not state.dep_dir(DEP).joinpath("ledger.1.ndjson").exists()
    before = led.records()
    LedgeredWriter(None, led).record_plan(_plan(OTHER_ACCOUNT))
    old = Ledger(state.dep_dir(DEP) / "ledger.1.ndjson").records()
    assert old == before  # kept as it was, for its receipt
    assert [(r["kind"], r.get("account")) for r in led.records()] == [("header", OTHER_ACCOUNT)]  # a fresh header
    assert led.replay().blobs == [] and led.replay().resources == {}
    led.append("intent", resource_kind="endpoint", name=EP)
    led.append("deleted", resource_kind="endpoint", name=EP)
    LedgeredWriter(None, led).record_plan(_plan(OTHER_ACCOUNT))
    assert state.dep_dir(DEP).joinpath("ledger.2.ndjson").exists()  # each generation keeps its own file
    assert Ledger(state.dep_dir(DEP) / "ledger.1.ndjson").records() == old


def test_a_new_generation_keeps_the_old_ones_unreleased_blobs_in_its_account(gpubox_home):
    """Audit lifecycle.0: a deploy that failed before ready, or a down cut short before its S3 step, ends a generation
    with its S3 blobs still there, and nothing reads ledger.<n>.ndjson again. A redeploy in the same account and region
    lists them in the new generation, so its down, or the next plan's release, deletes them (down's holder rule keeps
    one in use); a model prefix whose release completed stays behind."""
    led = _ledger()
    bucket = f"gpubox-{HOME_ACCOUNT}-us-east-1"
    led.append("blob", bucket=bucket, prefix="models/old/", content_hash="m", role="model-dir")
    led.append("blob", bucket=bucket, prefix="models/done/", content_hash="d", role="model-dir")
    led.append("setting", key=RELEASED + "models/done/", value="done")
    led.append("deleted", resource_kind="endpoint", name=EP)
    LedgeredWriter(None, led).record_plan(_plan(HOME_ACCOUNT))
    assert state.dep_dir(DEP).joinpath("ledger.1.ndjson").exists()
    st = led.replay()
    assert st.header is not None and st.header["plan_hash"] == "1" * 64 and st.resources == {}
    assert [(b["bucket"], b["prefix"], b["content_hash"], b["role"]) for b in st.blobs] == [
        (bucket, "bundles/x.tar.gz", "x", "bundle"),
        (bucket, "models/old/", "m", "model-dir"),
    ]


def test_create_never_records_deleted_for_what_lives_in_another_account(gpubox_home):
    """A real boto3 session with no credentials: the identity check runs before any call, so none is made."""
    led = _ledger()
    stack = Stack("gpubox", "arn:aws:iam::2:role/gpubox", "arn:aws:iam::2:role/gpubox-runtime", "b", "0.7-draft")
    elsewhere = Aws(boto3.Session(region_name="us-east-1"), OTHER_ACCOUNT, "us-east-1", stack, as_operator=True)
    before = led.records()
    req = {"kind": "endpoint", "name": EP, "action": "create", "api": "sagemaker:CreateEndpoint", "request": {}}
    with pytest.raises(GpuboxError) as raised:
        LedgeredWriter(elsewhere, led).create(req)
    assert (raised.value.code, raised.value.cls) == ("identity-mismatch", "preflight")
    assert led.records() == before  # the endpoint that lives in the ledger's account is never marked deleted
