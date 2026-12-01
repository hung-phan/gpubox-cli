"""LedgeredWriter: its create, adopt and recreate paths when AWS can't be read, and the retries its writes share. The
session is a real boto3 session with no credentials: the offline tier clears every source, so botocore raises
NoCredentialsError before it opens a socket (no stub, no fake service). The requests come from the real renderer; the
ledger is a real file under a private HOME."""

import json
import time
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from gpubox import state
from gpubox.engines import images
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.aws import Aws, Stack
from gpubox.targets.sagemaker.resources import describe
from gpubox.targets.sagemaker.writer import LedgeredWriter, adopts, busy, never_made, refused, retry_busy
from tests.harness.helpers import DEP, SHA

M0 = Path(__file__).resolve().parents[2] / "docs/spikes/m0"

ACCOUNT, REGION = "123456789012", "us-east-1"
BUCKET = f"gpubox-{ACCOUNT}-{REGION}"
RUNTIME_ROLE = f"arn:aws:iam::{ACCOUNT}:role/gpubox-runtime"


def _offline() -> Aws:
    stack = Stack("gpubox", f"arn:aws:iam::{ACCOUNT}:role/gpubox", RUNTIME_ROLE, BUCKET, "0.7-draft")
    return Aws(boto3.Session(region_name=REGION), ACCOUNT, REGION, stack, as_operator=True)


def _requests() -> dict[str, dict]:
    """A fresh deploy's requests by kind, from the real renderer (pure: no AWS)."""
    inp = render.Inputs(
        deployment=DEP,
        app="gliner2-base-v1",
        model="fastino/gliner2-base-v1",
        revision=SHA,
        instance_type="ml.c6i.xlarge",
        engine=images.for_instance("ml.c6i.xlarge"),
        bucket=BUCKET,
        runtime_role_arn=RUNTIME_ROLE,
        weights_files=("config.json", "model.safetensors"),
        bundle_sha256="ab" * 32,
    )
    return {r["kind"]: r for r in render.deploy_requests(inp)}


def _ledger() -> Ledger:
    led = Ledger(state.ledger_path(DEP))
    led.append("header", deployment=DEP, target="sagemaker", account=ACCOUNT, region=REGION, plan_hash="0" * 64)
    return led


def _statuses(led: Ledger, req: dict) -> list[str]:
    return [r["kind"] for r in led.records() if (r.get("resource_kind"), r.get("name")) == (req["kind"], req["name"])]


def _refusal(status: int | None) -> ClientError:
    """A create refusal as botocore raises it (built directly: no call, no stub)."""
    meta = {} if status is None else {"ResponseMetadata": {"HTTPStatusCode": status}}
    return ClientError({"Error": {"Code": "ValidationException", "Message": "nope"}, **meta}, "CreateEndpointConfig")


def test_a_refused_create_asks_describe_only_after_a_4xx_and_an_unreadable_answer_is_no(gpubox_home):
    """never_made: a 5xx or a timeout may have gone through, so it answers no without asking Describe; a 4xx asks
    Describe, and a Describe that can't be read answers no too, so the create's intent stays for `down` to find.
    Whether Describe was asked shows with a kind it doesn't know: it raises ValueError before any call, and
    never_made doesn't catch that."""
    aws, ec = _offline(), _requests()["endpoint-config"]
    with pytest.raises(NoCredentialsError):
        describe(aws, ec["kind"], ec["name"])  # this session really can't read
    assert never_made(aws, _refusal(400), ec["kind"], ec["name"]) is False
    with pytest.raises(ValueError, match="unknown resource kind"):
        never_made(aws, _refusal(400), "no-such-kind", ec["name"])  # a 4xx asks Describe
    for status in (500, None):  # a 5xx or a timeout never asks
        assert never_made(aws, _refusal(status), "no-such-kind", ec["name"]) is False


def test_an_unreadable_describe_never_moves_a_resource_on_in_the_ledger(gpubox_home):
    """create() over a `created` record asks Describe before it does anything: unreadable, it raises and records
    nothing (never `deleted`, never a new intent). adopt_reused() over a killed run's intent likewise leaves the intent
    as it is, so status and `down` still treat the resource as possibly there."""
    aws, ec = _offline(), _requests()["endpoint-config"]
    led = _ledger()
    led.append("intent", resource_kind=ec["kind"], name=ec["name"])
    led.append("created", resource_kind=ec["kind"], name=ec["name"], arn="arn:aws:sagemaker:x")
    before = led.records()
    with pytest.raises(NoCredentialsError):
        LedgeredWriter(aws, led).create(ec)
    assert led.records() == before
    assert led.replay().resources[ec["kind"], ec["name"]].status == "created"

    model = _requests()["model"]
    led.append("intent", resource_kind=model["kind"], name=model["name"])  # the create a SIGKILL interrupted
    before = led.records()
    with pytest.raises(NoCredentialsError):
        LedgeredWriter(aws, led).adopt_reused([{**model, "action": "none"}])
    assert led.records() == before and _statuses(led, model) == ["intent"]


def test_a_recreate_that_cant_reach_aws_is_raised_and_keeps_its_intent(gpubox_home):
    """create_fresh over an IC that delete() saw go writes its intent before the call. Not reaching AWS (no
    credentials: a BotoCoreError, not a refusal) is raised as it is, and create never records that intent deleted,
    so the IC still reads as possibly on its way and `down` looks for it. (create_fresh's retry of "already exists"
    only, and its raising any other refusal at once, need real refusals: tests/integration/aws/test_t2_apply_paths.py.)"""
    aws, ic = _offline(), _requests()["inference-component"]
    led = _ledger()
    for kind in ("intent", "created", "deleted"):  # the old IC, which delete() saw go
        led.append(kind, resource_kind=ic["kind"], name=ic["name"])
    with pytest.raises(NoCredentialsError):
        LedgeredWriter(aws, led).create_fresh(ic)
    assert _statuses(led, ic) == ["intent", "created", "deleted", "intent"]
    assert [r.name for r in led.replay().live()] == [ic["name"]]


def test_a_recreated_ic_never_adopts_its_old_namesake():
    """The errors are built directly (botocore's own class, no boto3 call and no stub), the way botocore raises them."""
    taken = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "Cannot create already existing inference component."}},
        "CreateInferenceComponent",
    )
    other = ClientError(
        {"Error": {"Code": "ValidationException", "Message": "not enough memory available"}}, "CreateInferenceComponent"
    )
    assert adopts(taken, fresh=False)  # a resumed apply: the ledger's intent made it, so it's kept
    assert not adopts(taken, fresh=True)  # right after gpubox deleted it: the old IC may still hold the name
    assert not adopts(other, fresh=False)


def test_a_refused_create_is_a_4xx_that_never_went_through():
    """Final review item 2(a): a create refused with a 4xx (a ValidationException, AccessDenied, a limit) never went
    through, so once Describe says "not found" create() records `deleted` for its intent; a 5xx or no status (a
    timeout) may have gone through, and stays an intent. The errors are built as botocore raises them (no call)."""

    def err(status: int | None) -> ClientError:
        meta = {} if status is None else {"ResponseMetadata": {"HTTPStatusCode": status}}
        return ClientError({"Error": {"Code": "ValidationException", "Message": "nope"}, **meta}, "CreateX")

    assert refused(err(400)) and refused(err(403)) and refused(err(429))
    assert not refused(err(500)) and not refused(err(503)) and not refused(err(None))


def recorded(name: str, op: str) -> ClientError:
    """A refusal M0 recorded, rebuilt as botocore raises it (pure input: no boto3 call and no stub)."""
    text = json.loads((M0 / name).read_text())["error"]
    return ClientError({"Error": {"Code": "ValidationException", "Message": text.split("operation: ", 1)[1]}}, op)


def test_busy_refusals_are_retried_until_the_deadline():
    """The one busy-retry helper (LedgeredWriter.delete here, stop and start in Task 10): an IC that is Updating refuses calls
    until it settles (M0 (g) and (h) attempt 4). Only those refusals are retried, and only until the deadline."""
    updating = recorded("h-attempt4.json", "UpdateInferenceComponentRuntimeConfig")
    assert busy(updating) and busy(recorded("g-attempt1.json", "UpdateInferenceComponent"))
    denied = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "not authorized"}}, "DeleteInferenceComponent"
    )
    assert not busy(denied)

    calls = []

    def settles_on_the_third_try():
        calls.append(1)
        if len(calls) < 3:
            raise updating
        return "done"

    assert retry_busy(settles_on_the_third_try, deadline=time.monotonic() + 60, poll_s=0) == "done" and len(calls) == 3

    def refuses(e):
        def attempt():
            calls.append(1)
            raise e

        return attempt

    calls.clear()
    with pytest.raises(ClientError) as raised:
        retry_busy(refuses(denied), deadline=time.monotonic() + 60, poll_s=0)
    assert raised.value is denied and len(calls) == 1  # any other refusal: at once, no retry
    calls.clear()
    with pytest.raises(ClientError) as raised:
        retry_busy(refuses(updating), deadline=time.monotonic() - 1, poll_s=0)
    assert raised.value is updating and len(calls) == 1  # still busy past the deadline: raised


def test_a_delete_denied_on_a_resource_made_moments_ago_is_retried_and_nothing_else_is(gpubox_home):
    """T2 (2026-10-13): DeleteEndpointConfig on a config made seconds before was refused AccessDenied, since the
    deletes are allowed on the gpubox:app tag, which IAM may not see on a new resource yet. Such a denial is retried
    until the window after its `created` passes, then raised as it is (a real permission gap still shows as
    AccessDenied); any other refusal, and a denial on an older resource or one gpubox never recorded, at once. The
    errors are built as botocore raises them (no boto3 call, no stub); the ledger is a real one."""
    from gpubox.events import now_ts
    from gpubox.targets.sagemaker.writer import NEW_DENIED_S, created_ago, new_denial, retry_new_denied

    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no policy allows"}}, "Delete")
    invalid = ClientError({"Error": {"Code": "ValidationException", "Message": "nope"}}, "Delete")
    assert new_denial(denied, 3.0) and new_denial(denied, NEW_DENIED_S - 1)
    assert not new_denial(denied, NEW_DENIED_S) and not new_denial(denied, None) and not new_denial(invalid, 3.0)
    ledger = Ledger(state.ledger_path(DEP))
    ledger.append(
        "header", deployment=DEP, target="sagemaker", account="1" * 12, region="us-east-1", plan_hash="0" * 64
    )
    kind, name = "endpoint-config", f"gpubox-{DEP}-0a1b2c3d"
    assert created_ago(ledger, kind, name) is None
    ledger.append("intent", resource_kind=kind, name=name)
    ledger.append("created", resource_kind=kind, name=name)
    assert 0 <= (created_ago(ledger, kind, name) or -1) < 5

    def refused_until(n: int, err: ClientError):
        calls: list[int] = []

        def attempt() -> str:
            calls.append(1)
            if len(calls) < n:
                raise err
            return "deleted"

        return attempt, calls

    attempt, calls = refused_until(3, denied)
    assert retry_new_denied(attempt, ledger, kind, name, poll_s=0) == "deleted" and len(calls) == 3
    attempt, calls = refused_until(3, invalid)
    with pytest.raises(ClientError):
        retry_new_denied(attempt, ledger, kind, name, poll_s=0)
    assert len(calls) == 1  # not a denial: at once
    attempt, calls = refused_until(3, denied)
    with pytest.raises(ClientError):
        retry_new_denied(attempt, ledger, "model", f"gpubox-{DEP}-1b2c3d4e", poll_s=0)
    assert len(calls) == 1  # never recorded created: a real gap
    # Retried every poll, then raised once the window would pass before the next try. A clock that moves only when
    # the retry sleeps makes it exact: no real time passes, so no load can close the window early.
    clock = [time.time()]

    def sleep(s: float) -> None:
        clock[0] += s

    attempt, calls = refused_until(99, denied)
    with pytest.raises(ClientError):
        retry_new_denied(attempt, ledger, kind, name, poll_s=10, now=lambda: clock[0], sleep=sleep)
    assert len(calls) == NEW_DENIED_S // 10  # tries at 0, 10, ... 110 s after the create; the next would be past it
    old = f"gpubox-{DEP}-2c3d4e5f"
    ledger.append("intent", resource_kind=kind, name=old)
    rec = {"v": 1, "kind": "created", "ts": now_ts(datetime_ago(NEW_DENIED_S + 1)), "resource_kind": kind, "name": old}
    with ledger.path.open("a") as f:  # a `created` from minutes ago, as an earlier run wrote it
        f.write(json.dumps(rec) + "\n")
    attempt, calls = refused_until(3, denied)
    with pytest.raises(ClientError):
        retry_new_denied(attempt, ledger, kind, old, poll_s=0)
    assert len(calls) == 1


def datetime_ago(seconds: float):
    from datetime import datetime, timedelta, timezone

    return datetime.now(timezone.utc) - timedelta(seconds=seconds)


def test_an_adopted_resource_is_aged_from_the_killed_runs_intent(gpubox_home):
    """N-1: a resumed apply records `created` when it adopts what a killed run made (adopt, or create's "already
    exists" on a resume). The adoption isn't the creation, but the killed run's `intent` came before its create call,
    so the age is taken from that intent: never less than the resource's own. A fresh adoption keeps the retry for a
    new resource's tags (a down right after a resumed deploy); an old one is raised at once."""
    from gpubox.events import now_ts
    from gpubox.targets.sagemaker.writer import NEW_DENIED_S, LedgeredWriter, created_ago, retry_new_denied

    ledger = Ledger(state.ledger_path(DEP))
    ledger.append(
        "header", deployment=DEP, target="sagemaker", account="1" * 12, region="us-east-1", plan_hash="0" * 64
    )
    kind, name = "endpoint-config", f"gpubox-{DEP}-0a1b2c3d"
    req = {"kind": kind, "name": name, "action": "none"}
    ledger.append("intent", resource_kind=kind, name=name)
    LedgeredWriter(None, ledger).adopt(
        req, {"EndpointConfigArn": "arn:aws:sagemaker:us-east-1:111111111111:endpoint-config/x"}
    )
    last = ledger.records()[-1]
    assert (last["kind"], last.get("adopted")) == ("created", True)
    assert 0 <= (created_ago(ledger, kind, name) or -1) < 5  # its intent was just now
    denied = ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no policy allows"}}, "Delete")
    tries: list[int] = []

    def refused_twice() -> str:
        tries.append(1)
        if len(tries) < 3:
            raise denied
        return "deleted"

    assert retry_new_denied(refused_twice, ledger, kind, name, poll_s=0) == "deleted" and len(tries) == 3
    old = f"gpubox-{DEP}-1b2c3d4e"  # a killed run's intent from minutes ago, adopted now
    rec = {"v": 1, "kind": "intent", "ts": now_ts(datetime_ago(NEW_DENIED_S + 60)), "resource_kind": kind, "name": old}
    with ledger.path.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    LedgeredWriter(None, ledger).adopt(
        {**req, "name": old},
        {"EndpointConfigArn": "arn:aws:sagemaker:us-east-1:111111111111:endpoint-config/y"},
    )
    assert (created_ago(ledger, kind, old) or 0) >= NEW_DENIED_S + 60
    tries.clear()
    with pytest.raises(ClientError):
        retry_new_denied(refused_twice, ledger, kind, old, poll_s=0)
    assert len(tries) == 1  # old: a real gap, raised at once
    ledger.append("deleted", resource_kind=kind, name=name)
    ledger.append("intent", resource_kind=kind, name=name)
    ledger.append("created", resource_kind=kind, name=name)  # this run's own create
    assert 0 <= (created_ago(ledger, kind, name) or -1) < 5
    lone = f"gpubox-{DEP}-2c3d4e5f"  # a hand-edited ledger: an adoption with no intent before it has no age
    with ledger.path.open("a") as f:
        f.write(
            json.dumps(
                {"v": 1, "kind": "created", "ts": now_ts(), "resource_kind": kind, "name": lone, "adopted": True}
            )
            + "\n"
        )
    assert created_ago(ledger, kind, lone) is None
    from gpubox.targets.sagemaker.apply import failure_text

    assert "no policy allows" in failure_text(denied)  # a ClientError is classed first (from_client_error)
