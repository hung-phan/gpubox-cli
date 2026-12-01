"""T2: the CLI's plain-text output (no --json) against the real test account: plan, status, logs and both bootstrap
commands, as a human reads them. Every call is read-only, except the logs test, which writes one log line into a
gpubox-named, test-tagged log group it creates (as an endpoint's container would). Each test with a deployment ID
(plan, status, logs) reaps it in `finally` and fails if anything is left.
Cost: $0 (no endpoint; the log group holds one line for a few seconds)."""

import json
import re
import secrets
import time
from datetime import datetime, timezone

import pytest

from gpubox import state
from gpubox.card import lines as card_text
from gpubox.card.lines import EngineCard
from gpubox.events import now_ts
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker.aws import TEMPLATE_VERSION
from gpubox.targets.sagemaker.bootstrap import render_text
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from gpubox.targets.sagemaker.render import ResourceNames
from tests.integration.aws import t2 as harness

PRICE = {"usd": 0.204, "source": "static us-east-1 rate", "as_of": "2026-10-11"}  # ml.c6i.xlarge (test_t2_plan)


def listed_lines(doc: dict) -> list[str]:
    """The indented lines `gpubox plan` prints for the plan --json gave as `doc`: the engine lines first (task, engine,
    routes...: EngineCard.lines, the card's engine section; interfaces doc, "The engine lines"), then a line per
    resource with its note (card_text.row_note: a log group's retention, say). This test's check, and its offline twin's (test_t2_expectations), which runs it on lifecycle._plan_lines with
    no AWS call."""
    return [f"  {x}" for x in EngineCard.of(doc).lines()] + [
        f"  {x['action']:<7} {x['kind']:<24} {x['name']}{card_text.row_note(x)}" for x in doc["resources"]
    ]


def _recorded(dep: str) -> None:
    """The local record a hero deploy leaves (the index entry, the ledger header and the deploy's plan.json, written
    the way apply writes them), for a deployment whose AWS resources are gone, or were never made: status and logs
    read from the ledger's account and region, and AWS has nothing under its gpubox-<id> names."""
    state.put_deployment(
        dep,
        {
            "target": "sagemaker",
            "app": f"test-{dep}",
            "state": "serving",
            "app_dir": "",
            "account": harness.ACCOUNT,
            "region": harness.REGION,
            "created_at": now_ts(),
        },
    )
    Ledger(state.ledger_path(dep)).append(
        "header",
        deployment=dep,
        target="sagemaker",
        account=harness.ACCOUNT,
        region=harness.REGION,
        plan_hash="0" * 64,
        command="deploy",
    )
    state.atomic_write_json(
        state.plan_path(dep),
        {
            "command": "deploy",
            "model": harness.HERO,
            "revision": "f" * 40,
            "template": "gliner2",
            "instance_type": "ml.c6i.xlarge",
            "price_per_hour": PRICE,
            "requests": [],
        },
    )


@pytest.mark.aws
@pytest.mark.aws_exclusive(
    reason=(
        "compares two plans whose weights and bundle actions follow whether the shared hero blobs are staged, which "
        "another test's stage or down changes between them"
    ),
)
def test_plan_prints_the_hero_plan_as_text(t2):
    """`gpubox plan` without --json: the plan line, the engine lines (the task first) and a line per resource (the same
    ones --json gives), the idle tail, and nothing created."""
    dep, app_dir = t2.init_hero()
    try:
        as_json = t2.cli("plan", "--dir", str(app_dir), "--json")
        assert as_json.returncode == 0, as_json.stderr.decode()
        doc = json.loads(as_json.stdout)
        r = t2.cli("plan", "--dir", str(app_dir))
        assert r.returncode == 0, r.stderr.decode()
        out = r.stdout.decode().splitlines()
        heads = [x for x in out if x.startswith("plan ")]
        assert len(heads) == 1, out
        head = rf"plan [0-9a-f]{{12}} for {dep} \(sagemaker, deploy\): ml\.c6i\.xlarge, \$0\.204/h"
        assert re.fullmatch(head, heads[0]), heads[0]
        listed = [x for x in out if x.startswith("  ")]
        assert listed == listed_lines(doc), out
        # counted from when the deploy is done (human, 2026-10-17: a serving deploy holds its copy until then)
        assert (
            f"idle tail: with no calls, billing stops {IDLE_TAIL_CPU['to_zero_instances_s'] / 60:.0f} min after the "
            f"deploy is done (the copy goes at {IDLE_TAIL_CPU['to_zero_copies_s'] / 60:.0f} min, then its instance)"
        ) in out, out
        # I5: the smoke request as its summary (plan --json has no body either), the same line as the consent card's
        assert "body_base64" not in doc["smoke"] and card_text.smoke_line(doc) in out, out
        assert not state.ledger_path(dep).exists()  # plan never writes the ledger
        assert t2.leftovers(dep) == []
    finally:
        left = t2.reap(dep)  # the backstop: a regression that wrote anything can't leave it behind
    assert left == [], left


@pytest.mark.aws
def test_status_prints_copies_and_the_rate_for_a_deployment_aws_no_longer_has(t2):
    """`gpubox status` without --json, after the deployment's endpoint went away outside gpubox: the Describe calls
    find nothing, so it reads not-deployed at 0 of 0 copies, with the instance type and rate the deploy recorded, and
    the index follows."""
    dep = harness.run_id("t2-cli")
    _recorded(dep)
    try:
        r = t2.cli("status", "-d", dep)
        assert r.returncode == 0, r.stderr.decode()
        assert r.stdout.decode().splitlines() == [
            f"{dep}: not-deployed, 0 of 0 copies, 0 instances (ml.c6i.xlarge at $0.204/h)"
        ]
        entry = state.get_deployment(dep)
        assert entry is not None and entry["state"] == "not-deployed"
        assert t2.leftovers(dep) == []  # read-only: nothing made
    finally:
        left = t2.reap(dep)
    assert left == [], left


@pytest.mark.aws
def test_logs_prints_each_line_as_text(t2):
    """`gpubox logs` without --json: one line per log event, `<ts>  <source> <message>`, read as the operator role from
    the deployment's endpoint log group (the inference component's doesn't exist, and is skipped)."""
    dep = harness.run_id("t2-cli")
    _recorded(dep)
    group, stream = ResourceNames.of(dep).log_groups[0], "t2-cli/0"
    message = f"gpubox t2 cli text {secrets.token_hex(4)}"
    logs = t2.admin.client("logs")
    out: list[str] = []
    try:
        logs.create_log_group(logGroupName=group, tags={"gpubox:app": f"test-{dep}"})
        logs.put_retention_policy(logGroupName=group, retentionInDays=1)  # a backstop if the reap below fails
        logs.create_log_stream(logGroupName=group, logStreamName=stream)
        ms = int(time.time() * 1000)
        logs.put_log_events(logGroupName=group, logStreamName=stream, logEvents=[{"timestamp": ms, "message": message}])
        deadline = time.time() + 120  # CloudWatch indexes a new event within seconds
        while not out and time.time() < deadline:
            r = t2.cli("logs", "-d", dep, "--since", "10m")
            assert r.returncode == 0, r.stderr.decode()
            out = r.stdout.decode().splitlines()
            if not out:
                time.sleep(5)
        assert out == [f"{now_ts(datetime.fromtimestamp(ms / 1000, tz=timezone.utc))}  endpoint {message}"]
    finally:
        left = t2.reap(dep)
    assert left == [], left
    assert t2.standing(dep) == []


@pytest.mark.aws
def test_bootstrap_print_renders_the_commands_as_text(t2):
    """`gpubox bootstrap print` without --json: the text the document renders to, naming the caller's account."""
    as_json = t2.cli("bootstrap", "print", "--json")
    assert as_json.returncode == 0, as_json.stderr.decode()
    doc = json.loads(as_json.stdout)
    r = t2.cli("bootstrap", "print")
    assert r.returncode == 0, r.stderr.decode()
    text = r.stdout.decode()
    assert text == render_text(doc) + "\n"
    lines = text.splitlines()
    # The heading follows the account's own state, and the test account keeps its stack between sessions
    # (docs/working-rules.md), so pinning the create variant here only ever passed on a stackless account. Both
    # variants are pinned offline in tests/unit/test_bootstrap_print.py; what this run proves is the real account.
    where = f"account {harness.ACCOUNT} ({harness.REGION})"
    heads = [x for x in lines if x.startswith("# An admin runs this")]
    assert heads and all(where in x for x in heads), heads  # each names the caller's own account and region
    if doc["existing"]:  # the stack is there, so the command adds to it and the card says what it will hold
        assert f"# DeployPrincipals after it: {', '.join(doc['deploy_principals'])}" in lines
    else:
        assert f"# An admin runs this once in {where}:" in lines
    assert "--stack-name gpubox" in doc["commands"][0] and doc["commands"][0] in lines


@pytest.mark.aws
def test_bootstrap_status_prints_one_line(t2):
    r = t2.cli("bootstrap", "status")
    assert r.returncode == 0, r.stderr.decode()
    want = (
        f"stack gpubox in {harness.ACCOUNT}/{harness.REGION}: version {TEMPLATE_VERSION}, "
        f"bucket gpubox-{harness.ACCOUNT}-{harness.REGION}"
    )
    assert r.stdout.decode().splitlines() == [want]
