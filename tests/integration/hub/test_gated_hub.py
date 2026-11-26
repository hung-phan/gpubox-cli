"""M2b on the real Hugging Face Hub: a gated or private repo reads with the person's own login, as huggingface_hub
finds it, and every entry that reads the Hub (detect: init, train init, plan and recommend) refuses one the login
can't read, before it writes anything, with the fix that sends the person to their browser and to `hf auth login`
(W1, W2). Every read runs in a child with exactly the login the test gives it (tests/integration/hub/login.py). No
assert has a child's raw output as an operand (pytest prints it): each binds the redacted text first."""

import json

import pytest

from gpubox import state
from gpubox.detect.hub import PRIVATE_FIX
from gpubox.errors import redact
from gpubox.ship.weights import RELOGIN_FIX
from tests.integration.hub.login import (
    GATED,
    MANUAL,
    PRIVATE,
    STAGED,
    TOKEN,
    cli,
    detect_as,
    flat,
    needs_private,
    needs_token,
    stage_as,
)

pytestmark = pytest.mark.network


def test_a_gated_repo_without_a_login_is_refused_with_the_browser_and_login_fix(tmp_path):
    err = detect_as(tmp_path, *GATED)
    assert (err["class"], err["code"]) == ("preflight", "gated-repo"), err
    assert err["cause"] == f"{GATED[0]} is gated, and your Hugging Face login on this machine can't read it"
    assert err["fix"].startswith(
        f"request access on https://huggingface.co/{GATED[0]} in your browser (access comes as soon as you accept "
        "its terms), then log in on this machine as that user with `hf auth login`"
    ), err["fix"]


def test_a_manually_approved_repo_says_its_owner_decides(tmp_path):
    err = detect_as(tmp_path, *MANUAL)
    assert (
        err["code"] == "gated-repo" and "(its owner approves each request by hand, which can take days)" in err["fix"]
    )


@needs_token
def test_a_gated_repo_reads_with_the_login(tmp_path):
    got = detect_as(tmp_path, *GATED, token=TOKEN)
    assert got == {"sha": GATED[1], "gated": True, "approval": "auto", "private": False, "licence": "mit"}, got


@needs_token
def test_every_read_checks_the_login_again(tmp_path):
    """D2: one HF_HOME, read with the login and then without it. The second read refuses, whatever the Hub cache
    kept from the first."""
    got = detect_as(tmp_path, *GATED, token=TOKEN)
    assert got["gated"] is True, got
    err = detect_as(tmp_path, *GATED)
    assert err["code"] == "gated-repo", err


@needs_private
def test_a_private_repo_reads_with_the_login_and_is_not_found_without_it(tmp_path):
    got = detect_as(tmp_path, PRIVATE, "main", token=TOKEN)
    assert (got["private"], got["gated"], got["approval"]) == (True, False, ""), got
    err = detect_as(tmp_path, PRIVATE, "main")
    assert err["code"] == "model-not-found" and err["fix"] == f"check the model ID; {PRIVATE_FIX}", err


def test_a_token_the_hub_does_not_know_reads_as_no_login_and_is_never_printed(gpubox_home, tmp_path):
    """W10: the Hub answers a gated auth-check with an unknown token as it answers none (401 GatedRepo, measured
    2026-10-20), so an expired login gets the same fix. The token is in no output."""
    fake = "hf_" + "Zq9" * 12  # no one's token
    r = cli(gpubox_home, tmp_path, "init", GATED[0], "--dir", str(tmp_path / "app"), token=fake)
    rc, said, leaked = r.returncode, redact(r.stderr), fake in r.stdout + r.stderr
    assert rc == 10 and "preflight/gated-repo:" in said, said
    assert not leaked


def test_init_and_train_init_without_access_refuse_and_write_nothing(gpubox_home, tmp_path):
    """W2: init reads the Hub as plan does, so a gated repo the login can't read stops it before anything is written
    (it warned before M2b, then wrote a gated chat model's task as completion)."""
    d = tmp_path / "app"
    for args in (("init", MANUAL[0]), ("train", "init", MANUAL[0])):
        r = cli(gpubox_home, tmp_path, *args, "--dir", str(d), "--json")
        rc, said = r.returncode, redact(r.stdout + r.stderr)
        assert rc == 10, (args, said)
        code = json.loads(r.stdout.splitlines()[-1])["error"]["code"]
        assert code == "gated-repo", (args, said)
    assert not d.exists() and state.load_index()["deployments"] == {}
    text = flat(redact(cli(gpubox_home, tmp_path, "init", MANUAL[0], "--dir", str(d)).stderr))
    assert text.startswith(
        f"preflight/gated-repo: {MANUAL[0]} is gated, and your Hugging Face login on this machine can't read it fix: "
        f"request access on https://huggingface.co/{MANUAL[0]} in your browser (its owner approves each request by hand"
    ), text


@needs_token
def test_with_the_login_every_entry_reads_a_gated_repo_and_without_it_each_refuses(gpubox_home, tmp_path):
    """W1, W3 and Q8: init writes the app with no gated-repo warning; plan goes on to its next check, the unwritten
    skeleton (app-not-written, before any AWS call), so the old refusal is gone; recommend reads it and ranks; train
    init pins the base. Without the login, plan and recommend of the same app each refuse: every Hub read checks."""
    d = tmp_path / "app"
    init = cli(gpubox_home, tmp_path, "init", GATED[0], "--dir", str(d), "--json", token=TOKEN)
    rc, said = init.returncode, redact(init.stdout + init.stderr)
    assert rc == 0, said
    doc = json.loads(init.stdout)
    gated, codes = doc["gated"], [w["code"] for w in doc["warnings"]]
    assert gated is True and "gated-repo" not in codes, said
    plan = cli(gpubox_home, tmp_path, "plan", "--dir", str(d), "--json", token=TOKEN)
    code, said = json.loads(plan.stdout)["error"]["code"], redact(plan.stdout + plan.stderr)
    assert code == "app-not-written", said
    rec = cli(gpubox_home, tmp_path, "recommend", "--dir", str(d), "--json", token=TOKEN)
    rc, said = rec.returncode, redact(rec.stdout + rec.stderr)
    assert rc == 0, said
    rows = json.loads(rec.stdout)["rows"]
    assert rows, said
    for args in (("plan",), ("recommend",)):
        refused = cli(gpubox_home, tmp_path, *args, "--dir", str(d), "--json")
        code, said = json.loads(refused.stdout)["error"]["code"], redact(refused.stdout + refused.stderr)
        assert code == "gated-repo", (args, said)
    run = cli(gpubox_home, tmp_path, "train", "init", GATED[0], "--dir", str(tmp_path / "run"), "--json", token=TOKEN)
    rc, said = run.returncode, redact(run.stdout + run.stderr)
    assert rc == 0, said
    gated = json.loads(run.stdout.splitlines()[-1])["gated"]
    assert gated is True, said


def test_staging_without_the_login_is_a_named_refusal_not_a_retry(gpubox_home, tmp_path):
    *_, refused = stage_as(gpubox_home, tmp_path, *GATED)  # LICENSE is open in the gated repo: it comes first
    got = (refused["class"], refused["code"], refused["fix"])
    assert got == ("ship", "gated-repo", RELOGIN_FIX), redact(json.dumps(refused))
    assert not list((gpubox_home / ".gpubox" / "staging").glob("run-*"))  # the run went with the refusal


@needs_token
def test_staging_downloads_a_gated_repo_with_the_login_and_checks_each_oid(gpubox_home, tmp_path):
    staged = stage_as(gpubox_home, tmp_path, *GATED, token=TOKEN)
    same, said = staged == STAGED, redact(json.dumps(staged))
    assert same, said
    assert not list((gpubox_home / ".gpubox" / "staging").glob("run-*"))
