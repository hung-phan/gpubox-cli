"""M2b's deploy path for a gated or private repo on the real Hub, with the RecordsTarget stand-in for AWS
(tests/harness/stand_in.py: its plan names the real bundle, and its apply writes gpubox's records over a folder of local
files). The plan records the repo's access and licence and shows them (D2), and no token value reaches any file or
output (D1). Each gpubox runs in a child with exactly the login the test gives it (tests/integration/hub/login.py). No
assert has a child's raw output as an operand (pytest prints it): each binds the redacted text first."""

import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from gpubox import state
from gpubox.errors import redact
from gpubox.events import validate_doc
from gpubox.ship.bundle import build
from tests.harness.helpers import NO_AWS, RECORDS_CHILD, leaks
from tests.harness.stand_in import LocalCloud
from tests.integration.hub.login import (
    GATED,
    HF_LOGIN,
    PRIVATE,
    STAGED,
    TOKEN,
    cli,
    flat,
    hub_env,
    needs_private,
    needs_token,
    stage_as,
)
from tests.integration.local.test_approve import YES, _approve_on_pty

pytestmark = pytest.mark.network

ACCESS = {"gated": "auto", "private": False, "licence": "mit"}
LINE = (
    "gated (auto approval), licence mit; your Hugging Face login can read it, and its weights go to this account's "
    "bucket"
)


@needs_token
def test_a_gated_plan_records_and_shows_its_access(gpubox_home, tmp_path):
    """W5: plan --json carries hub_access, and gpubox plan prints the access line. Without the login the same plan is
    gated-repo (W3)."""
    cloud, d = tmp_path / "cloud", tmp_path / "app"
    init = cli(gpubox_home, tmp_path, "init", GATED[0], "--dir", str(d), "--json", token=TOKEN, cloud=cloud)
    rc, said = init.returncode, redact(init.stdout + init.stderr)
    assert rc == 0, said
    js = cli(gpubox_home, tmp_path, "plan", "--dir", str(d), "--json", token=TOKEN, cloud=cloud)
    rc, said = js.returncode, redact(js.stdout)[-2000:] + redact(js.stderr)[-2000:]
    assert rc == 0, said
    doc = json.loads(redact(js.stdout))
    validate_doc("plan", doc)
    access = doc["hub_access"]
    assert access == ACCESS, said
    said = flat(redact(cli(gpubox_home, tmp_path, "plan", "--dir", str(d), token=TOKEN, cloud=cloud).stdout))
    assert f"access: {LINE}" in said, said
    refused = cli(gpubox_home, tmp_path, "plan", "--dir", str(d), "--json", cloud=cloud)
    code, said = json.loads(refused.stdout)["error"]["code"], redact(refused.stdout + refused.stderr)
    assert code == "gated-repo", said


@needs_private
def test_a_private_plan_records_that_it_is_private(gpubox_home, tmp_path):
    cloud, d = tmp_path / "cloud", tmp_path / "app"
    init = cli(gpubox_home, tmp_path, "init", PRIVATE, "--dir", str(d), "--json", token=TOKEN, cloud=cloud)
    rc, said = init.returncode, redact(init.stdout + init.stderr)
    assert rc == 0, said
    js = cli(gpubox_home, tmp_path, "plan", "--dir", str(d), "--json", token=TOKEN, cloud=cloud)
    said = redact(js.stdout)[-2000:] + redact(js.stderr)[-2000:]
    access = json.loads(redact(js.stdout))["hub_access"]
    got = (access["gated"], access["private"])
    assert got == (None, True), said


def read_all(root: Path) -> dict[str, bytes]:
    """Every regular file under `root`, by its resolved path. Each is a test's small record; a big one fails the test
    unread."""
    paths = [p for p in root.rglob("*") if p.is_file() and not p.is_symlink()]
    big = [str(p) for p in paths if p.stat().st_size > 16 << 20]
    assert not big, big
    return {str(p.resolve()): p.read_bytes() for p in paths}


def unpacked(data: bytes) -> dict[str, bytes]:
    """The code bundle's files, by name: the bundle the plan's request names and the apply uploads."""
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar.getmembers():
            f = tar.extractfile(m) if m.isfile() else None
            if f is not None:
                out[f"bundle:{m.name}"] = f.read()
    return out


def approver_env(tmp: Path, token: str = "") -> dict[str, str]:
    """What _approve_on_pty adds to this process's environment: hub_env's login and AWS files only."""
    return {k: v for k, v in hub_env(tmp, token).items() if k.startswith(("HF_", "AWS_"))}


def no_login_here(monkeypatch) -> None:
    """The approve child starts from this process's environment: no login, no AWS and no test login (GPUBOX_TEST_HF_*)
    in it, so approver_env's is the only one it has."""
    for k in (*HF_LOGIN, *NO_AWS, *(k for k in os.environ if k.startswith("GPUBOX_TEST_HF_"))):
        monkeypatch.delenv(k, raising=False)


def filed(home: Path, tmp: Path, cloud: Path, d: Path, outputs: list[str]) -> str:
    """init, plan and a filed deploy of GATED with the token, as an agent runs them; each output kept. The deployment."""
    (home / ".gpubox").mkdir(exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    dep = ""
    for args, want in ((("init", GATED[0]), 0), (("plan",), 0), (("deploy",), 3)):  # deploy files it: exit 3
        r = cli(home, tmp, *args, "--dir", str(d), "--json", token=TOKEN, cloud=cloud)
        outputs.append(r.stdout + r.stderr)
        rc, said = r.returncode, redact(r.stdout)[-2000:] + redact(r.stderr)[-2000:]
        assert rc == want, (args, said)
        if args[0] == "init":
            dep = json.loads(r.stdout)["deployment"]
        if args[0] == "plan":
            access = json.loads(redact(r.stdout))["hub_access"]
            assert access == ACCESS, said  # the token was in use: no plan reads GATED without it
    return dep


@needs_token
def test_no_token_value_reaches_any_file_or_output_of_a_gated_deploy(gpubox_home, tmp_path, monkeypatch):
    """D1: gpubox never stores, passes or logs a token. After a gated repo's whole deploy, every file under HOME (all
    of ~/.gpubox: the pending plan, the events, plan.json, the ledger, the index, staging), the app dir, the cloud, the
    bundle's files and every output of every step are read, and none holds the token. Not read: the AWS request bodies
    and the S3 manifest, which the RecordsTarget stand-in replaces; tests/unit/test_no_token_in_product_code.py holds
    that gpubox reads and passes no token to build them."""
    no_login_here(monkeypatch)
    cloud, d, outputs = tmp_path / "cloud", tmp_path / "app", []
    dep = filed(gpubox_home, tmp_path, cloud, d, outputs)
    [pending] = sorted(state.pending_dir(dep).glob("*.json"))
    before = read_all(gpubox_home)  # the pending plan: approve uses it up
    rc, out = _approve_on_pty(
        gpubox_home, [YES], str(cloud), "approve", "--json", module=RECORDS_CHILD, env=approver_env(tmp_path, TOKEN)
    )
    outputs.append(out)
    said = flat(redact(out))
    assert rc == 0, said[-2000:]
    assert f"access: {LINE}" in said, said[-2000:]  # the card the person approved
    staged = stage_as(gpubox_home, tmp_path, *GATED, token=TOKEN)
    same, said = staged == STAGED, redact(json.dumps(staged))
    assert same, said
    after = read_all(gpubox_home) | read_all(d) | read_all(cloud) | unpacked(build(d / "app").data)
    read = {*before, *after}
    records = (pending, state.events_path(dep), state.ledger_path(dep), state.plan_path(dep))
    unread = [str(p) for p in records if str(Path(p).resolve()) not in read]
    assert unread == []  # the scan read the records it must
    seen = after | {f"output of step {i}": o.encode() for i, o in enumerate(outputs)}
    found = leaks(before, TOKEN) + leaks(seen, TOKEN)
    assert found == [], "a token value is in these (place, byte offset)"


@needs_token
def test_an_approval_without_the_login_refuses_before_any_write(gpubox_home, tmp_path, monkeypatch):
    """W1 and Review Focus 2: the person approves in a terminal with no Hugging Face login. gpubox approve renders the
    plan again, which reads the Hub with that terminal's login, so it refuses gated-repo and nothing is applied."""
    no_login_here(monkeypatch)
    cloud, d = tmp_path / "cloud", tmp_path / "app"
    filed(gpubox_home, tmp_path, cloud, d, [])
    rc, out = _approve_on_pty(
        gpubox_home,
        [YES],
        str(cloud),
        "approve",
        "--json",
        module=RECORDS_CHILD,
        env=approver_env(tmp_path / "terminal"),
    )
    said = redact(out)
    assert rc != 0 and "gated-repo" in said, said[-2000:]
    assert LocalCloud(cloud).live() == set()  # no resource made
