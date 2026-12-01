"""The real ~/.gpubox is never a test's (controller, 2026-10-13: a P6 broker render landed in the real
~/.gpubox/state/deployments/<id>/events.ndjson during a round-3 test run). For a session of unit and integration/local
tests only, tests/conftest.py points HOME at a session temp dir before the first test, so a test without its own HOME
(gpubox_home), a child started from it, and any thread that outlives its test (gpubox_home's HOME is put back when
the test ends) all land there. The real home is recorded at import, before that, and the session fails if anything
under its .gpubox changed."""

import os
import secrets
import subprocess
import sys
from pathlib import Path

import pytest

from tests import conftest

REPO = Path(__file__).resolve().parents[2]


def test_a_test_without_a_home_of_its_own_runs_under_the_session_s():
    assert conftest.REAL_HOME.is_absolute()
    home = Path(os.environ["HOME"])
    assert home != conftest.REAL_HOME and home.name.startswith("session-home"), home
    assert Path.home() == home


def test_a_child_started_without_a_home_of_its_own_gets_the_session_s():
    out = subprocess.run(
        [sys.executable, "-c", "import pathlib; print(pathlib.Path.home())"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    ).stdout.strip()
    assert out == os.environ["HOME"] and Path(out) != conftest.REAL_HOME


def test_gpubox_home_still_gives_a_test_its_own_and_puts_the_session_s_back(gpubox_home, monkeypatch):
    assert Path.home() == gpubox_home
    monkeypatch.undo()  # what the test's teardown does: HOME goes back to the session's, never the real one
    assert Path.home() != conftest.REAL_HOME and Path.home().name.startswith("session-home")


def test_the_check_names_what_changed_under_the_real_gpubox(tmp_path):
    """The session-end check itself, on a stand-in tree: a new file, a changed one and a removed one are each named."""
    root = tmp_path / ".gpubox"
    (root / "state").mkdir(parents=True)
    (root / "state" / "kept").write_text("a")
    (root / "state" / "changed").write_text("a")
    (root / "state" / "gone").write_text("a")
    before = conftest.snapshot(root)
    (root / "state" / "changed").write_text("bb")
    (root / "state" / "gone").unlink()
    (root / "state" / "new").write_text("c")
    found = conftest.changes(before, conftest.snapshot(root))
    assert set(found) - {f"changed: {root / 'state'}"} == {  # the folder's own times may share a clock tick
        f"changed: {root / 'state' / 'changed'}",
        f"created: {root / 'state' / 'new'}",
        f"removed: {root / 'state' / 'gone'}",
    }, found
    assert conftest.changes(conftest.snapshot(tmp_path / "none"), conftest.snapshot(tmp_path / "none")) == []


# A real collection (collect-only: nothing runs, so no cluster, container or AWS call) of a tier, with a plugin that
# prints the session's guard verdict (tests/conftest.py pytest_collection_finish) once conftest has decided it.
PROBE = """
import sys, pytest

class Probe:
    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session):
        from tests import conftest
        import os
        print("guarded:", session.config.stash.get(conftest._GUARDED, None), len(session.items))
        print("profiles:", [os.environ.get(k) for k in conftest.SHELL_PROFILES])

sys.exit(pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", *sys.argv[1:]], plugins=[Probe()]))
"""


@pytest.mark.parametrize(
    ("args", "guarded"),
    [
        (["tests/integration/k3d"], True),
        (["-m", "container", "tests/integration/containers"], True),
        (["-m", "not aws and not network", "tests/integration/aws", "tests/spike"], True),  # the tooling self-tests
        (
            ["tests/integration/aws/test_t2_expectations.py", "tests/integration/aws/test_t2_plan.py"],
            False,
        ),  # tooling + aws
    ],
)
def test_every_session_without_an_aws_test_is_guarded(args, guarded):
    """Trial fixes (d), 2026-10-23: the guard used to leave a whole session unguarded for one network test, so a unit
    test without its own HOME, run beside the containers tier, wrote the real ~/.gpubox. Now only an aws test
    keeps the real HOME; the containers, k3d and hub tiers and the tooling self-tests run under the session's."""
    r = probe(args)
    verdict = next((line.split() for line in r.stdout.splitlines() if line.startswith("guarded:")), None)
    assert r.returncode == 0 and verdict is not None, r.stdout[-3000:] + r.stderr[-3000:]
    assert verdict[1] == str(guarded) and int(verdict[2]) > 0, verdict


def test_a_gpubox_write_never_reaches_the_real_home():
    """Whatever the session: the session's HOME when it is guarded, else this test's own (offline_home)."""
    from gpubox import state
    from tests.harness.helpers import seed_training

    dep = f"tune-{secrets.token_hex(3)}"
    seed_training(dep, jobs=[])  # the index entry and a training ledger, as the stray tune-0a1b2c record had
    assert state.ledger_path(dep).is_file() and not state.ledger_path(dep).is_relative_to(conftest.REAL_HOME)


def test_a_unit_test_beside_an_aws_test_still_writes_only_into_a_temp_home(tmp_path):
    """A session that mixes a unit test with an aws test keeps the real HOME for the aws one (unguarded), and the unit
    test still writes into a temp HOME. The child's "real" HOME is `tmp_path`, and GPUBOX_T2 is off, so the aws test
    skips before any AWS call, and nothing could reach your own ~/.gpubox even if the guard failed."""
    real = tmp_path / "real"
    real.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("COVERAGE_")}
    env |= {"HOME": str(real), "GPUBOX_T2": "0", "GPUBOX_SPIKE": "0"}  # the shell's values beat .env's
    tests = [
        "tests/unit/test_home_guard.py::test_a_gpubox_write_never_reaches_the_real_home",
        "tests/integration/aws/test_t2_plan.py::test_plan_is_read_only_and_prices_the_hero",
    ]
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", *tests],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    assert r.returncode == 0 and "1 passed, 1 skipped" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    assert not (real / ".gpubox").exists()


@pytest.mark.parametrize("tier", ["tests/integration/k3d", "tests/integration/aws/test_t2_plan.py", "tests/unit"])
def test_no_tier_sees_the_shell_s_aws_profile(tier):
    """2026-11-16: the shell's AWS_PROFILE (the person's own, as `aws.profile` in their ~/.gpubox names it) reached
    the k3d tier, which keeps the shell's AWS settings, and every plan there failed no-profile. No tier sees it."""
    r = probe([tier], {"AWS_PROFILE": "gpubox-shell-profile", "AWS_DEFAULT_PROFILE": "gpubox-shell-profile"})
    assert r.returncode == 0 and "profiles: [None, None]" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]


def probe(args: list[str], extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("COVERAGE_")} | (extra or {})
    return subprocess.run(
        [sys.executable, "-c", PROBE, *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        stdin=subprocess.DEVNULL,
        check=False,
    )
