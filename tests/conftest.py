import contextlib
import ipaddress
import json
import os
import socket
import sys
from pathlib import Path

import pytest
from dotenv import find_dotenv, load_dotenv

# The real-AWS test configuration (GPUBOX_AWS_*, .env.example) from the git-ignored `.env`, the one place tests load
# it; the shell's own values win. Without it the real-AWS tests skip, and the offline suites (unit, integration/local)
# need none of it (tests/harness/testenv.py).
load_dotenv(find_dotenv(usecwd=True), override=False)

# The real home, read at import, before session_home moves HOME (controller, 2026-10-13: a background render reached
# the real ~/.gpubox during a test run). Its .gpubox is checked at the session's end (pytest_sessionfinish).
REAL_HOME = Path(os.path.realpath(Path.home()))
REAL_GPUBOX = REAL_HOME / ".gpubox"
# The person's own profile (their shell's AWS_PROFILE, often what `gpubox config set aws.profile` names) is never a
# test's, in any tier: the network tiers keep the shell's AWS settings (offline_tier), and with it set every k3d plan
# failed no-profile (2026-11-16). A test that needs a profile names it (GPUBOX_AWS_*, testenv).
SHELL_PROFILES = ("AWS_PROFILE", "AWS_DEFAULT_PROFILE")
for _name in SHELL_PROFILES:
    os.environ.pop(_name, None)
# The same for the region, by the same reasoning: the person's shell region is never a test's. A machine that exports
# its own (this devbox exports AWS_REGION=us-west-2) otherwise leaks it into every test that compares the two, and the
# 2026-11-19 run lost three tests to exactly that -- the keep-warm pair assert GPUBOX_AWS_REGION and AWS_REGION agree,
# and the bootstrap text names the region it prints. `make test-sglang-gpu` already set both by hand for its own run;
# this generalises that to every launch form. Only when the test region is configured: without it there is no test
# account, and the offline tiers keep the shell's AWS settings on purpose (offline_tier).
SHELL_REGIONS = ("AWS_REGION", "AWS_DEFAULT_REGION")
if _test_region := os.environ.get("GPUBOX_AWS_REGION"):
    for _name in SHELL_REGIONS:
        os.environ[_name] = _test_region
_BEFORE = pytest.StashKey[dict]()
_GUARDED = pytest.StashKey[bool]()
_WORKERS = pytest.StashKey[list]()

_XDIST_CPU_FRACTION = 0.8
TESTS = Path(__file__).resolve().parent
SUITES = {"unit": TESTS / "unit", "integration": TESTS / "integration"}  # docs/verification.md
# docs/verification.md: T1 engine containers, the k3d tier, the HyperPod tier and the stack tier
TIERS = {
    "container": TESTS / "integration" / "containers",
    "k3d": TESTS / "integration" / "k3d",
    "hyperpod": TESTS / "integration" / "hyperpod",
    "stack": TESTS / "integration" / "stack",
}
# What offline_tier keeps of gpubox's variables: the test configuration from `.env` (GPUBOX_AWS_* and GPUBOX_TEST_*,
# but GPUBOX_TEST_HF_*) by prefix, and the tier switches by exact name (P6 C3); any other GPUBOX_ variable goes.
KEEP_GPUBOX_PREFIX = ("GPUBOX_AWS_", "GPUBOX_TEST_")
KEEP_GPUBOX = ("GPUBOX_T2", "GPUBOX_SPIKE")
# The test configuration's AWS files (testenv.aws_config), and the modules that resolve them once, at import
AWS_FILES = ("GPUBOX_AWS_CONFIG_FILE", "GPUBOX_AWS_SHARED_CREDENTIALS_FILE")
HARNESS = ("tests.spike.sm", "tests.integration.aws.t2", "tests.reaper.reap")


def _available_cpu_count() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, NotImplementedError, OSError):
        return os.cpu_count() or 1


def pytest_xdist_auto_num_workers(config: pytest.Config) -> int | None:
    _ = config
    if os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS"):
        return None
    return max(1, int(_available_cpu_count() * _XDIST_CPU_FRACTION))


@pytest.hookimpl(tryfirst=True)  # before `-m` selects on the markers
def pytest_collection_modifyitems(config, items):
    """Every test is marked by where it lives: `unit` under tests/unit, `integration` under tests/integration, and
    the tiers of integration (TIERS): `container` under tests/integration/containers, `k3d` under
    tests/integration/k3d and `hyperpod` under tests/integration/hyperpod. Spikes
    and the reaper's checks (tests/spike) get none."""
    _ = config
    for item in items:
        path = Path(item.path).resolve()
        for mark, root in {**SUITES, **TIERS}.items():
            if path.is_relative_to(root):
                item.add_marker(mark)


def _loopback(address) -> bool:
    host = address[0] if isinstance(address, tuple) else address
    if isinstance(host, bytes):
        host = host.decode()
    if host in {None, "", "localhost"}:
        return True
    try:
        return ipaddress.ip_address(str(host).split("%", 1)[0]).is_loopback
    except ValueError:
        return False  # a name to resolve: a DNS query


class UnitNetworkError(RuntimeError):
    """A unit test reached for the network (not an OSError, so no client retries it)."""


@pytest.fixture(autouse=True)
def unit_stays_offline(request, monkeypatch):
    """A unit test never touches the network: off loopback, every TCP/UDP connect and every name lookup raises
    UnitNetworkError. A test that needs the Hub belongs in tests/integration/hub (tests/unit/test_unit_purity.py)."""
    if request.node.get_closest_marker("unit") is None:
        yield
        return
    connect, connect_ex, getaddrinfo = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo

    def refuse(what) -> UnitNetworkError:
        return UnitNetworkError(f"a unit test reached for the network ({what!r}): move it to tests/integration/hub")

    def guarded_connect(sock, address):
        if sock.family in {socket.AF_INET, socket.AF_INET6} and not _loopback(address):
            raise refuse(address)
        return connect(sock, address)

    def guarded_connect_ex(sock, address):
        if sock.family in {socket.AF_INET, socket.AF_INET6} and not _loopback(address):
            raise refuse(address)
        return connect_ex(sock, address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if not _loopback((host,)):
            raise refuse(host)
        return getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    yield


def _stamp(path: str) -> tuple[int, ...]:
    st = os.lstat(path)  # a link is itself
    # mode, not ctime: the person's own gpubox, run beside the tests, re-sets 0700 on its dirs (a ctime-only change)
    return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_mode)


def snapshot(root: Path) -> dict[str, tuple[int, ...]]:
    """Every entry under `root`, `root` included, with its inode, size, mtime and mode; {} when there is none. It
    reads metadata only, and writes nothing."""
    out: dict[str, tuple[int, ...]] = {}
    with contextlib.suppress(OSError):
        out[str(root)] = _stamp(str(root))
    for top, dirs, files in os.walk(root):
        for name in (*dirs, *files):
            path = str(Path(top) / name)
            with contextlib.suppress(OSError):  # gone since the listing
                out[path] = _stamp(path)
    return out


def changes(before: dict[str, tuple[int, ...]], after: dict[str, tuple[int, ...]]) -> list[str]:
    """What differs between two snapshots, one line per path: changed, created, removed."""
    return (
        [f"changed: {p}" for p in sorted(before.keys() & after.keys()) if before[p] != after[p]]
        + [f"created: {p}" for p in sorted(after.keys() - before.keys())]
        + [f"removed: {p}" for p in sorted(before.keys() - after.keys())]
    )


def _offline(item: pytest.Item) -> bool:
    """A test of a tier that writes nothing to an AWS account, not marked aws (unit, integration/local, the tooling
    self-tests, and the network tiers: containers, k3d and hub, whose one AWS call is a read-only ECR token): the tests
    session_home moves HOME for. The aws tier keeps the real HOME (its credential helpers)."""
    return item.get_closest_marker("aws") is None


def pytest_sessionstart(session: pytest.Session) -> None:
    session.config.stash[_BEFORE] = snapshot(REAL_GPUBOX)
    session.config.stash[_WORKERS] = []


def pytest_collection_finish(session: pytest.Session) -> None:
    """The session is guarded when every test it runs is offline (_offline); one aws test, which may need the
    real HOME at session scope (the T2 harness's credential helpers), leaves the whole session as it is (offline_home
    then gives every other test a temp HOME of its own)."""
    session.config.stash[_GUARDED] = bool(session.items) and all(_offline(i) for i in session.items)


@pytest.fixture(scope="session", autouse=True)
def session_home(request, tmp_path_factory):
    """In a guarded session, HOME is a session temp dir from before the first test, so no test reaches the real
    ~/.gpubox by default: not one without gpubox_home, nor a child it starts, nor a thread (a UI apply) that outlives
    its test, since gpubox_home's HOME goes back to this one when the test ends. It isn't put back at
    the end: a thread still running then must not find the real home either. Tests that need their own HOME still use
    gpubox_home. A network test's read-only ECR token (tests/harness/engines_local.py, through tests.spike.sm's AWS config)
    runs the profile's credential helper, which reads its login under the real HOME: so sm's config becomes the T2
    harness's copy (t2.write_config), whose credential_process runs there."""
    if not request.config.stash.get(_GUARDED, False):
        yield None
        return
    home = tmp_path_factory.mktemp("session-home")
    os.environ["HOME"] = str(home)
    if "tests.spike.sm" in sys.modules and any(i.get_closest_marker("network") for i in request.session.items):
        from tests.integration.aws.t2 import write_config
        from tests.spike import sm

        sm.AWS_CONFIG = write_config(tmp_path_factory.mktemp("aws") / "config", sm.AWS_CONFIG, REAL_HOME)
    yield home


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error) -> None:
    """xdist: each worker's verdict on its session (pytest_sessionfinish below), for the controller's check."""
    node.config.stash[_WORKERS].append(getattr(node, "workeroutput", {}).get("gpubox_guarded", False))


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus) -> None:
    """Fail the run, naming each path, if anything under the real ~/.gpubox was created, changed or removed while a
    guarded session ran (every worker's, under xdist: checked once, by the controller, after they all ended)."""
    config = session.config
    guarded = config.stash.get(_GUARDED, False)
    if hasattr(config, "workerinput"):  # an xdist worker: the controller checks, once every worker is down
        config.workeroutput["gpubox_guarded"] = guarded  # pyrefly: ignore[missing-attribute]  set by xdist
        return
    workers = config.stash.get(_WORKERS, [])
    if workers:
        guarded = all(workers)
    if not guarded:
        return
    found = changes(config.stash[_BEFORE], snapshot(REAL_GPUBOX))
    if found:
        sys.stderr.write(
            f"\nThe real {REAL_GPUBOX} changed during this test session: a test or a child it started wrote outside "
            "its temp HOME. Find it and fix it (tests/conftest.py session_home):\n"
            + "".join(f"  {line}\n" for line in found)
        )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def keeps(name: str) -> bool:
    """Whether offline_tier keeps one GPUBOX_ variable. Never the Hub tests' own login (GPUBOX_TEST_HF_*, W9)."""
    return (name.startswith(KEEP_GPUBOX_PREFIX) and not name.startswith("GPUBOX_TEST_HF_")) or name in KEEP_GPUBOX


@pytest.fixture(autouse=True)
def offline_home(request, tmp_path_factory, monkeypatch):
    """In a session that also runs an aws test (not guarded: those keep the real HOME), every other test still
    gets a temp HOME of its own, so none writes the real ~/.gpubox; gpubox_home, set after it, still wins, and HOME
    goes back when the test ends. A guarded session needs none: session_home moved HOME already."""
    if not request.config.stash.get(_GUARDED, False) and _offline(request.node):
        monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))


@pytest.fixture(autouse=True)
def offline_tier(request, tmp_path_factory, monkeypatch):
    """The offline suites never reach an account (final review item 10): for every test not marked `aws`
    (tests/integration/aws, spikes) or `network` (tests/integration/hub), so every unit and integration/local test,
    clear every way botocore finds credentials or a role (container and web-identity credentials included), turn
    instance metadata off, and point the AWS config files at nothing: botocore's, .env's GPUBOX_AWS_CONFIG_FILE and
    GPUBOX_AWS_SHARED_CREDENTIALS_FILE (testenv.aws_config takes them first), and the copies the harness modules
    resolved at import, during collection (HARNESS), so no offline test finds a real profile or runs its
    credential_process. A test that needs a config writes its own. Any other GPUBOX_ variable in the shell goes too;
    one that a test needs, it sets itself."""
    if request.node.get_closest_marker("aws") or request.node.get_closest_marker("network"):
        yield
        return
    from tests.harness.helpers import NO_AWS

    for k in NO_AWS:
        monkeypatch.delenv(k, raising=False)
    for k in [k for k in os.environ if k.startswith("GPUBOX_") and not keeps(k)]:
        monkeypatch.delenv(k)
    nothing = tmp_path_factory.getbasetemp() / "no-aws-config-here"
    for k in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE", *AWS_FILES):
        monkeypatch.setenv(k, str(nothing))
    for module in (sys.modules.get(name) for name in HARNESS):
        if module is not None:
            monkeypatch.setattr(module, "AWS_CONFIG", nothing)
            monkeypatch.setattr(module, "AWS_CREDENTIALS", nothing)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    yield


@pytest.fixture
def gpubox_home(tmp_path, tmp_path_factory, monkeypatch):
    """A private HOME, so ~/.gpubox is per test. Path.home() reads $HOME on POSIX. Its KUBECONFIG (a file beside, not in,
    the test's folder, which a test may bundle) holds the contexts the tests' apps use, on no cluster: init and plan
    refuse a context the kubeconfig lacks (bad-context)."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    kubeconfig = tmp_path_factory.mktemp("kube") / "config"
    kubeconfig.write_text(
        json.dumps(
            {
                "apiVersion": "v1",
                "kind": "Config",
                "clusters": [{"name": "c", "cluster": {"server": "https://127.0.0.1:1"}}],
                "users": [{"name": "u", "user": {"token": "never-read"}}],
                "contexts": [
                    {"name": n, "context": {"cluster": "c", "user": "u"}}
                    for n in ("team-ctx", "ctx", "my-cluster", "c")
                ],
            }
        )
    )
    monkeypatch.setenv("KUBECONFIG", str(kubeconfig))
    return home


@pytest.fixture
def approve_plan(gpubox_home):
    """In-process approval for library-level tests (spec 9.1). No gpubox command, flag, env var or config file reaches it."""
    from gpubox import consent

    def _approve(doc):
        consent.write_pending(doc)
        return consent.PendingPlan(doc["deployment"], doc["plan_hash"]).approve(via="fixture")

    return _approve
