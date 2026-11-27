"""The real-AWS test configuration: GPUBOX_AWS_* (and the few GPUBOX_TEST_* that aren't AWS) from the environment,
which tests/conftest.py fills from the git-ignored `.env` (see .env.example). Every account, profile, role, cluster and
namespace the tests use comes from here, so no literal lives in the repo. Imports nothing from gpubox (tests/spike
stays plain boto3).

A missing value makes the real-AWS tests skip (`missing`), and the offline suites need none of them.

The AWS profiles are your own, made any way you like (human, 2026-10-13: "it is better to let user control AWS
profile and account, region"). They're found the way the AWS SDK finds them: the file `GPUBOX_AWS_CONFIG_FILE` names,
else `$AWS_CONFIG_FILE`, else `~/.aws/config` of the real home (and the credentials file the same way). A relative path
is taken from the main checkout. Nothing here writes them.

The tests' lock files live in `local_dir()`: the git-ignored `.integration/` folder of the main checkout, shared by
every worktree (human, 2026-10-13: "it is better to have local config in the repo, we can ignore it by default and
don't commit it"). Nothing goes into the real home."""

from __future__ import annotations

import contextlib
import fcntl
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

import botocore.session
from botocore.exceptions import ConfigParseError

if TYPE_CHECKING:
    from collections.abc import Iterable

REPO = Path(__file__).resolve().parents[2]  # this checkout's root
LOCAL = ".integration"
REAL_HOME = Path.home()  # read at import, before a fixture points HOME at a temp dir
# What git reads to pick a repo other than the one around the directory it runs in (a git hook sets GIT_DIR).
_GIT_REDIRECTS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR")
# The variables that name an AWS profile: `missing` checks the AWS config has each one it's asked about.
PROFILES = ("GPUBOX_AWS_PROFILE", "GPUBOX_AWS_RO_PROFILE")
# What the spikes need (they read with the read-only profile too), and what T2 needs (its harness and the session
# stack, which trusts the admin role as DeployPrincipals). The read-only profile is optional for T2: the one test that
# uses it skips without it.
# The test account's instance types (docs/working-rules.md): the test stack allows only these, whatever the template's
# default, and the LLM and embedding T2s run only on its GPU ones. Training: the stack's TrainInstanceTypes. Every GPU
# test on p4d: the account has no ml.g6.xlarge (human 2026-11-02, 2026-11-17).
TEST_TYPES = ("ml.c6i.xlarge", "ml.p4d.24xlarge")
TEST_TRAIN_TYPES = ("ml.c5.xlarge", "ml.p4d.24xlarge")
SPIKE_NEEDS = ("GPUBOX_AWS_ACCOUNT", "GPUBOX_AWS_PROFILE", "GPUBOX_AWS_RO_PROFILE", "GPUBOX_AWS_ADMIN_ROLE")
T2_NEEDS = ("GPUBOX_AWS_ACCOUNT", "GPUBOX_AWS_PROFILE", "GPUBOX_AWS_ADMIN_ROLE")


def get(name: str, default: str = "") -> str:
    """The variable's value, or `default` when it's unset, empty or still .env.example's `<placeholder>`."""
    value = os.environ.get(name, "").strip()
    if value.startswith("<") and value.endswith(">"):
        value = ""
    return value or default


def names(name: str) -> tuple[str, ...]:
    """A comma-separated variable (the protected namespaces and k3d clusters) as a tuple of names."""
    return tuple(n.strip() for n in get(name).split(",") if n.strip())


def main_checkout(repo: Path = REPO) -> Path:
    """The main checkout's root: the folder above the repo's common git dir (the main checkout's `.git`, so every
    worktree of `repo` gets the same one), else `repo` itself (no git)."""
    git = shutil.which("git")
    if git is not None:
        env = {k: v for k, v in os.environ.items() if k not in _GIT_REDIRECTS}
        r = subprocess.run(
            [git, "-C", str(repo), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
            timeout=30,
        )
        if r.returncode == 0 and r.stdout.strip():
            return Path(r.stdout.strip()).parent
    return repo


def local_dir(repo: Path = REPO) -> Path:
    """The folder for the integration tests' local files: `$GPUBOX_TEST_LOCAL` if set, else `.integration` in the main
    checkout (`main_checkout`), so every worktree of `repo` gets the same folder and its locks serialise tests across
    worktrees."""
    if override := get("GPUBOX_TEST_LOCAL"):
        return Path(override).expanduser()
    return main_checkout(repo) / LOCAL


def deployments_dir() -> Path:
    """`<local_dir>/deployments`: one empty file per deployment ID a test's gpubox made (T2.cli marks them), so the
    session sweep can take a dead test deployment's leases and EKS copies, whose IDs carry no test prefix or tag."""
    d = local_dir() / "deployments"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


def outcomes_path() -> Path:
    """`<local_dir>/outcomes.ndjson`: one line per non-passing test phase, appended by the worker that ran it.

    It exists because pytest-xdist hands a worker's output to the controller only at the end of the run, so a suite
    that takes most of a day keeps every error to itself until it finishes. Two reproducible setup errors stayed
    unreadable through two launches that way (2026-11-19). The worker writes this file itself, so a run can be read
    while it is still going."""
    local = local_dir()
    with contextlib.suppress(FileExistsError):
        local.mkdir(mode=0o700, parents=True)
    return local / "outcomes.ndjson"


def locks_dir() -> Path:
    """`<local_dir>/locks`, made on demand with mode 700: the empty lock files that serialise the real-AWS tests (T2,
    the spikes and the reaper's sweeps) across processes and worktrees."""
    local = local_dir()
    with contextlib.suppress(FileExistsError):  # an existing folder (another process may make it first) stays as it is
        local.mkdir(mode=0o700, parents=True)
    locks = local / "locks"
    locks.mkdir(mode=0o700, exist_ok=True)
    locks.chmod(0o700)
    return locks


# The account's instance cap (fix round 1, stack-t2-4; fix round 2, N-1): a shared account allows only a few
# SageMaker instances at once. GPUBOX_AWS_MAX_INSTANCES slot files in locks_dir() (instance-slot-<i>.lock) bound the
# instances every T2 test and spike holds, in every process, run and worktree: a test holds one slot (flock, exclusive)
# for each instance it can hold at once (instance_count: aws_instances(n), else 1) for its whole life, its reap
# included. gpu.lock (one GPU endpoint anywhere) is taken before the slots, so a test waiting for the GPU holds none.
GPU_LOCK = "gpu.lock"
MAX_INSTANCES_DEFAULT = 3
SLOT_TURNSTILE = "instance-slots.lock"  # one taker at a time, so a test that needs k slots gets all k in turn
# What this process holds right now (t2.hold, spike_locks, instance_slots): a lock file -> its flock mode, and
# <locks>/instance-slots.lock -> the slots held. An entry is set once its flock is granted and dropped before it closes.
HELD: dict[Path, int] = {}
# The wait polls like the stack waits (a Delay and MaxAttempts): 3 h, twice the longest T2 (about 85 min).
SLOT_WAIT = {"Delay": 10, "MaxAttempts": 1080}


def max_instances() -> int:
    """.env's GPUBOX_AWS_MAX_INSTANCES (a positive integer), else MAX_INSTANCES_DEFAULT."""
    raw = get("GPUBOX_AWS_MAX_INSTANCES", str(MAX_INSTANCES_DEFAULT))
    assert raw.isdigit() and int(raw) >= 1, f"GPUBOX_AWS_MAX_INSTANCES={raw} is not a positive integer"
    return int(raw)


def instance_count(marks) -> int:
    """How many SageMaker instances a test can hold at once, from its pytest marks: aws_instances(n), else 1."""
    for m in marks:
        if m.name == "aws_instances":
            return int(m.args[0])
    return 1


def _try_flock(fh, mode: int = fcntl.LOCK_EX) -> bool:
    try:
        fcntl.flock(fh, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def wait_flock(fh, name: str, why: str, wait: dict | None = None, mode: int = fcntl.LOCK_EX) -> None:
    """Take a flock on `fh` (the lock file `name`; exclusive, or `mode` LOCK_SH), polling like the slot wait
    (SLOT_WAIT's Delay and MaxAttempts), then raise a TimeoutError naming the lock and `why` it's held (fix round 3,
    R2-5, and fix round 4, R3-6 for t2.lock and its turnstile: a test that hangs elsewhere, in another worktree too,
    never blocks the next one forever without a word)."""
    wait = SLOT_WAIT if wait is None else wait
    for _ in range(wait["MaxAttempts"]):
        if _try_flock(fh, mode):
            return
        time.sleep(wait["Delay"])
    if _try_flock(fh, mode):
        return
    raise TimeoutError(
        f"{name} is still held after {wait['Delay'] * wait['MaxAttempts']} s: {why} (a test that hangs "
        "in this run, a spike run or another worktree; find it before you run again)"
    )


@contextlib.contextmanager
def instance_slots(locks: Path, count: int, cap: int | None = None, wait: dict | None = None):
    """Hold `count` of the `cap` (max_instances) instance slots in `locks` for the block, all of them or none: the
    taker holds the slot turnstile while it gathers them, so a later one waits its turn. Each flock lives as long as its
    open file, so a holder that dies (a crashed xdist worker) frees its slots with its process; the endpoint it leaves
    is the cleanup sweep's (docs/verification.md). The wait polls every Delay seconds for MaxAttempts (SLOT_WAIT), then
    raises TimeoutError; a count past the cap can never be met, so it's refused at once."""
    cap = max_instances() if cap is None else cap
    wait = SLOT_WAIT if wait is None else wait
    if count <= 0:
        yield
        return
    if count > cap:
        raise RuntimeError(
            f"this test may hold {count} SageMaker instances at once, past GPUBOX_AWS_MAX_INSTANCES "
            f"({cap}): raise it in .env if the account allows that many, or don't run this test"
        )
    tries = 0

    def pause() -> None:
        nonlocal tries
        tries += 1
        if tries > wait["MaxAttempts"]:
            raise TimeoutError(
                f"no free instance slot of GPUBOX_AWS_MAX_INSTANCES ({cap}) after "
                f"{wait['Delay'] * wait['MaxAttempts']} s: other tests (this run, a spike run or "
                "another worktree) still hold them all"
            )
        time.sleep(wait["Delay"])

    with contextlib.ExitStack() as held:
        with (locks / SLOT_TURNSTILE).open("a", encoding="utf-8") as gate:
            while not _try_flock(gate):
                pause()
            taken: set[int] = set()
            while len(taken) < count:
                for i in sorted(set(range(cap)) - taken):
                    # held open while it's ours: the flock lives as long as the file
                    fh = (locks / f"instance-slot-{i}.lock").open("a", encoding="utf-8")
                    if _try_flock(fh):
                        held.enter_context(fh)
                        taken.add(i)
                        if len(taken) == count:
                            break
                    else:
                        fh.close()
                if len(taken) < count:
                    pause()
            fcntl.flock(gate, fcntl.LOCK_UN)
        HELD[locks / SLOT_TURNSTILE] = count
        held.callback(HELD.pop, locks / SLOT_TURNSTILE, None)
        yield


def require_held(instance_types: Iterable[str], instances: int = 0) -> None:
    """Refuse, before anything is made, a GPU type unless this process holds gpu.lock (its test is marked aws_gpu),
    and `instances` at once unless it holds that many slots (aws_instances(n)): the markers can't be forgotten."""
    from gpubox import instances as catalog

    types = catalog.load()
    gpu = [t for t in instance_types if t in types and catalog.gpu_count(t)]
    if gpu and not any(p.name == GPU_LOCK for p in HELD):
        raise RuntimeError(f"{gpu[0]} is a GPU type: mark the test aws_gpu, so it holds gpu.lock")
    slots = sum(n for p, n in HELD.items() if p.name == SLOT_TURNSTILE)
    if instances > slots:
        raise RuntimeError(f"this can hold {instances} instances at once: mark the test aws_instances({instances})")


# After an xdist worker dies (fix round 4, R3-1): its endpoint may still be up while its instance slot (flock) is free,
# and xdist 3.8 hands its unfinished tests, the crashed one too, to the workers left (or to a replacement), so a GPU
# test could deploy a second GPU endpoint beside the dead worker's. The controller's pytest_testnodedown (the aws and
# spike conftests) writes this run's crash marker in locks_dir() before xdist reschedules, and every real-AWS test
# that starts after it skips (crash_refusal: t2_lock, aws_lock). The marker is keyed by xdist's testrunuid, which
# every worker of the run gets, and the controller removes it when it ends.
CRASHED = "xdist-crashed-{run}"
AFTER_A_CRASH = (
    "an xdist worker crashed in this run ({crashed}), so no test that starts after it creates an endpoint: xdist hands "
    "the dead worker's unfinished tests to the workers left, and the endpoint it was running may still be up while "
    "its instance slot is free. The verify sweep after the run deletes what it left; run again once that passes"
)
_CRASHES: set[Path] = set()  # the markers this process (the xdist controller) wrote: removed when it ends


def crash_marker(locks: Path, run: str) -> Path:
    """The crash marker of the xdist run `run` (its testrunuid) in `locks`."""
    return locks / CRASHED.format(run="".join(c if c.isalnum() or c in "-_." else "_" for c in run))


def mark_crash(locks: Path, run: str, worker: str, error: object) -> Path:
    """Record, on the xdist controller, that `worker` of run `run` went down with `error` (one line per worker)."""
    path = crash_marker(locks, run)
    line = f"{worker}: {' '.join(str(error).split())[:300]}"
    if line not in (path.read_text(encoding="utf-8").splitlines() if path.is_file() else []):
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    _CRASHES.add(path)
    return path


def crash_refusal(locks: Path, workerinput: dict | None) -> str | None:
    """Why a real-AWS test must not start: a worker of this xdist run (`workerinput`, the worker's config.workerinput)
    has crashed. None outside xdist (one process: a crash ends the run) and before any crash."""
    run = (workerinput or {}).get("testrunuid")
    if not run:
        return None
    try:
        lines = crash_marker(locks, run).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return None
    return AFTER_A_CRASH.format(crashed="; ".join(line for line in lines if line) or "a worker")


def clear_crashes() -> None:
    """The controller's end: remove the crash markers it wrote."""
    while _CRASHES:
        _CRASHES.pop().unlink(missing_ok=True)


def _aws_file(ours: str, standard: str, name: str, repo: Path) -> Path:
    """`$ours`, else `$standard`, else `<real home>/.aws/<name>`; `~` and `$VARS` expand as botocore expands them, and a
    relative path is taken from the main checkout."""
    value = get(ours) or get(standard)
    if not value:
        return REAL_HOME / ".aws" / name
    path = Path(os.path.expandvars(value)).expanduser()
    return path if path.is_absolute() else main_checkout(repo) / path


def aws_config(repo: Path = REPO) -> Path:
    """The AWS config file with your profiles: `$GPUBOX_AWS_CONFIG_FILE`, else `$AWS_CONFIG_FILE`, else
    `<real home>/.aws/config`. The harness, the spikes and the reaper hand it to boto3 and the CLI children."""
    return _aws_file("GPUBOX_AWS_CONFIG_FILE", "AWS_CONFIG_FILE", "config", repo)


def aws_credentials_file(repo: Path = REPO) -> Path:
    """The AWS credentials file, found the same way: `$GPUBOX_AWS_SHARED_CREDENTIALS_FILE`, else
    `$AWS_SHARED_CREDENTIALS_FILE`, else `<real home>/.aws/credentials`."""
    return _aws_file("GPUBOX_AWS_SHARED_CREDENTIALS_FILE", "AWS_SHARED_CREDENTIALS_FILE", "credentials", repo)


def aws_profiles(config: Path, credentials: Path) -> set[str]:
    """The profile names botocore finds in the two files (`[profile x]` and `[default]` in the config, `[x]` in the
    credentials); a missing file has none. It reads the files only: no call to AWS. A file that doesn't parse raises
    botocore's ConfigParseError."""
    bs = botocore.session.Session()
    bs.set_config_variable("config_file", str(config))
    bs.set_config_variable("credentials_file", str(credentials))
    return set(bs.available_profiles)


def no_profile(profile: str, config: Path) -> str:
    """The skip reason for a profile `.env` names that the AWS files don't have."""
    return (
        f"profile '{profile}' isn't in {config}; create it (any method, e.g. `aws configure sso`) or set "
        "GPUBOX_AWS_CONFIG_FILE in .env"
    )


def missing(needs: tuple[str, ...], config: Path | None = None, credentials: Path | None = None) -> str | None:
    """The skip reason for the first variable in `needs` that isn't set, then for the first profile among them that
    the AWS files don't have; None when all are there. The files are `config` and `credentials` when given (a caller
    that moved AWS_CONFIG_FILE passes the ones it resolved first), else `aws_config()` and `aws_credentials_file()`."""
    for name in needs:
        if not get(name):
            return f"set {name} in .env (see .env.example)"
    wanted = [get(name) for name in needs if name in PROFILES]
    if not wanted:
        return None
    config = config or aws_config()
    try:
        have = aws_profiles(config, credentials or aws_credentials_file())
    except ConfigParseError as e:
        return f"{e}: fix it, or set GPUBOX_AWS_CONFIG_FILE in .env"
    return next((no_profile(p, config) for p in wanted if p not in have), None)
