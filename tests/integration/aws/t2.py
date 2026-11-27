"""T2 harness: a private HOME for gpubox, the test profiles (rendered for it), the account pin, the CLI in a pty, the
reaper check, and the locks that let T2 tests run side by side (`locks_for`, `hold`), or one alone
(`require_exclusive`).

The reaper is independent of gpubox (tests/reaper/reap.py). gpubox itself runs as its operator role, assumed from the
admin test profile (GPUBOX_AWS_PROFILE, spec 9.3): reads and invokes by name, an apply with the plan's session name,
tags and policy. The harness's own steps take a read session (`reader`) or the operator role (`operator`); only its
account pin and the reaper run as admin.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import secrets
import select
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import boto3
import botocore.session
from botocore.config import Config

from tests.harness import testenv
from tests.reaper import reap

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable

    import httpx

    from gpubox.ui.server import UiServer

# Every AWS test runs in the test account in `.env` (human, 2026-10-11: "you can move all the test to <test-account>").
ACCOUNT, REGION = testenv.get("GPUBOX_AWS_ACCOUNT"), testenv.get("GPUBOX_AWS_REGION", "us-east-1")
PROFILE = testenv.get("GPUBOX_AWS_PROFILE")
# The role the admin profile assumes: the session stack's DeployPrincipals, so `bootstrap print`'s principal.
ADMIN_ROLE_ARN = f"arn:aws:iam::{ACCOUNT}:role/{testenv.get('GPUBOX_AWS_ADMIN_ROLE')}"
REAL_HOME = testenv.REAL_HOME  # read at import, before a fixture points HOME at a temp dir
# Your AWS config and credentials files (tests/harness/testenv.py), also resolved at import: `setup` points AWS_CONFIG_FILE at
# its own copy of the config.
AWS_CONFIG, AWS_CREDENTIALS = testenv.aws_config(), testenv.aws_credentials_file()
REPO = Path(__file__).resolve().parents[3]
CLEARED = (
    "AWS_PROFILE",
    "AWS_DEFAULT_PROFILE",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
)
HERO = "fastino/gliner2-base-v1"
LLM_INSTANCE_DEFAULT = "ml.p4d.24xlarge"  # every GPU test on p4d (human 2026-11-02; was ml.g6.xlarge)
# How many SageMaker instances the account may hold at once (fix round 1, stack-t2-4; fix round 2, N-1): a shared
# account allows only a few. Every T2 test holds at most one endpoint at a time, of one instance, or of two when it
# updates a serving IC in place (Task 17A: the surge instance) or scales past one copy (Task 17), marked
# aws_instances(2) (gpubox never updates an endpoint to a new config; the two-deployment tests deploy one and only
# plan, or refuse before any create, the other), so each takes its instance slots (testenv.instance_slots, shared with
# the spikes and every worktree), and the worker-count check (worker_cap_error) is the fast refusal of a run that would
# only wait. GPU tests stay one at a time under gpu.lock, taken before the slot.
MAX_INSTANCES_DEFAULT = testenv.MAX_INSTANCES_DEFAULT
max_instances = testenv.max_instances


def xdist_workers(environ: dict, numprocesses: object) -> int:
    """How many sessions run tests at once: an xdist worker's PYTEST_XDIST_WORKER_COUNT, else the controller's -n
    (0 or none: this one process)."""
    if str(environ.get("PYTEST_XDIST_WORKER_COUNT", "")).isdigit():
        return int(environ["PYTEST_XDIST_WORKER_COUNT"])
    if isinstance(numprocesses, int) and not isinstance(numprocesses, bool):
        return max(1, numprocesses)
    if numprocesses in {"auto", "logical"}:
        return max(1, os.cpu_count() or 1)
    return 1


def worker_cap_error(workers: int, cap: int) -> str | None:
    """Why a run of `workers` sessions can't start under an instance cap of `cap` (each may hold one instance), with
    the fix; None when it can."""
    if workers <= cap:
        return None
    return (
        f"{workers} xdist workers may hold {workers} SageMaker instances at once, past GPUBOX_AWS_MAX_INSTANCES "
        f"({cap}): run make test-aws GPUBOX_AWS_WORKERS={cap} (or fewer), or raise GPUBOX_AWS_MAX_INSTANCES in "
        ".env if the account allows more"
    )


def llm_instance() -> str:
    """The instance type of the LLM and embedding T2s' GPU deployments (the human, 2026-10-15: "on that account, use
    this instance type p4d.24xlarge" for the embedding model or LLM): .env's GPUBOX_AWS_LLM_INSTANCE, else
    ml.p4d.24xlarge; one of the test account's GPU types only (testenv.TEST_TYPES, which the test stack allows:
    tests/spike/conftest.py). Smaller models keep their own types."""
    from gpubox import instances

    t = testenv.get("GPUBOX_AWS_LLM_INSTANCE", LLM_INSTANCE_DEFAULT)
    gpus = [g for g in testenv.TEST_TYPES if instances.load()[g].gpu]
    assert t in gpus, f"GPUBOX_AWS_LLM_INSTANCE={t} is not one of the test account's GPU types: {gpus}"
    testenv.require_held([t])  # one endpoint on it at a time: the test reading it must be marked aws_gpu
    return t


def llm_gpu() -> dict:
    """llm_instance()'s GPU as instances.json has it (the model, memory and bandwidth its checks scale with)."""
    from gpubox import instances

    return dict(instances.load()[llm_instance()].gpu or {})


# What a gated command says once it filed its plan (cli/base.py, NeedsApproval), wrapped wherever the console wraps it.
NEEDS_APPROVAL = re.compile(r"Needs approval: the\s+(?P<command>\S+)\s+of\s+(?P<dep>\S+)\s+waits")
HERO_BODY = {"text": "Ada Lovelace joined Acme in London.", "labels": ["person", "company", "location"]}
# IAM throttles its policy simulator at a few calls a second: every simulator client takes this. The tests that lean
# on it also share one xdist group (`iam-sim`), so `make test-aws` runs them on one worker, in turn.
SIMULATOR = Config(retries={"mode": "adaptive", "max_attempts": 12})
ALLOW_ALL = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "*", "Resource": "*"}]}
TEMPLATE = REPO / "src/gpubox/cfn/bootstrap.yaml"


@dataclass(frozen=True)
class StackIds:
    """The session stack's account, region and two role ARNs, as the simulator names its principals."""

    account: str
    region: str
    operator: str
    runtime: str


def simulator(t2):
    """The IAM client for the policy simulator, with the retry policy that rides out its throttling."""
    return t2.admin.client("iam", config=SIMULATOR)


def stack_ids(t2) -> StackIds:
    from gpubox.targets.sagemaker.aws import read_stack

    stack = read_stack(t2.admin, "gpubox", REGION)
    return StackIds(ACCOUNT, REGION, stack.role_arn, stack.runtime_role_arn)


def rendered_deny(sid: str) -> dict:
    """The operator role's statement `sid` from the template, as an IAM policy document: the `!If` that guards it
    resolved true, its tags read as CloudFormation's `Fn::` keys, and nothing else rendered (the deny has no !Sub)."""
    import yaml

    class Cfn(yaml.SafeLoader):
        pass

    def tag(loader, suffix, node):
        if isinstance(node, yaml.ScalarNode):
            value = loader.construct_scalar(node)
        elif isinstance(node, yaml.SequenceNode):
            value = loader.construct_sequence(node, deep=True)
        else:
            value = loader.construct_mapping(node, deep=True)
        return {suffix if suffix in {"Ref", "Condition"} else f"Fn::{suffix}": value}

    Cfn.add_multi_constructor("!", tag)
    doc = yaml.load(TEMPLATE.read_text(), Loader=Cfn)  # noqa: S506  a SafeLoader subclass with CloudFormation's tags
    for st in doc["Resources"]["Role"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]:
        taken = st["Fn::If"][1] if set(st) == {"Fn::If"} else st  # the branch for a true condition
        if taken.get("Sid") == sid:
            return {"Version": "2012-10-17", "Statement": [taken]}
    raise KeyError(sid)


def wrap(config_text: str, real_home: Path) -> str:
    """The CLI children's copy of your AWS config (pure). The children run under a temp HOME, so every
    credential_process runs under the real HOME: your credential helper reads its SSO session there. A role profile
    (botocore assumes it from its source profile), every other profile and every other section are copied as they
    are. Profiles that sign in with SSO aren't supported: botocore finds no SSO token cache under the temp HOME."""
    return re.sub(
        r"(?m)^(credential_process\s*=\s*)", rf"\g<1>/usr/bin/env HOME={shlex.quote(str(real_home))} ", config_text
    )


def missing(needs: tuple[str, ...]) -> str | None:
    """testenv.missing against your AWS files as resolved at import (inside a test, AWS_CONFIG_FILE is the copy)."""
    return testenv.missing(needs, AWS_CONFIG, AWS_CREDENTIALS)


def admin_session(config: Path) -> boto3.Session:
    bs = botocore.session.Session()
    bs.set_config_variable("config_file", str(config))
    bs.set_config_variable("credentials_file", str(AWS_CREDENTIALS))
    s = boto3.Session(botocore_session=bs, profile_name=PROFILE, region_name=REGION)
    got = s.client("sts").get_caller_identity()["Account"]
    if got != ACCOUNT:
        raise RuntimeError(f"identity pin failed: {PROFILE} is account {got}, want {ACCOUNT}")
    return s


def write_config(dest: Path, config: Path | None = None, real_home: Path = REAL_HOME) -> Path:
    """A private copy of your AWS config (mode 600), rendered for the CLI children (`wrap`). Tests may change or
    delete the copy; your own files are only read. A config that doesn't exist (the profile is in the credentials
    file) copies as empty. `config`: your AWS_CONFIG, read when called (an offline test's points at nothing)."""
    config = config or AWS_CONFIG
    text = config.read_text(encoding="utf-8") if config.is_file() else ""
    dest.write_text(wrap(text, real_home), encoding="utf-8")
    dest.chmod(0o600)
    return dest


# The T2 tests' cross-process locks, in <local_dir>/locks (tests/harness/testenv.py), shared by every xdist worker, session and
# worktree (docs/verification.md, The locks that serialize paid runs). t2.lock is a readers-writer lock: an ordinary aws test holds it shared, an
# aws_exclusive one exclusive, so that one runs alone. The turnstile gives a waiting exclusive test priority: a shared
# test arriving after it waits behind it, so a stream of shared tests can't starve it. gpu.lock: one aws_gpu test at a
# time (some GPU endpoint quotas are 1).
T2_LOCK, TURNSTILE, GPU_LOCK = "t2.lock", "t2-turnstile.lock", testenv.GPU_LOCK
SHARED, EXCLUSIVE = fcntl.LOCK_SH, fcntl.LOCK_EX
NOT_EXCLUSIVE = (
    "this step changes what every T2 test shares (the kept stack's parameters), so it runs only in an aws_exclusive "
    "test, which holds t2.lock exclusive"
)
# Who holds what a T2 test waits for, by lock and mode (fix round 4, R3-6: each wait ends with one of these).
WAITS_FOR = {
    (TURNSTILE, EXCLUSIVE): "an aws_exclusive test waits there for t2.lock",
    (T2_LOCK, SHARED): "an aws_exclusive test runs",
    (T2_LOCK, EXCLUSIVE): "other T2 tests still run",
}


def locks_for(markers: Iterable[str]) -> list[tuple[str, int]]:
    """The locks an aws test takes, in order, from its marker names (pure): t2.lock shared, or exclusive for
    aws_exclusive, then gpu.lock for aws_gpu, exclusive, or shared with aws_gpu_shared (a test that counts every live
    GPU instance against the account's cap itself, before any create). Every test takes them in this one order, so no
    two deadlock."""
    names = set(markers)
    plan = [(T2_LOCK, EXCLUSIVE if "aws_exclusive" in names else SHARED)]
    if "aws_gpu" in names:
        plan.append((GPU_LOCK, SHARED if "aws_gpu_shared" in names else EXCLUSIVE))
    return plan


@contextlib.contextmanager
def hold(
    locks: Path,
    plan: list[tuple[str, int]],
    instances: int = 0,
    cap: int | None = None,
    wait: dict | None = None,
    check=None,
) -> Generator[None, None, None]:
    """Hold the planned locks (`locks_for`) for the block, then `instances` instance slots (testenv.instance_slots,
    after gpu.lock: a test waiting for the GPU holds no slot). t2.lock is taken through the turnstile: held exclusive
    while t2.lock is requested, then let go, so a shared request waits behind an exclusive one that is already
    waiting. Every wait has the slot wait's deadline and names its lock (testenv.wait_flock; fix round 4, R3-6 for
    t2.lock and the turnstile). Each flock lives as long as its open file, so a killed test frees them. `check`
    (t2_lock's crash check) runs before the slots and after them: a worker crash while this test waited stops it
    before it creates anything (fix round 4, R3-1)."""
    with contextlib.ExitStack() as stack:
        for name, mode in plan:
            path = locks / name
            fh = stack.enter_context(path.open("a", encoding="utf-8"))
            if name == T2_LOCK:
                with (locks / TURNSTILE).open("a", encoding="utf-8") as gate:
                    testenv.wait_flock(gate, TURNSTILE, WAITS_FOR[TURNSTILE, EXCLUSIVE], wait)
                    testenv.wait_flock(fh, T2_LOCK, WAITS_FOR[T2_LOCK, mode], wait, mode)
            elif name == GPU_LOCK:  # with a deadline that names it (fix round 3, R2-5)
                testenv.wait_flock(fh, GPU_LOCK, "another GPU test or GPU spike runs", wait, mode)
            else:
                fcntl.flock(fh, mode)
            testenv.HELD[path] = mode
            stack.callback(testenv.HELD.pop, path, None)  # before the file closes (LIFO)
        if check is not None:
            check()
        stack.enter_context(testenv.instance_slots(locks, instances, cap, wait))
        if check is not None:
            check()
        yield


def require_exclusive(locks: Path) -> None:
    """Refuse unless this process holds `locks`/t2.lock exclusive (an aws_exclusive test, through `hold`), so no other
    T2 test, in any worktree, runs beside the step that called it. testenv.HELD mirrors the kernel: `hold` records a
    lock only once its flock is granted, and drops it before the file (and so the flock) closes."""
    if testenv.HELD.get(locks / T2_LOCK) != EXCLUSIVE:
        raise RuntimeError(NOT_EXCLUSIVE)


def gpubox_argv(args: tuple[str, ...], *, init: bool = False) -> list[str]:
    """`python -m gpubox <args>`, refused before it is spawned when click wouldn't parse it (test_t2_own_image ran
    `gpubox approve --plan`, an option approve never had, into click's usage error on real AWS, 2026-10-17), or when it
    inits a SageMaker app outside T2.init_app, which tags it test-<id>: the reapers match gpubox:app == test-<id>. An
    EKS app (the cluster tiers) lives in its frame's namespace and is tagged by the frame."""
    import typer

    from gpubox.cli import app

    on = args[args.index("--on") + 1] if "--on" in args[:-1] else "sagemaker"
    if (args[:1] == ("init",) or args[:2] == ("train", "init")) and on != "eks" and not init:
        raise RuntimeError(f"gpubox {' '.join(args)}: init a T2 app through T2.init_app, which tags it test-<id>")
    cmd, rest = typer.main.get_command(app), list(args)
    while hasattr(cmd, "commands") and rest and not rest[0].startswith("-"):
        assert rest[0] in cmd.commands, f"gpubox has no command {rest[0]!r}: gpubox {' '.join(args)}"
        cmd, rest = cmd.commands[rest[0]], rest[1:]
    cmd.make_context("gpubox", rest)  # click's own parse: an option or argument the command lacks is its usage error
    return [sys.executable, "-m", "gpubox", *args]


@dataclass
class T2:
    home: Path
    tmp: Path
    config: Path
    admin: boto3.Session
    account: str = ACCOUNT
    deployments: list[str] = field(default_factory=list)
    repos: list[str] = field(default_factory=list)  # the ECR repos byoc_image made, which drop_repos deletes

    @property
    def env(self) -> dict:
        env = {k: v for k, v in os.environ.items() if k not in CLEARED}
        return {
            **env,
            "HOME": str(self.home),
            "AWS_CONFIG_FILE": str(self.config),
            "AWS_SHARED_CREDENTIALS_FILE": str(AWS_CREDENTIALS),
        }

    def cli(
        self, *args: str, timeout: float = 300, stdin: bytes | None = None, init: bool = False
    ) -> subprocess.CompletedProcess:
        """gpubox as a subprocess with no TTY (stdin is /dev/null unless given): the agent's view. Each deployment in
        the test HOME's index is marked for the reaper (testenv.deployments_dir) as soon as it exists. `init`: only
        init_app's (gpubox_argv)."""
        argv = gpubox_argv(args, init=init)
        try:
            return subprocess.run(
                argv,
                cwd=REPO,
                env=self.env,
                capture_output=True,
                input=stdin,
                stdin=None if stdin is not None else subprocess.DEVNULL,
                timeout=timeout,
            )
        finally:
            index = self.home / ".gpubox" / "index.json"
            for dep in json.loads(index.read_text(encoding="utf-8"))["deployments"] if index.is_file() else ():
                (testenv.deployments_dir() / dep).touch()

    def pty(self, *args: str, answer: bytes = b"yes\n", timeout: float = 2400) -> tuple[int, str]:
        """A gated command as the person runs it (R10: it never prompts): `gpubox <args>` files its plan and exits 3,
        then `gpubox approve` on a real pty shows that plan's card and types `answer` at its prompt: the human's view.
        Returns approve's exit code and both outputs; a command that filed no plan returns its own code and output.
        `timeout` bounds both together. The command's text output is what it reads: --json's result line names no
        "Needs approval", so it is refused here rather than returned as a silent exit 3."""
        assert "--json" not in args, "t2.pty reads the needs-approval text line: drop --json"
        deadline = time.time() + timeout
        filed = self.cli(*args, timeout=min(timeout, 600))
        out = filed.stdout.decode(errors="replace") + filed.stderr.decode(errors="replace")
        found = NEEDS_APPROVAL.search(out)
        if filed.returncode != 3 or found is None:
            return filed.returncode, out
        left = max(1.0, deadline - time.time())
        code, shown = self.on_pty(
            "approve", "-d", found["dep"], "--command", found["command"], answer=answer, timeout=left
        )
        return code, out + shown

    def on_pty(self, *args: str, answer: bytes = b"yes\n", timeout: float = 2400) -> tuple[int, str]:
        """gpubox on a real pty; types `answer` at gpubox approve's prompt (`Type "yes"`, or `Type "deploy anyway"`
        for a plan whose eval gate failed)."""
        argv = gpubox_argv(args)
        master, slave = os.openpty()
        p = subprocess.Popen(
            argv,
            cwd=REPO,
            env=self.env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        buf, answered, deadline = b"", False, time.time() + timeout
        try:
            while time.time() < deadline:
                ready, _, _ = select.select([master], [], [], 0.5)
                if ready:
                    try:
                        chunk = os.read(master, 65536)
                    except OSError:  # EIO once the child has exited
                        break
                    if not chunk:
                        break
                    buf += chunk
                if not answered and b'" to apply this plan' in buf:
                    os.write(master, answer)
                    answered = True
                if p.poll() is not None and not ready:
                    break
            else:
                p.kill()  # by its own Popen, then reaped
                p.wait(30)
                raise TimeoutError(
                    f"gpubox {' '.join(args)} ran past {timeout}s:\n{buf.decode(errors='replace')[-3000:]}"
                )
        except BaseException:  # a Ctrl-C or the frame's session timer: an approve left running holds the apply lock
            p.kill()
            p.wait(30)
            raise
        finally:
            os.close(master)
        return p.wait(30), buf.decode(errors="replace")

    def init_app(self, app_dir: Path, *args: str, timeout: float = 120, **fields) -> str:
        """`gpubox <args> --dir <app_dir> --json` (init or train init), the one way a T2 inits an app (gpubox_argv
        refuses any other), tagged as a test app: gpubox:app=test-<id>, which the reaper matches. `fields` set
        AppConfig fields (engine, instance_type...), each replacing init's value. Returns the deployment."""
        from gpubox.config import APP_FILE, load_app

        r = self.cli(*args, "--dir", str(app_dir), "--json", timeout=timeout, init=True)
        assert r.returncode == 0, r.stderr.decode()
        dep = json.loads(r.stdout)["deployment"]
        cfg = load_app(app_dir / APP_FILE)
        cfg.app = f"test-{dep}"
        for key, value in fields.items():
            setattr(cfg, key, value)
        rewrite_app(app_dir, cfg)
        self.deployments.append(dep)
        return dep

    def init_hero(self, name: str = "hero", model: str = HERO, *, fixture: bool = True) -> tuple[str, Path]:
        """`gpubox init` a model (the hero by default), which writes the generic app every model gets, then deploy the
        GLiNER2 fixture as the user's own code in it (tests/harness/helpers.py `use_gliner2_fixture`: its app/, its
        playground.json view and its example as the [invoke] example), and tag it as a test app:
        gpubox:app=test-<id>, which the reaper matches. `fixture=False` keeps init's generic skeleton."""
        from tests.harness.helpers import use_gliner2_fixture

        app_dir = self.tmp / name
        dep = self.init_app(app_dir, "init", model)
        if fixture:
            use_gliner2_fixture(app_dir)
        return dep, app_dir

    def init_blank(self, name: str = "blank", *, instance_type: str | None = None) -> tuple[str, Path]:
        """`gpubox init --blank` as a test app (gpubox:app=test-<id>, which the reaper matches, as init_hero's).
        `instance_type`: `--instance-type` (the Ray CUDA T2's ml.p4d.24xlarge; none: init's CPU default)."""
        app_dir = self.tmp / name
        extra = ("--instance-type", instance_type) if instance_type else ()
        return self.init_app(app_dir, "init", "--blank", *extra), app_dir

    def init_model(self, name: str, model: str, on: str = "sagemaker", **fields) -> tuple[str, Path]:
        """`gpubox init` any model as a test app (gpubox:app=test-<id>, which the reaper matches), with AppConfig
        fields set (engine, engine_args, goal, instance_type): the engine and Ray task deployments of the
        task-endpoints plan. init's own app (none for vLLM and TEI, the task's for Ray) is kept. Each field replaces
        init's value, engine_args too (init's proposed table, a reasoning parser say, is gone): to add to init's
        [engine_args], load gpubox.toml after this and merge them by hand."""
        app_dir = self.tmp / name
        return self.init_app(app_dir, "init", model, "--on", on, timeout=180, **fields), app_dir

    def init_image(self, name: str, image: str, **fields) -> tuple[str, Path]:
        """`gpubox init --image` (Task 14) as a test app (gpubox:app=test-<id>, which the reaper matches, as
        init_hero's), with AppConfig fields set (instance_type, startup_timeout_s...)."""
        app_dir = self.tmp / name
        return self.init_app(app_dir, "init", "--image", image, **fields), app_dir

    def init_train(
        self, name: str, model: str | None = None, *, instance_type: str | None = None, **train_fields
    ) -> tuple[str, Path]:
        """`gpubox train init --dir <tmp>/test-<name>` as a test run: the directory names the deployment, so its ID
        and its runs/<id>/ start test- (the reaper's session sweep takes runs/test-*), and gpubox:app=test-<id>, as
        init_blank's. `model`: the base, pinned to main's commit as `train init <model>` pins it (that would name
        the deployment after the model); `instance_type`: --instance-type; `train_fields`: [train] fields."""
        import dataclasses

        from gpubox.config import APP_FILE, TrainConfig, load_app
        from gpubox.detect.hub import fetch

        app_dir = self.tmp / f"test-{name}"
        extra = ("--instance-type", instance_type) if instance_type else ()
        dep = self.init_app(app_dir, "train", "init", *extra)
        assert dep.startswith("test-"), dep  # else no sweep takes its runs/<id>/
        cfg = load_app(app_dir / APP_FILE)
        if model:
            cfg.model, cfg.revision = model, fetch(model).sha
        cfg.train = dataclasses.replace(cfg.train or TrainConfig(), **train_fields)
        rewrite_app(app_dir, cfg)
        return dep, app_dir

    def wait_run(self, dep: str, timeout_s: float = 2400) -> dict:
        """`gpubox status --json` of a training run every 30 s until its job has ended (trained, stopped or failed):
        that status doc. A timeout names the last state and SecondaryStatus read."""
        from gpubox.targets.sagemaker.train import ENDED

        deadline, doc = time.monotonic() + timeout_s, {}
        while time.monotonic() < deadline:
            r = self.cli("status", "-d", dep, "--json", timeout=300)
            assert r.returncode == 0, r.stderr.decode()[-2000:]
            doc = json.loads(r.stdout)
            if doc["state"] in ENDED:
                return doc
            time.sleep(30)
        job = doc.get("job") or {}
        raise TimeoutError(f"{dep} still {doc.get('state')} ({job.get('secondary_status')}) after {timeout_s:.0f} s")

    def job_times(self, job: str) -> dict:
        """A training job's seconds in each SecondaryStatus it passed (starting_s, downloading_s, training_s...), and
        SageMaker's training and billable seconds, read as admin: what the T2s record of each run."""
        d = self.admin.client("sagemaker").describe_training_job(TrainingJobName=job)
        out = {
            f"{t['Status'].lower()}_s": round((t["EndTime"] - t["StartTime"]).total_seconds(), 1)
            for t in d.get("SecondaryStatusTransitions", [])
            if t.get("EndTime")
        }
        return {
            **out,
            "TrainingTimeInSeconds": d.get("TrainingTimeInSeconds"),
            "BillableTimeInSeconds": d.get("BillableTimeInSeconds"),
        }

    def retarget(self, app_dir: Path, model: str, **fields) -> None:
        """Point a test app at another model, as a user editing gpubox.toml would: init the model into a scratch
        directory (Hub reads only), copy its model, revision, task and app/ (a Ray task's app; none for vLLM and
        TEI) into app_dir, keeping the deployment ID, apply `fields` (engine, engine_args, goal: each replaces
        init's, as init_model's do), and then write [invoke] and its example for the engine the plan will select
        with those fields, so the smoke request fits the contract plan checks (plan refuses smoke-route or
        smoke-shape otherwise). The next deploy recreates the IC on the same endpoint (render.reconcile).

        The engine comes from plan's own selection (prepare.select_engine, on the same Hub files), with the quality
        risks `fields` set accepted: retarget only learns the engine from it, and plan gates the risk again
        (--accept-quality-risk: `plan(..., accept_quality_risk=True)`)."""
        import shutil

        from gpubox.config import APP_FILE, load_app
        from gpubox.detect import detect
        from gpubox.detect.rules import staged_bytes
        from gpubox.scaffold.invoke import write_invoke
        from gpubox.targets.prepare import select_engine

        scratch = self.tmp / f"scratch-{secrets.token_hex(3)}"
        # init=True: the scratch app only lends its fields to app_dir, whose tag stays; it is never deployed
        r = self.cli("init", model, "--dir", str(scratch), "--json", timeout=180, init=True)
        assert r.returncode == 0, r.stderr.decode()
        new, cfg = load_app(scratch / APP_FILE), load_app(app_dir / APP_FILE)
        cfg.model, cfg.revision, cfg.task, cfg.task_hint = new.model, new.revision, new.task, new.task_hint
        cfg.engine_args, cfg.engine = dict(new.engine_args), ""
        for key, value in fields.items():
            setattr(cfg, key, value)
        shutil.rmtree(app_dir / "app", ignore_errors=True)
        if (scratch / "app").is_dir():
            shutil.copytree(scratch / "app", app_dir / "app")
        found = detect(cfg.model, cfg.revision)
        sel = select_engine(cfg, found.meta, found.files, staged_bytes(found.meta), True)
        if sel.engine == "ray":  # a Ray task's [invoke] and examples are init's own
            cfg.invoke = new.invoke
            shutil.copytree(scratch / "examples", app_dir / "examples", dirs_exist_ok=True)
        else:
            mask = found.files.tokenizer_config.get("mask_token")
            cfg.invoke = write_invoke(app_dir, task=sel.task, engine=sel.engine, dep=cfg.deployment, mask_token=mask)
        rewrite_app(app_dir, cfg)

    def leftovers(self, dep: str, prefixes: tuple[str, ...] = ()) -> list[dict]:
        return reap.find(self.admin, dep, s3_prefixes=prefixes)

    def standing(self, dep: str, prefixes: tuple[str, ...] = ()) -> list[dict]:
        """What `down` should have removed that the reaper finds and a Describe (or an S3 list) still confirms. The
        tagging index lags a delete, so a resource `down` just removed can still be listed for a while. SageMaker's
        lineage entities outlive `down` by design (the receipt sums them up; the reaper removes test apps' ones). A
        shared blob another holder has now isn't this run's leftover either: `make test-aws` runs tests in parallel, and
        another test may stage the same weights or bundle again right after this `down` removed them."""
        found = [i for i in self.leftovers(dep, prefixes) if i["kind"] not in reap.LINEAGE]
        if any(i["kind"] == "s3-prefix" for i in found):
            held = self.held_by_others(dep, prefixes)
            found = [i for i in found if not (i["kind"] == "s3-prefix" and i["name"] in held)]
        return [i for i in found if not reap._gone(self.admin, i)]

    def held_by_others(self, dep: str, prefixes: tuple[str, ...]) -> set[str]:
        """Which of a deployment's blobs (`s3://<bucket>/<key>`) another holder has right now, read as admin: a
        gpubox-* Model this deployment's ledger doesn't own (`down` leaves it standing) that references the blob, or
        another deployment's lease on it that is under 24 h old or whose deployment still has a gpubox-* Model. This
        is what `down`'s receipt must keep, computed apart from gpubox's own rule."""
        from datetime import timedelta

        from gpubox import state
        from gpubox.ledger import Ledger

        bucket = f"gpubox-{self.account}-{REGION}"
        own = {r.name for r in Ledger(state.ledger_path(dep)).replay().live() if r.resource_kind == "model"}
        smc, s3 = self.admin.client("sagemaker"), self.admin.client("s3")
        models, refs = [], set()
        for page in smc.get_paginator("list_models").paginate(NameContains="gpubox-"):
            for m in page["Models"]:
                if m["ModelName"].startswith("gpubox-") and m["ModelName"] not in own:
                    models.append(m["ModelName"])
                    c = smc.describe_model(ModelName=m["ModelName"]).get("PrimaryContainer", {})
                    refs.add(c.get("ModelDataSource", {}).get("S3DataSource", {}).get("S3Uri", ""))
                    refs.update(a["S3DataSource"]["S3Uri"] for a in c.get("AdditionalModelDataSources", []))
        held, now = set(), datetime.now(timezone.utc)
        for key in prefixes:
            blob = f"s3://{bucket}/{key}"
            if any(r and (r.startswith(blob) or blob.startswith(r)) for r in refs):
                held.add(blob)
            listed = s3.list_objects_v2(Bucket=bucket, Prefix=f"leases/{key.rstrip('/')}/").get("Contents", [])
            for o in listed:
                holder = o["Key"].rsplit("/", 1)[-1]
                fresh = now - o["LastModified"] <= timedelta(hours=24)
                if holder != dep and (fresh or any(n.startswith(f"gpubox-{holder}-") for n in models)):
                    held.add(blob)
        return held

    def blobs(self, prefixes: Iterable[str]) -> dict[str, tuple[str, str]]:
        """Every object under each bucket prefix and under its leases, by key: its ETag and LastModified, read as
        admin. Two reads that are equal show nothing was uploaded, replaced, leased or deleted between them."""
        from gpubox.ship import leases

        bucket, s3 = f"gpubox-{self.account}-{REGION}", self.admin.client("s3")
        out = {}
        for k in prefixes:
            for prefix in (k, leases.lease_prefix(k)):
                for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
                    out |= {o["Key"]: (o["ETag"], o["LastModified"].isoformat()) for o in page.get("Contents", [])}
        return out

    def ic_streams(self, dep: str, since_ms: int, *, lines: int = 0, endpoint: bool = False) -> list[dict]:
        """The IC's log streams (a stream for each copy, named for its instance), read as admin, oldest first: each
        one's name, its creation, first and last line in seconds from `since_ms` (epoch ms), and with `lines` its last
        lines (at most 300 characters each). Where a copy's time went, and what an old copy said as it stopped, when
        an apply's own phase is one span (a start, an update in place). The last-line time is CloudWatch's
        lastEventTimestamp, which it updates late (the rolling T2's old copy read -120.3 s with lines up to 20.0 s):
        the tail's own times are the ones to read. `endpoint`: the endpoint's log group instead (render.ResourceNames), for
        what SageMaker itself wrote there; a group not made yet reads as no stream."""
        from gpubox.targets.sagemaker import render

        group, logs, out = render.ResourceNames.of(dep).log_groups[0 if endpoint else 1], self.admin.client("logs"), []
        rel = lambda ms: None if ms is None else round((ms - since_ms) / 1000, 1)  # noqa: E731
        try:
            pages = list(logs.get_paginator("describe_log_streams").paginate(logGroupName=group))
        except logs.exceptions.ResourceNotFoundException:
            return out
        for page in pages:
            for st in page["logStreams"]:
                item = {
                    "stream": st["logStreamName"],
                    "created_s": rel(st["creationTime"]),
                    "first_line_s": rel(st.get("firstEventTimestamp")),
                    "last_line_s": rel(st.get("lastEventTimestamp")),
                }
                if lines:
                    got = logs.get_log_events(
                        logGroupName=group, logStreamName=st["logStreamName"], limit=lines, startFromHead=False
                    )["events"]
                    item["tail"] = [(rel(e["timestamp"]), e["message"][:300]) for e in got]
                out.append(item)
        return sorted(out, key=lambda x: x["created_s"])

    def utilization(self, dep: str, start: float, end: float) -> dict[str, list[tuple[int, float]]]:
        """The 1-minute maxima of the IC's and its endpoint's utilization from `start` to `end` (epoch s), read as
        admin from CloudWatch, as (seconds from `start`, percent) pairs: each copy's CPU and memory over its
        reservation (/aws/sagemaker/InferenceComponents), and the instances' CPU, memory and disk
        (/aws/sagemaker/Endpoints). SageMaker publishes both with detailed observability off. Whether a copy ran out of
        memory, or its instance's disk filled, as it stopped answering (the rolling T2's outage of 2026-10-17, whose
        old copy's log just ends). Read a few minutes after `end` at the earliest: CloudWatch publishes late."""
        from gpubox.targets.sagemaker import render

        n = render.ResourceNames.of(dep)
        ic = [{"Name": "InferenceComponentName", "Value": n.ic}]
        variant = [{"Name": "EndpointName", "Value": n.endpoint}, {"Name": "VariantName", "Value": "AllTraffic"}]
        metrics = {
            "ic_cpu": ("/aws/sagemaker/InferenceComponents", "CPUUtilizationNormalized", ic),
            "ic_memory": ("/aws/sagemaker/InferenceComponents", "MemoryUtilizationNormalized", ic),
            "cpu": ("/aws/sagemaker/Endpoints", "CPUUtilization", variant),
            "memory": ("/aws/sagemaker/Endpoints", "MemoryUtilization", variant),
            "disk": ("/aws/sagemaker/Endpoints", "DiskUtilization", variant),
        }
        queries = [
            {
                "Id": key,
                "MetricStat": {
                    "Metric": {"Namespace": ns, "MetricName": name, "Dimensions": dims},
                    "Period": 60,
                    "Stat": "Maximum",
                },
            }
            for key, (ns, name, dims) in metrics.items()
        ]
        got = self.admin.client("cloudwatch").get_metric_data(
            MetricDataQueries=queries,
            StartTime=datetime.fromtimestamp(start - 120, timezone.utc),
            EndTime=datetime.fromtimestamp(end + 120, timezone.utc),
        )["MetricDataResults"]
        return {
            r["Id"]: sorted(
                (round(ts.timestamp() - start), round(v, 1)) for ts, v in zip(r["Timestamps"], r["Values"], strict=True)
            )
            for r in got
        }

    def platform_record(self, dep: str, wall: float) -> dict:
        """What a copy's own log can't say (Task 20 fix 7: the rolling T2's old copy's log just ends, 5 s into the
        update, with no shutdown line): SageMaker's lines in the endpoint's log group (ic_streams) and the copy's and
        the instances' 1-minute CPU, memory and disk (utilization), from `wall` (epoch s) to now. A read that fails
        is recorded as its error, so the caller's own assertion still reports."""
        from botocore.exceptions import BotoCoreError, ClientError

        reads = {
            "endpoint_streams": lambda: self.ic_streams(dep, int(wall * 1000), lines=40, endpoint=True),
            "utilization": lambda: self.utilization(dep, wall, time.time()),
        }
        out: dict = {}
        for key, read in reads.items():
            try:
                out[key] = read()
            except (ClientError, BotoCoreError) as e:
                out[key] = {"error": f"{type(e).__name__}: {e}"[:300]}
        return out

    def model_dir_left(self, dep: str, prefixes: Iterable[str]) -> list[str]:
        """The deployment's model prefixes (bundles/models/<digest>/) still holding objects with no lease on them
        (review E-14): `down` removes the prefix, or keeps it for another live holder, whose lease is then there. Read
        as admin. `dep` names the failing deployment for the caller's message only."""
        from gpubox.ship import leases, model_dir

        bucket, s3 = f"gpubox-{self.account}-{REGION}", self.admin.client("s3")
        there = [
            k
            for k in prefixes
            if k.startswith(model_dir.PREFIX) and s3.list_objects_v2(Bucket=bucket, Prefix=k, MaxKeys=1).get("KeyCount")
        ]
        lease_keys = [
            o["Key"]
            for k in there
            for o in s3.list_objects_v2(Bucket=bucket, Prefix=leases.lease_prefix(k)).get("Contents", [])
        ]
        return reap.unleased_models(there, lease_keys)

    def byoc_image(self) -> str:
        """Spike C's stdlib server (tests/spike/ds/byoc/, Task 13's own image), built and pushed as
        gpubox/test-byoc-<run>:v1, the repo created as admin as test_t2_own_image.py creates its own; the image URI
        with its tag. drop_repos deletes the repo (and t2.reap, which sweeps test-* ECR repos, any it missed). It
        serves where its PORT env says, 8080 by default: SageMaker pings 8080."""
        from tests.spike.ds import ds

        run = run_id("byoc")
        local, repo = f"gpubox-t2-byoc:{run}", f"gpubox/test-{run}"
        ds.build(REPO / "tests" / "spike" / "ds" / "byoc", local, {})
        uri = ds.create_repo(self.admin, ds.new_run("own-image"), repo)
        self.repos.append(repo)
        ds.push(self.admin, local, f"{uri}:v1")
        return f"{uri}:v1"

    def drop_repos(self) -> None:
        """Delete every repo byoc_image made, with its images (gpubox never deletes an image: the harness does)."""
        ecr = self.admin.client("ecr")
        while self.repos:
            with contextlib.suppress(ecr.exceptions.RepositoryNotFoundException):  # gone already
                ecr.delete_repository(repositoryName=self.repos.pop(), force=True)

    def reap(self, dep: str, prefixes: tuple[str, ...] = ()) -> list[dict]:
        """The backstop: delete whatever the run left, and return what's still there afterwards. It never deletes a
        shared, content-addressed blob (gpubox's own `down` removes one no other holder has, and `standing` checks
        it), only this run's own leases, spike/<run>/ keys and resources, and `prefixes`, this run's own bucket
        prefixes (a training run's runs/<id>/, which one run's reap doesn't take on its own)."""
        assert not any(p.startswith(reap.SHARED) for p in prefixes), prefixes  # never a shared blob
        got = self.admin.client("sts").get_caller_identity()["Account"]
        assert got == self.account, f"identity pin failed before teardown: {got}, want {self.account}"
        return reap.reap(self.admin, self.leftovers(dep, prefixes), apply=True)


def setup(home: Path, tmp: Path, setenv, delenv) -> T2:
    config = write_config(tmp / "aws-config")
    for k in CLEARED:
        delenv(k, raising=False)
    setenv("AWS_CONFIG_FILE", str(config))
    setenv("AWS_SHARED_CREDENTIALS_FILE", str(AWS_CREDENTIALS))
    gpubox_dir = home / ".gpubox"
    gpubox_dir.mkdir(mode=0o700, exist_ok=True)
    (gpubox_dir / "config.toml").write_text(f'[aws]\nprofile = "{PROFILE}"\nregion = "{REGION}"\nstack = "gpubox"\n')
    return T2(home=home, tmp=tmp, config=config, admin=admin_session(config))


def rewrite_app(app_dir: Path, cfg) -> None:
    """An edited gpubox.toml (merge review init-1): write_app makes only a new file (R2), so the edit replaces the one
    init wrote, as a user's editor would. Every T2 edit goes through here."""
    from gpubox.config import APP_FILE, write_app

    (app_dir / APP_FILE).unlink(missing_ok=True)
    write_app(app_dir / APP_FILE, cfg)


NETWORK = "GPUBOX_T2_NETWORK"  # the A/B's switch (Task 20 fix 7): open, or unset for v 3's isolated default


def network_switch(app_dir: Path) -> str:
    """The rolling and one-prefix T2s' network, for the A/B of Task 20 fix 7: with GPUBOX_T2_NETWORK=open, network =
    "open" in the app's gpubox.toml (call it before the first plan); unset, the file stays as init wrote it (v 3:
    isolated). Returns the setting, for the test's evidence. Any other value is refused, so a typo can't run the
    isolated arm under the open one's name."""
    from gpubox.config import APP_FILE, load_app

    value = os.environ.get(NETWORK, "")
    if value not in {"", "open"}:
        raise ValueError(f"{NETWORK}={value!r}: set it to open, or leave it unset")
    if value:
        cfg = load_app(app_dir / APP_FILE)
        cfg.network = "open"
        rewrite_app(app_dir, cfg)
    return value or "isolated"


def run_id(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(3)}"


def plan(command: str, app_dir: Path, *, accept_quality_risk: bool = False) -> dict:
    """The full plan document, made the way the CLI makes it (gpubox.targets.make_plan). `down`, `stop` and `start`
    plan what is deployed (the ledger and the deploy's plan fields), never gpubox.toml (SageMakerTarget.config_for).
    `accept_quality_risk`: `gpubox plan --accept-quality-risk` (an [engine_args] hf_overrides, say)."""
    from gpubox import targets
    from gpubox.config import APP_FILE, UserConfig, load_app
    from gpubox.targets.sagemaker.target import SageMakerTarget

    user, cfg = UserConfig.load(), load_app(app_dir / APP_FILE)
    if command in targets.FROM_DEPLOYED:
        cfg = SageMakerTarget().config_for(command, cfg.deployment)
    return targets.make_plan(command, cfg, user, region=user.aws.region, accept_quality_risk=accept_quality_risk)


def phase_seconds(events: list[dict], *, since: int, phase: str) -> float:
    """The `seconds` of the last succeeded `phase` event after the first `since` events (pure): the events file holds
    every command of a deployment, so a test counts them before the command it times (test_t2_redeploy's way)."""
    got = [
        e["detail"]["seconds"]
        for e in events[since:]
        if e["phase"] == phase and e["status"] == "succeeded" and "seconds" in e["detail"]
    ]
    assert got, f"no succeeded {phase} event with seconds after the first {since}"
    return got[-1]


def model_request(doc: dict) -> dict:
    """The CreateModel request of a plan's request set (R52: the T2 files share this one)."""
    return next(r["request"] for r in doc["requests"] if r["kind"] == "model")


def finding(findings: list[str], what: str, **numbers: object) -> None:
    """Record what an engine, SageMaker or a model did that the test expected otherwise: printed as it happens, with
    its numbers, and asserted empty only at the very end, after down and the reaper, so the rest of the run still
    runs (R52: the T2 files share this one; final review T-5)."""
    line = f"{what} {json.dumps(numbers, default=str)}"
    print(f"\nFINDING {line}", flush=True)
    findings.append(line)


def measured(what: str, **numbers: object) -> None:
    """Print what a T2 measured for the docs (M1c Task 13: a MEASURED line the main session copies into
    docs/verification.md; pytest shows a passed test's lines with -rP)."""
    print(f"\nMEASURED {what} {json.dumps(numbers, default=str)}", flush=True)


def deploy(doc: dict, approve_plan) -> dict:
    """Apply an approved deploy plan as the CLI does after consent (`approve_plan`: tests/conftest.py's fixture), its
    events in the deployment's own file (R52: the T2 files share this one)."""
    from gpubox import targets

    return targets.get("sagemaker").apply(doc, approve_plan(doc), emitter(doc["deployment"]))


def operator(dep: str):
    """The operator role for a harness step that writes outside a plan (T2 only). gpubox itself assumes it only in
    Target._approved (tests/unit/test_operator_paths.py); the harness builds the same session from the same pieces,
    with no session policy, pinned to the test account."""
    from gpubox.config import UserConfig
    from gpubox.targets import aws_session
    from gpubox.targets.sagemaker import aws

    user = UserConfig.load()
    source = aws_session.source_session(user.aws.profile, REGION)
    stack = aws.read_stack(source, user.aws.stack, REGION)
    a = aws.Aws(aws.assume(source, stack.role_arn, REGION, name=aws.session_name(dep)), ACCOUNT, REGION, stack, True)
    aws.pin(a, ACCOUNT, REGION)
    return a


def reader(dep: str):
    """What gpubox's reads and invokes use: the operator role by name (aws.connect, write=False), assumed from the
    test profile and pinned to the account."""
    from gpubox.config import UserConfig
    from gpubox.targets.sagemaker import aws

    return aws.connect(UserConfig.load(), region=REGION, deployment=dep, write=False)


def emitter(dep: str):
    from gpubox import state
    from gpubox.events import Emitter

    return Emitter(dep, path=state.events_path(dep), json_out=False, echo=False)


@contextlib.contextmanager
def proxy() -> Generator[UiServer, None, None]:
    """gpubox ui in this process on a free 127.0.0.1 port, with its /r/ surface and the test HOME's proxy key."""
    from gpubox.ui.server import UiServer

    srv = UiServer(0).start_in_thread()
    try:
        yield srv
    finally:
        srv.stop()


def page(srv: UiServer) -> httpx.Client:
    """An httpx client holding the page's launch-token cookie and CSRF header, as a browser tab would: the handshake
    tests/harness/ui_client.py's client() makes (the launch token for its cookie), with the Origin, CSRF and
    Sec-Fetch-Site headers its post() sends on every request: gpubox ui refuses a POST that doesn't say same-origin
    (sec-fetch-site-required), as every current browser's fetch from the page does (test_t2_expectations)."""
    from gpubox.ui.server import CSRF_HEADER
    from tests.harness.ui_client import client

    c = client(srv)
    c.headers.update(
        {"origin": f"http://127.0.0.1:{srv.launch.port}", CSRF_HEADER: srv.launch.csrf, "sec-fetch-site": "same-origin"}
    )
    return c


def blob_prefixes(doc: dict) -> tuple[str, ...]:
    """The bucket keys a deploy plan writes (its bundle and weights), for the reaper's check."""
    from gpubox.ship import leases

    return tuple(r["name"].split("/", 3)[3] for r in doc["requests"] if r["kind"] in leases.BLOB_KINDS)


def ledger_prefixes(dep: str) -> tuple[str, ...]:
    """Every bucket key a deployment's ledger recorded (its bundles and weights prefix), for the reaper's check."""
    from gpubox import state
    from gpubox.ledger import Ledger

    return tuple(dict.fromkeys(b["prefix"] for b in Ledger(state.ledger_path(dep)).replay().blobs))


def down_record(dep: str, receipt: dict) -> dict:
    """What a training run's `down` showed of SageMaker (M1c Task 10's open questions), for `measured`: each job's
    seconds from the ledger record before its `deleted` one (DeleteTrainingJob then Deleting until Describe says not
    found; the first job's starts at the end of down-stop-billing), against writer.DELETE_DEADLINE_S; how many trial
    components down had to delete itself (0: DeleteTrainingJob took them); and each job's billed seconds as the
    receipt has them (BillableTimeInSeconds, else TrainingTimeInSeconds)."""
    from itertools import pairwise

    from gpubox import state
    from gpubox.events import parse_ts
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker.writer import DELETE_DEADLINE_S

    recs = Ledger(state.ledger_path(dep)).records()
    deleting = [
        round((parse_ts(r["ts"]) - parse_ts(prev["ts"])).total_seconds(), 1)
        for prev, r in pairwise(recs)
        if r["kind"] == "deleted" and r.get("resource_kind") == "training-job"
    ]
    return {
        "job_delete_s": deleting,
        "deadline_s": DELETE_DEADLINE_S,
        "trial_components_down_deleted": sum(x["kind"] == "trial-component" for x in receipt["deleted"]),
        "jobs": len(receipt["training_jobs"]),
        "billable_s": [j["billable_s"] for j in receipt["training_jobs"]],
    }


def gone_prefixes(prefixes: tuple[str, ...], receipt: dict) -> tuple[str, ...]:
    """The prefixes `down` didn't keep: a blob another gpubox-* Model still references stays (the shared-object
    rule), so only the rest must be gone."""
    kept = {k["name"].split("/", 3)[3] for k in receipt["kept"]}
    return tuple(p for p in prefixes if p not in kept)


def wait_event(dep: str, phase: str, status: str, timeout_s: float, since=None) -> dict:
    """Wait for `phase` to reach `status`. Any `failed` event (at or after `since`) ends the wait at once: a failure
    in another phase means `phase` will never come."""
    from gpubox import state
    from gpubox.events import read_events

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        for e in reversed(read_events(state.events_path(dep), since)):
            if e["status"] == "failed":
                raise AssertionError(f"{dep}: {e['phase']} failed while waiting for {phase} {status}: {e.get('error')}")
            if e["phase"] == phase and e["status"] == status:
                return e
        time.sleep(5)
    raise TimeoutError(f"no {phase} {status} for {dep} within {timeout_s}s")


def wait_in_service(admin, dep: str, *, instances: int = 1, timeout_s: float = 1200) -> None:
    """Until the deployment's endpoint is InService again with its surge instance gone (Task 17A, review R2-11): about
    600 s after an update in place SageMaker releases the surge instance, the endpoint is Updating for a minute or
    more, and a plan then is refused busy. The endpoint stays InService with both instances until that release, so
    InService alone would pass at once: it waits for the endpoint's current and desired instances back down to
    `instances` (the copies' floor: one copy an instance) as well. Read-only (DescribeEndpoint every 15 s); fails with
    the last status and count it saw on timeout."""
    sm, name, deadline, last = admin.client("sagemaker"), f"gpubox-{dep}", time.monotonic() + timeout_s, None
    while time.monotonic() < deadline:
        d = sm.describe_endpoint(EndpointName=name)
        variant = next(iter(d.get("ProductionVariants") or []), {})
        count = max(variant.get("CurrentInstanceCount") or 0, variant.get("DesiredInstanceCount") or 0)
        last = (d["EndpointStatus"], count)
        if d["EndpointStatus"] == "InService" and count <= instances:
            return
        time.sleep(15)
    raise AssertionError(f"{name} still {last} (status, instances) after {timeout_s:.0f} s")


def assert_scaling_armed(admin, dep: str, *, wake: str | None = None, windowed: bool = True, held: bool = True) -> None:
    """Scale to zero as deployed: the scalable target at min 0 and max 1 and target tracking. With wake = "start" (the
    default, P6 design 3.6) that is all: no wake policy, no wake alarm. With wake = "traffic", the wake policy too,
    and the wake alarm acting on its ARN; apply fills that ARN in at create time, so only a Describe can show it's
    right. `windowed`: both warm-window actions are set, each Min 0 / Max 0 at a one-time at() time. `held`: right
    after an apply that ended serving, min copies is 1 until its end, gpubox-<id>-idle-from (Min 0 at done plus the
    idle tail, one-time, still to come: human, 2026-10-17); False after a failed apply, which releases at once."""
    from gpubox.config import WAKE_DEFAULT
    from gpubox.targets.sagemaker.render import MAX_COPIES, MIN_COPIES

    wake = wake or WAKE_DEFAULT
    rid, dim = f"inference-component/gpubox-{dep}", "sagemaker:inference-component:DesiredCopyCount"
    aas = admin.client("application-autoscaling")
    found = aas.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[rid], ScalableDimension=dim)[
        "ScalableTargets"
    ]
    lo = 1 if held else MIN_COPIES
    assert [(t["MinCapacity"], t["MaxCapacity"]) for t in found] == [(lo, MAX_COPIES)], found
    pols = {
        p["PolicyName"]: p
        for p in aas.describe_scaling_policies(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=dim)[
            "ScalingPolicies"
        ]
    }
    tt, wake_policy = f"gpubox-{dep}-tt", f"gpubox-{dep}-wake"
    alarms = admin.client("cloudwatch").describe_alarms(AlarmNames=[f"gpubox-{dep}-wake-alarm"])["MetricAlarms"]
    if wake == "traffic":
        assert set(pols) == {tt, wake_policy}, sorted(pols)
        assert (pols[tt]["PolicyType"], pols[wake_policy]["PolicyType"]) == ("TargetTrackingScaling", "StepScaling")
        assert [a["AlarmActions"] for a in alarms] == [[pols[wake_policy]["PolicyARN"]]], alarms
    else:
        assert set(pols) == {tt} and pols[tt]["PolicyType"] == "TargetTrackingScaling", sorted(pols)
        assert alarms == [], [a["AlarmName"] for a in alarms]
    actions = aas.describe_scheduled_actions(ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=dim)[
        "ScheduledActions"
    ]
    window = {a["ScheduledActionName"]: a for a in actions if a["ScheduledActionName"] != f"gpubox-{dep}-idle-from"}
    end = next((a for a in actions if a["ScheduledActionName"] == f"gpubox-{dep}-idle-from"), None)
    if held:
        assert end is not None and end["ScalableTargetAction"] == {"MinCapacity": 0}, end
        at = re.fullmatch(r"at\(([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})\)", end["Schedule"])
        assert at is not None, end["Schedule"]
        when = datetime.strptime(at[1], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        assert when > datetime.now(timezone.utc), when  # still to come: the copy is held
    if not windowed:
        assert window == {}, sorted(window)
        return
    assert sorted(window) == [f"gpubox-{dep}-warm-until", f"gpubox-{dep}-warm-until-2"], sorted(window)
    for a in window.values():
        schedule = a["Schedule"]
        assert re.fullmatch(r"at\([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\)", schedule), schedule
        target = a["ScalableTargetAction"]
        assert (target.get("MinCapacity"), target.get("MaxCapacity")) == (0, 0), target
