"""Pinned engine images run locally for T1 (task-endpoints plan Tasks 13 and 16): pulled with a read-only ECR login
into a private DOCKER_CONFIG (your own ~/.docker is never written), the model's files at /opt/ml/model, on an
--internal Docker network with no published ports (nothing reachable from outside this machine). The host reaches
the container by its bridge IP (Linux). Every container and network serve() starts is named NAME_PREFIX... and is
removed by that name when serve() ends, passed or failed."""

from __future__ import annotations

import base64
import contextlib
import fcntl
import importlib.metadata
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import urlparse

import boto3
import botocore.session
import httpx
from huggingface_hub import hf_hub_download

from gpubox.bench import load
from gpubox.detect.hub import fetch
from gpubox.ship.weights import select
from gpubox.targets.sagemaker.engine_env import WEIGHTS_DIR
from tests.harness import testenv
from tests.spike import sm

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

T = TypeVar("T")
DOCKER = shutil.which("docker") or "docker"  # a full path: no PATH lookup in the child (ruff S607)
CHILD_PATH = "/usr/bin:/bin:/usr/local/bin"
WEIGHTS = WEIGHTS_DIR  # where SageMaker puts the Model's primary data source (imported, never copied: T-8)
NAME_PREFIX = "gpubox-t1-"  # every container and network serve() starts (docker ps -a --filter name=^gpubox-t1-)
# The label serve() puts on each: the pid of the test process that started it, so a sweep removes only what a run
# that has ended left, never another T1 session's live containers (final re-review RR-2)
OWNER_LABEL = "gpubox.t1.owner"


def owner() -> str:
    """This process's owner label value (OWNER_LABEL): its pid."""
    return str(os.getpid())


TAIL = 3000  # the characters of a container's output an error quotes
LONG_TEXT = "gpubox deploys models to your own account " * 120  # past 512 tokens: AUTO_TRUNCATE cuts at the maximum
THROUGHPUT = Path(__file__).resolve().parents[2] / "docs/spikes/te/tei-throughput.json"
DAEMON = ("DOCKER_HOST", "DOCKER_CONTEXT")  # which Docker daemon the CLI talks to: passed through when set
# The models' staged files, kept between runs (Task 13 review N6): git-ignored, beside the tests' locks
WEIGHTS_CACHE = "t1-weights"
# A measured rate is written to tei-throughput.json only when you ask (Task 13 review M6): T1 runs anywhere, and
# REF_IPS is pinned to the file, so an unasked run on another machine never moves the evidence
RECORD_RATES = "GPUBOX_RECORD_RATES"


def _env(config: Path) -> dict[str, str]:
    """The docker CLI's environment: the private DOCKER_CONFIG, a fixed PATH, and the daemon you point it at
    (DOCKER_HOST, DOCKER_CONTEXT: rootless Docker, say) when set."""
    chosen = {k: os.environ[k] for k in DAEMON if os.environ.get(k)}
    return {"DOCKER_CONFIG": str(config), "PATH": CHILD_PATH, **chosen}


def docker(*args: str, config: Path, timeout: float = 1800, check: bool = True) -> str:
    """The docker CLI with the private DOCKER_CONFIG: its stdout. With `check`, a failure raises with docker's own
    stderr."""
    r = subprocess.run(
        [DOCKER, *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        env=_env(config),
    )
    if check and r.returncode != 0:
        raise RuntimeError(f"docker {args[0]} exited {r.returncode}: {r.stderr.strip()[-TAIL:]}")
    return r.stdout.strip()


def logs(name: str, config: Path) -> str:
    """A container's own output, its stdout and stderr merged as `docker logs` prints them."""
    r = subprocess.run(
        [DOCKER, "logs", name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
        env=_env(config),
    )
    return r.stdout


def has_image(image_uri: str, config: Path) -> bool:
    r = subprocess.run(
        [DOCKER, "image", "inspect", "--format", "{{.Id}}", image_uri],
        capture_output=True,
        timeout=60,
        check=False,
        env=_env(config),
    )
    return r.returncode == 0


def _read_only(region: str) -> boto3.Session:
    """The test read-only profile from the AWS files tests.harness.testenv resolves (tests.spike.sm's, GPUBOX_AWS_CONFIG_FILE
    first); only read."""
    bs = botocore.session.Session()
    bs.set_config_variable("config_file", str(sm.AWS_CONFIG))
    bs.set_config_variable("credentials_file", str(sm.AWS_CREDENTIALS))
    return boto3.Session(botocore_session=bs, profile_name=sm.RO_PROFILE, region_name=region)


def pull(image_uri: str, docker_config: Path) -> None:
    """The pinned image into the local Docker, once: nothing when Docker has it (a digest-pinned image is those bytes),
    else one read-only AWS call, ecr:GetAuthorizationToken with the test read-only profile, and `docker login` with
    its token into the private `docker_config`, logged out again after the pull. The identity pin is the token's own
    registry (proxyEndpoint: the caller's account), so the pull makes no other AWS call, and a token for another
    account than GPUBOX_AWS_ACCOUNT is never used. An ECR token is good for every registry the principal may pull
    from, AWS's DLC registries included."""
    docker_config.mkdir(parents=True, exist_ok=True)
    if has_image(image_uri, docker_config):
        return
    reason = testenv.missing(("GPUBOX_AWS_ACCOUNT", "GPUBOX_AWS_RO_PROFILE"), sm.AWS_CONFIG, sm.AWS_CREDENTIALS)
    if reason:
        raise RuntimeError(f"identity pin: {reason}")
    registry = image_uri.split("/", 1)[0]  # <account>.dkr.ecr.<region>.amazonaws.com
    _login(registry, docker_config)
    try:
        docker("pull", image_uri, config=docker_config, timeout=3600)
    finally:
        docker("logout", registry, config=docker_config, check=False)


def public_pull(image: str, docker_config: Path) -> None:
    """A public-ECR image by digest into the local Docker, once: anonymous, with no login and no AWS call (the SGLang
    DLC's public mirror)."""
    docker_config.mkdir(parents=True, exist_ok=True)
    if not has_image(image, docker_config):
        docker("pull", image, config=docker_config, timeout=3600)


# The SGLang adapter's coverage inside the DLC (plan Task 3 step 8, I11): git-ignored, mounted at /cov
SGLANG_COV = Path(__file__).resolve().parents[2] / "build/t1-sglang"
SGLANG_COVERAGERC = """[run]
source = /opt/ml/model/gpubox_sglang
data_file = /cov/out/containers-sglang.coverage
branch = true
parallel = true
sigterm = true
"""


def sglang_coverage() -> Path:
    """SGLANG_COV, ready for a container's adapter to record its lines: the dev group's own coverage version, as a
    wheel for the DLC's Python 3.12 (the dev venv's is for its own Python), in site/ with a sitecustomize.py that starts
    it (PYTHONPATH=/opt/ml/model:/cov/site, COVERAGE_PROCESS_START=/cov/coveragerc), and out/ for the data files. The
    install runs once (uv pip install --target); branch = true as gpubox's own [tool.coverage.run], or combining fails
    (N1)."""
    site, version = SGLANG_COV / "site", importlib.metadata.version("coverage")
    if not (site / f"coverage-{version}.dist-info").is_dir():
        uv = shutil.which("uv") or "uv"
        subprocess.run(
            [
                uv,
                "pip",
                "install",
                "--quiet",
                "--target",
                str(site),
                "--python-version",
                "3.12",
                "--python-platform",
                "x86_64-manylinux_2_28",
                "--only-binary",
                ":all:",
                f"coverage=={version}",
            ],
            check=True,
            capture_output=True,
            timeout=600,
        )
    (site / "sitecustomize.py").write_text("import coverage\n\ncoverage.process_startup()\n", encoding="utf-8")
    (SGLANG_COV / "coveragerc").write_text(SGLANG_COVERAGERC, encoding="utf-8")
    (SGLANG_COV / "out").mkdir(exist_ok=True)
    return SGLANG_COV


def ecr_token(registry: str) -> tuple[str, str]:
    """The read-only ECR login (user, password) for `registry` (<account>.dkr.ecr.<region>.amazonaws.com): one
    ecr:GetAuthorizationToken with the test read-only profile, the only AWS call. The identity pin is the token's own
    registry (proxyEndpoint: the caller's account), so a token for another account than GPUBOX_AWS_ACCOUNT is never
    used. T1's docker login and the k3d tier's registries.yaml (tests/harness/kube_harness.py) both take it from here."""
    data = _read_only(registry.split(".")[3]).client("ecr").get_authorization_token()["authorizationData"][0]
    if (urlparse(data["proxyEndpoint"]).hostname or "").split(".")[0] != sm.ACCOUNT:
        raise RuntimeError("identity pin failed: the read-only profile isn't in GPUBOX_AWS_ACCOUNT's account")
    user, password = base64.b64decode(data["authorizationToken"]).decode().split(":", 1)
    return user, password


def _login(registry: str, docker_config: Path) -> None:
    """The token and `docker login` with it, in a frame of their own that is gone before the pull, so no traceback
    of a failed pull holds the token (pytest -l shows each frame's locals: Task 13 review M7). The token is dropped
    before a failed login is reported."""
    user, password = ecr_token(registry)
    r = subprocess.run(
        [DOCKER, "login", "--username", user, "--password-stdin", registry],
        input=password,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
        env=_env(docker_config),
    )
    del password
    if r.returncode != 0:
        raise RuntimeError(f"docker login to {registry} exited {r.returncode}: {r.stderr.strip()[-TAIL:]}")


def weights_dir(repo: str, sha: str, dest: Path | None = None) -> Path:
    """The files plan stages for an engine deployment of the model (ship.weights.select with code=False: none the
    image would run as code, R53), at the pinned sha: /opt/ml/model's contents, exactly (a file staging no longer keeps
    is removed). `dest` defaults to the git-ignored cache <tests' local dir>/t1-weights/<org>--<name>/<sha>
    (tests.harness.testenv.local_dir, beside the locks), so a file already there at that sha isn't downloaded again."""
    dest = dest or testenv.local_dir() / WEIGHTS_CACHE / repo.replace("/", "--") / sha
    names = [n for n, _ in select(fetch(repo, sha).files, code=False)]
    for name in names:
        hf_hub_download(repo, name, revision=sha, local_dir=dest)
    for path in [p for p in dest.rglob("*") if p.is_file()]:
        rel = path.relative_to(dest)
        if rel.parts[0] != ".cache" and rel.as_posix() not in names:  # .cache: the Hub library's own bookkeeping
            path.unlink()
    return dest


def remove(*args: str, config: Path) -> None:
    """One cleanup call (`docker rm -f <name>`, `docker network rm <name>`): its failure, a timeout included, never
    stops the next one (Task 13 review M5)."""
    with contextlib.suppress(subprocess.TimeoutExpired):
        docker(*args, config=config, timeout=120, check=False)


def where(cpus: float | None) -> str:
    """What a local rate was measured on, for tei-throughput.json (Task 13 review M6): the host's CPU model, Docker's
    CPU flag and how many CPUs the container saw. No host name, user or path."""
    info = Path("/proc/cpuinfo").read_text(encoding="utf-8") if Path("/proc/cpuinfo").exists() else ""
    model = next((x.split(":", 1)[1].strip() for x in info.splitlines() if x.startswith("model name")), "a CPU")
    seen = len(os.sched_getaffinity(0))
    return f"local Docker on {model}: --cpus {cpus} (a CFS quota, as an IC), {seen} CPUs visible"


@contextlib.contextmanager
def serve(
    image: str,
    env: dict,
    weights: Path,
    *,
    port: int,
    docker_config: Path,
    args: tuple[str, ...] = ("serve",),
    ready_path: str = "/ping",
    timeout_s: float = 600,
    cpus: float | None = None,
    log: Path | None = None,
    extra_mounts: dict[Path, str] | None = None,
) -> Generator[str, None, None]:
    """The engine image serving `weights` (read-only at /opt/ml/model) with `env`, started as SageMaker starts it
    (`args`), on a new --internal network with no published port: yields http://<container ip>:<port> once
    `ready_path` answers 200. Docker never pulls here (--pull=never: `pull` did). `cpus`: the IC's CPU reservation,
    a CFS quota, as an IC enforces it (no cpuset: an IC reserves CPU by quota, Task 13 fix round 2). `extra_mounts`:
    more host folders, each read-only at its path inside (a Ray app: its bundle is `weights`, at /opt/ml/model, and its
    model's files are at the additional data source's mount, Task 16). The container and the network are removed
    afterwards by the names this call gave them on every path, a failed start or a failed log write included; `log`
    keeps the container's own output."""
    token = secrets.token_hex(3)
    net, name = f"{NAME_PREFIX}net-{token}", f"{NAME_PREFIX}{token}"
    label = f"--label={OWNER_LABEL}={owner()}"
    docker("network", "create", "--internal", label, net, config=docker_config)
    try:
        flags = [label, *(f"--env={k}={v}" for k, v in env.items())]
        flags += [f"--cpus={cpus}"] if cpus else []
        flags += [f"--volume={host.resolve()}:{inside}:ro" for host, inside in (extra_mounts or {}).items()]
        try:
            docker(
                "run",
                "-d",
                "--pull=never",
                "--name",
                name,
                "--network",
                net,
                "-v",
                f"{weights.resolve()}:{WEIGHTS}:ro",
                *flags,
                image,
                *args,
                config=docker_config,
            )
            info = json.loads(docker("inspect", name, config=docker_config))[0]
            base = f"http://{info['NetworkSettings']['Networks'][net]['IPAddress']}:{port}"
            deadline = time.monotonic() + timeout_s
            while True:
                with contextlib.suppress(httpx.HTTPError):
                    if httpx.get(base + ready_path, timeout=5, trust_env=False).status_code == 200:
                        break
                if docker("inspect", "-f", "{{.State.Running}}", name, config=docker_config) != "true":
                    raise RuntimeError(f"{image} exited before it was ready:\n{logs(name, docker_config)[-TAIL:]}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{image} wasn't ready in {timeout_s} s:\n{logs(name, docker_config)[-TAIL:]}")
                time.sleep(2)
            yield base
        finally:
            try:
                if log is not None:
                    log.write_text(logs(name, docker_config), encoding="utf-8")
            finally:
                remove("rm", "-f", name, config=docker_config)
    finally:
        remove("network", "rm", net, config=docker_config)


def timed(call: Callable[[], T]) -> tuple[T, float]:
    start = time.monotonic()
    out = call()
    return out, time.monotonic() - start


def inputs_per_second(call: Callable[[], int], inputs: int, *, seconds: float, workers: int) -> tuple[float, list[int]]:
    """Inputs per second with `workers` calls of `inputs` inputs each in flight, for about `seconds`, and the statuses
    of the calls that failed. `call` returns its HTTP status; only a 200 counts its inputs, and a failed call's time
    still counts, so a caller checks the failures before it uses the rate (Task 13 review M4). The loop is gpubox's
    own (bench.load, which recommend --benchmark runs)."""
    results, took = load(call, workers=workers, seconds=seconds, max_calls=sys.maxsize)
    return sum(inputs for s in results if s == 200) / took, [s for s in results if s != 200]


def recording() -> bool:
    """Whether this run writes its rates to tei-throughput.json (GPUBOX_RECORD_RATES=1: review M6)."""
    return os.environ.get(RECORD_RATES) == "1"


def record_throughput(key: str, repo: str, weights_bytes: int, rate: float, measured_on: str) -> None:
    """One measured TEI rate into docs/spikes/te/tei-throughput.json (no account information: a model, its staged
    bytes, the rate, what it ran on, the date), the evidence tests/unit/test_engine_env.py pins REF_IPS to. The lock
    is in the tests' own lock folder (tests.harness.testenv.locks_dir): the CPU and GPU T2 tests write the file from parallel
    workers."""
    THROUGHPUT.parent.mkdir(parents=True, exist_ok=True)
    with (testenv.locks_dir() / "tei-throughput.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(THROUGHPUT.read_text(encoding="utf-8")) if THROUGHPUT.exists() else {}
        data[key] = {
            "model": repo,
            "weights_bytes": weights_bytes,
            "inputs_per_s": round(rate, 3),
            "input": "maximum length (truncated at 512 tokens)",
            "measured": time.strftime("%Y-%m-%d"),
            "where": measured_on,
        }
        THROUGHPUT.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
