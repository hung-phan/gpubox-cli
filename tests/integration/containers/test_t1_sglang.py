"""SGLang's pinned DLC locally (plan Task 3, T1, $0): the image by digest from its public mirror (anonymous, no AWS
call), gpubox's adapter bundle at /opt/ml/model and the Wan2.2 fixture's configs (no weights) at the weights mount,
started as SageMaker starts it (`serve`), with --network none and no published port; probes run inside the container
(docker exec). The adapter records its lines here under coverage (engines_local.sglang_coverage, I11), combined into
build/containers-sglang.coverage when the module ends.

This host has no GPU, and SGLang 0.5.22's `sglang serve` can't start without one: vsa/__init__.py calls
torch.cuda.get_device_capability(0) on import, and multimodal_gen/.../video_sparse_attn.py:11 catches ImportError only
(the plan's CPU generation gate, R10: the FINDING in Task 3's report). So a generation runs only in the T2."""

import contextlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from gpubox.engines import images
from gpubox.ship.bundle import adapter_bundle
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.logs import fatal_line
from tests.harness import engines_local
from tests.harness.helpers import wan22_render

pytestmark = [pytest.mark.network, pytest.mark.skipif(shutil.which("docker") is None, reason="needs Docker")]
REPO = Path(__file__).resolve().parents[3]
ENTRY = images.lock()["sagemaker"]["sglang"]
IMAGE = f"{ENTRY['public_mirror']}@{ENTRY['uri'].split('@', 1)[1]}"  # the pinned digest, from the public mirror
CONFIGS = REPO / "tests/fixtures/configs/Wan-AI--Wan2.2-TI2V-5B-Diffusers@b8fff73"  # model_index.json, the DiT's config
COVERAGE = REPO / "build/containers-sglang.coverage"  # the Makefile's COV_SGLANG_T1
# The env plan renders for this model on ml.p4d.24xlarge (planners.engine_render: one replica over the 8 GPUs, no FSDP,
# and SGLang's own split: its 24 heads divide 8, so CFG parallel, then Ulysses), with the 127.0.0.1 bind every test
# uses (ruling I10; SageMaker's copy keeps BIND) and the in-container coverage (I11) on top
ENV = {
    **wan22_render().env,
    "GPUBOX_SGLANG_BIND": "127.0.0.1",
    "PYTHONPATH": "/opt/ml/model:/cov/site",
    "COVERAGE_PROCESS_START": "/cov/coveragerc",
}
# A probe from inside the container (no port is published): the call's status and body, as JSON on stdout
PROBE = """
import json, sys, urllib.error, urllib.request
method, path, body = sys.argv[1], sys.argv[2], sys.argv[3].encode()
data = b"x" * (7 * 2**20) if body == b"7MiB" else body if method == "POST" else None
req = urllib.request.Request("http://127.0.0.1:8080" + path, data, method=method)
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        print(json.dumps([r.status, r.read().decode()]))
except urllib.error.HTTPError as e:
    print(json.dumps([e.code, e.read().decode()]))
"""


@pytest.fixture(scope="module")
def docker_config(tmp_path_factory):
    """A private DOCKER_CONFIG with the DLC pulled anonymously from its public mirror (conftest's own logs in to ECR)."""
    path = tmp_path_factory.mktemp("docker")
    engines_local.public_pull(IMAGE, path)
    return path


@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> Path:
    """adapter_bundle() extracted, as SageMaker extracts a model's tar.gz at /opt/ml/model."""
    root = tmp_path_factory.mktemp("bundle")
    with tarfile.open(fileobj=io.BytesIO(adapter_bundle().data)) as tar:
        tar.extractall(root, filter="data")
    return root


@pytest.fixture(scope="module")
def cov(docker_config):
    """build/t1-sglang for the containers' coverage; afterwards its data files, written as the container's root, are
    given to this user and combined into COVERAGE (pyproject's [tool.coverage.paths] maps /opt/ml/model/gpubox_sglang)."""
    root = engines_local.sglang_coverage()
    for old in (root / "out").iterdir():
        old.unlink()
    yield root
    engines_local.docker(
        "run",
        "--rm",
        "--network",
        "none",
        "-v",
        f"{root}:/cov",
        "--entrypoint",
        "chown",
        IMAGE,
        "-R",
        f"{os.getuid()}:{os.getgid()}",
        "/cov/out",
        config=docker_config,
    )
    if any((root / "out").iterdir()):
        subprocess.run(
            [sys.executable, "-m", "coverage", "combine", "-q", f"--data-file={COVERAGE}", str(root / "out")],
            cwd=REPO,
            check=True,
            capture_output=True,
            timeout=300,
        )


@contextlib.contextmanager
def started(docker_config: Path, bundle: Path, cov: Path, *args: str, entrypoint: str = ""):
    """The DLC as SageMaker runs it (`serve`, as root, --network none, no published port), or `entrypoint` with
    `args`: its container name; removed afterwards by that name (conftest's sweep finds what a killed run left)."""
    name = f"{engines_local.NAME_PREFIX}{secrets.token_hex(3)}"
    flags = [
        f"--label={engines_local.OWNER_LABEL}={engines_local.owner()}",
        "--network",
        "none",
        "-v",
        f"{bundle}:/opt/ml/model:ro",
        "-v",
        f"{CONFIGS}:{render.WEIGHTS_MOUNT}:ro",
        "-v",
        f"{cov}:/cov",
        *(f"--env={k}={v}" for k, v in ENV.items()),
    ]
    flags += ["--entrypoint", entrypoint] if entrypoint else []
    engines_local.docker(
        "run", "-d", "--pull=never", "--name", name, *flags, IMAGE, *(args or ("serve",)), config=docker_config
    )
    try:
        yield name
    finally:
        engines_local.remove("rm", "-f", name, config=docker_config)


def running(name: str, config: Path) -> bool:
    return engines_local.docker("inspect", "-f", "{{.State.Running}}", name, config=config) == "true"


def probe(name: str, config: Path, method: str, path: str, body: object = "") -> tuple[int, dict]:
    raw = body if isinstance(body, str) else json.dumps(body)
    out = engines_local.docker(
        "exec",
        "-e",
        "COVERAGE_PROCESS_START=",
        name,
        "python3",
        "-c",
        PROBE,
        method,
        path,
        raw,
        config=config,
        timeout=120,
    )
    status, text = json.loads(out.splitlines()[-1])
    return status, json.loads(text) if text.startswith("{") else {"text": text}


def wait_for(check, timeout_s: float, what: str) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        if time.monotonic() > deadline:
            raise TimeoutError(what)
        time.sleep(0.5)


def test_the_dlc_hands_over_to_the_adapter(docker_config, bundle, cov):
    with started(docker_config, bundle, cov) as name:
        wait_for(
            lambda: "gpubox-sglang: starting sglang serve" in engines_local.logs(name, docker_config),
            180,
            "no start line in 180 s",
        )
        assert probe(name, docker_config, "GET", "/ping")[0] == 503  # while sglang serve loads
        wait_for(lambda: not running(name, docker_config), 600, "still running after 600 s")
        code = engines_local.docker("inspect", "-f", "{{.State.ExitCode}}", name, config=docker_config)
        lines = engines_local.logs(name, docker_config).splitlines()
    start = next(x for x in lines if x.startswith("gpubox-sglang: starting sglang serve "))
    cmd = json.loads(start.removeprefix("gpubox-sglang: starting sglang serve "))
    assert cmd[cmd.index("--model-path") + 1] == "/tmp/gpubox-model/Wan-AI/Wan2.2-TI2V-5B-Diffusers"  # noqa: S108
    assert cmd[cmd.index("--num-gpus") + 1] == "8" and code == "1"  # no GPU, no weights
    assert fatal_line(lines, "sglang") == next(x for x in lines if x.startswith("gpubox-sglang: sglang serve exited"))
    assert not [x for x in lines if re.search(r"launch_server.py: error|unrecognized arguments", x)]  # never parsed


def test_a_sigterm_stops_the_copy_in_seconds_and_isnt_read_as_a_crash(docker_config, bundle, cov):
    """SageMaker's stop is SIGTERM, then SIGKILL 30 s later (scale-in, update, delete). The adapter is PID 1 (the DLC's
    serve execs python3), so only its own handler gets the signal: it stops real sglang serve while it loads, says so,
    and exits 0 long before the SIGKILL; the start watch finds no fatal line (task-3-review item 14)."""
    with started(docker_config, bundle, cov) as name:
        wait_for(
            lambda: "gpubox-sglang: starting sglang serve" in engines_local.logs(name, docker_config),
            180,
            "no start line in 180 s",
        )
        assert running(name, docker_config)  # inside the load window (SGLang runs about 27 s here)
        began = time.monotonic()
        engines_local.docker("stop", "-t", "30", name, config=docker_config, timeout=120)
        took = time.monotonic() - began
        code = engines_local.docker("inspect", "-f", "{{.State.ExitCode}}", name, config=docker_config)
        lines = engines_local.logs(name, docker_config).splitlines()
    assert took < 15 and code == "0", (took, code, lines[-5:])  # not the SIGKILL at 30 s (exit 137)
    assert "gpubox-sglang: stopping on SIGTERM" in lines and fatal_line(lines, "sglang") is None, lines[-5:]


def test_the_image_imports_what_the_adapter_and_sglang_need(docker_config):
    """AWS's diffusers>=0.38.0 pin didn't break SGLang's import (the import logs a no-GPU warning and goes on)."""
    engines_local.docker(
        "run",
        "--rm",
        "--network",
        "none",
        "--entrypoint",
        "python3",
        IMAGE,
        "-c",
        "import PIL, diffusers, sglang.multimodal_gen.registry",
        config=docker_config,
        timeout=600,
    )


SERVE_ONLY = (
    "from gpubox_sglang import adapter\nadapter.serve('127.0.0.1', 8080, adapter.Jobs('video')).serve_forever()"
)


def test_the_adapter_refuses_before_sglang_answers(docker_config, bundle, cov):
    """The adapter's HTTP half alone in the DLC's Python 3.12, with no SGLang (tests/integration/local's refusals)."""
    with started(docker_config, bundle, cov, "-c", SERVE_ONLY, entrypoint="python3") as name:
        wait_for(lambda: probe(name, docker_config, "GET", "/foo")[0] == 404, 120, "the adapter didn't answer")
        assert probe(name, docker_config, "POST", "/invocations", "7MiB")[0] == 413
        assert probe(name, docker_config, "POST", "/invocations", "not json")[0] == 400
        assert probe(name, docker_config, "POST", "/invocations", {"op": "x"})[0] == 400
        extra = {"op": "submit", "prompt": "a cat", "extra": {"conditions": [{"uri": "/etc/passwd"}]}}
        status, doc = probe(name, docker_config, "POST", "/invocations", extra)
        assert status == 400 and "extra.conditions[0].uri" in doc["message"]
        assert probe(name, docker_config, "POST", "/invocations", {"op": "submit", "prompt": "a cat"}) == (
            503,
            {"error": "loading", "message": "SGLang is loading the model"},
        )
        assert probe(name, docker_config, "GET", "/ping")[0] == 503
        assert probe(name, docker_config, "POST", "/ping", "")[0] == 503
        engines_local.docker("stop", "-t", "5", name, config=docker_config)  # coverage saves on SIGTERM (sigterm)
