"""The Hugging Face login of the gated and private repo tests (M2b, decision 3): the human's own read token from the
git-ignored .env (GPUBOX_TEST_HF_TOKEN; that account accepted pyannote/segmentation-3.0's terms) and their tiny
private repo (GPUBOX_TEST_HF_PRIVATE_REPO, `<user>/<name>`). Neither is ever in git (tests/unit/test_no_account_info.py
reads both). Every Hub read here runs in a child with exactly the login a test gives it (hub_env), so neither the
shell's HF_TOKEN, nor this machine's `hf auth login` file, nor a shared Hub cache can change an answer. Never run these
tests with `--showlocals` (`-l`) or `-vv`: a failure would print the token."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.harness import testenv
from tests.harness.helpers import NO_AWS, RECORDS_CHILD

REPO = Path(__file__).resolve().parents[3]
# Every way huggingface_hub finds a login before its token file (utils/_auth.get_token), the token file's own path,
# offline mode, the Hub caches HF_HOME doesn't move, whether the login is sent, and which Hub is asked
HF_LOGIN = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_TOKEN_PATH",
    "HF_OIDC_RESOURCE",
    "HF_HUB_OFFLINE",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_XET_CACHE",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN",
    "HF_ENDPOINT",
)
GATED = ("pyannote/segmentation-3.0", "e66f3d3b9eb0873085418a7b813d3b369bf160bb")  # auto approval, licence mit
MANUAL = ("meta-llama/Llama-3.2-1B", "4e20de362430cd3b72f300e6b0f18e50e7166e08")  # manual approval
TOKEN = testenv.get("GPUBOX_TEST_HF_TOKEN")
PRIVATE = testenv.get("GPUBOX_TEST_HF_PRIVATE_REPO")
needs_token = pytest.mark.skipif(not TOKEN, reason=testenv.missing(("GPUBOX_TEST_HF_TOKEN",)) or "")
needs_private = pytest.mark.skipif(
    not (TOKEN and PRIVATE), reason=testenv.missing(("GPUBOX_TEST_HF_TOKEN", "GPUBOX_TEST_HF_PRIVATE_REPO")) or ""
)


def flat(text: str) -> str:
    return " ".join(text.split())


def hub_env(tmp: Path, token: str = "") -> dict[str, str]:
    """A child's environment with exactly one Hugging Face login: `token` as HF_TOKEN, or none, and an HF_HOME of its
    own under `tmp` (no `hf auth login` file, its own Hub cache). No AWS credentials, the AWS files at nothing, and
    none of the test login's own variables (GPUBOX_TEST_HF_*)."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in HF_LOGIN and k not in NO_AWS and not k.startswith("GPUBOX_TEST_HF_")
    }
    nothing = str(tmp / "no-aws")
    env |= {
        "HF_HOME": str(tmp / "hf-home"),
        "AWS_CONFIG_FILE": nothing,
        "AWS_SHARED_CREDENTIALS_FILE": nothing,
        "AWS_EC2_METADATA_DISABLED": "true",
    }
    return env | ({"HF_TOKEN": token} if token else {})


def cli(
    home: Path, tmp: Path, *args: str, token: str = "", cloud: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """gpubox in a child, HOME at `home`, with hub_env's login: `python -m gpubox`, or, given `cloud`, gpubox with the
    RecordsTarget stand-in over that folder (tests/integration/local/records_child.py), whose plan and apply call no
    AWS."""
    argv = ["-m", RECORDS_CHILD, str(cloud)] if cloud is not None else ["-m", "gpubox"]
    return subprocess.run(
        [sys.executable, *argv, *args],
        cwd=REPO,
        env=hub_env(tmp, token) | {"HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


DETECT = """\
import json, sys
from gpubox.detect import detect
from gpubox.errors import GpuboxError
try:
    m = detect(sys.argv[1], sys.argv[2]).meta
    print(json.dumps({"sha": m.sha, "gated": m.gated, "approval": m.approval, "private": m.private,
                      "licence": m.licence}))
except GpuboxError as e:
    print(json.dumps(e.to_dict()))
"""


def detect_as(tmp: Path, repo: str, revision: str, token: str = "") -> dict:
    """detect() in a child with exactly `token` as its login: the meta's access fields, or the refusal's error."""
    r = subprocess.run(
        [sys.executable, "-c", DETECT, repo, revision],
        cwd=REPO,
        env=hub_env(tmp, token),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return json.loads(r.stdout)


STAGE = """\
import json, sys
from huggingface_hub import HfApi
from gpubox.detect.hub import oids_of
from gpubox.errors import GpuboxError
from gpubox.ship import weights
repo, sha = sys.argv[1:3]
info = HfApi().model_info(repo, revision=sha, files_metadata=True)  # a gated repo's listing is public
files = [(s.rfilename, s.size or 0) for s in info.siblings or []]
try:
    with weights.staging_run() as where:
        for name, path in weights.fetch_each(repo, sha, [n for n, _ in weights.select(files)],
                                             dict(oids_of(info.siblings or [])), dict(files), where):
            print(json.dumps({"name": name, "bytes": path.stat().st_size}))
except GpuboxError as e:
    print(json.dumps(e.to_dict()))
"""
# GATED's default selection at its pinned sha (read 2026-10-20)
STAGED = [
    {"name": "LICENSE", "bytes": 1061},
    {"name": "config.yaml", "bytes": 399},
    {"name": "pytorch_model.bin", "bytes": 5905440},
]


def stage_as(home: Path, tmp: Path, repo: str, sha: str, token: str = "") -> list[dict]:
    """The repo's default selection staged as weights.stage stages it, minus the upload (no AWS): one file at a time
    in a staging run under HOME's ~/.gpubox/staging, each checked against its pinned oid, with exactly `token` as the
    login. One line per file handed over, or the refusal's error."""
    r = subprocess.run(
        [sys.executable, "-c", STAGE, repo, sha],
        cwd=REPO,
        env=hub_env(tmp, token) | {"HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    return [json.loads(x) for x in r.stdout.splitlines()]
