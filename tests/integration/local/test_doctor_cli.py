"""`gpubox doctor` as the CLI runs it, with no AWS credentials anywhere (T0, $0): a test HOME whose AWS config and
credentials files are empty, instance metadata off. Every check that needs AWS fails or skips locally."""

import fcntl
import json
import os
import re
import select
import subprocess
import sys
import termios
import time
from pathlib import Path

import pytest

from gpubox.events import validate_doc
from gpubox.targets import aws_session
from tests.harness.helpers import NO_AWS

REPO = Path(__file__).resolve().parents[3]
NAMES = [
    "config",
    "region",
    "credentials",
    "stack",
    "role",
    "vendoring",
    "isolation",
    "image-pull",
    "cluster-tools",
    "ui-port",
]


CONFIG = '[aws]\nregion = "us-east-1"\n'
DEAD = "http://127.0.0.1:9"  # the discard port: nothing listens, so no request could reach AWS even if a guard broke


def doctor_env(home: Path, tmp_path: Path, config: str = CONFIG, aws_config: str = "") -> dict:
    """gpubox's environment: a test HOME with its config.toml, AWS config and credentials files of the test's own (empty
    unless `aws_config` says otherwise), instance metadata off."""
    (home / ".gpubox").mkdir(mode=0o700, exist_ok=True)
    (home / ".gpubox" / "config.toml").write_text(config)
    files = {name: tmp_path / name for name in ("aws-config", "aws-credentials")}
    files["aws-config"].write_text(aws_config)
    files["aws-credentials"].write_text("")
    env = {k: v for k, v in os.environ.items() if k not in NO_AWS and not k.startswith("GPUBOX_")}
    return env | {
        "HOME": str(home),
        "AWS_CONFIG_FILE": str(files["aws-config"]),
        "AWS_SHARED_CREDENTIALS_FILE": str(files["aws-credentials"]),
        "AWS_EC2_METADATA_DISABLED": "true",
        "TERM": "dumb",
    }


def doctor(home: Path, tmp_path: Path, *args: str, config: str = CONFIG):
    return subprocess.run(
        [sys.executable, "-m", "gpubox", "doctor", *args],
        cwd=REPO,
        env=doctor_env(home, tmp_path, config),
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
        check=False,
    )


def test_no_credentials_exits_10_with_a_valid_document(gpubox_home, tmp_path):
    r = doctor(gpubox_home, tmp_path, "--json")
    assert r.returncode == 10, r.stderr.decode()
    doc = json.loads(r.stdout)
    validate_doc("doctor", doc)
    by = {c["name"]: c for c in doc["checks"]}
    assert [c["name"] for c in doc["checks"]] == NAMES
    assert doc["ok"] is False and doc["v"] == 1
    assert (by["config"]["status"], by["region"]["status"]) == ("ok", "ok")
    assert by["credentials"]["status"] == "fail" and by["credentials"]["fix"]
    assert (by["stack"]["status"], by["role"]["status"]) == ("skip", "skip")
    assert by["ui-port"]["status"] in {"ok", "warn"}  # port 8000 on this machine is not the test's to decide
    assert r.stdout.count(b"\n") == 1  # one JSON line


def test_the_text_is_one_line_per_check_and_ends_with_the_consent_sentence(gpubox_home, tmp_path):
    r = doctor(gpubox_home, tmp_path)
    assert r.returncode == 10, r.stderr.decode()
    lines = r.stdout.decode().splitlines()
    assert lines[-1].startswith("Consent is a check your coding agent agrees to respect, not a lock")
    assert lines[-1].endswith("with or without gpubox.")
    for name in NAMES:
        assert sum(1 for line in lines if re.match(rf"^\S+\s+{re.escape(name)}\s", line)) == 1, (name, lines)


def test_an_old_mfa_serial_line_fails_the_config_check_and_skips_the_rest(gpubox_home, tmp_path):
    r = doctor(gpubox_home, tmp_path, "--json", config='[aws]\nregion = "us-east-1"\nmfa_serial = "arn:x"\n')
    assert r.returncode == 10
    doc = json.loads(r.stdout)
    validate_doc("doctor", doc)
    by = {c["name"]: c for c in doc["checks"]}
    assert by["config"]["status"] == "fail" and "mfa_serial" in by["config"]["detail"]
    assert {by[n]["status"] for n in ("region", "credentials", "stack", "role")} == {"skip"}


def test_a_region_flag_that_is_unsupported_fails_region(gpubox_home, tmp_path):
    r = doctor(gpubox_home, tmp_path, "--json", "--region", "mars-north-1")
    assert r.returncode == 10
    by = {c["name"]: c["status"] for c in json.loads(r.stdout)["checks"]}
    assert (by["region"], by["credentials"]) == ("fail", "skip")


def test_the_region_falls_back_to_the_profiles_and_the_config_line_names_a_differing_aws_profile(gpubox_home, tmp_path):
    """First-user trial 12: no aws.region and no --region, but the AWS profile has one; AWS_PROFILE names another."""
    config = '[aws]\nprofile = "p"\n'
    env = doctor_env(gpubox_home, tmp_path, config, aws_config="[profile p]\nregion = eu-west-1\n")
    r = subprocess.run(
        [sys.executable, "-m", "gpubox", "doctor", "--json"],
        cwd=REPO,
        env=env | {"AWS_PROFILE": "other"},
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
        check=False,
    )
    by = {c["name"]: c for c in json.loads(r.stdout)["checks"]}
    assert (by["region"]["status"], by["region"]["detail"]) == ("ok", "eu-west-1"), r.stderr.decode()
    where = gpubox_home / ".gpubox" / "config.toml"
    assert by["config"]["detail"].endswith(f"AWS_PROFILE=other is set but gpubox uses aws.profile p from {where}")


# R10: a profile that asks for a one-time code. botocore would read the code with getpass from the terminal; gpubox
# refuses it before any request, so a person (or an agent on a pty) is never asked.
ONE_TIME_CODE_PROFILE = """\
[profile otc]
role_arn = arn:aws:iam::123456789012:role/Dev
mfa_serial = arn:aws:iam::123456789012:mfa/me
source_profile = base

[profile base]
aws_access_key_id = AKIAIOSFODNN7EXAMPLE
aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY
"""


def _controlling_tty() -> None:
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)  # after setsid: the pty becomes the child's terminal, as getpass would open


def on_pty(env: dict, *args: str, timeout: float = 60) -> tuple[int, str]:
    master, slave = os.openpty()
    p = subprocess.Popen(
        [sys.executable, "-m", "gpubox", "doctor", *args],
        cwd=REPO,
        env=env,
        stdin=slave,
        stdout=slave,
        stderr=slave,
        close_fds=True,
        start_new_session=True,
        preexec_fn=_controlling_tty,  # noqa: PLW1509  runs between fork and exec of this test's own child only
    )
    os.close(slave)
    out, deadline = b"", time.time() + timeout
    try:
        while time.time() < deadline:
            if select.select([master], [], [], 0.2)[0]:
                try:
                    chunk = os.read(master, 65536)
                except OSError:  # EIO once the child has exited
                    break
                if not chunk:
                    break
                out += chunk
        else:
            p.kill()  # a prompt would wait here until the deadline
        code = p.wait(timeout=10)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        os.close(master)
    return code, out.decode(errors="replace")


@pytest.mark.parametrize("via", ["config", "flag"])
def test_a_one_time_code_profile_is_no_credentials_and_nothing_asks_for_a_code(gpubox_home, tmp_path, via):
    config = '[aws]\nprofile = "otc"\nregion = "us-east-1"\n' if via == "config" else CONFIG
    env = doctor_env(gpubox_home, tmp_path, config, ONE_TIME_CODE_PROFILE)
    env |= {"AWS_ENDPOINT_URL": DEAD, "HTTPS_PROXY": DEAD, "HTTP_PROXY": DEAD}
    started = time.time()
    code, out = on_pty(env, *(["--profile", "otc"] if via == "flag" else []))
    assert code == 10, out
    assert time.time() - started < 30  # a prompt would have run to the 60 s deadline
    assert aws_session.ONE_TIME_CODE in out and "no code" in out.replace("\r", "")  # the cause and the fix text
    assert "MFA code" not in out and "Enter" not in out  # botocore's own prompt never shows
    lines = [line.rstrip("\r") for line in out.splitlines()]
    assert re.match(r"^fail\s+credentials\s", next(line for line in lines if " credentials " in line))
    assert re.match(r"^skip\s+stack\s", next(line for line in lines if " stack " in line))
    assert re.match(r"^skip\s+role\s", next(line for line in lines if " role " in line))
    assert "wJalrXUtnFEMI" not in out  # no secret on the terminal
