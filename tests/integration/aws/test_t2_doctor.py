"""T2: `gpubox doctor` on the real test stack (read-only: DescribeStacks, GetCallerIdentity and one AssumeRole of the
operator role). Cost: $0. Run in T5."""

import json
import secrets

import pytest

from gpubox import doctor
from gpubox.events import validate_doc
from gpubox.targets.sagemaker.aws import TEMPLATE_VERSION
from tests.integration.aws import t2 as harness

BOOTSTRAP_VERSION = TEMPLATE_VERSION  # the harness's stack is this checkout's template (test_template pins the two)


@pytest.mark.aws
def test_t2_doctor(t2):
    r = t2.cli("doctor", "--json")
    assert r.returncode == 0, (r.stdout.decode(), r.stderr.decode())
    doc = json.loads(r.stdout)
    validate_doc("doctor", doc)
    by = {c["name"]: c for c in doc["checks"]}
    assert doc["ok"] is True
    for name in ("config", "region", "credentials", "stack", "role"):
        assert by[name]["status"] == "ok", by[name]
    assert {c["name"] for c in doc["checks"]} >= {"vendoring", "isolation", "image-pull"}
    assert by["ui-port"]["status"] in {"ok", "warn"}  # a warning is allowed: the port may be in use on this machine
    assert BOOTSTRAP_VERSION in by["stack"]["detail"] and harness.REGION in by["region"]["detail"]

    text = t2.cli("doctor")
    assert text.returncode == 0, text.stderr.decode()
    last = text.stdout.decode().splitlines()[-1]
    assert last.startswith("Consent is a check your coding agent agrees to respect, not a lock")


@pytest.mark.aws
def test_t2_doctor_a_missing_stack_fails_stack_and_skips_role(t2):
    """$0: [aws] stack names a stack that doesn't exist. The real read_stack answers bootstrap-missing, doctor maps it
    to the admin fix, and the role check is skipped, not run."""
    absent = f"gpubox-absent-{secrets.token_hex(4)}"
    (t2.home / ".gpubox" / "config.toml").write_text(
        f'[aws]\nprofile = "{harness.PROFILE}"\nregion = "{harness.REGION}"\nstack = "{absent}"\n'
    )
    r = t2.cli("doctor", "--json")
    assert r.returncode == 10, (r.stdout.decode(), r.stderr.decode())
    doc = json.loads(r.stdout)
    validate_doc("doctor", doc)
    by = {c["name"]: c for c in doc["checks"]}
    assert doc["ok"] is False
    assert (by["config"]["status"], by["region"]["status"], by["credentials"]["status"]) == ("ok", "ok", "ok")
    assert by["stack"]["status"] == "fail" and by["stack"]["fix"] == doctor.stack_fix(harness.REGION)
    assert absent in by["stack"]["detail"]
    assert by["role"]["status"] == "skip"
