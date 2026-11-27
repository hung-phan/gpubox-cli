"""Final review item 10: the offline tier (T0) never reaches an account. tests/conftest.py's autouse guard clears every
way botocore finds credentials or a role (container and web-identity credentials included), turns instance metadata
off and points the config files at nothing, for every test not marked `aws` or `network`."""

import os
import re
import subprocess
import sys
from pathlib import Path

import boto3
import tomllib

from tests.harness.helpers import NO_AWS


def test_the_offline_tier_finds_no_aws_credentials_anywhere():
    for k in NO_AWS:
        assert k not in os.environ, k
    assert os.environ["AWS_EC2_METADATA_DISABLED"] == "true"
    for var in ("AWS_CONFIG_FILE", "AWS_SHARED_CREDENTIALS_FILE"):
        assert not Path(os.environ[var]).exists(), var
    assert boto3.Session(region_name="us-east-1").get_credentials() is None
    assert [k for k in os.environ if k.startswith("GPUBOX_TEST_HF_")] == []  # W9: names only, never a value


REPO = Path(__file__).resolve().parents[2]


def test_the_offline_tier_drops_the_hub_tests_login():
    """W9: the human's Hugging Face token and private repo (GPUBOX_TEST_HF_*) reach no offline test, nor the gpubox
    children it starts with its environment. The test above, in a child pytest whose environment sets a stand-in
    token: offline_tier drops it before the test runs."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("COVERAGE_") and k != "PYTEST_ADDOPTS"}
    env["GPUBOX_TEST_HF_TOKEN"] = "not-a-token"
    test = "tests/unit/test_offline_tier.py::test_the_offline_tier_finds_no_aws_credentials_anywhere"
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", test]
    r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=120, check=False)
    rc, said = r.returncode, r.stdout[-3000:] + r.stderr[-3000:]  # names only: the child asserts no value
    assert rc == 0, said


def _expand(cmd: str) -> str:
    """`cmd` with the Makefile's own `NAME := value` variables expanded (a `?=` one, set from outside, stays)."""
    variables = dict(re.findall(r"^(\w+) := (.*)$", (REPO / "Makefile").read_text(), re.MULTILINE))
    while (ref := re.search(r"\$\((\w+)\)", cmd)) and ref.group(1) in variables:
        cmd = cmd.replace(ref.group(0), variables[ref.group(1)])
    return cmd


def _make_recipe(target: str) -> str:
    """The first command of a make target, expanded; inside `$(call verified,...)` (the command, then the verify
    sweep), the command."""
    text = (REPO / "Makefile").read_text()
    m = re.search(rf"^{target}:.*\n(?:\t#.*\n)*\t(.+)$", text, re.MULTILINE)
    assert m, target
    return _expand(re.sub(r"^\$\(call verified,(.*)\)$", r"\1", m.group(1)))


SUITES = {  # the docs/verification.md line that documents each run, and the make target that runs it
    "- **Unit**": "test-unit",
    "  - **Integration, local**": "test-local",
    "  - **Integration, hub**": "test-network",
    "  - **Integration, containers**": "test-containers",
    "  - **Integration, aws**": "test-aws",
    "  - **The tooling self-tests**": "test-tooling",
    "  - **The Ray Python run**": "test-ray-python",
}
CONTAINERS = REPO / "tests" / "integration" / "containers"


def test_the_documented_suite_commands_are_what_make_runs():
    """Minor 12: docs/verification.md used to say `pytest -m "not aws"`, which also ran the network tests. Each documented
    command is the one its make target runs, and `make test`, the offline commit gate, runs the dashboard app's tests,
    unit and local, the tooling self-tests, and the unit suite again in the Ray images' Python (Task 14)."""
    lines = (REPO / "docs/verification.md").read_text().splitlines()
    for prefix, target in SUITES.items():
        line = next(ln for ln in lines if ln.startswith(prefix))
        assert f"`{_make_recipe(target)}`" in line, target
    makefile = (REPO / "Makefile").read_text()
    gate = re.search(r"^test: (.+)$", makefile, re.MULTILINE)
    assert gate and gate.group(1).split() == [
        "test-frontend",
        "test-unit",
        "test-local",
        "test-tooling",
        "test-ray-python",
    ]
    # The real-AWS runs (test-aws, and coverage's aws step) end with the verify sweep, and the docs say which.
    aws = next(ln for ln in lines if ln.startswith(next(p for p, t in SUITES.items() if t == "test-aws")))
    assert f"`{_expand('$(VERIFY)')}`" in aws and "--verify" in _expand("$(VERIFY)")
    # Prerequisites are allowed on the target line (test-aws takes TMPDIR's directory as an order-only one); what this
    # pins is the recipe: one line, the verified AWS command, so no step can run the suite without the sweep after it.
    assert re.search(r"^test-aws:.*\n\t\$\(call verified,\$\(AWS\)\)$", makefile, re.MULTILINE)
    assert (
        "\t$(call verified,COVERAGE_FILE=$(COV_AWS) COVERAGE_CORE=ctrace $(AWS) $(COV) --cov-context=test --cov-report=)\n"
        in makefile
    )


def test_every_engine_container_test_is_marked_container_from_its_path():
    """The T1 engine container tier (docs/verification.md) is set from the path, as the suites are: `make test-containers`
    selects -m container, so a test under tests/integration/containers without the marker would never run. What
    pytest itself resolves, from a real collection (collect-only: nothing runs, no container starts), outside this
    run's coverage."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("COVERAGE_")}

    def collect(expr: str) -> subprocess.CompletedProcess:
        cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-m", expr]
        return subprocess.run([*cmd, str(CONTAINERS)], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)

    unmarked = collect("not (container and integration and network)")
    assert unmarked.returncode == 5, unmarked.stdout[-3000:] + unmarked.stderr[-3000:]  # 5: no test selected
    tier = collect("container")
    assert tier.returncode == 0 and "test_t1_tei_container.py::" in tier.stdout, tier.stdout[-3000:]
    markers = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]["markers"]
    assert any(m.startswith("container:") and "tests/integration/containers" in m for m in markers)


def test_the_aws_marker_says_it_gates_t2_and_the_spikes():
    markers = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]["markers"]
    aws = next(m for m in markers if m.startswith("aws:"))
    assert "T2" in aws and "spike" in aws.lower() and "GPUBOX_T2=1" in aws and "GPUBOX_SPIKE=1" in aws
