"""init --blank --instance-type ml.g6.xlarge: own code on Ray CUDA (spec 2.4's "own code with deps on a GPU")."""

import json

from gpubox.config import load_app
from tests.integration.local.test_cli_core import run


def test_a_blank_gpu_app_records_its_type(gpubox_home, tmp_path):
    d = tmp_path / "ranker"
    r = run(gpubox_home, "init", "--blank", "--instance-type", "ml.g6.xlarge", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    assert json.loads(r.stdout)["accelerator"] == "gpu"
    assert load_app(d / "gpubox.toml").instance_type == "ml.g6.xlarge"


def test_an_off_list_type_is_a_usage_error(gpubox_home, tmp_path):
    r = run(gpubox_home, "init", "--blank", "--instance-type", "ml.inf2.xlarge", "--dir", str(tmp_path / "x"), "--json")
    assert r.exit_code == 2 and "no Neuron or Habana engine" in r.output  # the catalog leaves it out, saying why


def test_the_8_gpu_type_is_written_with_no_stack_warning(gpubox_home, tmp_path):
    """Decision B (2026-10-22): nothing is named-only, so init writes the 8-GPU type with no instance-named-only
    warning; plan alone reads the stack and refuses a type it leaves out. No AWS call: init only writes files."""
    d = tmp_path / "big"
    r = run(gpubox_home, "init", "--blank", "--instance-type", "ml.p4d.24xlarge", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    assert doc["instance_type"] == "ml.p4d.24xlarge" and doc["accelerator"] == "gpu"
    assert "instance-named-only" not in [w["code"] for w in doc["warnings"]]
    assert load_app(d / "gpubox.toml").instance_type == "ml.p4d.24xlarge"


def test_a_type_is_sagemakers_only_and_upgrade_takes_none(gpubox_home, tmp_path):
    """gpubox.toml's instance_type applies only to target sagemaker (config), so init never writes one it would refuse
    to read back; init --upgrade rewrites a file and takes no type."""
    eks = run(
        gpubox_home,
        "init",
        "--blank",
        "--on",
        "eks",
        "--instance-type",
        "ml.g6.xlarge",
        "--dir",
        str(tmp_path / "e"),
        "--json",
    )
    assert eks.exit_code == 2 and not (tmp_path / "e").exists()
    up = run(gpubox_home, "init", "--upgrade", "--instance-type", "ml.g6.xlarge", "--dir", str(tmp_path), "--json")
    assert up.exit_code == 2
