"""The k3d tier (rulings 17 and 18): one local k3d cluster `gpubox-test` per session with the real KubeRay operator,
and one namespace `gpubox-test` per test (tests/harness/kube_harness.py holds the guards). $0 apart from one read-only ECR token
for the pinned DLC images. Serial (`-n 0`): there is one namespace. Every module here sets
`pytestmark = pytest.mark.network`, so the offline guard leaves its AWS files and switches alone."""

from __future__ import annotations

import json
import os
import shutil

import pytest
import yaml
from typer.testing import CliRunner

from gpubox.cli import app
from tests.harness import kube_harness as kh, testenv
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function
from tests.spike import sm

TOOLS = ("k3d", "kubectl", "helm", "docker")
NS = kh.NAMESPACE


def skip_reason() -> str | None:
    """Why the tier can't run here: a missing tool, or no read-only profile for the ECR token."""
    gone = [t for t in TOOLS if shutil.which(t) is None]
    if gone:
        return f"the k3d tier needs {', '.join(gone)} on PATH"
    return testenv.missing(("GPUBOX_AWS_ACCOUNT", "GPUBOX_AWS_RO_PROFILE"), sm.AWS_CONFIG, sm.AWS_CREDENTIALS)


@pytest.fixture(scope="session")
def k3d_cluster(tmp_path_factory):
    """The session's k3d cluster with KubeRay KUBERAY_VERSION, deleted at the end, passed or failed. One that k3d_up
    didn't create (it exists already) is never deleted."""
    if reason := skip_reason():
        pytest.skip(reason)
    cluster = kh.k3d_up(tmp_path_factory.mktemp("k3d"))
    try:
        kh.install_kuberay(cluster, kh.KUBERAY_VERSION)
        yield cluster
    finally:
        kh.k3d_down()


@pytest.fixture
def k3d_ns(k3d_cluster):
    """`gpubox-test`, made for this test and deleted after it; the test fails while the namespace is still there."""
    run_id = kh.new_run()
    uid = kh.create_namespace(k3d_cluster, run_id)
    try:
        yield k3d_cluster, run_id
    finally:
        kh.delete_namespace(k3d_cluster, uid, run_id)  # waits until it's gone, else raises naming what holds it


def run(home, *args):
    return CliRunner().invoke(app, list(args), env={"HOME": str(home), "COLUMNS": "400"})


@pytest.fixture
def echo(k3d_ns, gpubox_home, tmp_path, monkeypatch):
    """A blank echo app made by `gpubox init --blank --on eks`, its load and predict written."""
    cluster, _run = k3d_ns
    monkeypatch.setenv("KUBECONFIG", str(cluster.kubeconfig))
    d = tmp_path / "echo"
    r = run(
        gpubox_home,
        "init",
        "--blank",
        "--on",
        "eks",
        "--context",
        cluster.admin_context,
        "-n",
        NS,
        "--dir",
        str(d),
        "--json",
    )
    assert r.exit_code == 0, r.stderr
    # ship unset (the S3 default) on k3d's ARN-less cluster: a blank app copies nothing, so ConfigMap mode (2026-11-10)
    code = (d / "app" / "deployment.py").read_text()
    (d / "app" / "deployment.py").write_text(
        write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
    )
    return cluster, gpubox_home, d, json.loads(r.stdout)["deployment"]


def kubeconfig_copy(cluster, path, edit) -> str:
    """The harness's kubeconfig with `edit` applied to its parsed form, written 0600 (it holds the admin key)."""
    doc = yaml.safe_load(cluster.kubeconfig.read_text())
    edit(doc)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as fh:
        json.dump(doc, fh)
    return str(path)
