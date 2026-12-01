"""The rights gpubox asks for are the rights it uses (M4a final review I1): plan, deploy, status, invoke and down of a
blank echo app, all as a ServiceAccount in `gpubox-test` whose one Role is built from preflight.RIGHTS alone
(kube_harness.rules_of), on the real KubeRay operator. A kubectl call a later change adds without its right fails
here first."""

from __future__ import annotations

import json
import time

import pytest

from gpubox.targets.eks import preflight
from tests.harness import kube_harness as kh
from tests.harness.helpers import BLANK_LOAD, BLANK_PREDICT, write_function
from tests.integration.k3d.conftest import run
from tests.integration.k3d.test_k3d_deploy import NS, deploy, full_plan
from tests.integration.k3d.test_k3d_down import down, nothing_left

pytestmark = pytest.mark.network


def test_the_whole_flow_runs_with_exactly_the_rights_the_plan_checks(
    k3d_ns, gpubox_home, tmp_path, monkeypatch, approve_plan
):
    cluster, run_id = k3d_ns
    person = kh.confine(cluster, run_id, rules=kh.rules_of(preflight.RIGHTS))
    monkeypatch.setenv("KUBECONFIG", str(person.confined))  # gpubox as that identity, here and in its children
    d = tmp_path / "echo"
    r = run(
        gpubox_home,
        "init",
        "--blank",
        "--on",
        "eks",
        "--context",
        kh.CONFINED_CONTEXT,
        "-n",
        NS,
        "--dir",
        str(d),
        "--json",
    )
    assert r.exit_code == 0, r.stderr
    dep = json.loads(r.stdout)["deployment"]
    toml = d / "gpubox.toml"  # k3d names no EKS cluster ARN, so no S3 mode (the default)
    toml.write_text(toml.read_text().replace("[eks]\n", '[eks]\nship = "configmap"\n'))
    code = (d / "app" / "deployment.py").read_text()
    (d / "app" / "deployment.py").write_text(
        write_function(write_function(code, "load", BLANK_LOAD), "predict", BLANK_PREDICT)
    )
    p = run(gpubox_home, "plan", "--dir", str(d), "--json")
    assert p.exit_code == 0, p.stdout
    deploy(full_plan(d), approve_plan)
    for _ in range(30):  # the worker's own readiness probe can pass a few seconds after deploy returns
        s = run(gpubox_home, "status", "--dir", str(d), "--json")
        if json.loads(s.stdout).get("workers") == {"ready": 1, "desired": 1}:
            break
        time.sleep(2)
    assert s.exit_code == 0 and json.loads(s.stdout)["state"] == "serving", s.stdout
    inv = run(gpubox_home, "invoke", "--data", '{"x": 1}', "--dir", str(d), "--json")
    assert inv.exit_code == 0 and json.loads(inv.stdout)["body"] == {"payload": {"x": 1}}, inv.stdout
    rec = down(dep, approve_plan)["receipt"]
    assert rec["leftovers"] == [] and len(rec["deleted"]) == 2, rec
    nothing_left(cluster, dep)  # read as admin: k3d_ns's cluster has no confined kubeconfig


def test_an_sglang_plan_with_the_identity_probe_checks_the_probe_s_rights(k3d_ns, monkeypatch):
    """The StatefulSet plan on a gpubox-made cluster lists the identity probe: its plan checks RIGHTS_PROBE too."""
    from gpubox.errors import GpuboxError
    from gpubox.targets.eks.kube import Kube

    cluster, run_id = k3d_ns
    person = kh.confine(cluster, run_id, rules=kh.rules_of(preflight.SGLANG_RIGHTS))
    monkeypatch.setenv("KUBECONFIG", str(person.confined))
    k = Kube(kh.CONFINED_CONTEXT, NS)
    preflight.read(k, sglang=True)  # without the probe, SGLANG_RIGHTS are enough
    with pytest.raises(GpuboxError) as e:
        preflight.read(k, sglang=True, probe=True)
    assert e.value.code == "access-missing" and any(r in e.value.cause for _v, r in preflight.RIGHTS_PROBE)
