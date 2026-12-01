"""Which EKS workload a deploy plan applies (workloads.workload_for), and what each stages (pure)."""

from gpubox.targets.eks.rayservice import RayServiceWorkload
from gpubox.targets.eks.sglang import SglangWorkload
from gpubox.targets.eks.workloads import workload_for


def req(kind: str, **extra) -> dict:
    return {"kind": kind, "name": "gpubox-d", "action": "create", "api": "kubectl:apply", "request": {}, **extra}


def test_a_statefulset_plan_is_sglangs_and_any_other_the_rayservices():
    assert isinstance(workload_for({"requests": [req("configmap"), req("statefulset")]}), SglangWorkload)
    assert isinstance(workload_for({"requests": [req("configmap"), req("rayservice")]}), RayServiceWorkload)
    assert isinstance(workload_for({"requests": []}), RayServiceWorkload)


def test_a_code_only_redeploy_stages_nothing_and_every_other_deploy_stages():
    edit = workload_for({"requests": [req("rayservice", flow="eks-code-redeploy")]})
    assert isinstance(edit, RayServiceWorkload) and edit.code_only and not edit.stages
    assert workload_for({"requests": [req("rayservice")]}).stages
    assert workload_for({"requests": [req("statefulset")]}).stages
