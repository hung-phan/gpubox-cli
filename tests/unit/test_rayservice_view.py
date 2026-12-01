"""RayServiceView: a RayService read without writing (pure)."""

import yaml

from gpubox.targets.eks import render
from gpubox.targets.eks.rayservice_view import RayServiceView


def rs(serve=None, **status):
    spec = {"rayClusterConfig": {}, **({"serveConfigV2": serve} if serve is not None else {})}
    return {"metadata": {"generation": 2}, "spec": spec, "status": status}


def llm(pp, mins=(0,)):
    configs = [
        {
            "engine_kwargs": {"pipeline_parallel_size": pp},
            "deployment_config": {"autoscaling_config": {"min_replicas": m}},
        }
        for m in mins
    ]
    return yaml.safe_dump({"applications": [{"args": {"llm_configs": configs}}]})


def test_no_worker_group_reads_as_one_cpu_worker_on_any_type():
    v = RayServiceView(rs())
    assert (v.worker_gpus, v.max_workers, v.worker_type, v.copy_nodes) == (0, 1, None, 1)


def test_copy_nodes_is_the_pipeline_parallel_size_only_in_range():
    assert RayServiceView(rs(llm(2))).copy_nodes == 2
    assert RayServiceView(rs(llm(render.PP_MAX + 1))).copy_nodes == 1


def test_idle_reads_the_scaled_minimums_and_none_for_what_isnt_yaml():
    assert RayServiceView(rs(llm(1, (0, 1)))).idle == "mixed"
    assert RayServiceView(rs(llm(1, (1,)))).idle == "off"
    assert RayServiceView(rs("applications: [")).idle is None
    assert RayServiceView(rs()).idle is None and RayServiceView(None).scale == {}
    assert RayServiceView(rs(llm(1))).scale == {"min_replicas": 0}


def test_the_status_readers_take_none_as_no_object():
    none = RayServiceView(None)
    assert (none.target_cluster, none.reconciled, none.on_hyperpod, none.served_bundles) == (None, False, False, set())
    v = RayServiceView(
        rs(
            observedGeneration=2,
            activeServiceStatus={"rayClusterName": "old"},
            pendingServiceStatus={"rayClusterName": "new"},
        )
    )
    assert (v.target_cluster, v.reconciled) == ("new", True)
