"""The LLM path on EKS (M4b plan Task 8, ruling 35): a vLLM selection that generates renders Ray Serve LLM's
build_openai_app on the ray-llm image, sized from the catalog row of [eks] node_selector, with no code ConfigMap; the
linter pins that shape; idle reaches it through its llm_configs; the apply proves it env-only and its smoke reads
/v1/models. Pure, or on real files in a temp HOME (the k3d tier applies it: tests/integration/k3d/test_k3d_llm.py)."""

import copy
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

from gpubox import engines, state
from gpubox.config import AppConfig
from gpubox.contracts import sizing
from gpubox.contracts.select import Selection
from gpubox.engines import images
from gpubox.engines.planners import engine_render
from gpubox.errors import GpuboxError
from gpubox.invoke.defaults import GENERIC_SMOKE
from gpubox.ledger import Ledger
from gpubox.targets.eks import card as eks_card, hardware, preflight, rayservice, render, target, workload
from gpubox.targets.eks.plan import deploy as deploy_plan, lifecycle as deployed_plan
from gpubox.targets.eks.plan_view import EksPlan, Kind
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.prepare import DeployPrepared
from tests.harness.eks_llm import CHAT, DEP, FETCH, NS, SMALL, WEIGHTS, cfg, ctx_of, files, prepared
from tests.unit.test_eks_preflight import FIELDS

LLM_IMAGE = images.engine("ray-llm").uri


def llm(c: AppConfig | None = None, **kw) -> tuple[list[dict], list[dict]]:
    return deploy_plan.llm_render(ctx_of(c or cfg()), prepared(**kw), image=LLM_IMAGE, fetch=FETCH)


def refused(c: AppConfig | None = None, **kw) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        llm(c, **kw)
    assert e.value.cls == "preflight"
    return e.value


def rendered_rayservice(plan) -> dict:
    return plan[0][-1]


def manifests(plan) -> list[dict]:
    return plan[0]


def app_of(rs: dict) -> dict:
    return yaml.safe_load(rs["spec"]["serveConfigV2"])["applications"][0]


@pytest.fixture
def llm_plan():
    return llm()


SIZED = engine_render(
    CHAT, cfg(), files(), instance="ml.g6.xlarge", weights_bytes=WEIGHTS[0][1], engine=images.engine("ray-llm")
).size


def test_the_llm_application_is_build_openai_app_with_sized_kwargs(llm_plan):
    app = yaml.safe_load(rendered_rayservice(llm_plan)["spec"]["serveConfigV2"])["applications"][0]
    assert (app["name"], app["import_path"], app["route_prefix"]) == ("llm", "ray.serve.llm:build_openai_app", "/")
    llm_config = app["args"]["llm_configs"][0]
    assert llm_config["model_loading_config"] == {"model_id": DEP, "model_source": "/gpubox/weights"}
    kw = llm_config["engine_kwargs"]
    assert kw["max_model_len"] == 8192 and kw["gpu_memory_utilization"] == 0.9 and "tensor_parallel_size" not in kw
    s = llm_config["deployment_config"]["autoscaling_config"]
    assert SIZED is not None and sizing.target(SIZED) > render.RAY_TARGET  # the sizer's, not Ray's default
    assert s == {
        "min_replicas": 0,
        "initial_replicas": 1,
        "max_replicas": 1,
        "target_ongoing_requests": sizing.target(SIZED),
        "upscale_delay_s": 30,
        "downscale_delay_s": 600,
        "downscale_to_zero_delay_s": 900,
    }
    assert "accelerator_type" not in llm_config
    assert llm_config["runtime_env"] == {"env_vars": render.LLM_ENV}
    worker = rendered_rayservice(llm_plan)["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]
    assert {"name": "VLLM_PORT", "value": "8004"} in worker["containers"][0]["env"]
    assert {"name": "HOME", "value": render.LLM_HOME} in worker["containers"][0]["env"]  # /root is not writable
    assert [m["kind"] for m in manifests(llm_plan)] == ["RayService"]
    head = rendered_rayservice(llm_plan)["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]
    assert head["containers"][0]["image"] == worker["containers"][0]["image"] == images.engine("ray-llm").uri
    assert "VLLM_PORT" not in {e["name"] for e in head["containers"][0]["env"]}
    for pod in (head, worker):  # HAProxy and gRPC on both (spike 2026-11-09)
        assert render.LLM_SERVE_ENV.items() <= {e["name"]: e["value"] for e in pod["containers"][0]["env"]}.items()
    assert app["args"]["ingress_deployment_config"] == {
        "autoscaling_config": {
            "max_replicas": 1,
            "target_ongoing_requests": sizing.target(SIZED),
            "upscale_delay_s": 30,
            "downscale_delay_s": 600,
        },
        "ray_actor_options": {"num_cpus": 1},
    }  # no min_replicas: Ray Serve LLM's own, 0 here as the LLM's is
    # no code: no code volume or mount, no PYTHONPATH; the weights fetch on the same image
    for pod in (head, worker):
        assert "code" not in {v["name"] for v in pod["volumes"]}
        assert "PYTHONPATH" not in {e["name"] for e in pod["containers"][0]["env"]}
    assert worker["initContainers"][0]["image"] == LLM_IMAGE
    assert worker["containers"][0]["resources"]["limits"][render.GPU] == "1"
    render.lint(manifests(llm_plan), DEP, NS)


def test_scale_max_scales_the_llm_one_per_gpu_worker():
    """M4g: an LLM's replicas go up to [scale] max, each on a worker of its own through its GPUs (Ray Serve LLM
    places a replica by placement group, which Serve refuses beside max_replicas_per_node, so none is set)."""
    m, _ = llm(dataclasses.replace(cfg(), preset="auto", scale_max=2, scale_target=5.0))
    dc = config0(yaml.safe_load(m[-1]["spec"]["serveConfigV2"]))["deployment_config"]
    assert dc["autoscaling_config"]["target_ongoing_requests"] == 5.0  # [scale] target wins over the sizer's
    assert (
        dc == {"autoscaling_config": {**dc["autoscaling_config"], "max_replicas": 2}}
        and RayServiceView(m[-1]).max_workers == 2
    )
    render.lint(m, DEP, NS)
    fewer = edited(
        (m, None), lambda e: config0(e.doc)["deployment_config"]["autoscaling_config"].update(max_replicas=1)
    )
    with pytest.raises(GpuboxError, match="isn't gpubox's scaling"):
        render.lint(fewer, DEP, NS)


def test_the_ingress_scales_one_replica_per_llm_replica():
    """Ray Serve LLM's OpenAiIngress takes every call; its own default is one replica (spike 2026-11-09: it capped
    40 copies near 90 req/s). It scales 1:1 with the LLM (spike 2026-11-10): the LLM's max and target."""
    for most in (1, 8, 9, 40):
        m, _ = llm(dataclasses.replace(cfg(), preset="auto", scale_max=most, scale_target=5.0))
        a = app_of(m[-1])["args"]["ingress_deployment_config"]["autoscaling_config"]
        assert (a["max_replicas"], a["target_ongoing_requests"], "min_replicas" in a) == (most, 5.0, False)
        render.lint(m, DEP, NS)


def test_ingress_per_copy_scales_the_ingress_by_rays_method_the_lint_and_the_card_take_it():
    """Human 2026-11-10: [eks] ingress_per_copy, ingress replicas per model copy (default 1, the measured best). The
    ingress's max is the LLM's max times it, rounded up, and its target the LLM's over it (half the target, twice the
    replicas); an int target stays an int, so 1:1 renders as before. The lint takes any allowed value, never another."""
    for most, per, top, each in ((40, 0.125, 5, 40), (9, 0.5, 5, 10), (40, 1, 40, 5), (40, 2, 80, 2.5)):
        c = cfg()
        assert c.eks is not None
        c = dataclasses.replace(
            c, preset="auto", scale_max=most, scale_target=5, eks=dataclasses.replace(c.eks, ingress_per_copy=per)
        )
        m, _ = llm(c)
        a = app_of(m[-1])["args"]["ingress_deployment_config"]["autoscaling_config"]
        assert (a["max_replicas"], a["target_ongoing_requests"]) == (top, each), per
        assert type(a["target_ongoing_requests"]) is (float if per > 1 else int)
        render.lint(m, DEP, NS)
        note = eks_card.ingress_note(per, m[-1])
        if per == 1:
            assert note is None
            continue
        assert note is not None and note["code"] == "eks-ingress"
        assert f"up to {top} OpenAiIngress replicas, 1 CPU each" in note["message"]
        assert "Serve restarts every model copy" in note["message"]
    off = edited(
        (m, None),
        lambda e: e.doc["applications"][0]["args"]["ingress_deployment_config"]["autoscaling_config"].update(
            max_replicas=60
        ),
    )  # 1.5 per copy: no allowed value renders it
    with pytest.raises(GpuboxError, match="an \\[eks\\] ingress_per_copy"):
        render.lint(off, DEP, NS)


def test_ingress_per_copy_on_a_ray_app_is_refused():
    c = cfg()
    assert c.eks is not None
    two = dataclasses.replace(c, eks=dataclasses.replace(c.eks, ingress_per_copy=2))
    ray = dataclasses.replace(prepared(), sel=dataclasses.replace(CHAT, engine="ray"))
    with pytest.raises(GpuboxError) as e:
        preflight.refusals(two, ray, False, s3=True)
    assert e.value.code == "bad-config" and "remove ingress_per_copy" in e.value.fix
    preflight.refusals(c, ray, False, s3=True)  # the default passes
    preflight.refusals(two, prepared(), False, s3=True)  # an LLM takes it


def test_the_ingress_cpus_come_from_one_constant(monkeypatch):
    """The ingress ratio test (Ray's docs: 2 ingress replicas per LLM replica) patches INGRESS_CPUS; the render and
    its lint take it, and a render with another value than the lint's is refused."""
    monkeypatch.setattr(render, "INGRESS_CPUS", 0.25)
    m, _ = llm(dataclasses.replace(cfg(), preset="auto", scale_max=8, scale_target=5.0))
    assert app_of(m[-1])["args"]["ingress_deployment_config"]["ray_actor_options"] == {"num_cpus": 0.25}
    render.lint(m, DEP, NS)
    monkeypatch.setattr(render, "INGRESS_CPUS", 1)
    with pytest.raises(GpuboxError, match="ingress_deployment_config isn't gpubox's"):
        render.lint(m, DEP, NS)


def test_the_card_names_the_ray_llm_image_the_heads_node_pulls(llm_plan):
    (line,) = llm_plan[1]
    assert line["code"] == "eks-gpu" and "pulls the Ray LLM image too" in line["message"]


def test_the_ray_llm_image_is_vllm_0_26_0_on_ray_2_58_0():
    caps, e = engines.VllmCaps.load("ray-llm"), images.engine("ray-llm")
    assert (caps.version, e.version, e.family, e.accelerator, e.ami, e.python) == (
        "0.26.0",
        "2.58.0",
        "ray-llm",
        "gpu",
        None,
        "3.13",
    )
    assert {"/v1/chat/completions", "/v1/completions", "/v1/models"} <= {r["path"] for r in caps.routes}
    assert e.tag.startswith("serve-llm-cuda-v") and e.uri.split("/", 1)[1].startswith("ray@sha256:")


def test_rayversion_is_the_ray_llm_entrys(llm_plan):
    assert rendered_rayservice(llm_plan)["spec"]["rayClusterConfig"]["rayVersion"] == "2.58.0"


def test_typed_reads_each_value_back_as_json_else_keeps_the_string():
    got = deploy_plan.typed(
        {
            "enable_prefix_caching": "true",
            "max_num_seqs": "64",
            "override_generation_config": '{"max_new_tokens":256}',
            "dtype": "auto",
        }
    )
    assert got == {
        "enable_prefix_caching": True,
        "max_num_seqs": 64,
        "override_generation_config": {"max_new_tokens": 256},
        "dtype": "auto",
    }


def test_engine_args_reach_engine_kwargs_typed():
    m, _ = llm(cfg(engine_args={"max_num_seqs": 64, "enable_auto_tool_choice": True}))
    kw = app_of(m[-1])["args"]["llm_configs"][0]["engine_kwargs"]
    assert (kw["max_num_seqs"], kw["enable_auto_tool_choice"]) == (64, True)


@pytest.mark.parametrize(
    "selector", [{}, {"karpenter.sh/nodepool": "gpu"}, {"node.kubernetes.io/instance-type": "c6i.xlarge"}]
)
def test_no_gpu_row_is_gpu_unknown(selector):
    e = refused(cfg(selector))
    assert (
        e.code == "gpu-unknown"
        and "vLLM sizes its KV cache from the GPU's memory" in e.fix
        and "--instance-type" in e.fix
    )
    assert "node.kubernetes.io/instance-type" in e.fix and "eks.amazonaws.com/instance-gpu-name" in e.fix


@pytest.mark.parametrize(
    "sel",
    [
        dataclasses.replace(CHAT, task="embeddings", runner="pooling"),
        Selection("embeddings", "tei", "gpu", "r", "t"),
        dataclasses.replace(CHAT, task="vision-chat"),
        dataclasses.replace(CHAT, task="automatic-speech-recognition"),
    ],
)
def test_pooling_and_tei_stay_engine_not_on_eks(sel):
    with pytest.raises(GpuboxError) as e:
        preflight.refusals(cfg(), dataclasses.replace(prepared(), sel=sel), False)
    assert e.value.code == "engine-not-on-eks" and 'set `engine = "ray"`' in e.value.fix
    preflight.refusals(cfg(), prepared(), False)  # a vLLM selection that generates passes


def test_an_architecture_the_eks_image_doesnt_serve_is_refused_with_the_sagemaker_fix():
    # in vLLM 0.31.1, not 0.26.0
    arch = sorted(engines.VllmCaps.load().generate - engines.VllmCaps.load("ray-llm").generate)[0]
    e = refused(config={**SMALL, "architectures": [arch]})
    assert e.code == "architecture-unsupported" and arch in e.cause
    assert e.fix == "the EKS LLM image runs vLLM 0.26.0; deploy it on SageMaker (vLLM 0.33.0)"


@pytest.mark.parametrize(
    ("goal", "mode"), [("latency", "interactivity"), ("throughput", "throughput"), ("balanced", None)]
)
def test_the_goals_vllm_performance_mode_reaches_the_engine_as_on_sagemaker(goal, mode):
    m, _ = llm(cfg(goal=goal))
    assert app_of(m[-1])["args"]["llm_configs"][0]["engine_kwargs"].get("performance_mode") == mode
    render.lint(m, DEP, NS)


def test_trust_remote_code_is_refused_as_on_sagemaker():
    e = refused(cfg(engine_args={"trust_remote_code": True}))
    assert e.code == "engine-arg-forbidden" and "trust_remote_code" in e.cause


def test_with_the_layout_picker_two_pinned_gpus_split_the_copy_in_one_pod():
    m, lines = llm(cfg({"node.kubernetes.io/instance-type": "g6.12xlarge"}, gpus=2))
    assert app_of(m[-1])["args"]["llm_configs"][0]["engine_kwargs"]["tensor_parallel_size"] == 2
    worker = m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]
    assert worker["resources"]["requests"][render.GPU] == worker["resources"]["limits"][render.GPU] == "2"
    assert "asks 2 nvidia.com/gpu" in lines[0]["message"]
    render.lint(m, DEP, NS)


def test_unpinned_on_pcie_the_layout_takes_the_fewest_gpus_that_fit():
    m, _ = llm(cfg({"node.kubernetes.io/instance-type": "g6.12xlarge"}))  # 4 L4: one fits it
    assert "tensor_parallel_size" not in app_of(m[-1])["args"]["llm_configs"][0]["engine_kwargs"]


# ---- the linter: ruling 35's shape, pinned -------------------------------------------------------------------------


def edited(plan, edit) -> list[dict]:
    m = copy.deepcopy(manifests(plan))
    rs = m[-1]
    doc = yaml.safe_load(rs["spec"]["serveConfigV2"])
    edit(SimpleNamespace(doc=doc, rs=rs))  # the parsed Serve config, or the RayService itself
    rs["spec"]["serveConfigV2"] = yaml.safe_dump(doc, sort_keys=False)
    return m


def config0(doc) -> dict:
    return doc["applications"][0]["args"]["llm_configs"][0]


def _images(rs, key):
    cluster = rs["spec"]["rayClusterConfig"]
    for g in (cluster["headGroupSpec"], *cluster["workerGroupSpecs"]):
        for c in [*g["template"]["spec"]["containers"], *g["template"]["spec"].get("initContainers", [])]:
            c["image"] = images.engine(key).uri
    cluster["rayVersion"] = images.engine(key).version  # past the Ray version check, to the LLM's own
    rs["metadata"]["annotations"][render.CLUSTER] = render.cluster_hash(rs)


def _head_image(rs, key):
    rs["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]["containers"][0]["image"] = images.engine(
        key
    ).uri


BREAKERS = {
    "import_path": (lambda e: e.doc["applications"][0].update(import_path="deployment:app"), "ray-llm"),
    "model_source": (lambda e: config0(e.doc)["model_loading_config"].update(model_source="org/m"), "model_loading"),
    "model_id": (lambda e: config0(e.doc)["model_loading_config"].update(model_id="other"), "model_loading"),
    "pip": (lambda e: config0(e.doc)["runtime_env"].update(pip=["x"]), "runtime_env"),
    "env": (lambda e: config0(e.doc)["runtime_env"]["env_vars"].update(VLLM_X="1"), "runtime_env"),
    "kwarg": (lambda e: config0(e.doc)["engine_kwargs"].update(worker_cls="x.Y"), "worker_cls"),
    "utilization": (lambda e: config0(e.doc)["engine_kwargs"].update(gpu_memory_utilization=0.99), "utilization"),
    "accelerator_type": (lambda e: config0(e.doc).update(accelerator_type="L4"), "accelerator_type"),
    "max_replicas": (
        lambda e: config0(e.doc)["deployment_config"]["autoscaling_config"].update(max_replicas=2),
        "scaling",
    ),
    "min_replicas": (
        lambda e: config0(e.doc)["deployment_config"]["autoscaling_config"].update(min_replicas=2),
        "scaling",
    ),
    "target": (
        lambda e: config0(e.doc)["deployment_config"]["autoscaling_config"].update(target_ongoing_requests=0),
        "scaling",
    ),
    "max_ongoing": (lambda e: config0(e.doc)["deployment_config"].update(max_ongoing_requests=9), "scaling"),
    "two_models": (lambda e: e.doc["applications"][0]["args"]["llm_configs"].append(config0(e.doc)), "one llm_configs"),
    "route": (lambda e: e.doc["applications"][0].update(route_prefix="/x"), "at /"),
    "args_null": (lambda e: e.doc["applications"][0].update(args=None), "one llm_configs"),
    "args_number": (lambda e: e.doc["applications"][0].update(args=3), "one llm_configs"),
    "no_ingress": (lambda e: e.doc["applications"][0]["args"].pop("ingress_deployment_config"), "one llm_configs"),
    "ingress_max": (
        lambda e: e.doc["applications"][0]["args"]["ingress_deployment_config"]["autoscaling_config"].update(
            max_replicas=9
        ),
        "ingress_deployment_config",
    ),
    "ingress_cpu": (
        lambda e: e.doc["applications"][0]["args"]["ingress_deployment_config"].update(
            ray_actor_options={"num_gpus": 1}
        ),
        "ingress_deployment_config",
    ),
    "performance_mode": (lambda e: config0(e.doc)["engine_kwargs"].update(performance_mode="x"), "performance_mode"),
    "head_on_ray_cuda": (lambda e: _head_image(e.rs, "ray-cuda"), "more than one lock entry"),
    "all_on_ray_cuda": (lambda e: _images(e.rs, "ray-cuda"), "ray-llm"),
    "all_on_ray_cpu": (lambda e: _images(e.rs, "ray-cpu"), "ray-llm"),
}


@pytest.mark.parametrize("name", list(BREAKERS))
def test_the_linter_refuses_what_ruling_35_doesnt_render(llm_plan, name):
    edit, words = BREAKERS[name]
    with pytest.raises(GpuboxError) as e:
        render.lint(edited(llm_plan, edit), DEP, NS)
    assert e.value.code == "lint" and words in e.value.cause, e.value.cause


def test_the_kinds_are_an_ordered_subset_of_kinds_with_the_configmap_optional(llm_plan, tmp_path):
    from tests.unit.test_eks_render import build

    ray = render.manifests(
        dataclasses.replace(cfg(), model="", task="custom"),
        image=images.engine("ray-cpu").uri,
        bundle=build(tmp_path),
        env={},
        fetch=None,
    )
    render.lint(ray, DEP, NS)  # M4a's ConfigMap and RayService
    render.lint(manifests(llm_plan), DEP, NS)  # the RayService alone
    for bad, words in (
        ([ray[1], ray[0]], "a v1 ConfigMap (none for an LLM)"),
        ([ray[0]], "lack the RayService"),
        ([ray[1]], "with no code ConfigMap, and a Ray app"),
        ([ray[0], *manifests(llm_plan)], "with no code ConfigMap"),
        ([*manifests(llm_plan), *manifests(llm_plan)], "a v1 ConfigMap (none for an LLM)"),
    ):
        with pytest.raises(GpuboxError) as e:
            render.lint(bad, DEP, NS)
        assert words in e.value.cause, e.value.cause


# ---- the plan's records, idle, start, the proof and the smoke ------------------------------------------------------


def deployed(plan, idle: str = "on") -> tuple[dict, dict]:
    """An LLM deploy's plan.json and ledger as the approving process writes them, and the live RayService."""
    m = manifests(plan)
    reqs = deploy_plan.requests_for(m, None, None, bundle=None, selected=WEIGHTS)
    doc = {
        "deployment": DEP,
        "command": "deploy",
        "plan_hash": "1" * 64,
        **FIELDS,
        "idle": idle,
        "wake": "start",
        "warm_s": None,
        "requests": reqs,
        "smoke": GENERIC_SMOKE,
        "contract": {},
    }
    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    state.atomic_write_json(state.plan_path(DEP), doc)
    led = Ledger(state.ledger_path(DEP))
    workload.record(led, doc)
    led.append("intent", resource_kind="rayservice", name=f"gpubox-{DEP}")
    led.append("created", resource_kind="rayservice", name=f"gpubox-{DEP}", uid="u-rs")
    live = {
        "metadata": {
            "name": f"gpubox-{DEP}",
            "uid": "u-rs",
            "generation": 1,
            "annotations": dict(m[-1]["metadata"]["annotations"]),
        }
    }
    rayservice.record_generation(led, live)
    return doc, live


def test_the_requests_are_the_rayservice_and_the_weights(llm_plan):
    reqs = deploy_plan.requests_for(manifests(llm_plan), None, None, bundle=None, selected=WEIGHTS)
    assert [(r["kind"], r["action"], r.get("flow")) for r in reqs] == [
        ("rayservice", "create", "eks-deploy"),
        ("weights", "none", None),
    ]
    assert RayServiceView(reqs[0]["request"]).idle == "on"


@pytest.mark.parametrize(("idle", "low"), [("off", 1), ("on", 0)])
def test_idle_sets_each_llm_configs_min_replicas(gpubox_home, llm_plan, idle, low):
    _doc, live = deployed(llm_plan)
    plan = deployed_plan.idle_plan(Ledger(state.ledger_path(DEP)).replay(), state.last_plan(DEP) or {}, live, idle)
    rs = EksPlan({"requests": plan.requests}).request(Kind.RAYSERVICE)["request"]
    app = yaml.safe_load(rs["spec"]["serveConfigV2"])["applications"][0]
    assert [c["deployment_config"]["autoscaling_config"]["min_replicas"] for c in app["args"]["llm_configs"]] == [low]
    assert "deployments" not in app
    assert RayServiceView(rs).idle == idle
    assert [r["kind"] for r in plan.requests] == ["rayservice", "weights"]


def test_a_stopped_llm_starts_with_no_configmap(gpubox_home, llm_plan):
    doc, _live = deployed(llm_plan)
    led = Ledger(state.ledger_path(DEP))
    led.append("deleted", resource_kind="rayservice", name=f"gpubox-{DEP}")
    reqs = deployed_plan.start_requests(led.replay(), doc)
    assert [(r["kind"], r["action"]) for r in reqs] == [("rayservice", "create"), ("weights", "none")]


def test_an_llm_is_proven_by_its_rayservice_alone(llm_plan):
    reqs = deploy_plan.requests_for(manifests(llm_plan), None, None, bundle=None, selected=WEIGHTS)
    plan = {"requests": reqs}
    rs = {**manifests(llm_plan)[-1], "status": {"observedGeneration": 1}}
    rs["metadata"] = {**rs["metadata"], "generation": 1}
    assert rayservice.proven(rs, None, plan) is None
    assert EksPlan(plan).wanted_bundle is None  # no bundle record: the smoke checks no stamp
    assert EksPlan(plan).is_llm and not EksPlan({"requests": []}).is_llm


def test_the_llm_smoke_needs_v1_models_to_list_the_deployment():
    def answer(body: dict, status: int = 200) -> httpx.Response:
        return httpx.Response(status, json=body, request=httpx.Request("GET", "http://127.0.0.1/v1/models"))

    rayservice.models_listed(answer({"data": [{"id": DEP, "object": "model"}]}), DEP)
    with pytest.raises(GpuboxError) as e:
        rayservice.models_listed(answer({"data": [{"id": "org/m"}]}), DEP)
    assert e.value.code == "not-the-plan" and "org/m" in e.value.cause and DEP in e.value.cause
    with pytest.raises(GpuboxError) as e:
        rayservice.models_listed(answer({"data": "x"}), DEP)
    assert "no model" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        rayservice.models_listed(answer([DEP]), DEP)  # pyrefly: ignore[bad-argument-type] a list, not the object vLLM sends
    assert "no model" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        rayservice.models_listed(answer({"error": "loading"}, 503), DEP)
    assert e.value.code != "not-the-plan"  # classified as the POST's is


def test_idle_refuses_a_rayservice_gone_from_the_cluster(gpubox_home, llm_plan):
    deployed(llm_plan)
    with pytest.raises(GpuboxError) as e:
        deployed_plan.idle_plan(Ledger(state.ledger_path(DEP)).replay(), state.last_plan(DEP) or {}, None, "on")
    assert e.value.code == "not-deployed" and f"gpubox down -d {DEP}" in e.value.fix


def test_a_recorded_rayservice_of_the_wrong_shape_is_refused_as_not_what_gpubox_renders():
    reqs = [{"kind": "rayservice", "api": "kubectl:apply", "request": {"kind": "RayService", "spec": None}}]
    with pytest.raises(GpuboxError) as e:
        deployed_plan.linted(reqs, DEP, NS, {})
    assert "isn't what this gpubox renders" in e.value.cause and f"gpubox down -d {DEP}" in e.value.fix


def test_a_plan_with_no_eks_section_is_a_programming_error():
    with pytest.raises(ValueError, match=r"\[eks\]"):
        deploy_plan.DeployPlanner.of(ctx_of(dataclasses.replace(cfg(), eks=None))).plan()
    with pytest.raises(ValueError, match=r"\[eks\]"):
        deploy_plan.gpu_worker(dataclasses.replace(cfg(), eks=None), prepared())


def test_deploy_reads_the_apps_own_gpubox_toml(gpubox_home, tmp_path):
    from gpubox.config import APP_FILE, write_app

    write_app(tmp_path / APP_FILE, cfg())
    state.put_deployment(DEP, {"target": "eks", "state": "initialized", "app_dir": str(tmp_path)})
    assert target.EksTarget().config_for("deploy", DEP) == cfg()


# Pipeline parallel (human 2026-10-30): a synthetic bf16 decoder of about 470 GB, over one p4d's 8 x 40 GB
HUGE = {**SMALL, "num_hidden_layers": 94, "num_attention_heads": 64, "num_key_value_heads": 4, "hidden_size": 8192}
P4D = {"node.kubernetes.io/instance-type": "p4d.24xlarge"}


def huge(gb: int = 470) -> DeployPrepared:
    w = [("model.safetensors", gb * 10**9)]
    return DeployPrepared(CHAT, files(HUGE), Path(), {}, None, w, w[0][1])


def huge_render(c: AppConfig | None = None, gb: int = 470, hp: render.Placement | None = None):
    return deploy_plan.llm_render(ctx_of(c or cfg(P4D)), huge(gb), image=LLM_IMAGE, fetch=FETCH, hp=hp)


def test_a_model_too_large_for_one_node_spans_two_by_pipeline_parallel():
    c = cfg(P4D)
    m, lines = huge_render(c)
    rs = m[-1]
    group = rs["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]
    kw = app_of(rs)["args"]["llm_configs"][0]["engine_kwargs"]
    assert (kw["tensor_parallel_size"], kw["pipeline_parallel_size"]) == (8, 2)
    assert (
        group["minReplicas"],
        group["maxReplicas"],
        RayServiceView(rs).worker_gpus,
        RayServiceView(rs).copy_nodes,
    ) == (0, 2, 8, 2)
    assert app_of(rs)["args"]["llm_configs"][0]["deployment_config"]["autoscaling_config"]["max_replicas"] == 1
    pp = next(x for x in lines if x["code"] == "eks-pipeline-parallel")["message"]
    assert "spans 2 of them (tensor parallel 8 per node, pipeline parallel 2)" in pp and "full weights" in pp
    codes = [x["code"] for x in eks_card.card("on", None, rs)]
    assert "eks-one-worker" not in codes and "eks-replicas" not in codes
    render.lint(m, c.deployment, NS)
    with pytest.raises(GpuboxError):  # one node alone refuses it, as on SageMaker
        engine_render(
            CHAT, c, files(HUGE), instance="ml.p4d.24xlarge", weights_bytes=470 * 10**9, engine=images.engine("ray-llm")
        )


def test_pipeline_parallel_scales_whole_copies_and_lint_holds_the_group_to_them():
    c = dataclasses.replace(cfg(P4D), preset="auto", scale_min=1, scale_max=3)
    m, _ = huge_render(c)
    rs = m[-1]
    assert RayServiceView(rs).max_workers == 6
    line = eks_card.replicas(rs)["message"]
    assert line.startswith("1 to 3 groups of 2 workers") and "6 nodes at most" in line
    assert "2 workers and the head stay up" in eks_card.idle_card("off", rs)["message"]
    bad = copy.deepcopy(m)
    doc = yaml.safe_load(bad[-1]["spec"]["serveConfigV2"])
    doc["applications"][0]["args"]["llm_configs"][0]["engine_kwargs"]["pipeline_parallel_size"] = 4
    bad[-1]["spec"]["serveConfigV2"] = yaml.safe_dump(doc, sort_keys=False)
    with pytest.raises(GpuboxError, match="pipeline_parallel_size"):
        render.lint(bad, c.deployment, NS)
    with pytest.raises(GpuboxError) as e:
        huge_render(dataclasses.replace(c, scale_max=40))
    assert e.value.code == "bad-config" and "lower [scale] max to 32" in e.value.fix


def test_pipeline_parallel_is_refused_past_eight_nodes_on_hyperpod_and_under_a_gpus_pin():
    with pytest.raises(GpuboxError) as e:
        huge_render(gb=2600)
    assert (
        e.value.code in {"model-too-large", "kv-too-small"}
        and "p4d.24xlarge nodes, and gpubox spans at most 8" in e.value.cause
    )
    with pytest.raises(GpuboxError) as e:
        huge_render(hp=render.Placement(None))
    assert "not yet on HyperPod" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        huge_render(dataclasses.replace(cfg(P4D), gpus=4))
    assert "span" not in e.value.cause


def test_pipeline_parallel_keeps_the_refusal_when_a_node_cant_split_the_heads():
    odd = {**HUGE, "num_attention_heads": 12, "num_key_value_heads": 4}
    w = [("model.safetensors", 470 * 10**9)]
    with pytest.raises(GpuboxError) as e:
        deploy_plan.llm_render(
            ctx_of(cfg(P4D)),
            DeployPrepared(CHAT, files(odd), Path(), {}, None, w, w[0][1]),
            image=LLM_IMAGE,
            fetch=FETCH,
        )
    assert e.value.code == "model-too-large" and "span" not in e.value.cause


def test_tracing_gives_the_llm_vllms_own_span_to_the_add_ons_agent_only():
    def kwargs(m):
        return app_of(m[-1])["args"]["llm_configs"][0]["engine_kwargs"]

    on, _ = deploy_plan.llm_render(ctx_of(cfg()), prepared(), image=LLM_IMAGE, fetch=FETCH)
    assert kwargs(on)["otlp_traces_endpoint"] == render.LLM_TRACES
    render.lint(on, DEP, NS)
    c = cfg()
    assert c.eks is not None
    off = dataclasses.replace(c, eks=dataclasses.replace(c.eks, tracing=False))
    m, _ = deploy_plan.llm_render(ctx_of(off), prepared(), image=LLM_IMAGE, fetch=FETCH)
    assert "otlp_traces_endpoint" not in kwargs(m)
    moved = copy.deepcopy(on)  # an edited endpoint would send the spans elsewhere: refused
    doc = yaml.safe_load(moved[-1]["spec"]["serveConfigV2"])
    doc["applications"][0]["args"]["llm_configs"][0]["engine_kwargs"]["otlp_traces_endpoint"] = (
        "http://x:4318/v1/traces"
    )
    moved[-1]["spec"]["serveConfigV2"] = yaml.safe_dump(doc, sort_keys=False)
    with pytest.raises(GpuboxError, match="otlp_traces_endpoint"):
        render.lint(moved, DEP, NS)


def test_a_wake_of_a_copy_over_nodes_names_all_its_workers():
    m, _ = huge_render()  # one copy over 2 p4d nodes
    rs = m[-1]
    for card in (
        eks_card.idle_card("on", rs),
        eks_card.start_wakes(rs),
        eks_card.for_copy(eks_card.UNCHANGED, rs),
        eks_card.for_copy(eks_card.IN_PLACE, rs),
        eks_card.for_copy(eks_card.START, rs),
    ):
        assert "one copy's 2 workers, a node each," in card["message"] and "one worker" not in card["message"]
    one, _ = deploy_plan.llm_render(ctx_of(cfg(P4D)), prepared(), image=LLM_IMAGE, fetch=FETCH)
    # one node a copy: the words as they were
    assert eks_card.for_copy(eks_card.UNCHANGED, one[-1]) is eks_card.UNCHANGED


def test_eks_efa_asks_the_types_efa_devices_or_is_refused():
    """[eks] efa (human 2026-10-30: an option, though serving measured no gain): each GPU worker asks its type's EFA
    devices, requests and limits alike, no hugepages; off, none. On a type without EFA, or a HyperPod group, the plan
    stops."""

    def worker(m):
        return m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]

    c = cfg(P4D)
    assert c.eks is not None
    on = dataclasses.replace(c, eks=dataclasses.replace(c.eks, efa=True))
    m, _ = huge_render(on)
    res = worker(m)["resources"]
    for k in ("requests", "limits"):  # p4d.24xlarge: 4 EFA devices (EC2's MaximumEfaInterfaces)
        assert res[k][render.EFA] == "4" and not any(r.startswith("hugepages") for r in res[k])
    render.lint(m, c.deployment, NS)
    assert render.EFA not in worker(huge_render(c)[0])["resources"]["requests"]
    assert render.worker_efa(on, None, 8) == 0 and render.worker_efa(on, hardware.row_for(P4D), 0) == 0
    line = eks_card.efa_line(4, hyperpod=False)
    assert line["code"] == "eks-efa" and "4 EFA devices" in line["message"] and "no gain" in line["message"]
    for efa, hp, code in ((0, False, "efa-not-on-type"), (4, True, "efa-not-on-hyperpod")):
        with pytest.raises(GpuboxError) as e:
            eks_card.efa_line(efa, hyperpod=hp)
        assert e.value.code == code


def test_a_pinned_node_fills_with_llm_copies():
    """Fill the node on EKS (2026-11-02): 4 L4 at 2 GPUs a copy serve up to 2 Serve LLM replicas, a worker each."""
    m, _ = llm(cfg({"node.kubernetes.io/instance-type": "g6.12xlarge"}, gpus=2))
    scale = app_of(m[-1])["args"]["llm_configs"][0]["deployment_config"]["autoscaling_config"]
    assert (scale["min_replicas"], scale["max_replicas"], RayServiceView(m[-1]).max_workers) == (0, 2, 2)
    render.lint(m, DEP, NS)
