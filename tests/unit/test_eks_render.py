"""The EKS renderer and linter (M4 plan Task 3), on real bundles of the skeleton init writes (templates.render)."""

import base64
import copy
import dataclasses
import io
import json
import re
import tarfile

import pytest
import yaml

from gpubox import ids, instances
from gpubox.config import AppConfig, CodeConfig, EksConfig, TargetName
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.ids import content_hash
from gpubox.ship import bundle as bundles
from gpubox.targets.cluster import spec as spec_of
from gpubox.targets.eks import card as eks_card, manifest_lint, render
from gpubox.targets.eks.plan import lifecycle as deployed_plan
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.templates.render import render_app

DEP, NS = "app-a1b2c3", "team-a"
IMAGE = images.engine("ray-cpu").uri
SHA = "f171d7baecaf37b5da5a3616d8833b9969753535"
FETCH = {"revision": SHA, "files": ["config.json", "vocab.txt"]}
LABEL = re.compile(r"(?:[A-Za-z0-9](?:[-A-Za-z0-9_.]{0,61}[A-Za-z0-9])?)?\Z")  # a Kubernetes label value
HF_SHAPED = "hf_" + "a" * 34  # a token-shaped value, not a token


BASE = AppConfig(DEP, "app", "", "", "custom", TargetName.EKS, eks=EksConfig("ctx", NS), v=3)


def cfg(**kw) -> AppConfig:
    return dataclasses.replace(BASE, **kw)


def build(tmp_path, files: dict[str, str] | None = None):
    render_app(tmp_path)
    for rel, text in (files or {}).items():
        (tmp_path / "app" / rel).write_text(text)
    return bundles.build(tmp_path / "app")


@pytest.fixture
def bundle(tmp_path):
    return build(tmp_path)


@pytest.fixture
def rendered(bundle):
    return render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None)


def spec(m):
    return m[-1]["spec"]


def head(m):
    return spec(m)["rayClusterConfig"]["headGroupSpec"]


def pod(m, role="worker"):
    return (head(m) if role == "head" else spec(m)["rayClusterConfig"]["workerGroupSpecs"][0])["template"]["spec"]


def ray(m, role="worker"):
    return pod(m, role)["containers"][0]


def apps(m):
    return yaml.safe_load(spec(m)["serveConfigV2"])["applications"]


def serve(m, **app):
    spec(m)["serveConfigV2"] = yaml.safe_dump({"applications": [{"name": "app", "import_path": "d:app", **app}]})


def refused(manifests, fragment: str) -> GpuboxError:
    with pytest.raises(GpuboxError) as e:
        render.lint(manifests, DEP, NS)
    assert (e.value.cls, e.value.code) == ("preflight", "lint")
    assert fragment in e.value.cause, e.value.cause
    return e.value


def _fetching(bundle):
    return render.manifests(cfg(model="org/name"), image=IMAGE, bundle=bundle, env={}, fetch=FETCH)


def from_yaml(tmp_path, text):
    """render.applications of the skeleton with this config.yaml."""
    return render.applications(build(tmp_path, {"config.yaml": text}), cfg())


def test_the_rayservice_is_pinned_cpu_only_and_names_no_service_account(rendered, bundle):
    rs = rendered[-1]
    cluster = rs["spec"]["rayClusterConfig"]
    assert [m["kind"] for m in rendered] == ["ConfigMap", "RayService"]  # ConfigMap mode: no ServiceAccount
    assert rs["spec"]["upgradeStrategy"] == {"type": "NewCluster"}
    assert "authOptions" not in cluster
    assert cluster["rayVersion"] == render.RAY_VERSION == "2.59.0"
    assert cluster["headGroupSpec"]["rayStartParams"] == {
        "num-cpus": "0",
        "num-gpus": "0",
        "runtime-env-agent-port": "52367",
    }
    worker = cluster["workerGroupSpecs"][0]
    assert {k: v for k, v in worker.items() if k != "template"} == {
        "groupName": "cpu",
        "replicas": 0,
        "minReplicas": 0,
        "maxReplicas": 1,
        "scaleStrategy": {},
        "rayStartParams": {},
    }
    for t, role in ((cluster["headGroupSpec"]["template"], "head"), (worker["template"], "worker")):
        assert "serviceAccountName" not in t["spec"] and t["spec"]["automountServiceAccountToken"] is False
        placed = {render.PLACEMENT: render.placement(worker)} if role == "worker" else {}
        assert t["metadata"]["annotations"] == {
            "karpenter.sh/do-not-disrupt": "true",
            **placed,  # no gpubox/bundle
            "instrumentation.opentelemetry.io/inject-python": "true",
        }
        assert t["metadata"]["labels"] == render.labels_of(cfg())
        assert t["spec"]["nodeSelector"] == {"kubernetes.io/arch": "amd64"}
        (c,) = t["spec"]["containers"]
        assert (c["name"], c["image"]) == (f"ray-{role}", IMAGE)
        assert c["securityContext"] == {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
        assert c["resources"]["limits"]["memory"] == c["resources"]["requests"]["memory"]
        assert c["lifecycle"]["preStop"]["exec"]["command"] == ["ray", "stop"]
        assert c["env"] == [
            {"name": "PYTHONPATH", "value": render.APP_MOUNT},
            {"name": "RAY_LOG_TO_STDERR", "value": "1"},
            {"name": "RAY_event_stats_print_interval_ms", "value": "86400000"},  # a day; never -1 (the GCS would loop)
            *(
                [{"name": "RAY_DASHBOARD_SUBPROCESS_MODULE_WAIT_READY_TIMEOUT", "value": "300"}]
                if role == "head"
                else []
            ),
            {"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"},  # no GPU in this pod (M4c try 2)
            *({"name": n, "value": v} for n, v in render.tracing_env(DEP).items()),  # [eks] tracing, on by default
        ]
        assert [v["mountPath"] for v in c["volumeMounts"]][:2] == [render.APP_MOUNT, render.RAY_TMP]
    assert ray(rendered, "head")["resources"]["requests"] == {"cpu": "2", "memory": "4Gi"}
    assert ray(rendered)["resources"]["requests"] == {"cpu": "2", "memory": "8Gi"}
    assert ray(rendered)["volumeMounts"][-1]["mountPath"] == render.WEIGHTS_MOUNT
    assert "initContainers" not in pod(rendered)
    assert rs["metadata"]["annotations"] == {
        "gpubox/spec-sha256": content_hash(rs["spec"]),
        render.CLUSTER: content_hash(cluster),
        render.MIN_COPIES: "1",
    }
    assert (rs["metadata"]["name"], rs["metadata"]["namespace"]) == ("gpubox-app-a1b2c3", NS)
    render.lint(rendered, DEP, NS)  # passes


def test_idle_renders_one_shape_and_lints(rendered):
    rc = rendered[-1]["spec"]["rayClusterConfig"]
    assert rc["enableInTreeAutoscaling"] is True
    assert rc["autoscalerOptions"]["idleTimeoutSeconds"] == 300 and rc["autoscalerOptions"]["version"] == "v2"
    assert rc["autoscalerOptions"]["volumeMounts"] == [
        {"name": "autoscaler-token", "mountPath": render.SA_PATH, "readOnly": True}
    ]
    head = rc["headGroupSpec"]["template"]["spec"]
    assert head["automountServiceAccountToken"] is False and "serviceAccountName" not in head
    assert all(m["name"] != "autoscaler-token" for m in head["containers"][0]["volumeMounts"])
    w = rc["workerGroupSpecs"][0]
    assert (w["replicas"], w["minReplicas"], w["maxReplicas"]) == (0, 0, 1)
    assert w["scaleStrategy"] == {}  # ruling 38: the finalizer Update then changes no spec
    assert all(v["name"] != "autoscaler-token" for v in w["template"]["spec"]["volumes"])
    app = yaml.safe_load(rendered[-1]["spec"]["serveConfigV2"])["applications"][0]
    assert app["deployments"] == [
        {
            "name": "App",
            "autoscaling_config": {
                "min_replicas": 0,
                "initial_replicas": 1,
                "max_replicas": 1,
                "target_ongoing_requests": 2,
                "upscale_delay_s": 30,
                "downscale_delay_s": 600,
                "downscale_to_zero_delay_s": 900,
            },
        }
    ]
    render.lint(rendered, "app-a1b2c3", "team-a")


def test_idle_off_changes_only_the_serve_config(bundle):
    on, off = (render.manifests(cfg(idle=i), image=IMAGE, bundle=bundle, env={}, fetch=None) for i in ("on", "off"))
    assert on[-1]["spec"]["rayClusterConfig"] == off[-1]["spec"]["rayClusterConfig"]
    assert '"min_replicas": 1' in json.dumps(yaml.safe_load(off[-1]["spec"]["serveConfigV2"]))
    render.lint(off, DEP, NS)


def _most(bundle, n: int, idle: str = "on") -> list[dict]:
    return render.manifests(cfg(idle=idle, preset="auto", scale_max=n), image=IMAGE, bundle=bundle, env={}, fetch=None)


def _rehash(m) -> None:
    """The worker group's placement hash and the cluster hash again, after an edit the linter must refuse anyway."""
    group = rc(m)["workerGroupSpecs"][0]
    group["template"]["metadata"]["annotations"][render.PLACEMENT] = render.placement(group)
    m[-1]["metadata"]["annotations"][render.CLUSTER] = content_hash(rc(m))


def test_max_replicas_scales_serve_the_worker_group_and_the_head(bundle, rendered):
    """M4g: [scale] max is each scaled deployment's Serve max_replicas, one replica per worker
    (max_replicas_per_node 1), the worker group's maxReplicas, and the head's step (render.head_size)."""
    m = _most(bundle, 3)
    assert apps(m)[0]["deployments"] == [
        {"name": "App", "max_replicas_per_node": 1, "autoscaling_config": render.scaling(0, 3)}
    ]
    assert render.scaling(0, 3)["max_replicas"] == 3 and render.scaling(1, 3)["min_replicas"] == 1
    assert rc(m)["workerGroupSpecs"][0]["maxReplicas"] == RayServiceView(m[-1]).max_workers == 3
    assert ray(m, "head")["resources"] == {"requests": {"cpu": "2", "memory": "4Gi"}, "limits": {"memory": "4Gi"}}
    render.lint(m, DEP, NS)
    big = _most(bundle, 17)
    assert ray(big, "head")["resources"] == {"requests": {"cpu": "8", "memory": "32Gi"}, "limits": {"memory": "32Gi"}}
    render.lint(big, DEP, NS)
    assert [render.head_size(n) for n in (1, 4, 5, 16, 17, 64)] == [("2", "4Gi")] * 2 + [("4", "8Gi")] * 2 + [
        ("8", "32Gi")
    ] * 2
    # an LLM's head holds the Ray LLM image's page cache: it thrashed on 8 and 16 GB nodes (2026-10-29, 10-30, 11-02)
    assert [render.head_size(n, llm=True) for n in (1, 5, 17)] == [("4", "28Gi"), ("4", "28Gi"), ("8", "32Gi")]
    assert "max_replicas_per_node" not in apps(rendered)[0]["deployments"][0]  # one replica: today's shape
    assert RayServiceView(rendered[-1]).max_workers == 1


def _serve_deployment(m, **change) -> None:
    doc = yaml.safe_load(spec(m)["serveConfigV2"])
    d = doc["applications"][0]["deployments"][0]
    for k, v in change.items():
        if v is None:
            d.pop(k, None)
        elif k == "max_replicas":
            d["autoscaling_config"]["max_replicas"] = v
        else:
            d[k] = v
    spec(m)["serveConfigV2"] = yaml.safe_dump(doc)


def test_the_linter_holds_serve_to_the_worker_groups_max_replicas(bundle):
    m = _most(bundle, 3)
    _serve_deployment(m, max_replicas=2)
    refused(m, "doesn't scale as gpubox renders it")
    m = _most(bundle, 3)
    _serve_deployment(m, max_replicas_per_node=None)  # replicas past one could pack a worker
    refused(m, "max_replicas_per_node 1 past one")
    m = _most(bundle, 3)
    rc(m)["workerGroupSpecs"][0]["maxReplicas"] = 2  # more workers than Serve's replicas, or fewer
    _rehash(m)
    refused(m, "doesn't scale as gpubox renders it")
    m = _most(bundle, 1)
    rc(m)["workerGroupSpecs"][0]["maxReplicas"] = 2
    _rehash(m)
    refused(m, "doesn't scale as gpubox renders it")
    # [scale]'s values out of their range, or initial_replicas off min's: plan.json is a trust boundary
    for k, v in (
        ("upscale_delay_s", 0),
        ("downscale_delay_s", 3601),
        ("target_ongoing_requests", "2"),
        ("target_ongoing_requests", 0),
        ("min_replicas", 4),
        ("initial_replicas", 2),
        ("upscale_delay_s", None),
    ):
        m = _most(bundle, 3)
        doc = yaml.safe_load(spec(m)["serveConfigV2"])
        doc["applications"][0]["deployments"][0]["autoscaling_config"][k] = v
        spec(m)["serveConfigV2"] = yaml.safe_dump(doc)
        refused(m, "doesn't scale as gpubox renders it")


def test_the_head_leaves_the_serve_service_only_when_a_worker_always_serves(bundle):
    """M4g: KubeRay's excludeHeadPodFromServeSvc keeps the head's proxy off the serve Service, but only with idle off;
    at zero (idle on) the head's proxy is what takes, and wakes on, a call."""
    on, off = _most(bundle, 2), _most(bundle, 2, "off")
    assert "excludeHeadPodFromServeSvc" not in spec(on) and spec(off)["excludeHeadPodFromServeSvc"] is True
    assert rc(on) == rc(off)  # a spec field outside rayClusterConfig: no new cluster
    render.lint(off, DEP, NS)
    spec(on)["excludeHeadPodFromServeSvc"] = True
    refused(on, "excludeHeadPodFromServeSvc isn't true exactly when")
    for value in (None, False, "true", 1):
        off = _most(bundle, 2, "off")
        if value is None:
            spec(off).pop("excludeHeadPodFromServeSvc")
        else:
            spec(off)["excludeHeadPodFromServeSvc"] = value
        refused(off, "excludeHeadPodFromServeSvc")


def test_eks_health_check_s_sets_the_worker_probes_period_and_lints(bundle, tmp_path):
    """Human 2026-11-09: [eks] health_check_s, 5 to 60 s, default 5 (KubeRay's own); only the period changes."""
    from gpubox.config import APP_FILE, dump_app, load_app

    c = cfg()
    assert c.eks is not None
    eks = dataclasses.replace(c.eks, health_check_s=30)
    slow = dataclasses.replace(c, eks=eks)
    m = render.manifests(slow, image=IMAGE, bundle=bundle, env={}, fetch=None)
    probe = ray(m)["readinessProbe"]
    assert (probe["periodSeconds"], probe["failureThreshold"], probe["timeoutSeconds"]) == (30, 3, 5)
    render.lint(m, slow.deployment, eks.namespace, eks.priority_class_name)  # the lint takes the period
    (tmp_path / APP_FILE).write_text(dump_app(slow), encoding="utf-8")
    loaded = load_app(tmp_path / APP_FILE).eks
    assert loaded is not None and loaded.health_check_s == 30
    assert "health_check_s" not in dump_app(c)  # the default is not written
    for bad in (4, 61, 5.5, "5", True):
        text = dump_app(c).replace("[eks]\n", f"[eks]\nhealth_check_s = {json.dumps(bad)}\n", 1)
        (tmp_path / APP_FILE).write_text(text, encoding="utf-8")
        with pytest.raises(GpuboxError) as e:
            load_app(tmp_path / APP_FILE)
        assert "eks.health_check_s" in e.value.cause, bad


def test_eks_ingress_per_copy_is_one_of_its_values_round_trips_and_is_refused_on_training(tmp_path):
    """Human 2026-11-10: [eks] ingress_per_copy, 0.125 to 4 by halves and doubles, default 1 (not written)."""
    from gpubox import config
    from gpubox.config import APP_FILE, dump_app, load_app

    c = cfg()
    assert c.eks is not None
    two = dataclasses.replace(c, eks=dataclasses.replace(c.eks, ingress_per_copy=0.5))
    (tmp_path / APP_FILE).write_text(dump_app(two), encoding="utf-8")
    loaded = load_app(tmp_path / APP_FILE).eks
    assert loaded is not None and loaded.ingress_per_copy == 0.5
    assert "ingress_per_copy" not in dump_app(c)  # the default is not written
    for bad in (0, 3, 8, 0.1, "2", True):
        text = dump_app(c).replace("[eks]\n", f"[eks]\ningress_per_copy = {json.dumps(bad)}\n", 1)
        (tmp_path / APP_FILE).write_text(text, encoding="utf-8")
        with pytest.raises(GpuboxError) as e:
            load_app(tmp_path / APP_FILE)
        assert "eks.ingress_per_copy" in e.value.cause, bad
    raw = {"context": "ctx", "namespace": NS, "ingress_per_copy": 2}
    assert (config._eks("p", raw, TargetName.EKS) or c.eks).ingress_per_copy == 2
    with pytest.raises(GpuboxError, match="a training run has no ingress"):
        config._eks("p", raw, config.TargetName.EKS_TRAINING)


def test_every_render_has_an_empty_scale_strategy_in_each_worker_group(rendered, bundle):
    for m in (rendered, _fetching(bundle)):
        assert [g["scaleStrategy"] for g in rc(m)["workerGroupSpecs"]] == [{}]


def test_the_worker_probe_is_kuberays_python_form_for_both_urls(rendered):
    probe = ray(rendered)["readinessProbe"]
    assert probe["exec"]["command"][:3] == ["python", "-I", "-c"]  # -I: no injected SDK on PYTHONPATH ([eks] tracing)
    assert "52365/api/local_raylet_healthz" in probe["exec"]["command"][3]  # KubeRay's Serve worker probe's URL
    assert "8000/-/healthz" in probe["exec"]["command"][3]
    assert "{os.environ['FQ_RAY_IP']}:8265/api/serve/applications/" in probe["exec"]["command"][3]  # the head's Serve
    assert not set(render.LLM_SERVE_ENV) & {e["name"] for e in ray(rendered)["env"] + ray(rendered, "head")["env"]}
    assert (probe["periodSeconds"], probe["failureThreshold"], probe["timeoutSeconds"]) == (5, 3, 5)
    assert "readinessProbe" not in ray(rendered, "head")
    compile(render.PROBE, "probe", "exec")  # it is Python


def test_serve_config_comes_from_the_apps_own_config_yaml(rendered, bundle):
    assert [(a["name"], a["import_path"]) for a in apps(rendered)] == [("app", "deployment:app")]
    assert render.app_names(rendered) == ["app"]
    assert apps(rendered)[0]["runtime_env"]["env_vars"] == {
        "GPUBOX_DEPLOYMENT": DEP,
        "GPUBOX_CPUS": "2",
        "GPUBOX_BUNDLE": render.bundle_digest(bundle),
    }


def test_each_application_keeps_its_deployments_args_and_env_vars_under_gpuboxs_and_the_callers(tmp_path):
    two = (
        "applications:\n  - name: a\n    import_path: x:app\n    route_prefix: /a\n    args: {k: v}\n"
        "    runtime_env:\n      env_vars: {MINE: '1'}\n"
        "    deployments: [{name: D, user_config: {t: 0.5}, ray_actor_options: {num_cpus: 1,"
        " runtime_env: {env_vars: {OWN: x}}}}]\n"
        "  - name: b\n    import_path: y:app\n    deployments: [{name: B}]\n"
    )
    m = render.manifests(
        cfg(), image=IMAGE, bundle=build(tmp_path, {"config.yaml": two}), env={"EXTRA": "e"}, fetch=None
    )
    a, b = apps(m)
    assert a == {
        "name": "a",
        "route_prefix": "/a",
        "import_path": "x:app",
        "args": {"k": "v"},
        "deployments": [
            {
                "name": "D",
                "user_config": {"t": 0.5},
                "ray_actor_options": {"num_cpus": 1, "runtime_env": {"env_vars": {"OWN": "x"}}},
                "autoscaling_config": render.scaling(),
            }
        ],
        "runtime_env": {
            "env_vars": {
                "MINE": "1",
                "GPUBOX_DEPLOYMENT": DEP,
                "GPUBOX_CPUS": "2",
                "GPUBOX_BUNDLE": a["runtime_env"]["env_vars"]["GPUBOX_BUNDLE"],
                "EXTRA": "e",
            }
        },
    }
    assert b["runtime_env"]["env_vars"]["EXTRA"] == "e"
    assert b["deployments"] == [{"name": "B", "autoscaling_config": render.scaling()}]  # each keeps its own
    assert render.app_names(m) == ["a", "b"]
    render.lint(m, DEP, NS)
    with pytest.raises(ValueError, match="GPUBOX_CPUS"):  # the caller's env never over gpubox's names
        render.manifests(cfg(), image=IMAGE, bundle=build(tmp_path), env={"GPUBOX_CPUS": "4"}, fetch=None)


@pytest.mark.parametrize(("import_path", "scaled"), [("deployment:app", ["App"]), ("y:app", None)])
def test_only_the_templates_import_path_falls_back_to_app(tmp_path, import_path, scaled):
    """Ruling 27: an application that lists no deployments is the templates' App only at deployment:app; Serve
    refuses settings for a deployment its application doesn't have (override_deployment_info)."""
    text = (
        "applications:\n  - name: a\n    import_path: x:app\n    deployments: [{name: D}]\n"
        f"  - name: b\n    route_prefix: /b\n    import_path: {import_path}\n"
    )
    bundle = build(tmp_path, {"config.yaml": text})
    if scaled is None:
        with pytest.raises(GpuboxError) as e:
            render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None)
        assert e.value.code == "eks-no-deployment-name" and "b lists no Serve deployments" in e.value.cause
        return
    m = render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None)
    assert [[d["name"] for d in x["deployments"]] for x in apps(m)] == [["D"], scaled]


DEPLOYMENT_ENV = (
    "applications:\n  - name: app\n    import_path: deployment:app\n    deployments:\n"
    "      - name: D\n        ray_actor_options: {{runtime_env: {{env_vars: {{{}: x}}}}}}\n"
)
APP_ENV = "applications:\n  - name: app\n    import_path: deployment:app\n    runtime_env: {{env_vars: {{{}: x}}}}\n"


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        (DEPLOYMENT_ENV.format("GPUBOX_WEIGHTS"), "would override gpubox's own GPUBOX_WEIGHTS"),
        (DEPLOYMENT_ENV.format("HF_HUB_OFFLINE"), "would override gpubox's own HF_HUB_OFFLINE"),
        (DEPLOYMENT_ENV.format("HF_TOKEN"), "deployments[0].ray_actor_options.runtime_env.env_vars.HF_TOKEN looks"),
        (APP_ENV.format("PYTHONPATH"), "would override gpubox's own PYTHONPATH"),
        (APP_ENV.format("GPUBOX_CPUS"), "would override gpubox's own GPUBOX_CPUS"),
        (APP_ENV.format("HF_TOKEN"), "applications[0].runtime_env.env_vars.HF_TOKEN looks like a secret"),
    ],
)
def test_a_config_yaml_env_var_gpubox_sets_or_that_looks_secret_is_refused(tmp_path, text, fragment):
    with pytest.raises(GpuboxError) as e:
        from_yaml(tmp_path, text)
    assert (e.value.code, e.value.fix) == ("lint", render.SERVE_ENV_FIX) and fragment in e.value.cause


def test_without_a_config_yaml_there_is_one_app_from_the_entrypoint(tmp_path):
    render_app(tmp_path)
    (tmp_path / "app" / "config.yaml").unlink()
    b = bundles.build(tmp_path / "app")
    assert render.applications(b, cfg()) == [{"name": "app", "route_prefix": "/", "import_path": "deployment:app"}]
    own = cfg(code=CodeConfig(entrypoint="serve:app"))
    assert render.applications(b, own)[0]["import_path"] == "serve:app"


def test_config_yaml_and_an_entrypoint_together_are_refused(bundle):
    with pytest.raises(GpuboxError) as e:
        render.applications(bundle, cfg(code=CodeConfig(entrypoint="serve:app")))
    assert e.value.code == "entrypoint-and-config"


@pytest.mark.parametrize("text", ["applications: [", "- a\n- b\n", "applications:\n  - name: a\n"])
def test_a_config_yaml_gpubox_cant_read_is_refused(tmp_path, text):
    with pytest.raises(GpuboxError) as e:
        from_yaml(tmp_path, text)
    assert e.value.code == "config-yaml-invalid"


@pytest.mark.parametrize("key", ["working_dir", "pip", "py_modules"])
def test_a_config_yaml_whose_application_installs_is_refused(tmp_path, key):
    text = f"applications:\n  - name: app\n    import_path: deployment:app\n    runtime_env: {{{key}: x}}\n"
    with pytest.raises(GpuboxError) as e:
        from_yaml(tmp_path, text)
    assert e.value.code == "config-installs-at-start" and key in e.value.cause  # entrypoint_for's own refusal


def test_a_gpubox_toml_below_v3_is_refused(bundle):
    with pytest.raises(GpuboxError) as e:
        render.manifests(cfg(v=2), image=IMAGE, bundle=bundle, env={}, fetch=None)
    assert (e.value.code, e.value.fix) == ("eks-needs-v3", "run gpubox init --upgrade")


def test_an_eks_render_needs_the_eks_table(bundle):
    with pytest.raises(ValueError, match=r"\[eks\]"):
        render.code_configmap(cfg(eks=None), bundle)


def test_the_code_configmap_items_round_trip_every_file(tmp_path):
    render_app(tmp_path)
    (tmp_path / "app" / "blob.bin").write_bytes(b"\xff\x00\xfe")
    run = tmp_path / "app" / "run.sh"
    run.write_text("#!/bin/sh\n")
    run.chmod(0o755)
    b = bundles.build(tmp_path / "app")
    cm, rs = render.manifests(cfg(), image=IMAGE, bundle=b, env={}, fetch=None)
    assert (cm["metadata"]["name"], cm["metadata"]["annotations"]) == (
        "gpubox-app-a1b2c3-code",
        {"gpubox/bundle": b.sha256},
    )
    with tarfile.open(fileobj=io.BytesIO(b.data), mode="r:gz") as tar:
        want = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}  # pyrefly: ignore[missing-attribute]
    items = pod([cm, rs])["volumes"][0]["configMap"]["items"]
    assert pod([cm, rs], "head")["volumes"][0]["configMap"] == {"name": cm["metadata"]["name"], "items": items}
    got = {}
    for i in items:
        got[i["path"]] = (
            cm["data"][i["key"]].encode() if i["key"] in cm["data"] else base64.b64decode(cm["binaryData"][i["key"]])
        )
    assert got == want and set(cm["binaryData"]) == {render._key("blob.bin")}
    assert [i["path"] for i in items if "mode" in i] == ["run.sh"]
    assert next(i for i in items if i["path"] == "run.sh")["mode"] == 0o755
    render.lint([cm, rs], DEP, NS)


def test_a_bundle_over_the_configmap_cap_is_refused_before_any_file_is_read(tmp_path):
    big = build(tmp_path, {"big.py": "x = 1\n" * 200_000})  # 1.2 MB of text, a few KiB packed
    with pytest.raises(GpuboxError) as e:
        render.manifests(cfg(), image=IMAGE, bundle=big, env={}, fetch=None)
    assert e.value.code == "bundle-too-large" and "in both EKS modes" in e.value.fix


def test_a_bundle_under_the_cap_that_serializes_over_it_is_refused(tmp_path):
    render_app(tmp_path)
    (tmp_path / "app" / "blob.bin").write_bytes(bytes(range(256)) * 2344)  # 600,064 bytes, 800 KB as base64
    with pytest.raises(GpuboxError) as e:
        render.code_configmap(cfg(), bundles.build(tmp_path / "app"))
    assert e.value.code == "bundle-too-large"


def test_the_worker_size_is_the_cpu_fit_rule():
    assert render.WORKER_MEMORY_GIB * 2**30 * instances.CPU_USABLE == instances.CPU_AUTO_BYTES


def test_with_a_model_the_worker_fetches_the_plans_files_without_a_token(bundle):
    m = render.manifests(cfg(model="org/name"), image=IMAGE, bundle=bundle, env={}, fetch=FETCH)
    (init,) = pod(m)["initContainers"]
    assert (init["name"], init["image"]) == ("gpubox-weights", IMAGE)
    cmd = init["command"]
    assert cmd[: len(render.FETCH_COMMAND)] == list(render.FETCH_COMMAND)
    assert cmd[cmd.index("--") + 1 :] == ["org/name", "config.json", "vocab.txt"]
    assert cmd[cmd.index("--revision") + 1] == SHA and cmd[cmd.index("--local-dir") + 1] == render.WEIGHTS_MOUNT
    assert {e["name"]: e["value"] for e in init["env"]} == {**render.FETCH_ENV, **render.NO_GPU_ENV}  # a CPU worker
    assert render.FETCH_ENV == {
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_HUB_DISABLE_UPDATE_CHECK": "1",
        "HF_HOME": "/gpubox/weights/.cache/hf-home",
        "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
    }
    assert not any("TOKEN" in e["name"] and e["name"] != "HF_HUB_DISABLE_IMPLICIT_TOKEN" for e in init["env"])
    assert init["resources"] == {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": "1Gi"}}
    assert init["terminationMessagePolicy"] == "FallbackToLogsOnError"
    assert init["volumeMounts"] == [{"name": "weights", "mountPath": render.WEIGHTS_MOUNT}]
    assert "initContainers" not in pod(m, "head")
    assert apps(m)[0]["runtime_env"]["env_vars"] == {
        "GPUBOX_DEPLOYMENT": DEP,
        "GPUBOX_CPUS": "2",
        "GPUBOX_BUNDLE": render.bundle_digest(bundle),
        "GPUBOX_WEIGHTS": render.WEIGHTS_MOUNT,
        "GPUBOX_MODEL_ID": "org/name",
        "GPUBOX_REVISION": SHA,
        "HF_HUB_OFFLINE": "1",
    }
    trusted = render.manifests(
        cfg(model="org/name", trust_remote_code=True), image=IMAGE, bundle=bundle, env={}, fetch=FETCH
    )
    extra = apps(trusted)[0]["runtime_env"]["env_vars"].items() - apps(m)[0]["runtime_env"]["env_vars"].items()
    assert dict(extra) == {"GPUBOX_TRUST_REMOTE_CODE": "1", "HF_MODULES_CACHE": f"{render.RAY_TMP}/gpubox-modules"}
    for role in ("head", "worker"):
        assert [e["name"] for e in ray(m, role)["env"]] == [
            "PYTHONPATH",
            "RAY_LOG_TO_STDERR",
            "RAY_event_stats_print_interval_ms",
            *([*render.HEAD_ENV] if role == "head" else []),
            "NVIDIA_VISIBLE_DEVICES",
            *render.tracing_env(DEP),
        ]  # no token, no HF variable
    render.lint(m, DEP, NS)


@pytest.mark.parametrize(
    "edit",
    [
        lambda env: env.append({"name": "HF_ENDPOINT", "value": "https://mirror.example"}),
        lambda env: env[4].update(value="/root/.cache/huggingface"),  # HF_HOME out of the weights emptyDir
        lambda env: env.pop(),  # xet's chunk cache back on
    ],
)
def test_the_fetch_env_is_exactly_gpuboxs(bundle, edit):
    m = render.manifests(cfg(model="org/name"), image=IMAGE, bundle=bundle, env={}, fetch=FETCH)
    edit(pod(m)["initContainers"][0]["env"])
    refused(m, "init container gpubox-weights's env isn't exactly the fetch's")


@pytest.mark.parametrize(
    "files",
    [[f"f{i}.json" for i in range(1001)], [f"{'d' * 700}/{i}.json" for i in range(100)]],
    ids=["names", "bytes"],
)
def test_too_many_files_for_the_fetch_command_are_refused(bundle, files):
    with pytest.raises(GpuboxError) as e:
        render.manifests(
            cfg(model="org/name"), image=IMAGE, bundle=bundle, env={}, fetch={"revision": SHA, "files": files}
        )
    assert (e.value.code, e.value.fix) == (
        "configmap-too-many-files",
        'S3 mode stages any number: remove [eks] ship = "configmap"',
    )


def test_names_fit_kubernetes_for_the_longest_deployment_id():
    longest = f"{'a' * ids.SLUG_MAX}-a1b2c3"
    assert ids.is_id(longest) and len(longest) == 31
    assert len(render.rayservice_name(longest)) <= 53
    assert render.code_name(DEP) == "gpubox-app-a1b2c3-code"
    assert render.serve_service(DEP) == "gpubox-app-a1b2c3-serve-svc"


def test_the_app_label_is_valid_for_any_app_name():
    value = render.labels_of(cfg(app="_" + "Ab." * 31 + "xy"))["gpubox/app"]
    assert LABEL.match(value) and len(value) <= 63


def worker_env(m, *entries):
    ray(m)["env"].extend(entries)


def rc(m):
    return spec(m)["rayClusterConfig"]


def volume(m, v):
    pod(m)["volumes"].append(v)


def token(m):
    (v,) = [v for v in pod(m, "head")["volumes"] if v["name"] == render.TOKEN_VOLUME]
    return v


def deployment_env(name):
    return {"deployments": [{"name": "d", "ray_actor_options": {"runtime_env": {"env_vars": {name: "x"}}}}]}


W = "workerGroupSpecs[0].template.spec"
WC = f"{W}.containers[0]"


@pytest.mark.parametrize("runtime_env", ["{env_vars: [A=1]}", "{env_vars: {A: {b: 1}}}"])
def test_a_config_yaml_env_vars_that_isnt_a_mapping_of_values_is_config_yaml_invalid(tmp_path, runtime_env):
    """Review M8: it passed the install and env checks, then raised TypeError in serve_config (an internal error)."""
    text = f"applications:\n  - name: app\n    import_path: deployment:app\n    runtime_env: {runtime_env}\n"
    with pytest.raises(GpuboxError) as e:
        render.manifests(cfg(), image=IMAGE, bundle=build(tmp_path, {"config.yaml": text}), env={}, fetch=None)
    assert e.value.code == "config-yaml-invalid", e.value


# ---- M4b Task 7: GPU workers (ruling 34) and the [eks] pod passthroughs --------------------------------------------

CUDA = images.engine("ray-cuda").uri
G6 = {"node.kubernetes.io/instance-type": "g6.xlarge"}


def gpu_cfg(selector=G6, **eks):
    return cfg(model="org/name", eks=EksConfig("ctx", NS, node_selector=dict(selector), **eks))


def gpu_render(bundle, *, selector=G6, gpus=1, image=CUDA, **eks):
    from gpubox.targets.eks import hardware

    return render.manifests(
        gpu_cfg(selector, **eks),
        image=image,
        bundle=bundle,
        env={},
        fetch=FETCH,
        row=hardware.row_for(selector),
        gpus=gpus,
    )


@pytest.fixture
def gpu_rendered(bundle):
    return gpu_render(bundle)


def test_a_gpu_worker_asks_whole_gpus_with_headroom(gpu_rendered):
    w = gpu_rendered[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]
    c = w["containers"][0]
    assert c["resources"] == {
        "requests": {"cpu": "3", "memory": "12Gi", "nvidia.com/gpu": "1"},
        "limits": {"memory": "12Gi", "nvidia.com/gpu": "1"},
    }  # ml.g6.xlarge: 4 vCPU, 16 GiB
    assert w["tolerations"][0] == render.GPU_TOLERATION
    assert w["nodeSelector"] == {"kubernetes.io/arch": "amd64", "node.kubernetes.io/instance-type": "g6.xlarge"}
    assert c["image"] == images.engine("ray-cuda").uri
    head = gpu_rendered[-1]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]
    assert "tolerations" not in head and head["nodeSelector"] == {"kubernetes.io/arch": "amd64"}
    assert head["containers"][0]["image"] == c["image"]  # one Ray on every node (ruling 34)
    assert gpu_rendered[-1]["spec"]["rayClusterConfig"]["rayVersion"] == images.engine("ray-cuda").version
    assert all(render.GPU not in (ray(gpu_rendered, "head")["resources"].get(k) or {}) for k in ("requests", "limits"))
    render.lint(gpu_rendered, DEP, NS)


def test_all_gpus_of_a_four_gpu_row_and_a_count_without_a_row(bundle):
    assert render.worker_resources(instances.load()["ml.g6.12xlarge"], 4) == {
        "requests": {"cpu": "36", "memory": "144Gi", "nvidia.com/gpu": "4"},
        "limits": {"memory": "144Gi", "nvidia.com/gpu": "4"},
    }
    assert render.worker_resources(None, 2) == {
        "requests": {"cpu": "2", "memory": "8Gi", "nvidia.com/gpu": "2"},
        "limits": {"memory": "8Gi", "nvidia.com/gpu": "2"},
    }
    assert (
        render.worker_resources(None, 0)
        == ray(render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None))["resources"]
    )


def test_the_gpu_apps_env_and_the_fetchs_memory(gpu_rendered, rendered):
    env = apps(gpu_rendered)[0]["runtime_env"]["env_vars"]
    assert (env["GPUBOX_GPUS"], env["GPUBOX_CPUS"]) == ("1", "3")
    assert "GPUBOX_GPUS" not in apps(rendered)[0]["runtime_env"]["env_vars"]
    assert pod(gpu_rendered)["initContainers"][0]["resources"]["limits"] == {
        "memory": "32Gi"
    }  # spike 2026-10-30: a 145 GB fetch OOMKilled at 4Gi


def test_the_users_tolerations_follow_the_gpu_one_and_the_priority_class_lands_on_both(bundle):
    mine = {"key": "gpu-mixed-workload", "operator": "Exists", "effect": "NoSchedule"}
    m = gpu_render(bundle, tolerations=[mine], priority_class_name="services")
    assert pod(m)["tolerations"] == [render.GPU_TOLERATION, mine]
    assert pod(m)["priorityClassName"] == pod(m, "head")["priorityClassName"] == "services"
    render.lint(m, DEP, NS, "services")
    refused(m, "priorityClassName isn't [eks] priority_class_name's (None)")


def test_a_gpubox_cluster_gives_each_role_its_class_and_the_users_class_still_wins(bundle):
    """gpubox cluster create's PriorityClasses: the head's and the workers' on a gpubox-made cluster, none elsewhere."""

    m = gpu_render(bundle, gpubox_cluster=True)
    assert (pod(m, "head")["priorityClassName"], pod(m)["priorityClassName"]) == ("gpubox-head", "gpubox-worker")
    render.lint(m, DEP, NS, gpubox_cluster=True)
    refused(m, "priorityClassName isn't [eks] priority_class_name's (None)")
    reqs = [{"kind": x["kind"].lower(), "api": "kubectl:apply", "request": x} for x in m]
    deployed_plan.linted(reqs, DEP, NS, {})  # a stop or idle plan re-lints the deployed classes
    mine = gpu_render(bundle, gpubox_cluster=True, priority_class_name="services")
    assert pod(mine, "head")["priorityClassName"] == pod(mine)["priorityClassName"] == "services"
    render.lint(mine, DEP, NS, "services", gpubox_cluster=True)
    deployed_plan.linted([{"kind": x["kind"].lower(), "api": "kubectl:apply", "request": x} for x in mine], DEP, NS, {})
    foreign = gpu_render(bundle)
    assert "priorityClassName" not in pod(foreign) and "priorityClassName" not in pod(foreign, "head")


def test_a_gpubox_cluster_puts_each_pod_on_its_own_tainted_pool(bundle):
    """The NAT network change's pools: on a gpubox-made cluster the head selects gpubox-cpu on-demand and tolerates
    that pool alone; a GPU worker gpubox-gpu (spot or on-demand: no capacity-type), tolerating nvidia.com/gpu first; a
    CPU worker gpubox-cpu. Elsewhere none of it."""
    cpu_tol, gpu_tol = spec_of.pool_toleration("cpu"), spec_of.pool_toleration("gpu")
    m = gpu_render(bundle, gpubox_cluster=True)
    assert pod(m, "head")["nodeSelector"] == {
        "kubernetes.io/arch": "amd64",
        "karpenter.sh/nodepool": "gpubox-cpu",
        "karpenter.sh/capacity-type": "on-demand",
    }
    assert pod(m, "head")["tolerations"] == [cpu_tol]
    # the pool takes any NVIDIA type: the app's [eks] node_selector names the node Karpenter launches
    assert pod(m)["nodeSelector"] == {
        "kubernetes.io/arch": "amd64",
        "node.kubernetes.io/instance-type": "g6.xlarge",
        "karpenter.sh/nodepool": "gpubox-gpu",
    }
    # none named: only the pool, and the pod's requests let Karpenter pick the cheapest type that holds them
    free = pod(gpu_render(bundle, selector={}, gpubox_cluster=True))
    assert free["nodeSelector"] == {"kubernetes.io/arch": "amd64", "karpenter.sh/nodepool": "gpubox-gpu"}
    assert free["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] == "1"
    assert "karpenter.sh/capacity-type" not in pod(m)["nodeSelector"]
    assert pod(m)["tolerations"] == [render.GPU_TOLERATION, gpu_tol]
    render.lint(m, DEP, NS, gpubox_cluster=True)
    with pytest.raises(GpuboxError, match="gpubox-cpu on-demand"):  # a pooled head off its pool
        bad = copy.deepcopy(m)
        pod(bad, "head")["nodeSelector"].pop("karpenter.sh/capacity-type")
        render.lint(bad, DEP, NS, gpubox_cluster=True)
    with pytest.raises(GpuboxError, match="the head gpubox-cpu's alone"):
        bad = copy.deepcopy(m)
        pod(bad, "head")["tolerations"] = [gpu_tol]
        render.lint(bad, DEP, NS, gpubox_cluster=True)
    cpu = render.manifests(
        cfg(eks=EksConfig("ctx", NS, gpubox_cluster=True)), image=IMAGE, bundle=bundle, env={}, fetch=None
    )
    assert pod(cpu)["nodeSelector"]["karpenter.sh/nodepool"] == "gpubox-cpu" and pod(cpu)["tolerations"] == [cpu_tol]
    render.lint(cpu, DEP, NS, gpubox_cluster=True)
    with pytest.raises(GpuboxError, match="gpubox-gpu pool's taint"):
        bad = copy.deepcopy(cpu)
        pod(bad)["tolerations"] = [gpu_tol]
        render.lint(bad, DEP, NS, gpubox_cluster=True)
    foreign = gpu_render(bundle)
    assert "tolerations" not in pod(foreign, "head") and "karpenter.sh/nodepool" not in pod(foreign)["nodeSelector"]


def test_spot_moves_the_workers_alone_to_the_mixed_pools(bundle):
    """[eks] spot = true (human 2026-10-28): the worker goes on its kind's spot-and-on-demand pool, with the same
    taint toleration; the head stays on gpubox-cpu on-demand. Off a gpubox cluster it changes nothing."""
    assert [render.worker_pool(gpu, spot) for gpu in (False, True) for spot in (False, True)] == [
        "gpubox-cpu",
        "gpubox-cpu-mixed",
        "gpubox-gpu",
        "gpubox-gpu-mixed",
    ]
    m = gpu_render(bundle, gpubox_cluster=True, spot=True)
    assert pod(m)["nodeSelector"]["karpenter.sh/nodepool"] == "gpubox-gpu-mixed"
    assert pod(m)["tolerations"] == [render.GPU_TOLERATION, spec_of.pool_toleration("gpu")]
    assert pod(m, "head")["nodeSelector"] == pod(gpu_render(bundle, gpubox_cluster=True), "head")["nodeSelector"]
    render.lint(m, DEP, NS, gpubox_cluster=True)
    cpu = render.manifests(
        cfg(eks=EksConfig("ctx", NS, spot=True, gpubox_cluster=True)), image=IMAGE, bundle=bundle, env={}, fetch=None
    )
    assert pod(cpu)["nodeSelector"]["karpenter.sh/nodepool"] == "gpubox-cpu-mixed"
    assert pod(cpu)["tolerations"] == [spec_of.pool_toleration("cpu")]
    assert pod(cpu, "head")["nodeSelector"]["karpenter.sh/nodepool"] == "gpubox-cpu"
    assert "karpenter.sh/nodepool" not in pod(gpu_render(bundle, spot=True))["nodeSelector"]


def test_tracing_annotates_both_pods_for_the_cloudwatch_add_on_unless_turned_off(bundle):
    """[eks] tracing (human 2026-10-29: per workload, on by default): both templates carry the add-on's Python
    injection annotation, "true" (its own Instrumentation), and the env that names the service and quiets Ray's own
    gRPC and dashboard polling; never a namespace's annotation. Off, neither. The worker's probe runs `python -I`, so
    the injected SDK never slows it past its 2 s timeout; a plan naming another Instrumentation is refused."""
    on = render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None)
    off = render.manifests(cfg(eks=EksConfig("ctx", NS, tracing=False)), image=IMAGE, bundle=bundle, env={}, fetch=None)
    for role in ("head", "worker"):
        group = head(on) if role == "head" else spec(on)["rayClusterConfig"]["workerGroupSpecs"][0]
        assert group["template"]["metadata"]["annotations"][render.TRACING[0]] == "true"
        env = {e["name"]: e["value"] for e in ray(on, role)["env"]}
        assert {k: env[k] for k in render.tracing_env(DEP)} == {
            "OTEL_SERVICE_NAME": DEP,
            "OTEL_AWS_SERVICE_EVENTS_ENABLED": "false",
            "OTEL_PYTHON_DISABLED_INSTRUMENTATIONS": "grpc_client,grpc_server,grpc_aio_client,grpc_aio_server,"
            "aiohttp-client,fastapi,jinja2",
            "OTEL_PYTHON_LOG_AUTO_INSTRUMENTATION": "false",
            "GPUBOX_TRACE_LOGS": "1",
        }
        assert "OTEL_RESOURCE_ATTRIBUTES" not in env  # the add-on's operator sets it (k8s.*; eks:<cluster>/<ns>)
        assert not any(e["name"].startswith("OTEL_") for e in ray(off, role)["env"])
        notes = (head(off) if role == "head" else spec(off)["rayClusterConfig"]["workerGroupSpecs"][0])["template"]
        assert render.TRACING[0] not in notes["metadata"]["annotations"]
    assert all(m["kind"] != "Namespace" for m in on)
    assert ray(on)["readinessProbe"]["exec"]["command"] == ["python", "-I", "-c", render.PROBE]
    assert render.cluster_hash(on[-1]) != render.cluster_hash(off[-1])  # turning it off is a NewCluster
    render.lint(on, DEP, NS)
    render.lint(off, DEP, NS)
    bad = copy.deepcopy(on)
    head(bad)["template"]["metadata"]["annotations"][render.TRACING[0]] = "other-ns/its-instrumentation"
    refused(bad, 'inject-python isn\'t "true"')


def test_the_plan_says_what_tracing_does_where():

    assert eks_card.tracing_note(False, True) is None and eks_card.tracing_note(False, False) is None
    made = eks_card.tracing_note(True, True)
    assert made is not None and made["code"] == "eks-tracing" and "$1.50 per million requests" in made["message"]
    assert "tracing = false in [eks] turns it off" in made["message"]
    own = eks_card.tracing_note(True, False)
    assert own is not None and own["code"] == "eks-tracing-addon"
    assert "on a cluster without that add-on the annotation does nothing" in own["message"]


def test_head_overrides_set_the_head_and_roll_a_new_cluster(bundle):
    """[eks] head_cpu and head_memory (human 2026-10-30): each replaces its half of the computed size, the memory
    limit with the request; the cluster hash moves, so a redeploy builds a new RayCluster. Below the computed size
    the plan warns (eks-head-small), naming that size and why."""

    eks = cfg().eks
    assert eks is not None
    big = dataclasses.replace(eks, head_memory="16Gi")
    m = render.manifests(cfg(eks=big), image=IMAGE, bundle=bundle, env={}, fetch=None)
    assert ray(m, "head")["resources"] == {"requests": {"cpu": "2", "memory": "16Gi"}, "limits": {"memory": "16Gi"}}
    render.lint(m, DEP, NS)
    plain = render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None)
    assert m[-1]["metadata"]["annotations"][render.CLUSTER] != plain[-1]["metadata"]["annotations"][render.CLUSTER]
    assert render.head_size(1, eks=dataclasses.replace(eks, head_cpu="500m")) == ("500m", "4Gi")
    assert eks_card.idle_card("on", m[-1])["message"].count("the head (2 CPU, 16Gi, plus") == 1
    assert eks_card.head_small(big, 1, llm=False) is None and eks_card.head_small(None, 1, llm=True) is None
    small = eks_card.head_small(dataclasses.replace(eks, head_cpu="1", head_memory="8Gi"), 1, llm=True)
    assert small is not None and small["code"] == "eks-head-small"
    assert 'head_cpu = "1" (computed 4) and head_memory = "8Gi" (computed 28Gi)' in small["message"]
    assert "page cache" in small["message"] and "gpubox asks what you set" in small["message"]
    step = eks_card.head_small(dataclasses.replace(eks, head_cpu="2"), 5, llm=False)
    assert step is not None and "(computed 4)" in step["message"] and "up to 5 workers ([scale] max)" in step["message"]


def test_the_plan_says_where_spot_puts_the_worker():

    assert eks_card.spot_note(False, True) is None and eks_card.spot_note(False, False) is None
    on = eks_card.spot_note(True, True)
    assert on is not None and on["code"] == "eks-spot" and "gpubox-cpu-mixed or gpubox-gpu-mixed" in on["message"]
    assert "up to the on-demand rate" in on["message"] and "the head stays on on-demand" in on["message"]
    off = eks_card.spot_note(True, False)
    assert off is not None and off["code"] == "spot-unused"


GCS = "rediss://gpubox-c-3f9a1c-abc123.serverless.use1.cache.amazonaws.com:6379"


def test_a_gpubox_clusters_rayservice_keeps_its_gcs_in_the_clusters_cache(bundle):
    """M4g (human: "remember when you run ray, always running on gcs"): on a gpubox-made cluster whose stack has the
    cache, the RayService names it (TLS); KubeRay then sets the head's RAY_REDIS_ADDRESS and storage namespace (the
    RayCluster's UID) and the workers' reconnect timeout, so no pod gets gpubox env for it. Elsewhere none."""

    m = gpu_render(bundle, gpubox_cluster=True, gcs_redis=GCS)
    ray = m[-1]["spec"]["rayClusterConfig"]
    assert ray["gcsFaultToleranceOptions"] == {"redisAddress": GCS}
    assert m[-1]["metadata"]["annotations"][render.CLUSTER] == render.cluster_hash(m[-1])  # a new cache: a new cluster
    assert not [e for p in (pod(m), pod(m, "head")) for c in p["containers"] for e in c["env"] if "REDIS" in e["name"]]
    render.lint(m, DEP, NS, gpubox_cluster=True)
    deployed_plan.linted([{"kind": x["kind"].lower(), "api": "kubectl:apply", "request": x} for x in m], DEP, NS, {})
    assert "gcsFaultToleranceOptions" not in gpu_render(bundle)[-1]["spec"]["rayClusterConfig"]
    assert "gcsFaultToleranceOptions" not in gpu_render(bundle, gpubox_cluster=True)[-1]["spec"]["rayClusterConfig"]
    for addr in ("redis://gpubox-c.serverless.use1.cache.amazonaws.com:6379", "rediss://evil.example.com:6379", None):
        bad = copy.deepcopy(m)
        bad[-1]["spec"]["rayClusterConfig"]["gcsFaultToleranceOptions"] = {"redisAddress": addr} if addr else {}
        bad[-1]["metadata"]["annotations"][render.CLUSTER] = render.cluster_hash(bad[-1])
        with pytest.raises(GpuboxError, match="isn't a gpubox cluster's ElastiCache cache"):
            render.lint(bad, DEP, NS, gpubox_cluster=True)
    bad = copy.deepcopy(m)
    bad[-1]["spec"]["rayClusterConfig"]["gcsFaultToleranceOptions"]["externalStorageNamespace"] = "shared"
    with pytest.raises(GpuboxError, match="externalStorageNamespace, which gpubox never renders"):
        render.lint(bad, DEP, NS, gpubox_cluster=True)


def test_a_gpubox_cluster_head_on_hyperpod_goes_to_gpubox_cpu_and_the_worker_stays_on_its_group(bundle):
    hp = render.Placement(head_type=None, head_auto=True)
    c = gpu_cfg({"node.kubernetes.io/instance-type": "ml.g5.xlarge"}, gpubox_cluster=True)
    m = render.manifests(c, image=CUDA, bundle=bundle, env={}, fetch=FETCH, gpus=1, hp=hp)
    assert pod(m, "head")["nodeSelector"]["karpenter.sh/nodepool"] == "gpubox-cpu" and "affinity" not in pod(m, "head")
    assert "karpenter.sh/nodepool" not in pod(m)["nodeSelector"] and pod(m)["tolerations"] == [render.GPU_TOLERATION]


def test_a_gpubox_cluster_with_both_built_in_pools_still_puts_the_head_on_gpubox_cpu(bundle):
    """cdk-vpc turns Auto Mode's general-purpose back on beside system: on a gpubox-made cluster the head still goes
    to on-demand gpubox-cpu (never general-purpose) and no pool warning shows; spot moves no HyperPod worker."""
    from gpubox.targets.eks import hyperpod

    compute = {"enabled": True, "nodePools": ["general-purpose", "system"]}
    assert hyperpod.auto_head(compute) and hyperpod.auto_mode_note(compute, gpubox_cluster=True) is None
    hp = render.Placement(head_type=None, head_auto=hyperpod.auto_head(compute))
    c = gpu_cfg({"node.kubernetes.io/instance-type": "ml.g5.xlarge"}, gpubox_cluster=True, spot=True)
    m = render.manifests(c, image=CUDA, bundle=bundle, env={}, fetch=FETCH, gpus=1, hp=hp)
    assert pod(m, "head")["nodeSelector"] == {**render.AMD64, **render.HEAD_POOL}
    assert pod(m, "head")["tolerations"] == [spec_of.pool_toleration("cpu")]
    assert "karpenter.sh/nodepool" not in pod(m)["nodeSelector"]  # the HyperPod worker stays on its group
    plain = render.manifests(
        cfg(eks=EksConfig("ctx", NS, gpubox_cluster=True)), image=IMAGE, bundle=bundle, env={}, fetch=None
    )
    assert pod(plain, "head")["nodeSelector"] == {**render.AMD64, **render.HEAD_POOL}  # plain Auto Mode: the same
    render.lint(plain, DEP, NS, gpubox_cluster=True)


def test_a_cpu_worker_keeps_the_users_tolerations_and_selector_but_never_the_gpu_toleration(bundle):
    mine = {"key": "spot", "operator": "Exists", "effect": "NoSchedule"}
    c = cfg(eks=EksConfig("ctx", NS, node_selector={"karpenter.sh/nodepool": "cpu"}, tolerations=[mine]))
    m = render.manifests(c, image=IMAGE, bundle=bundle, env={}, fetch=None)
    assert pod(m)["tolerations"] == [mine] and render.GPU not in ray(m)["resources"]["requests"]
    assert pod(m)["nodeSelector"] == {"kubernetes.io/arch": "amd64", "karpenter.sh/nodepool": "cpu"}
    assert pod(m, "head")["nodeSelector"] == {"kubernetes.io/arch": "amd64"} and "tolerations" not in pod(m, "head")
    render.lint(m, DEP, NS)


def _gpu_on_head(m):
    ray(m, "head")["resources"]["requests"][render.GPU] = ray(m, "head")["resources"]["limits"][render.GPU] = "1"


def _cpu_head(m):
    ray(m, "head")["image"] = IMAGE


GPU_BREAKERS = {
    "head-toleration": (lambda m: pod(m, "head").update(tolerations=[render.GPU_TOLERATION]), "only the worker"),
    "head-gpu": (_gpu_on_head, "only the worker asks nvidia.com/gpu"),
    "other-gpu-key": (lambda m: ray(m)["resources"]["requests"].update({"amd.com/gpu": "1"}), "requests.amd.com/gpu"),
    "gpu-limit-differs": (lambda m: ray(m)["resources"]["limits"].update({render.GPU: "2"}), "its limit the request"),
    "gpu-not-whole": (
        lambda m: [ray(m)["resources"][k].update({render.GPU: "500m"}) for k in ("requests", "limits")],
        "a whole number",
    ),
    "init-gpu": (
        lambda m: pod(m)["initContainers"][0]["resources"]["limits"].update({render.GPU: "1"}),
        "an init container asks",
    ),
    "no-gpu-toleration": (lambda m: pod(m).update(tolerations=[]), "first toleration isn't nvidia.com/gpu's"),
    "priority-class": (
        lambda m: [pod(m, r).update(priorityClassName="system-node-critical") for r in ("head", "worker")],
        "priorityClassName isn't [eks] priority_class_name's",
    ),
    "cpu-head-cuda-worker": (_cpu_head, "images of more than one lock entry (ray-cpu, ray-cuda)"),
    "ray-version": (
        lambda m: rc(m).update(rayVersion="2.58.0"),
        f"rayVersion isn't the lock's {images.engine('ray-cuda').version}",
    ),
}


@pytest.mark.parametrize(("breaker", "fragment"), GPU_BREAKERS.values(), ids=GPU_BREAKERS.keys())
def test_the_linter_pins_the_gpu_placement(gpu_rendered, breaker, fragment):
    render.lint(gpu_rendered, DEP, NS)
    breaker(gpu_rendered)
    refused(gpu_rendered, fragment)


@pytest.mark.parametrize(
    ("toleration", "tolerates"),
    [
        (render.GPU_TOLERATION, True),
        ({"key": "nvidia.com/gpu", "operator": "Equal", "value": "true", "effect": "NoSchedule"}, True),
        ({"operator": "Exists"}, True),
        ({"key": "", "operator": "Exists", "effect": "NoSchedule"}, True),
        ({"operator": "Exists", "effect": "NoExecute"}, False),
        ({"key": "gpu-mixed-workload", "operator": "Exists", "effect": "NoSchedule"}, False),
        ({"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoExecute"}, False),
    ],
)
def test_which_tolerations_tolerate_the_gpu_taint(toleration, tolerates):
    assert render.tolerates_gpu(toleration) is tolerates


def test_an_image_the_lock_doesnt_pin_is_a_render_bug(bundle):
    with pytest.raises(ValueError, match="pins no image"):
        render.manifests(cfg(), image="docker.io/rayproject/ray:2.59.0", bundle=bundle, env={}, fetch=None)


# ---- HyperPod placement (M4c ruling 42) ------------------------------------------------------------------------------


def test_a_placed_head_selects_its_cpu_type_and_still_tolerates_nothing(bundle):
    m = render.manifests(
        cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None, hp=render.Placement(head_type="ml.m5.xlarge")
    )
    assert pod(m, "head")["nodeSelector"] == {
        "kubernetes.io/arch": "amd64",
        "node.kubernetes.io/instance-type": "ml.m5.xlarge",
    }
    assert "tolerations" not in pod(m, "head") and pod(m)["nodeSelector"] == render.AMD64
    render.lint(m, DEP, NS)  # passes


def test_a_placed_llm_head_selects_its_cpu_type(bundle):
    m = render.llm_manifests(
        cfg(),
        image=images.engine(render.LLM_KEY).uri,
        kwargs={},
        target=1,
        fetch=FETCH,
        row=instances.load()["ml.g5.xlarge"],
        gpus=1,
        hp=render.Placement("ml.t3.large"),
    )
    assert pod(m, "head")["nodeSelector"]["node.kubernetes.io/instance-type"] == "ml.t3.large"
    assert ray(m, "head")["resources"] == {"requests": {"cpu": "4", "memory": "28Gi"}, "limits": {"memory": "28Gi"}}


@pytest.mark.parametrize("head_type", ["ml.g5.xlarge", "ml.c7g.xlarge", "ml.x9.huge"])
def test_the_linter_refuses_a_head_on_a_type_that_isnt_amd64_cpu(bundle, head_type):
    m = render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None, hp=render.Placement(head_type))
    refused(m, "nodeSelector")


HP = render.Placement(head_type="ml.m5.xlarge")


def test_hyperpod_pods_get_the_health_affinity(bundle):
    """M4c ruling 43: both templates go only to Schedulable nodes; plain EKS renders no affinity."""
    m = render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None, hp=HP)
    assert pod(m, "head")["affinity"] == pod(m)["affinity"] == render.HEALTH_AFFINITY
    assert pod(m)["affinity"] is not render.HEALTH_AFFINITY  # a copy: no plan shares the constant
    render.lint(m, DEP, NS)
    plain = render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None)
    assert "affinity" not in pod(plain, "head") and "affinity" not in pod(plain)


def test_no_kueue_label_is_ever_rendered(bundle):
    for hp in (None, HP):
        m = render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None, hp=hp)
        assert "kueue.x-k8s.io" not in json.dumps(m)


@pytest.mark.parametrize(
    "breaker",
    [
        lambda rs: head(rs)["template"]["spec"].__setitem__("affinity", {"podAntiAffinity": {}}),  # off the shape
        lambda rs: head(rs)["template"]["spec"]["affinity"]["nodeAffinity"][
            "requiredDuringSchedulingIgnoredDuringExecution"
        ]["nodeSelectorTerms"][0]["matchExpressions"][0]["values"].append(
            "Unschedulable"
        ),  # on the shape, not the value
        lambda rs: rs[-1]["metadata"]["labels"].__setitem__("kueue.x-k8s.io/queue-name", "q"),  # off the shape: refused
    ],
)
def test_the_linter_pins_the_affinity_and_refuses_kueue_labels(bundle, breaker):
    m = render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None, hp=HP)
    breaker(m)
    with pytest.raises(GpuboxError, match="lint"):
        render.lint(m, DEP, NS)


@pytest.mark.parametrize(
    "kind",
    ["RayDashboardConnection", "HyperpodRayEndpointAccessStrategy", "InferenceEndpointConfig", "Ingress", "Service"],
)
def test_the_linter_refuses_hyperpods_exposing_kinds(rendered, kind):
    """M4c: HyperPod's own ways to reach the Ray dashboard or jobs are kinds gpubox never renders."""
    extra = {"apiVersion": "v1", "kind": kind, "metadata": {"name": f"gpubox-{DEP}", "namespace": NS}}
    refused([*rendered, extra], f"{kind} ")


def _env(c: dict) -> dict:
    return {e["name"]: e.get("value") for e in c.get("env") or []}


def test_pods_without_a_gpu_tell_the_nvidia_runtime_void(gpu_rendered, rendered):
    """M4c combined session try 2: the head runs the worker's ray-cuda image (ruling 34), whose NVIDIA_VISIBLE_DEVICES
    is `all`; on a HyperPod CPU node whose containerd runs the NVIDIA runtime by default, that start failed
    (StartError, exit code 128). `void` makes the NVIDIA runtime act as runc; the GPU worker keeps the device plugin's."""
    assert _env(ray(gpu_rendered, "head"))["NVIDIA_VISIBLE_DEVICES"] == "void"
    assert "NVIDIA_VISIBLE_DEVICES" not in _env(ray(gpu_rendered))  # the GPU worker
    assert all("NVIDIA_VISIBLE_DEVICES" not in _env(c) for c in pod(gpu_rendered).get("initContainers") or [])
    auto = spec(gpu_rendered)["rayClusterConfig"]["autoscalerOptions"]  # KubeRay runs it on the head's image
    assert auto["env"] == [
        {"name": "NVIDIA_VISIBLE_DEVICES", "value": "void"},
        {"name": "RAY_NUM_REDIS_GET_RETRIES", "value": "50"},  # 100 s for the head's raylet (spike 2026-10-29)
    ]
    for role in ("head", "worker"):  # a CPU app: no pod has a GPU
        assert _env(ray(rendered, role))["NVIDIA_VISIBLE_DEVICES"] == "void"
    render.lint(gpu_rendered, DEP, NS)
    render.lint(rendered, DEP, NS)


def test_head_goes_to_auto_mode_on_a_mixed_cluster(bundle):
    """M4e ruling 66: on a HyperPod cluster whose EKS cluster runs Auto Mode's general-purpose pool, the head goes to
    an Auto Mode node (HyperPod's nodes are untainted, so without the selector it could sit on a GPU node)."""
    m = render.manifests(
        cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None, hp=render.Placement(head_type=None, head_auto=True)
    )
    assert pod(m, "head")["nodeSelector"] == {"kubernetes.io/arch": "amd64", "eks.amazonaws.com/compute-type": "auto"}
    assert manifest_lint._gpu_problem(True, pod(m, "head")) is None
    assert "affinity" not in pod(m, "head") and pod(m)["affinity"] == render.HEALTH_AFFINITY  # no HyperPod label there
    render.lint(m, DEP, NS)
    other = {**pod(m, "head"), "nodeSelector": {**render.AMD64, "eks.amazonaws.com/compute-type": "hybrid"}}
    assert manifest_lint._gpu_problem(True, other) is not None


def test_a_ray_app_s_threads_follow_the_worker_fitted_to_its_hyperpod_node(bundle):
    from gpubox.targets.eks import hardware

    m = render.manifests(
        gpu_cfg(),
        image=CUDA,
        bundle=bundle,
        env={},
        fetch=FETCH,
        row=hardware.row_for(G6),
        gpus=1,
        hp=render.Placement(None, room=((2, 11, 1),)),
    )
    worker = m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]
    envs = yaml.safe_load(m[-1]["spec"]["serveConfigV2"])["applications"][0]["runtime_env"]["env_vars"]
    assert worker["resources"]["requests"]["cpu"] == envs["GPUBOX_CPUS"] == "2"


# ---- fill the node on EKS (2026-11-02): a pinned multi-GPU node's default ceiling is its k copies ---------------------

P4D = {"node.kubernetes.io/instance-type": "p4d.24xlarge"}  # 8 A100


def ceiling(m) -> tuple[int, dict]:
    """(the worker group's maxReplicas, the scaled deployment's Serve config) of a rendered Ray app."""
    dep = yaml.safe_load(spec(m)["serveConfigV2"])["applications"][0]["deployments"][0]
    return RayServiceView(m[-1]).max_workers, dep


@pytest.mark.parametrize(
    ("selector", "gpus", "top", "want"),
    [
        (P4D, 1, {}, (8, 0)),  # demo: 0..8, scale to zero still works
        (P4D, 3, {}, (2, 0)),  # 8 // 3
        (P4D, 1, {"preset": "warm", "idle": "off"}, (8, 8)),  # warm keeps all 8: the node bills whole
        (P4D, 1, {"preset": "auto", "scale_min": 0, "scale_max": 2}, (2, 0)),  # an explicit [scale] max wins
        (P4D, 8, {}, (1, 0)),  # one copy holds the node
        ({"eks.amazonaws.com/instance-gpu-name": "a100"}, 1, {}, (1, 0)),  # unpinned: Karpenter picks the type
        (G6, 1, {}, (1, 0)),  # a 1-GPU type
    ],
)
def test_a_pinned_node_fills_with_copies_unless_scale_max_is_set(bundle, selector, gpus, top, want):
    from gpubox.targets.eks import hardware

    c = dataclasses.replace(gpu_cfg(selector), **top)
    m = render.manifests(c, image=CUDA, bundle=bundle, env={}, fetch=FETCH, row=hardware.row_for(selector), gpus=gpus)
    most, dep = ceiling(m)
    assert (most, dep["autoscaling_config"]["min_replicas"]) == want
    assert dep["autoscaling_config"]["max_replicas"] == most
    filled = top.get("preset") != "auto" and most > 1  # gpubox's own fill, not the person's [scale] max
    assert dep["autoscaling_config"]["initial_replicas"] == (
        most if filled else max(want[1], 1)
    )  # a filled node serves at once
    assert dep.get("max_replicas_per_node") == (1 if most > 1 else None)  # each copy on its own worker
    render.lint(m, DEP, NS)
    if want[0] == 8:  # 8 workers ask 8 x 9 of the p4d's 96 vCPUs: they share one node
        assert ray(m)["resources"]["requests"]["cpu"] == "9"


def test_on_hyperpod_the_node_doesnt_fill(bundle):
    from gpubox.targets.eks import hardware

    m = render.manifests(
        gpu_cfg(P4D),
        image=CUDA,
        bundle=bundle,
        env={},
        fetch=FETCH,
        row=hardware.row_for(P4D),
        gpus=1,
        hp=render.Placement(None),
    )
    assert ceiling(m)[0] == 1


def test_the_card_says_what_fills_and_what_sits_idle(bundle):
    from gpubox.targets.eks import hardware

    def lines(gpus, **top):
        c = dataclasses.replace(gpu_cfg(P4D), **top)
        m = render.manifests(c, image=CUDA, bundle=bundle, env={}, fetch=FETCH, row=hardware.row_for(P4D), gpus=gpus)
        return {w["code"]: w["message"] for w in eks_card.fill_lines(c, m[-1])}, m[-1]

    got, rs = lines(1)
    assert list(got) == ["eks-fill"] and "starts all 8 copies (1 GPU each)" in got["eks-fill"]
    assert "[scale] max" in got["eks-fill"] and "bills whole" in got["eks-fill"]
    assert (
        "8 workers fit one p4d.24xlarge node, which bills while it runs, so 1 node at most"
        in (eks_card.replicas(rs)["message"])
    )
    got, _ = lines(3)
    assert list(got) == ["eks-fill", "instance-billed-whole"] and "the other 2 sit idle" in got["instance-billed-whole"]
    got, _ = lines(5)  # one copy: no fill, 3 idle
    assert list(got) == ["instance-billed-whole"] and "a copy asks 5 of its 8 GPUs" in got["instance-billed-whole"]
    assert lines(1, preset="auto", scale_max=2)[0] == {}  # the person's own ceiling: nothing to say
