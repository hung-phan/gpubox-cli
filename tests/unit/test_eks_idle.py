"""EKS idle (M4b Task 2): ruling 27's scaled Serve deployments and their refusals, the idle plan from a ledger and a
plan.json written as the approving process writes them, ruling 38's generation check, the null idle tail, and status
under the apply lock. Pure, or on real files in a temp HOME; the k3d tier applies them (tests/integration/k3d)."""

import copy
import dataclasses
import json

import pytest
import yaml

from gpubox import bench, config, consent, state, targets
from gpubox.card.cost import tail_of
from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.contracts import catalog
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.events import validate_doc
from gpubox.invoke.defaults import GENERIC_SMOKE
from gpubox.ledger import Ledger
from gpubox.plan import build_plan, public_view
from gpubox.ship import bundle as bundles
from gpubox.targets.base import PlanContext
from gpubox.targets.eks import card as eks_card, preflight, rayservice, render, ship as eks_ship, target, workload
from gpubox.targets.eks.plan import deploy as deploy_plan, lifecycle as deployed_plan
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.targets.eks.status import status
from gpubox.targets.sagemaker import card as sm_card
from gpubox.templates.render import render_app
from tests.unit.test_eks_preflight import FIELDS, prepared

DEP, NS = "app-a1b2c3", "team-a"
IMAGE = images.engine("ray-cpu").uri
CFG = AppConfig(DEP, "app", "", "", "custom", TargetName.EKS, eks=EksConfig("ctx", NS), v=3, task="custom")


def built(tmp_path, files: dict[str, str] | None = None) -> bundles.Bundle:
    render_app(tmp_path)
    for rel, text in (files or {}).items():
        (tmp_path / "app" / rel).write_text(text)
    return bundles.build(tmp_path / "app")


def rendered(tmp_path, cfg: AppConfig = CFG, files: dict[str, str] | None = None) -> list[dict]:
    return render.manifests(cfg, image=IMAGE, bundle=built(tmp_path, files), env={}, fetch=None)


def deployments(m: list[dict]) -> list[dict]:
    return yaml.safe_load(m[-1]["spec"]["serveConfigV2"])["applications"][0]["deployments"]


def toml(tmp_path, extra: str, *, idle: bool = True) -> AppConfig:
    text = config.dump_app(CFG)
    path = tmp_path / "gpubox.toml"
    path.write_text((text if idle else text.replace('idle = "on"\n', "")) + extra)
    return config.load_app(path)


# ---- ruling 27: which Serve deployments gpubox scales, and the refusals ----------------------------------------


def test_a_listed_deployment_is_the_one_scaled(tmp_path):
    text = "applications:\n  - name: a\n    import_path: deployment:app\n    deployments: [{name: Model}]\n"
    assert deployments(rendered(tmp_path, files={"config.yaml": text})) == [
        {"name": "Model", "autoscaling_config": render.scaling()}
    ]


def test_a_listed_deployment_with_a_fixed_num_replicas_is_refused(tmp_path):
    text = "applications:\n  - name: a\n    import_path: deployment:app\n    deployments: [{name: Model, num_replicas: 2}]\n"
    with pytest.raises(GpuboxError) as e:
        rendered(tmp_path, files={"config.yaml": text})
    assert (e.value.cls, e.value.code) == ("preflight", "eks-own-scaling") and "Model" in e.value.cause
    assert "never idles" in e.value.cause and "autoscaling_config" in e.value.fix


def two(embed: str, rerank: str = "") -> str:
    """A pipeline app's config.yaml: Embed with `embed` and Rerank with `rerank` (each a flow mapping's extra keys)."""
    return (
        "applications:\n  - name: a\n    import_path: deployment:app\n    deployments:\n"
        f"      - {{name: Embed{embed}}}\n      - {{name: Rerank{rerank}}}\n"
    )


def test_a_deployment_with_its_own_autoscaling_config_scales_on_its_own(tmp_path):
    """F1 (human 2026-11-04): Embed keeps its own bounds and target with [scale]'s delays, Rerank keeps [scale]'s; the
    worker group's ceiling is their max_replicas summed, the head sized for it, and both still idle to zero."""
    m = rendered(
        tmp_path, files={"config.yaml": two(", autoscaling_config: {max_replicas: 3, target_ongoing_requests: 4}")}
    )
    embed, rerank = deployments(m)
    assert embed == {"name": "Embed", "autoscaling_config": render.scaling(0, 3, 4), "max_replicas_per_node": 1}
    assert rerank == {"name": "Rerank", "autoscaling_config": render.scaling()}  # one at most: no spread
    assert RayServiceView(m[-1]).max_workers == 4 and "excludeHeadPodFromServeSvc" not in m[-1]["spec"]
    assert preflight.need(m[-1])["pods"] == 5  # the quota preflight counts the head and 4 workers
    render.lint(m, DEP, NS)
    assert RayServiceView(m[-1]).idle == "on"
    line = eks_card.card("on", "start", m[-1])[1]["message"]
    assert line.startswith("0 to 4 workers") and "(Embed 0 to 3 replicas at 4; Rerank 0 to 1 replicas at 2)" in line
    auto = rendered(
        tmp_path / "auto", files={"config.yaml": two(", num_replicas: auto, autoscaling_config: {max_replicas: 2}")}
    )
    assert deployments(auto)[0] == {
        "name": "Embed",
        "autoscaling_config": render.scaling(0, 2),
        "max_replicas_per_node": 1,
    }
    render.lint(auto, DEP, NS)  # Serve's "auto" is its autoscaling_config: no num_replicas rendered
    one = rendered(tmp_path / "one", files={"config.yaml": two(", autoscaling_config: {max_replicas: 1}")})
    assert (
        RayServiceView(one[-1]).max_workers == 2 and eks_card.card("on", "start", one[-1])[1]["code"] == "eks-replicas"
    )
    alone = "applications:\n  - name: a\n    import_path: deployment:app\n    deployments: [{name: Embed, autoscaling_config: {}}]\n"
    single = rendered(tmp_path / "single", files={"config.yaml": alone})
    assert (
        RayServiceView(single[-1]).max_workers == 1
        and eks_card.card("on", "start", single[-1])[1] == eks_card.ONE_WORKER
    )
    render.lint(single, DEP, NS)


def test_own_bounds_that_keep_a_replica_make_a_mixed_idle(tmp_path):
    """F1: Embed's own min 1 keeps a replica while Rerank idles: the head stays in the Serve Service, the card says
    which keeps what, idle on takes both to zero and idle off brings back [scale]'s floor within each max."""
    m = rendered(tmp_path, files={"config.yaml": two(", autoscaling_config: {min_replicas: 1, max_replicas: 2}")})
    rs = m[-1]
    assert RayServiceView(rs).idle == "mixed" and "excludeHeadPodFromServeSvc" not in rs["spec"]
    render.lint(m, DEP, NS)
    idle = eks_card.card("on", "start", rs)[0]
    assert idle["code"] == "eks-idle-mixed" and "(Embed 1)" in idle["message"] and "(Rerank)" in idle["message"]
    on, off = deployed_plan.idle_request(rs, "on"), deployed_plan.idle_request(rs, "off")
    assert RayServiceView(on).idle == "on" and RayServiceView(off).idle == "off"
    assert [d["autoscaling_config"] for d in deployments([off])] == [render.scaling(1, 2), render.scaling(1, 1)]
    for request in (on, off):
        render.lint([*m[:-1], request], DEP, NS)
    assert (
        deploy_plan.changes(
            [{"kind": "rayservice", "action": "update", "flow": "x", "request": rs}],
            on,
            reverted=None,
            quotas=[],
            ns=NS,
        )[0]["code"]
        != "eks-idle-change"
    )  # a mix isn't a gpubox idle to undo
    warm = rendered(
        tmp_path / "warm",
        files={
            "config.yaml": two(
                ", autoscaling_config: {min_replicas: 2, max_replicas: 2}", ", autoscaling_config: {min_replicas: 1}"
            )
        },
    )
    assert warm[-1]["spec"]["excludeHeadPodFromServeSvc"] is True and RayServiceView(warm[-1]).idle == "off"
    # its mins, not the toml's
    assert eks_card.card("on", "start", warm[-1])[0]["message"].startswith("up to 3 workers")
    render.lint(warm, DEP, NS)
    kept = toml(tmp_path, '\n[scale]\npreset = "warm"\n', idle=False)
    cold = rendered(
        tmp_path / "cold",
        kept,
        files={
            "config.yaml": two(", autoscaling_config: {min_replicas: 0}", ", autoscaling_config: {min_replicas: 0}")
        },
    )
    assert eks_card.card("off", "start", cold[-1])[0]["code"] == "eks-idle"  # both own mins 0: they idle
    render.lint(cold, DEP, NS)


def test_the_hyperpod_head_pick_counts_the_workers_the_render_asks_for(tmp_path):
    """F1 gap (human 2026-11-04): worker_ceiling is the group's maxReplicas manifests renders (on HyperPod, unfilled):
    the deployments' maxes summed once one has its own, else [scale] max."""
    files = {"config.yaml": two(", autoscaling_config: {max_replicas: 3}")}
    assert (
        render.worker_ceiling(CFG, built(tmp_path, files))
        == RayServiceView(rendered(tmp_path / "r", files=files)[-1]).max_workers
        == 4
    )
    plain = {"config.yaml": two("")}
    assert render.worker_ceiling(CFG, built(tmp_path / "p", plain)) == config.bounds(CFG)[1]


def test_a_head_pick_over_the_worker_limit_is_refused_not_a_crash(tmp_path):
    """audit 2026-11-17: each deployment's own max_replicas passes own_scaling at EKS_MAX_REPLICAS, but their sum
    (worker_ceiling) can be twice it, and the HyperPod head pick sizes the head from that sum before any render
    refuses the count: head_size raised StopIteration there."""
    from gpubox.targets.eks import hyperpod

    most = config.EKS_MAX_REPLICAS
    own = f", autoscaling_config: {{max_replicas: {most}}}"
    assert render.worker_ceiling(CFG, built(tmp_path, {"config.yaml": two(own, own)})) == 2 * most
    for call in (lambda: render.head_size(2 * most), lambda: hyperpod.head_needs(2 * most)):
        with pytest.raises(GpuboxError) as e:
            call()
        assert e.value.code == "bad-config" and f"{2 * most} workers" in e.value.cause and str(most) in e.value.fix
    assert render.head_size(most) == ("8", "32Gi")


def test_idle_off_brings_back_each_deployments_own_floor(tmp_path):
    """F1 gap (human 2026-11-04): after idle on, idle off brings back Embed's own min 2 (render.OWN_MIN), Rerank
    [scale]'s floor; an annotation that isn't gpubox's map is read as none."""
    m = rendered(tmp_path, files={"config.yaml": two(", autoscaling_config: {min_replicas: 2, max_replicas: 3}")})
    assert json.loads(m[-1]["metadata"]["annotations"][render.OWN_MIN]) == {"a/Embed": 2}
    back = deployed_plan.idle_request(deployed_plan.idle_request(m[-1], "on"), "off")
    assert [d["autoscaling_config"] for d in deployments([back])] == [render.scaling(2, 3), render.scaling(1, 1)]
    render.lint([*m[:-1], back], DEP, NS)
    assert (
        render.OWN_MIN not in rendered(tmp_path / "none", files={"config.yaml": two("")})[-1]["metadata"]["annotations"]
    )
    for bad in ("x", "[1]", '{"a/Embed": 0}', '{"a/Embed": true}'):
        assert deployed_plan.own_mins(bad) == {}
    assert deployed_plan.own_mins(None) == {} and deployed_plan.own_mins('{"a/Embed": 2}') == {"a/Embed": 2}


@pytest.mark.parametrize(
    "own",
    [
        "x",
        "{max_replicas: 0}",
        "{min_replicas: 3, max_replicas: 2}",
        "{max_replicas: true}",
        "{upscale_delay_s: 3}",
        "{target_ongoing_requests: 0}",
        "{max_replicas: 65}",
        "{max_replicas: 1.5}",
        "{target_ongoing_requests: x}",
    ],
)
def test_an_own_autoscaling_config_gpubox_cant_render_is_refused(tmp_path, own):
    with pytest.raises(GpuboxError) as e:
        rendered(tmp_path, files={"config.yaml": two(f", autoscaling_config: {own}")})
    assert e.value.code == "config-yaml-invalid" and "Embed" in e.value.cause


def test_own_bounds_past_the_eks_ceiling_are_refused(tmp_path):
    with pytest.raises(GpuboxError) as e:
        rendered(
            tmp_path,
            files={
                "config.yaml": two(
                    ", autoscaling_config: {max_replicas: 40}", ", autoscaling_config: {max_replicas: 30}"
                )
            },
        )
    assert e.value.code == "bad-config" and "70 max_replicas" in e.value.cause


def test_the_linter_holds_own_bounds_to_the_worker_group(tmp_path):
    m = rendered(tmp_path, files={"config.yaml": two(", autoscaling_config: {max_replicas: 3}")})
    doc = yaml.safe_load(m[-1]["spec"]["serveConfigV2"])
    doc["applications"][0]["deployments"][0]["autoscaling_config"] = render.scaling(0, 2)  # 2 + 1: not the group's 4
    m[-1]["spec"]["serveConfigV2"] = yaml.safe_dump(doc, sort_keys=False)
    with pytest.raises(GpuboxError) as e:
        render.lint(m, DEP, NS)
    assert "Embed" in e.value.cause and "own max_replicas adding up to it" in e.value.cause


@pytest.mark.parametrize("deps", ["[Model]", "{name: Model}"])
def test_deployments_that_arent_a_list_of_named_mappings_are_config_yaml_invalid(tmp_path, deps):
    text = f"applications:\n  - name: a\n    import_path: deployment:app\n    deployments: {deps}\n"
    with pytest.raises(GpuboxError) as e:
        rendered(tmp_path, files={"config.yaml": text})
    assert e.value.code == "config-yaml-invalid"


def test_no_listed_deployment_and_no_class_app_is_refused(tmp_path):
    render_app(tmp_path)
    code = (tmp_path / "app" / "deployment.py").read_text()
    with pytest.raises(GpuboxError) as e:
        rendered(
            tmp_path,
            files={"deployment.py": code.replace("class App:", "class Model:").replace("App.bind", "Model.bind")},
        )
    assert (e.value.code, e.value.fix) == ("eks-no-deployment-name", "list your Serve deployments in app/config.yaml")


def test_scale_drives_serve_and_the_worker_group(tmp_path):
    """2026-10-29: [scale] min, max, target, idle_after and the two delays are each scaled deployment's Serve
    autoscaling_config, max the worker group's maxReplicas; min 1 or more takes the head off the serve Service."""
    cfg = toml(
        tmp_path,
        '\n[scale]\npreset = "auto"\nmin = 2\nmax = 6\ntarget = 3.5\nscale_out_after = "10s"\nscale_in_after = "2m"\n',
    )
    preflight.refusals(cfg, prepared(), False)  # no longer refused on EKS
    m = rendered(tmp_path / "a", cfg)
    assert deployments(m)[0]["autoscaling_config"] == {
        "min_replicas": 2,
        "initial_replicas": 2,
        "max_replicas": 6,
        "target_ongoing_requests": 3.5,
        "upscale_delay_s": 10,
        "downscale_delay_s": 120,
        "downscale_to_zero_delay_s": 900,
    }
    assert RayServiceView(m[-1]).max_workers == 6 and m[-1]["spec"]["excludeHeadPodFromServeSvc"] is True
    render.lint(m, DEP, NS)
    idle = toml(tmp_path, '\n[scale]\nidle_after = "30m"\n')
    m = rendered(tmp_path / "b", idle)
    assert deployments(m)[0]["autoscaling_config"] == render.scaling(to_zero=1800)
    assert "excludeHeadPodFromServeSvc" not in m[-1]["spec"]
    assert eks_card.idle_tail(m[-1]) == {"to_zero_copies_s": 2100, "to_zero_instances_s": None}
    assert "after 35 idle minutes (Serve's 1800 s" in eks_card.card("on", "start", m[-1])[0]["message"]
    fixed = rendered(tmp_path / "c", toml(tmp_path, '\n[scale]\npreset = "fixed"\nmax = 3\n', idle=False))
    assert eks_card.card("off", "start", fixed[-1])[0]["message"].startswith("3 workers and the head stay up")


def test_the_warm_preset_keeps_one_replica(tmp_path):
    cfg = toml(tmp_path, '\n[scale]\npreset = "warm"\n', idle=False)
    assert cfg.idle == "off"  # gpubox.toml decides the idle, as on SageMaker
    assert deployments(rendered(tmp_path / "w", cfg))[0]["autoscaling_config"]["min_replicas"] == 1


# ---- the idle plan, from the ledger and plan.json ---------------------------------------------------------------


def deployed(tmp_path, *, generation: bool = True, cfg: AppConfig = CFG) -> tuple[dict, dict]:
    """A deploy of `cfg`: its plan.json and ledger as the approving process writes them (with the generation its Ready
    recorded, unless `generation` is False: a deployment from before M4b), and the live RayService it made."""
    b = built(tmp_path)
    m = render.manifests(cfg, image=IMAGE, bundle=b, env={}, fetch=None)
    plan = {
        "deployment": DEP,
        "command": "deploy",
        "plan_hash": "1" * 64,
        **FIELDS,
        "idle": cfg.idle,
        "wake": "start",
        "warm_s": None,
        "requests": deploy_plan.requests_for(m, None, None, bundle=b),
        "smoke": GENERIC_SMOKE,
        "contract": catalog.load().contract("custom", "ray", deployment=DEP).to_dict(),
    }
    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    state.atomic_write_json(state.plan_path(DEP), plan)
    led = Ledger(state.ledger_path(DEP))
    workload.record(led, plan)
    for kind, name in (("configmap", f"gpubox-{DEP}-code"), ("rayservice", f"gpubox-{DEP}")):
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name, uid=f"u-{kind}")
    live = {
        "metadata": {
            "name": f"gpubox-{DEP}",
            "uid": "u-rayservice",
            "generation": 1,
            "annotations": dict(m[-1]["metadata"]["annotations"]),
        }
    }
    if generation:
        rayservice.record_generation(led, live)
    return plan, live


def idle_plan(live: dict | None, idle: str):
    return deployed_plan.idle_plan(Ledger(state.ledger_path(DEP)).replay(), state.last_plan(DEP) or {}, live, idle)


def test_idle_off_changes_only_the_serve_config_and_its_hash(gpubox_home, tmp_path):
    plan, live = deployed(tmp_path)
    tp = idle_plan(live, "off")
    (before,), (after,) = ([r for r in reqs if r["kind"] == "rayservice"] for reqs in (plan["requests"], tp.requests))
    old, new = before["request"], after["request"]
    # M4g: and the head leaves the serve Service, since a worker now always serves
    assert {**old["spec"], "serveConfigV2": None, "excludeHeadPodFromServeSvc": True} == {
        **new["spec"],
        "serveConfigV2": None,
    }
    assert "excludeHeadPodFromServeSvc" not in old["spec"] and new["spec"]["excludeHeadPodFromServeSvc"] is True
    assert old["metadata"]["annotations"]["gpubox/spec-sha256"] != new["metadata"]["annotations"]["gpubox/spec-sha256"]
    assert {**old["metadata"], "annotations": {}} == {**new["metadata"], "annotations": {}}
    assert yaml.safe_load(new["spec"]["serveConfigV2"])["applications"][0]["deployments"][0]["autoscaling_config"] == (
        render.scaling(1)
    )
    assert (after["action"], after["live"]) == ("update", rayservice.identity(live))
    assert [(r["kind"], r["action"]) for r in tp.requests] == [
        ("configmap", "none"),
        ("rayservice", "update"),
        ("bundle", "none"),
    ]
    assert tp.requests[0] == plan["requests"][0] | {"action": "none"} and tp.requests[2] == plan["requests"][2]
    assert (tp.smoke, tp.contract, tp.wake) == (plan["smoke"], plan["contract"], "start")  # carried, as plan.json's
    assert [w["code"] for w in tp.warnings] == ["eks-warm", "eks-one-worker", "eks-in-cluster-callers"]
    on = idle_plan(live, "on")  # what is deployed already: the same request, byte for byte
    assert on.requests[1]["request"] == before["request"]
    assert on.warnings[0]["code"] == "eks-idle" and "20 idle minutes" in on.warnings[0]["message"]


def test_the_idle_plans_document_holds_a_null_instance_tail(gpubox_home, tmp_path):
    _plan, live = deployed(tmp_path)
    cfg = AppConfig(DEP, DEP, "", "", "", TargetName.EKS, eks=EksConfig("ctx", NS), v=3, idle="off")
    doc = build_plan(command="idle", app=cfg, revision_sha="", tp=idle_plan(live, "off"))
    validate_doc("plan", public_view(doc))
    assert doc["idle_tail"] == {"to_zero_copies_s": 1200, "to_zero_instances_s": None}
    assert tail_of(doc) is None and sm_card.idle_line(doc) is None  # the card shows no tail: the node pool's


def test_a_request_this_gpubox_wouldnt_render_says_deploy_again(gpubox_home, tmp_path):
    """After an upgrade that bumps the Ray image, plan.json's request fails today's lint: the fix says deploy again."""
    plan, live = deployed(tmp_path)
    head = plan["requests"][1]["request"]["spec"]["rayClusterConfig"]["headGroupSpec"]["template"]["spec"]
    head["containers"][0]["image"] = "docker.io/rayproject/ray:2.9.0"
    state.atomic_write_json(state.plan_path(DEP), plan)
    with pytest.raises(GpuboxError) as e:
        idle_plan(live, "off")
    assert e.value.code == "lint" and "isn't one the engines lock pins" in e.value.cause
    assert e.value.fix.endswith(f"gpubox down -d {DEP}, then deploy again")


def test_a_traffic_wake_is_on_the_card(gpubox_home, tmp_path):
    """wake = "traffic" stays on EKS (main session, 2026-10-23): the card says a call wakes a worker, and that the
    approval covers it, as on SageMaker."""
    plan, live = deployed(tmp_path)
    state.atomic_write_json(state.plan_path(DEP), {**plan, "wake": "traffic"})
    codes = [w["code"] for w in idle_plan(live, "on").warnings]
    assert codes == ["eks-idle", "eks-one-worker", "eks-in-cluster-callers", "eks-wake-traffic"]
    assert "approving this plan approves those wakes" in eks_card.WAKE_TRAFFIC["message"]


@pytest.mark.parametrize("wake", ["start", "traffic"])
def test_every_idle_on_card_says_any_pod_in_the_cluster_wakes_it(wake):
    """Serve scales up from zero on any call through the head's proxy, whatever the wake: the deploy card and the
    idle on card (both card("on", wake)) say so; wake = traffic adds only gpubox invoke."""
    on, off = eks_card.card("on", wake), eks_card.card("off", wake)
    assert "at zero, a call from any pod in the cluster brings one worker back, and its node bills" in on[0]["message"]
    assert off[0]["code"] == "eks-warm" and "any pod" not in off[0]["message"]  # a worker is always up
    traffic = [w for w in on if w["code"] == "eks-wake-traffic"]
    assert traffic == ([eks_card.WAKE_TRAFFIC] if wake == "traffic" else [])
    assert "gpubox invoke at zero sends its call too" in eks_card.WAKE_TRAFFIC["message"]


def test_a_card_past_one_replica_names_what_the_extra_workers_bill(tmp_path):
    """M4g: [scale] max past one swaps the one-worker line for the replicas' billing line, from the rendered
    RayService: the most workers, Serve's target, each worker's ask and the head's for that many."""
    rs = rendered(tmp_path / "five", dataclasses.replace(CFG, preset="auto", scale_max=5))[-1]
    on = eks_card.card("on", "start", rs)
    assert [w["code"] for w in on] == ["eks-idle", "eks-replicas", "eks-in-cluster-callers"]
    line = on[1]["message"]
    for words in (
        "0 to 5 workers, one Serve replica on each",
        "above 2 per replica for 30s, and removes one after 10m below it",
        "so 5 nodes at most is the cost cap",
        "the worker asks 2 CPU, 8Gi",
        "the head asks 4 CPU, 8Gi for this many workers",
    ):
        assert words in line, line
    assert eks_card.card("on", "start", rendered(tmp_path / "one")[-1])[1] == eks_card.ONE_WORKER
    assert eks_card.new_cluster(
        {"requests": {"cpu": "2", "memory": "8Gi"}}, {"requests": {"cpu": "4", "memory": "8Gi"}}
    )["message"].startswith("KubeRay builds a second RayCluster (head 4/8Gi")


def test_an_m4a_deployment_has_no_idle_until_it_is_deployed_again(gpubox_home, tmp_path):
    plan, live = deployed(tmp_path)
    rs = plan["requests"][1]["request"]
    doc = yaml.safe_load(rs["spec"]["serveConfigV2"])
    doc["applications"][0].pop("deployments")  # M4a rendered none
    rs["spec"]["serveConfigV2"] = yaml.safe_dump(doc, sort_keys=False)
    state.atomic_write_json(state.plan_path(DEP), plan)
    with pytest.raises(GpuboxError) as e:
        idle_plan(live, "off")
    assert e.value.code == "scaling-not-armed" and "gpubox down" in e.value.fix


@pytest.mark.parametrize(
    ("indexed", "code"), [("stopped", "stopped"), ("deleted", "not-deployed"), ("down-incomplete", "down-incomplete")]
)
def test_a_stopped_deleted_or_half_down_deployment_has_no_idle_plan(gpubox_home, tmp_path, indexed, code):
    deployed(tmp_path)
    state.update_deployment(DEP, state=indexed)
    if indexed == "stopped":  # as a stop leaves it: the ledger's RayService deleted (ruling 26)
        Ledger(state.ledger_path(DEP)).append("deleted", resource_kind="rayservice", name=f"gpubox-{DEP}")
    ctx = PlanContext(
        command="idle",
        app=AppConfig(DEP, DEP, "", "", "", TargetName.EKS, idle="off"),
        user=config.UserConfig(),
        region=None,
        detection=None,
    )
    with pytest.raises(GpuboxError) as e:
        target.EksTarget().plan(ctx)  # refused before any kubectl call
    assert e.value.code == code
    if indexed == "stopped":
        assert e.value.fix == "gpubox start first, then gpubox idle off"


def test_a_ledger_with_no_rayservice_or_a_plan_without_one_is_not_deployed(gpubox_home, tmp_path):
    plan, live = deployed(tmp_path)
    state.atomic_write_json(state.plan_path(DEP), {**plan, "requests": plan["requests"][2:]})
    with pytest.raises(GpuboxError) as e:
        idle_plan(live, "on")
    assert e.value.code == "not-deployed"
    with pytest.raises(GpuboxError) as e:
        idle_plan(None, "on")
    assert e.value.code == "not-deployed"


def test_the_ledger_records_what_each_apply_approved(gpubox_home, tmp_path):
    """A deploy's header holds its wake (invoke's at_zero reads it, targets.last_window), an idle's record its idle;
    the idle's changes no window: gpubox.toml decides the next deploy's idle, as on SageMaker."""
    plan, _live = deployed(tmp_path)
    window = {"wake": "start", "warm_s": None, "idle": "on"}
    assert targets.last_window(DEP) == window
    led = Ledger(state.ledger_path(DEP))
    workload.record(led, {**plan, "command": "idle", "idle": "off", "plan_hash": "2" * 64})
    assert led.records()[-1] | {"ts": ""} == {
        "v": 1,
        "kind": "plan",
        "ts": "",
        "plan_hash": "2" * 64,
        "command": "idle",
        "idle": "off",
        "hyperpod_arn": None,
    }
    assert targets.last_window(DEP) == window


# ---- ruling 38: the recorded generation ------------------------------------------------------------------------


def test_a_moved_generation_is_a_foreign_edit(gpubox_home, tmp_path):
    _plan, live = deployed(tmp_path, generation=False)
    led = Ledger(state.ledger_path(DEP))
    assert deployed_plan.foreign_edit(led.replay(), live) is None
    assert [w["code"] for w in deployed_plan.unrecorded(led.replay(), live)] == ["generation-unrecorded"]
    rayservice.record_generation(led, live)
    assert led.replay().settings[rayservice.GENERATION] == {
        "kind": "rayservice",
        "uid": "u-rayservice",
        "generation": 1,
    }
    assert deployed_plan.foreign_edit(led.replay(), live) is None and deployed_plan.unrecorded(led.replay(), live) == []
    moved = {**live, "metadata": {**live["metadata"], "generation": 2}}
    e = deployed_plan.foreign_edit(led.replay(), moved)
    assert e is not None and (e.cls, e.code) == ("preflight", "foreign-edit")
    assert e.cause.startswith(f"someone changed gpubox-{DEP} outside gpubox") and e.fix == (
        "re-run gpubox deploy to take it back"
    )
    with pytest.raises(GpuboxError) as raised:
        idle_plan(moved, "off")
    assert raised.value.code == "foreign-edit"
    other = {**live, "metadata": {**live["metadata"], "uid": "u-new", "generation": 7}}  # another object: no record
    assert deployed_plan.foreign_edit(led.replay(), other) is None and deployed_plan.unrecorded(led.replay(), other)


def test_reverted_paths_name_what_differs_in_the_spec():
    live = {"spec": {"serveConfigV2": "a", "x": {"env": [1], "keep": 1}, "list": [{"a": 1}, {"a": 2}]}, "status": 1}
    merged = {"spec": {"serveConfigV2": "b", "x": {"env": [1, 2], "keep": 1}, "list": [{"a": 1}, {"a": 3}]}}
    assert rayservice.reverted_paths(live, merged) == ["spec.serveConfigV2", "spec.x.env", "spec.list[1].a"]
    assert rayservice.reverted_paths(live, live) == []


# ---- status and the benchmark's tail ----------------------------------------------------------------------------


def test_status_under_the_apply_lock_is_busy_and_writes_nothing(gpubox_home, tmp_path):
    deployed(tmp_path)
    state.update_deployment(DEP, target="eks", state="serving")
    path = state.events_path(DEP)
    e = {
        "v": 1,
        "ts": "2026-10-23T00:00:00.000Z",
        "deployment": DEP,
        "phase": "plan",
        "status": "started",
        "detail": {"command": "idle"},
    }
    path.write_text(json.dumps(e) + "\n")
    lock = consent.ApplyLock(DEP).acquire()
    try:
        assert status(DEP)["state"] == "updating"  # no kubectl call: none could run here
    finally:
        lock.release()
    assert (state.get_deployment(DEP) or {})["state"] == "serving"
    assert len(path.read_text().splitlines()) == 1  # no state event


def test_no_eks_path_reads_an_instance_tail(gpubox_home, tmp_path):
    """bench.cost_of reads to_zero_instances_s for SageMaker's types only: an EKS deployment has no instance type, and
    its benchmark plan carries Serve's idle tail (tests/unit/test_bench.py has the rest)."""
    deployed(tmp_path)
    state.update_deployment(DEP, target="eks", state="serving")
    assert (bench.cost_of(DEP) or {})["usd_up_to"] is None
    ctx = PlanContext(command="benchmark", app=CFG, user=config.UserConfig(), region=None, detection=None)
    assert target.EksTarget().plan(ctx).idle_tail == eks_card.idle_tail(
        deployed_plan.deployed_request(state.last_plan(DEP) or {})
    )


def test_an_idle_apply_refuses_another_plans_approval_before_any_cluster_call(gpubox_home, tmp_path):
    from gpubox.consent import Approval
    from gpubox.events import Emitter, read_events
    from gpubox.plan import plan_hash

    plan, _live = deployed(tmp_path)
    doc = {**plan, "command": "idle", "idle": "off"}
    doc["plan_hash"] = plan_hash(doc)
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        target.EksTarget().apply(doc, Approval(DEP, "9" * 64, "fixture", "now"), em)
    assert (e.value.code, e.value.emitted) == ("plan-changed", True)
    assert [x["phase"] for x in read_events(state.events_path(DEP)) if x["status"] == "failed"] == ["consent"]


def test_idle_and_start_plans_carry_the_headers_hyperpod_arn():
    header = {"deployment": DEP, "target": "eks", **FIELDS}
    h = {**header, "hyperpod_arn": "arn:aws:sagemaker:us-east-1:123456789012:cluster/abcdefghijkl"}
    assert eks_ship.mode_fields(h, {})["hyperpod_arn"] == h["hyperpod_arn"]
    assert "hyperpod_arn" not in eks_ship.mode_fields(header, {})


def test_idle_on_drops_a_scale_min_to_zero_and_idle_off_keeps_it(tmp_path):
    """2026-10-29: gpubox idle on scales a [scale] min of 2 to zero (the head back in the serve Service); idle off keeps
    the deploy's min, at least one, from zero too; both stay a serveConfigV2 change, which lints."""
    rs = rendered(tmp_path, toml(tmp_path, "\n[scale]\nmin = 2\nmax = 3\n"))[-1]
    on, off = deployed_plan.idle_request(rs, "on"), deployed_plan.idle_request(rs, "off")
    assert deployments([on])[0]["autoscaling_config"] == render.scaling(0, 3)
    assert deployments([off])[0]["autoscaling_config"] == render.scaling(2, 3)
    assert "excludeHeadPodFromServeSvc" not in on["spec"] and off["spec"]["excludeHeadPodFromServeSvc"] is True
    assert on["spec"]["rayClusterConfig"] == rs["spec"]["rayClusterConfig"]  # in place: no new RayCluster
    back = deployed_plan.idle_request(on, "off")  # from zero, idle off brings back the deploy's min (render.MIN_COPIES)
    assert deployments([back])[0]["autoscaling_config"] == render.scaling(2, 3)
    assert RayServiceView(back).idle == "off" and RayServiceView(on).idle == "on"  # a min of 2 is idle off too
    old = copy.deepcopy(on)  # a deploy from before MIN_COPIES: idle off keeps one
    del old["metadata"]["annotations"][render.MIN_COPIES]
    assert deployments([deployed_plan.idle_request(old, "off")])[0]["autoscaling_config"] == render.scaling(1, 3)
    for request in (on, off):
        render.lint([*rendered(tmp_path / "cm")[:-1], request], DEP, NS)
