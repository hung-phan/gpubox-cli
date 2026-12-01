"""EKS redeploys (M4b Task 4; rulings 30, 31 and 38), pure: what a deploy over a live RayService plans, row by row of
the plan's table, from real renders of real bundles against API-shaped live objects carrying the render's
annotations; the take-back's reverted paths; the cluster and placement hashes; the namespace quota's headroom;
eks-runtime-stale; and the apply's interpreters for an update (Serve's health-check restarts, the cluster it waits
on, upgrade-stuck, the proof). The k3d tier applies them (tests/integration/k3d/test_k3d_redeploy.py)."""

import copy
import inspect
from dataclasses import replace
from fractions import Fraction

import pytest
import yaml

from gpubox import instances
from gpubox.config import EksConfig
from gpubox.errors import GpuboxError
from gpubox.serve_runtime import stamp
from gpubox.ship import bundle as bundles
from gpubox.targets.eks import card as eks_card, preflight, rayservice, render
from gpubox.targets.eks.plan import deploy as deploy_plan, lifecycle as deployed_plan
from gpubox.targets.eks.plan_view import EksPlan
from gpubox.targets.eks.rayservice_view import RayServiceView
from gpubox.templates.render import render_app
from tests.unit.test_eks_idle import CFG, DEP, IMAGE, NS

ROUTES = "gpubox_serve/routes.py"


def built(
    tmp_path, files: dict[str, str] | None = None, *, append: dict[str, str] | None = None, drop: tuple[str, ...] = ()
) -> bundles.Bundle:
    """The skeleton's app/ with `files` written, `append` added to the end of a file and `drop` removed, bundled."""
    render_app(tmp_path)
    for rel, text in (files or {}).items():
        (tmp_path / "app" / rel).write_text(text)
    for rel, text in (append or {}).items():
        (tmp_path / "app" / rel).write_text((tmp_path / "app" / rel).read_text() + text)
    for rel in drop:
        (tmp_path / "app" / rel).unlink()
    return bundles.build(tmp_path / "app")


def manifests(b: bundles.Bundle, cfg=CFG, env: dict | None = None) -> list[dict]:
    return render.manifests(cfg, image=IMAGE, bundle=b, env=env or {}, fetch=None)


def live_rs(m: list[dict], generation: int = 3) -> dict:
    """The RayService `m` made, as the API returns it: its spec, annotations, uid and generation, and a status."""
    return {
        "metadata": {
            "name": m[1]["metadata"]["name"],
            "uid": "u-rs",
            "generation": generation,
            "annotations": dict(m[1]["metadata"]["annotations"]),
        },
        "spec": copy.deepcopy(m[1]["spec"]),
        "status": {"observedGeneration": generation, "activeServiceStatus": {"rayClusterName": "c-old"}},
    }


def live_cm(m: list[dict]) -> dict:
    return {
        "metadata": {
            "name": m[0]["metadata"]["name"],
            "uid": "u-cm",
            "annotations": dict(m[0]["metadata"]["annotations"]),
        }
    }


@pytest.fixture
def first(tmp_path):
    """The deployed app: its bundle and manifests."""
    b = built(tmp_path / "first")
    return b, manifests(b)


def plan(m, live, code, b, **kw) -> tuple[list[dict], list[dict]]:
    """requests_for and the card's redeploy warnings (changes), as plan_deploy makes them."""
    kw.setdefault("deployed", dict(b.file_sha256))
    reqs = deploy_plan.requests_for(m, live, code, bundle=b, **kw)
    return reqs, deploy_plan.changes(reqs, live, reverted=kw.get("reverted"), quotas=[], ns=NS)


def row(reqs: list[dict]) -> tuple[str, str, str]:
    return reqs[0]["action"], reqs[1]["action"], reqs[1]["flow"]


# ---- what a redeploy plans (the plan's table) -------------------------------------------------------------------


def test_no_live_rayservice_is_a_create_on_eks_deploy(first):
    b, m = first
    reqs, cards = plan(m, None, None, b)
    assert row(reqs) == ("create", "create", "eks-deploy") and cards == []
    assert row(plan(m, None, live_cm(m), b)[0]) == ("none", "create", "eks-deploy")  # over a stopped one
    other = {"metadata": {**live_cm(m)["metadata"], "annotations": {"gpubox/bundle": "0" * 64}}}
    assert row(plan(m, None, other, b)[0]) == ("update", "create", "eks-deploy")


def test_the_same_spec_and_bundle_is_nothing_to_change(first):
    b, m = first
    reqs, cards = plan(m, live_rs(m), live_cm(m), b)
    assert row(reqs) == ("none", "none", "eks-deploy") and cards == [eks_card.UNCHANGED]
    assert reqs[1]["live"] == rayservice.identity(live_rs(m))


def test_a_code_edit_with_the_same_cluster_hash_is_in_place(first, tmp_path):
    b, m = first
    b2 = built(tmp_path / "edit", append={"deployment.py": "\n# v2\n"})
    m2 = manifests(b2)
    assert render.cluster_hash(m2[1]) == render.cluster_hash(m[1])  # same files: the items are the same
    reqs, cards = plan(m2, live_rs(m), live_cm(m), b2, deployed=dict(b.file_sha256))
    assert row(reqs) == ("update", "update", "eks-code-redeploy") and cards == [eks_card.IN_PLACE]
    assert "wakes one worker (on GPU, a GPU node)" in eks_card.IN_PLACE["message"]


def test_a_new_file_is_another_cluster_hash_and_a_new_cluster(first, tmp_path):
    _b, m = first
    b2 = built(tmp_path / "file", {"extra.py": "X = 1\n"})
    m2 = manifests(b2)
    assert render.cluster_hash(m2[1]) != render.cluster_hash(m[1])  # the code volume's items changed
    reqs, cards = plan(m2, live_rs(m), live_cm(m), b2)
    assert row(reqs) == ("update", "update", "eks-deploy") and cards == [eks_card.NEW_CLUSTER]
    assert eks_card.NEW_CLUSTER["message"].startswith(
        "KubeRay builds a second RayCluster (head 2/4Gi, autoscaler "
        "500m/512Mi, one worker 2/8Gi) beside the running one"
    )
    g6 = render.worker_resources(instances.load()["ml.g6.xlarge"], 1)  # a GPU worker's line says its own size
    assert "one worker 3/12Gi, 1 GPU) beside" in eks_card.new_cluster(g6)["message"]


def edited(m: list[dict]) -> dict:
    """The live RayService `m` made, with its serveConfigV2 edited outside gpubox (its spec-sha256 left as it was)."""
    live = live_rs(m)
    live["spec"]["serveConfigV2"] += "# edited\n"
    return live


def test_a_take_back_on_the_same_cluster_is_in_place_with_its_paths_on_the_card(first):
    """Ruling 38's take-back that reverts nothing in rayClusterConfig keeps the cluster: in place, so a deployment at
    zero waits for no pod (review I2)."""
    b, m = first
    live = edited(m)
    reverted = rayservice.reverted_paths(live, m[1])
    assert reverted == ["spec.serveConfigV2"]
    reqs, cards = plan(m, live, live_cm(m), b, reverted=reverted)
    assert row(reqs) == ("none", "update", "eks-code-redeploy")  # where it would be none
    assert [c["code"] for c in cards] == ["foreign-edit", "eks-in-place"]
    assert "this deploy overwrites: spec.serveConfigV2;" in cards[0]["message"]
    assert "the fields gpubox doesn't render stay as that edit left them" in cards[0]["message"]


def test_a_take_back_with_a_code_edit_on_the_same_cluster_waits_for_the_mount(first, tmp_path):
    """Review I3: the take-back's ConfigMap changes and its cluster doesn't, so its apply is in_place's (the ConfigMap,
    MOUNT_SYNC_S, the RayService), its Serve wait lets Serve replace an unsynced replica, and its smoke is strict."""
    _b, m = first
    b2 = built(tmp_path / "edit", append={"deployment.py": "\n# v2\n"})
    m2, live = manifests(b2), edited(m)
    reqs, cards = plan(m2, live, live_cm(m), b2, reverted=rayservice.reverted_paths(live, m2[1]))
    assert row(reqs) == ("update", "update", "eks-code-redeploy")
    assert [c["code"] for c in cards] == ["foreign-edit", "eks-in-place"]
    assert EksPlan({"requests": reqs}).flow == "eks-code-redeploy"


def test_a_take_back_of_a_pod_template_edit_is_a_new_cluster(first):
    b, m = first
    live = edited(m)
    worker = live["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]["containers"][0]
    worker["env"].append({"name": "MINE", "value": "1"})
    env = "spec.rayClusterConfig.workerGroupSpecs[0].template.spec.containers[0].env"
    reverted = rayservice.reverted_paths(live, m[1])
    assert reverted == ["spec.serveConfigV2", env]
    reqs, cards = plan(m, live, live_cm(m), b, reverted=reverted)
    assert row(reqs) == ("none", "update", "eks-deploy")
    assert [c["code"] for c in cards] == ["foreign-edit", "eks-new-cluster"]
    assert f"overwrites: spec.serveConfigV2, {env};" in cards[0]["message"]


def test_a_take_back_of_fields_kuberays_hash_mutes_stays_in_place(first):
    """Re-review minor: hand edits of the workers' replicas and bounds, or of any template's tolerations or scheduling
    gates, make KubeRay build no cluster (ruling 31), so the take-back is in place; any other field there is not."""
    b, m = first
    live = edited(m)
    rcc = live["spec"]["rayClusterConfig"]
    worker = rcc["workerGroupSpecs"][0]
    worker.update(replicas=3, minReplicas=1, maxReplicas=4, scaleStrategy={"workersToDelete": ["w"]})
    worker["template"]["spec"]["tolerations"] = [{"key": "mine", "operator": "Exists"}]
    rcc["headGroupSpec"]["template"]["spec"]["schedulingGates"] = [{"name": "mine"}]
    reverted = rayservice.reverted_paths(live, m[1])
    assert len(reverted) == 7, reverted
    reqs, cards = plan(m, live, live_cm(m), b, reverted=reverted)
    assert row(reqs) == ("none", "update", "eks-code-redeploy")
    assert [c["code"] for c in cards] == ["foreign-edit", "eks-in-place"]
    for path in (
        "spec.rayClusterConfig.rayVersion",
        "spec.rayClusterConfig.workerGroupSpecs[0].groupName",
        "spec.rayClusterConfig.headGroupSpec.template.spec.containers[0].image",
        "spec.rayClusterConfig.workerGroupSpecs[0].template.spec.priorityClassName",
        "spec.rayClusterConfig.workerGroupSpecs",
        "spec.rayClusterConfig",
    ):
        assert deploy_plan.NEW_CLUSTER_PATH.match(path), path


def test_ready_means_every_desired_worker_is_ready():
    assert [rayservice.all_ready(w) for w in (None, (1, 0), (2, 1), (1, 1), (0, 0), (1, 2))] == [
        False,
        False,
        False,
        True,
        True,
        True,
    ]


def test_the_ready_timeout_names_the_count_and_the_probe():
    """workers_ready's timeout (carry from Task 4): the last count read, or 0 of 1 for a cluster not reconciled."""
    for got, said in (((1, 0), "0 of 1"), (None, "0 of 1"), ((2, 1), "1 of 2")):
        e = rayservice.not_ready(got)
        assert (e.cls, e.code) == ("health", "timeout")
        assert e.cause == f"KubeRay counted {said} workers ready {rayservice.READY_S} s after the smoke passed"
        assert e.fix == "kubectl describe the worker pod: its readiness probe says why"


@pytest.mark.parametrize("dropped", [tuple(render.LOG_ENV), ("RAY_event_stats_print_interval_ms",)])
def test_a_new_cluster_over_a_rayservice_without_the_log_env_says_why(first, dropped):
    """Ruling 32: a RayService rendered before the log env (before M4b Task 5, or with RAY_LOG_TO_STDERR alone, its
    first commit) has another cluster hash, and its card says so."""
    b, m = first
    old = copy.deepcopy(m)
    for group in (
        old[1]["spec"]["rayClusterConfig"]["headGroupSpec"],
        *old[1]["spec"]["rayClusterConfig"]["workerGroupSpecs"],
    ):
        for c in group["template"]["spec"]["containers"]:
            c["env"] = [e for e in c["env"] if e["name"] not in dropped]
    old[1]["metadata"]["annotations"].update(
        {render.CLUSTER: render.cluster_hash(old[1]), "gpubox/spec-sha256": "0" * 64}
    )
    assert not eks_card.logs_to_stderr(old[1]) and eks_card.logs_to_stderr(m[1])
    reqs, cards = plan(m, live_rs(old), live_cm(m), b)
    assert row(reqs) == ("none", "update", "eks-deploy") and cards == [eks_card.NEW_CLUSTER, eks_card.LOG_ENV]
    assert "RAY_event_stats_print_interval_ms" in eks_card.LOG_ENV["message"]
    assert "so this redeploy builds a new cluster" in eks_card.LOG_ENV["message"]


def test_a_redeploy_that_turns_idle_back_on_says_so(first):
    """Review M4: after gpubox idle off, a redeploy renders gpubox.toml's idle (on), and its card says it flips it."""
    b, m = first
    off = manifests(b, replace(CFG, idle="off"))
    reqs, cards = plan(m, live_rs(off), live_cm(m), b)
    assert row(reqs) == ("none", "update", "eks-code-redeploy")
    (change,) = [c for c in cards if c["code"] == "eks-idle-change"]
    assert change["message"].startswith(
        "this deploy turns idle on, as gpubox.toml says; the deployment runs with "
        "idle off now (a gpubox idle off set it)"
    )
    assert [c["code"] for c in plan(manifests(b, env={"X": "1"}), live_rs(m), live_cm(m), b)[1]] == ["eks-in-place"]
    assert (RayServiceView(off[1]).idle, RayServiceView(m[1]).idle) == ("off", "on")
    for broken in ({"spec": {"serveConfigV2": "["}}, {}, {"spec": {"serveConfigV2": "applications: {a: 1}"}}):
        assert RayServiceView(broken).idle is None


def test_the_take_back_shows_five_paths_then_how_many_more():
    live = {"metadata": {"name": f"gpubox-{DEP}"}}
    paths = [f"spec.p{i}" for i in range(7)]
    msg = deploy_plan.overwritten(live, paths)["message"]
    assert "overwrites: spec.p0, spec.p1, spec.p2, spec.p3, spec.p4, +2 more;" in msg
    assert "overwrites: nothing gpubox renders;" in deploy_plan.overwritten(live, [])["message"]


# ---- the hashes (ruling 31) ---------------------------------------------------------------------------------------


def test_the_cluster_hash_ignores_the_serve_config(first):
    _b, m = first
    rs = copy.deepcopy(m[1])
    rs["spec"]["serveConfigV2"] = yaml.safe_dump({"applications": []})
    assert render.cluster_hash(rs) == render.cluster_hash(m[1]) == m[1]["metadata"]["annotations"][render.CLUSTER]


@pytest.mark.parametrize(
    "change",
    [
        lambda g: g["template"]["spec"].update(
            tolerations=[{"key": "k", "operator": "Exists", "effect": "NoSchedule"}]
        ),
        lambda g: g["template"]["spec"].update(priorityClassName="high"),
        lambda g: g.update(maxReplicas=2),
    ],
    ids=["tolerations", "priority-class", "max-replicas"],
)
def test_a_placement_change_moves_the_placement_hash_and_so_the_cluster_hash(first, change):
    _b, m = first
    rs = copy.deepcopy(m[1])
    (group,) = rs["spec"]["rayClusterConfig"]["workerGroupSpecs"]
    before = render.placement(group)
    assert group["template"]["metadata"]["annotations"][render.PLACEMENT] == before
    change(group)
    group["template"]["metadata"]["annotations"][render.PLACEMENT] = render.placement(group)
    assert render.placement(group) != before and render.cluster_hash(rs) != render.cluster_hash(m[1])


def test_tolerations_render_on_the_worker_only_and_make_another_cluster_hash(first):
    b, m = first
    tol = [{"key": "gpubox-test", "operator": "Exists", "effect": "NoSchedule"}]
    m2 = manifests(b, replace(CFG, eks=EksConfig("ctx", NS, tolerations=tol)))
    rc = m2[1]["spec"]["rayClusterConfig"]
    assert rc["workerGroupSpecs"][0]["template"]["spec"]["tolerations"] == tol
    assert "tolerations" not in rc["headGroupSpec"]["template"]["spec"]
    assert render.cluster_hash(m2[1]) != render.cluster_hash(m[1])
    render.lint(m2, DEP, NS)
    assert row(plan(m2, live_rs(m), live_cm(m), b)[0]) == ("none", "update", "eks-deploy")


def test_the_bundle_digest_is_the_runtimes_over_the_same_files(first):
    b, m = first
    assert render.bundle_digest(b) == stamp.tree_digest(b.file_sha256)
    env = yaml.safe_load(m[1]["spec"]["serveConfigV2"])["applications"][0]["runtime_env"]["env_vars"]
    assert (
        env[stamp.ENV]
        == render.bundle_digest(b)
        == EksPlan({"requests": deploy_plan.requests_for(m, None, None, bundle=b)}).wanted_bundle
    )


# ---- room for the second cluster (ruling 31) ---------------------------------------------------------------------


def test_headroom_names_the_first_resource_short():
    quota = {"status": {"hard": {"requests.cpu": "4"}, "used": {"requests.cpu": "3500m"}}}
    assert preflight.headroom([quota], {"requests.cpu": 3500}) == "requests.cpu"
    assert preflight.headroom([quota], {"requests.cpu": 500}) is None
    assert preflight.headroom([], {"requests.cpu": 3500}) is None
    bare = {"spec": {"hard": {"memory": "8Gi", "pods": "10"}}}  # a quota's bare memory is requests.memory
    assert preflight.headroom([bare], {"requests.memory": 9 << 30, "pods": 2}) == "memory"
    assert preflight.headroom([bare], {"requests.memory": 8 << 30, "pods": 11}) == "pods"


def test_quantities_parse_in_their_base_unit():
    assert [preflight.parse_quantity(q) for q in ("3500m", "4", "4Gi", "1.5k", "1e3", "512Mi", ".5")] == [
        Fraction(7, 2),
        4,
        4 << 30,
        1500,
        1000,
        512 << 20,
        Fraction(1, 2),
    ]
    with pytest.raises(ValueError, match="quantity"):
        preflight.parse_quantity("4 cores")


def test_the_second_cluster_needs_the_head_the_autoscaler_and_one_worker(first):
    _b, m = first
    assert preflight.need(m[1]) == {
        "requests.cpu": 4500,
        "requests.memory": (4 << 30) + (512 << 20) + (8 << 30),
        "limits.memory": (4 << 30) + (512 << 20) + (8 << 30),
        "requests.nvidia.com/gpu": 0,
        "pods": 2,
    }


def test_the_quota_need_counts_an_init_container_as_kubernetes_does(first):
    """audit 2026-11-17: a GPU worker's weights fetch is limited to render.FETCH_LIMIT[True], over a small GPU
    worker's own limit, and a pod's effective limit is the larger of the init containers' and the containers' sum:
    the check passed on a quota that couldn't hold the fetch, and the pod then never scheduled."""
    _b, m = first
    rs = copy.deepcopy(m[1])
    group = rs["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]
    worker = {"requests": {"cpu": "1", "memory": "4Gi"}, "limits": {"memory": "4Gi"}}
    group["template"]["spec"]["containers"][0]["resources"] = worker
    group["template"]["spec"]["initContainers"] = [
        {"resources": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"memory": render.FETCH_LIMIT[True]}}}
    ]
    group["maxReplicas"] = 2
    got = preflight.need(rs)
    assert got["limits.memory"] == (4 << 30) + (512 << 20) + 2 * (32 << 30)  # the fetch's, not 2 x the worker's 4Gi
    assert got["requests.cpu"] == 2500 + 2 * 1000  # the containers' sum still tops the fetch's 250m
    assert got["requests.memory"] == (4 << 30) + (512 << 20) + 2 * (4 << 30)


def test_a_new_cluster_without_room_is_refused_at_plan(first, tmp_path):
    b, m = first
    b2 = built(tmp_path / "file", {"extra.py": "X = 1\n"})
    reqs = deploy_plan.requests_for(manifests(b2), live_rs(m), live_cm(m), bundle=b2, deployed=dict(b.file_sha256))
    quota = {"status": {"hard": {"requests.cpu": "4"}, "used": {"requests.cpu": "3500m"}}}
    with pytest.raises(GpuboxError) as e:
        deploy_plan.changes(reqs, live_rs(m), reverted=None, quotas=[quota], ns=NS)
    assert (e.value.code, e.value.fix) == ("quota-too-small", f"gpubox down -d {DEP}, then deploy: an outage")
    assert "requests.cpu" in e.value.cause
    edited = built(tmp_path / "e", append={"deployment.py": "#\n"})
    in_place = deploy_plan.requests_for(
        manifests(edited), live_rs(m), live_cm(m), bundle=edited, deployed=dict(b.file_sha256)
    )
    assert deploy_plan.changes(in_place, live_rs(m), reverted=None, quotas=[quota], ns=NS) == [eks_card.IN_PLACE]


# ---- eks-runtime-stale (ruling 30) ------------------------------------------------------------------------------


def test_a_copy_from_before_m4b_refuses_only_an_in_place_redeploy_whose_configmap_changes(tmp_path):
    """A copy with no gpubox_serve/stamp.py has no bundle check (review M1: that, not a byte comparison)."""
    b = built(tmp_path / "first", drop=(deploy_plan.STAMP_FILE,))  # deployed by an older gpubox: the same files
    m = manifests(b)
    old = built(tmp_path / "old", append={"deployment.py": "# v2\n"}, drop=(deploy_plan.STAMP_FILE,))
    with pytest.raises(GpuboxError) as e:
        deploy_plan.requests_for(manifests(old), live_rs(m), live_cm(m), bundle=old, deployed=dict(b.file_sha256))
    assert (e.value.code, e.value.fix) == (
        "eks-runtime-stale",
        deploy_plan.STALE_FIX,
    ) and "this bundle's" in e.value.cause
    assert "a copy from before M4b" in e.value.cause
    # a first deploy and a new cluster can't serve old code
    assert row(deploy_plan.requests_for(manifests(old), None, None, bundle=old))[1] == "create"
    grown = built(tmp_path / "grown", {"extra.py": "X = 1\n"}, drop=(deploy_plan.STAMP_FILE,))
    assert row(deploy_plan.requests_for(manifests(grown), live_rs(m), live_cm(m), bundle=grown))[2] == "eks-deploy"


def test_an_edited_copy_with_the_bundle_check_still_redeploys_in_place(first, tmp_path):
    b, m = first
    mine = built(tmp_path / "mine", append={ROUTES: "# mine\n", "deployment.py": "# v2\n"})
    reqs = deploy_plan.requests_for(manifests(mine), live_rs(m), live_cm(m), bundle=mine, deployed=dict(b.file_sha256))
    assert row(reqs) == ("update", "update", "eks-code-redeploy")


def test_a_pre_m4b_deployed_copy_refuses_an_in_place_redeploy_too(first, tmp_path):
    b, m = first
    b2 = built(tmp_path / "edit", append={"deployment.py": "\n# v2\n"})
    # plan.json's record of a copy from before M4b
    old = {p: h for p, h in b.file_sha256 if p != deploy_plan.STAMP_FILE}
    for deployed in (old, None):
        with pytest.raises(GpuboxError) as e:
            deploy_plan.requests_for(manifests(b2), live_rs(m), live_cm(m), bundle=b2, deployed=deployed)
        assert e.value.code == "eks-runtime-stale" and "the deployed bundle's" in e.value.cause


def test_an_env_only_in_place_change_passes_whatever_the_copy(first):
    b, m = first
    reqs = deploy_plan.requests_for(manifests(b, env={"MINE": "1"}), live_rs(m), live_cm(m), bundle=b, deployed={})
    assert row(reqs) == ("none", "update", "eks-code-redeploy")


# ---- the generation of an update (ruling 38; review I1) -----------------------------------------------------------


def test_an_update_of_its_own_rayservice_records_its_generation_as_it_lands(gpubox_home):
    """An update of the RayService the ledger holds `created` with the live UID records its generation at once (so a
    redeploy that fails before prove leaves no false foreign-edit); a create, an adopted one and a ConfigMap don't."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from tests.unit.test_eks_preflight import FIELDS

    ledger = Ledger(state.ledger_path(DEP))
    ledger.append("header", deployment=DEP, target="eks", plan_hash="0" * 64, command="deploy", **FIELDS)
    rs, name = {"kind": "rayservice"}, f"gpubox-{DEP}"
    for step in ("intent", "created"):
        ledger.append(step, resource_kind="rayservice", name=name, **({"uid": "u-rs"} if step == "created" else {}))
    obj = {"metadata": {"name": name, "uid": "u-rs", "generation": 3}}
    res = ledger.replay().resources["rayservice", name]
    assert rayservice.updated(rs, rayservice.before(res, obj), obj, True)
    stranger = {"metadata": {**obj["metadata"], "uid": "u-other"}}
    for r, steps, o, changed in (
        (rs, rayservice.before(res, obj), obj, False),
        (rs, ["intent"], obj, True),
        (rs, rayservice.before(res, stranger), stranger, True),
        (rs, ["intent"], None, True),
        ({"kind": "configmap"}, [], obj, True),
    ):
        assert not rayservice.updated(r, steps, o, changed)
    # what apply_objects records
    rayservice.record_generation(ledger, {"metadata": {**obj["metadata"], "generation": 4}})
    assert deployed_plan.foreign_edit(ledger.replay(), {"metadata": {**obj["metadata"], "generation": 4}}) is None


# ---- the apply's interpreters for an update -----------------------------------------------------------------------


def apps(status: str, message: str) -> dict:
    return {
        "status": {
            "activeServiceStatus": {
                "applicationStatuses": {
                    "app": {
                        "status": status,
                        "message": "Failed to update the deployments ['App'].",
                        "serveDeploymentStatuses": {"App": {"status": "UNHEALTHY", "message": message}},
                    }
                }
            }
        }
    }


@pytest.mark.parametrize("status", ["DEPLOY_FAILED", "UNHEALTHY"])
def test_a_health_check_failure_is_still_replacing_only_in_place(status):
    health = apps(status, "A replica's health check failed. This deployment will be UNHEALTHY until ...")
    # not running: serve_up waits
    assert rayservice.serve_state(health, ["app"], health_restarts_ok=True) == "replacing"
    with pytest.raises(GpuboxError) as e:
        rayservice.serve_state(health, ["app"])
    assert e.value.code == "serve-deploy-failed"
    with pytest.raises(GpuboxError) as e:
        rayservice.serve_state(
            apps(status, "The replica's constructor raised: KeyError"), ["app"], health_restarts_ok=True
        )
    assert e.value.code == "serve-deploy-failed" and "KeyError" in e.value.cause


def test_the_update_waits_on_the_pending_cluster_until_it_alone_serves():
    def rs(active=None, pending=None) -> dict:
        return {
            "status": {
                k: {"rayClusterName": v}
                for k, v in (("activeServiceStatus", active), ("pendingServiceStatus", pending))
                if v
            }
        }

    assert (
        RayServiceView(rs("old", "new")).target_cluster == "new" and RayServiceView(rs("old")).target_cluster == "old"
    )
    assert RayServiceView(None).target_cluster is None
    assert not rayservice.switched(rs("old", "new"), "new") and not rayservice.switched(rs("old"), "new")
    assert rayservice.switched(rs("new"), "new") and rayservice.switched(rs("old"), None)


def test_upgrade_stuck_names_the_old_cluster():
    late = GpuboxError("health", "timeout", "Serve's applications weren't all running", "kubectl describe")
    rs = {
        "status": {
            "activeServiceStatus": {"rayClusterName": "gpubox-x-old"},
            "pendingServiceStatus": {"rayClusterName": "gpubox-x-new"},
        }
    }
    e = rayservice.stuck(rs, late, DEP)
    assert (e.cls, e.code) == ("capacity", "upgrade-stuck")
    assert "the old RayCluster gpubox-x-old still serves" in e.cause and "gpubox-x-new" in e.cause
    assert "weren't all running" in e.cause and f"gpubox down -d {DEP}, then deploy (an outage)" in e.fix
    assert rayservice.stuck({"status": {"activeServiceStatus": {"rayClusterName": "c"}}}, late, DEP) is late
    assert rayservice.stuck(None, late, DEP) is late


def test_the_proof_reads_no_pod(first):
    """proven checks the spec hash, the reconciled generation and the ConfigMap's bundle, from those two objects
    alone: the replicas prove their code by the smoke's header (post_smoke)."""
    b, m = first
    assert list(inspect.signature(rayservice.proven).parameters) == ["rs", "code", "plan"]
    reqs = deploy_plan.requests_for(m, None, None, bundle=b)
    doc = {"requests": reqs}
    assert rayservice.proven(live_rs(m), live_cm(m), doc) is None
    assert "reconciled" in str(rayservice.proven({**live_rs(m), "status": {"observedGeneration": 2}}, live_cm(m), doc))
    assert "ConfigMap" in str(rayservice.proven(live_rs(m), {"metadata": {"annotations": {}}}, doc))
    assert EksPlan(doc).flow == "eks-deploy" and EksPlan({"requests": []}).flow == "eks-deploy"
    assert EksPlan({"requests": []}).wanted_bundle is None


def test_the_constants_are_the_rulings():
    assert (rayservice.MOUNT_SYNC_S, stamp.STAMP_RESTART_S, stamp.HEADER, stamp.ENV) == (
        121,
        20,
        "x-gpubox-bundle",
        "GPUBOX_BUNDLE",
    )
    assert render.PLACEMENT == "gpubox/placement-sha256"


def test_new_code_reads_the_bundle_the_rayservice_change_carries(first, tmp_path):
    """Final review I2: in_place's mount-sync wait and the strict smoke follow GPUBOX_BUNDLE in the planned
    serveConfigV2 against the live one, so a resumed code redeploy (its ConfigMap landed, its RayService not) still
    waits; an env-only change (the same bundle) doesn't, nor does an LLM with no bundle."""
    b, m = first
    edited = manifests(built(tmp_path / "edit", append={"deployment.py": "\n# v2\n"}))
    assert rayservice.new_code(edited[1], live_rs(m)) is True  # the ConfigMap's action may be none: a resumed redeploy
    assert rayservice.new_code(m[1], live_rs(m)) is False
    assert rayservice.new_code(manifests(b, env={"X": "1"})[1], live_rs(m)) is False  # env only
    assert rayservice.new_code(edited[1], None) is True
    llm = {"spec": {"serveConfigV2": yaml.safe_dump({"applications": [{"name": "llm", "args": {}}]})}}
    assert rayservice.new_code(llm, llm) is False and RayServiceView(None).served_bundles == set()
