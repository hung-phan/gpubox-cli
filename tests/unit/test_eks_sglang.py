"""SGLang diffusion on EKS (EKS step 1): the StatefulSet's render and its linter, on one node and over [eks] nodes with
its headless Service and EFA, the plan's request rows, stop's and start's plans from the ledger and plan.json alone,
the port-forward's target, down's rows and sweep, the staging that follows a safetensors index, the layout's CFG
parallel split, and the nodes option's flags, refusals, card lines and NCCL network check. Pure, or on real files in a
temp HOME; the cluster tier deploys it (tests/integration/hyperpod/test_eks_sglang.py)."""

import copy
import dataclasses
import json

import pytest

from gpubox import efa, state
from gpubox.config import AppConfig, EksConfig, TargetName
from gpubox.contracts import sizing
from gpubox.contracts.select import Selection
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.invoke.defaults import GENERIC_SMOKE
from gpubox.ledger import Ledger
from gpubox.ship import bundle as bundles, weights
from gpubox.targets.eks import efa_pool, hardware, portforward, preflight, render, sglang, teardown, workload
from gpubox.targets.eks.kube import Kube
from gpubox.targets.eks.plan_view import EksPlan, Kind
from tests.harness.helpers import WAN22_ID, wan22_render
from tests.unit.test_eks_preflight import FIELDS

DEP, NS = "wan-0a1b2c", "team-a"
SHA = "b8fff7315c7b5b4c2ebc8d6c3ba0e1bd41a3f3c1"
P4D = {hardware.INSTANCE_LABEL: "p4d.24xlarge"}
CFG = AppConfig(
    DEP, "wan", WAN22_ID, SHA, "text-to-video", TargetName.EKS, eks=EksConfig("ctx", NS, node_selector=P4D), v=3
)
SGLANG, COPIER = images.engine("sglang").uri, images.engine("ray-cpu").uri
FETCH = {"revision": SHA, "files": ["model_index.json", "transformer/config.json"]}
ACCOUNT, REGION = "0" * 12, "us-east-1"
BUCKET = f"gpubox-{ACCOUNT}-{REGION}"
S3 = {"bucket": BUCKET, "prefix": f"bundles/eks/{DEP}/{'d' * 64}/", "weights": f"weights/o--m/{SHA}-nocode/"}
S3 |= {"region": REGION, "deps": False}
NAME = f"gpubox-{DEP}"


def manifests(cfg: AppConfig = CFG, *, s3: dict | None = None, replicas: int | None = None) -> list[dict]:
    eng = wan22_render()
    b = bundles.adapter_bundle()
    d = render.sglang_statefulset(
        cfg,
        image=SGLANG,
        copier=COPIER,
        bundle=b,
        env=eng.env,
        row=hardware.row_for(P4D),
        gpus=8,
        fetch=FETCH,
        s3=s3,
        replicas=replicas,
    )
    svc = [render.sglang_service(cfg)] if render.sglang_headless(cfg) else []
    return [*([render.service_account(cfg)] if s3 else []), render.code_configmap(cfg, b), *svc, d]


def lint(m: list[dict], *, s3: bool = False, gpubox_cluster: bool = False) -> None:
    render.lint(m, DEP, NS, None, (BUCKET, REGION) if s3 else None, gpubox_cluster=gpubox_cluster, top="StatefulSet")


def pod(m: list[dict]) -> dict:
    return m[-1]["spec"]["template"]["spec"]


def refused(m: list[dict], match: str, **kw) -> None:
    with pytest.raises(GpuboxError, match=match):
        lint(m, **kw)


def test_the_statefulset_runs_the_adapter_on_every_gpu_of_the_node():
    m = manifests()
    lint(m)
    d = m[-1]
    assert [x["kind"] for x in m] == ["ConfigMap", "StatefulSet"] and d["apiVersion"] == "apps/v1"
    assert (d["spec"]["replicas"], d["spec"]["updateStrategy"]) == (1, {"type": "OnDelete"})
    assert d["spec"]["podManagementPolicy"] == "Parallel" and render.nodes_of(d) == 1
    (c,) = pod(m)["containers"]
    assert c["image"] == SGLANG and c["command"] == render.SGLANG_COMMAND
    assert c["resources"]["limits"][render.GPU] == "8" and c["readinessProbe"]["httpGet"]["path"] == "/ping"
    assert render.EFA not in c["resources"]["limits"] and "add" not in c["securityContext"]["capabilities"]
    env = {e["name"]: e["value"] for e in c["env"]}
    assert env["GPUBOX_WEIGHTS"] == render.WEIGHTS_MOUNT and env["GPUBOX_SGLANG_PORT"] == str(render.SERVE_PORT)
    assert env["PYTHONPATH"] == render.SGLANG_CODE and env["GPUBOX_MODEL_ID"] == WAN22_ID
    assert {"name": "dshm", "emptyDir": {"medium": "Memory"}} in pod(m)["volumes"]
    (init,) = pod(m)["initContainers"]
    assert init["image"] == COPIER and init["name"] == render.FETCHER and "--revision" in init["command"]
    assert pod(m)["tolerations"][0] == render.GPU_TOLERATION and pod(m)["nodeSelector"] == {**render.AMD64, **P4D}
    assert "serviceAccountName" not in pod(m) and pod(m)["automountServiceAccountToken"] is False


def test_s3_mode_copies_the_staged_weights_as_the_service_account():
    m = manifests(s3=S3)
    lint(m, s3=True)
    assert [x["kind"] for x in m] == ["ServiceAccount", "ConfigMap", "StatefulSet"]
    assert pod(m)["serviceAccountName"] == NAME
    (init,) = pod(m)["initContainers"]
    assert init["command"][-2:] == [f"s3://{BUCKET}/{S3['weights']}", render.S3_WEIGHTS]
    env = {e["name"]: e["value"] for e in pod(m)["containers"][0]["env"]}
    assert env["GPUBOX_WEIGHTS"] == render.S3_WEIGHTS
    refused(manifests(s3=S3), "S3 mode runs only on an EKS cluster")  # no bucket to check the copy against


def test_a_gpubox_cluster_pins_the_gpu_pool_and_its_priority_class():
    cfg = dataclasses.replace(CFG, eks=EksConfig("ctx", NS, node_selector=P4D, gpubox_cluster=True))
    m = manifests(cfg)
    lint(m, gpubox_cluster=True)
    assert pod(m)["nodeSelector"][render.NODEPOOL] == render.POOL and pod(m)["priorityClassName"]
    assert sglang._pooled(m[-1]) and not sglang._pooled(manifests()[-1])
    refused(m, "priorityClassName")  # linted as a plain cluster's: no class there


def test_a_stopped_statefulset_keeps_the_running_spec_hash():
    m, stopped = manifests(), manifests(replicas=0)
    lint(stopped)
    assert render.scaled_to(m[-1], 0) == stopped[-1] and render.scaled_to(stopped[-1], None) == m[-1]


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda d: d["spec"].update(replicas=2), "nodes"),
        (lambda d: d["spec"].update(updateStrategy={"type": "RollingUpdate"}), "OnDelete"),
        (lambda d: d["metadata"]["annotations"].update({render.NODES: "9"}), "nodes"),
        (lambda d: d["spec"].update(selector={"matchLabels": {"app": "x"}}), "spec.selector"),
        (lambda d: d["metadata"]["annotations"].update({"gpubox/spec-sha256": "0" * 64}), "spec's hash"),
        (lambda d: d["spec"]["template"]["spec"].update(hostNetwork=True), "never renders"),
        (lambda d: d["spec"]["template"]["metadata"]["annotations"].clear(), "do-not-disrupt"),
        (lambda d: d["spec"]["template"]["spec"].update(automountServiceAccountToken=True), "automount"),
        (lambda d: d["spec"]["template"]["spec"].update(serviceAccountName="x"), "serviceAccountName"),
        (lambda d: d["spec"]["template"]["spec"].update(priorityClassName="x"), "priorityClassName"),
        (lambda d: d["spec"]["template"]["spec"]["containers"][0].update(image=COPIER), "SGLang image"),
        (lambda d: d["spec"]["template"]["spec"]["containers"][0].update(command=["sh"]), "adapter"),
        (lambda d: d["spec"]["template"]["spec"]["initContainers"][0].update(image=SGLANG), "init container"),
        (
            lambda d: d["spec"]["template"]["spec"]["containers"][0].update(securityContext={"capabilities": {}}),
            "hardened",
        ),
        (
            lambda d: d["spec"]["template"]["spec"]["containers"][0]["env"].append({"name": "HF_TOKEN", "value": "x"}),
            "secret",
        ),
        (lambda d: d["spec"]["template"]["spec"]["initContainers"][0]["env"].pop(), "env isn't exactly"),
        (lambda d: d["spec"]["template"]["spec"]["volumes"][3].update(emptyDir={}), "volumes"),
        (lambda d: d["spec"]["template"]["spec"]["volumes"][0]["configMap"].update(name="x"), "volumes"),
        (lambda d: d["spec"]["template"]["spec"].update(tolerations=[]), "first toleration"),
        (lambda d: d["spec"]["template"]["spec"]["initContainers"][0]["command"].insert(2, "--x"), "fetch"),
    ],
)
def test_the_linter_refuses_what_gpubox_never_renders(edit, match):
    m = manifests()
    edit(m[-1])
    if "spec-sha256" not in match and "hash" not in match:  # the shape and pins, before the hash would differ
        m[-1]["metadata"]["annotations"]["gpubox/spec-sha256"] = render.ids.content_hash(
            {**m[-1]["spec"], "replicas": 1}
        )
    refused(m, match)


def test_the_statefulset_needs_its_code_configmap():
    refused(manifests()[1:], "code ConfigMap")


def test_s3_mode_copies_only_the_staged_weights():
    m = manifests(s3=S3)
    pod(m)["initContainers"][0]["command"][-2] = "s3://other-bucket/weights/x/"
    m[-1]["metadata"]["annotations"]["gpubox/spec-sha256"] = render.ids.content_hash({**m[-1]["spec"], "replicas": 1})
    refused(m, "S3 mode's copies", s3=True)


def test_the_plan_rows_follow_the_live_objects():
    m = manifests()
    cm, d = m
    fresh = sglang.requests_for(m, {})
    assert [(r["kind"], r["action"]) for r in fresh] == [("configmap", "create"), ("statefulset", "create")]
    assert EksPlan({"requests": fresh}).request(Kind.STATEFULSET)["flow"] == "eks-deploy" and fresh[1]["live"] is None
    live_d = {**copy.deepcopy(d), "metadata": {**d["metadata"], "uid": "u", "generation": 2}}
    live_d["status"] = {"updatedReplicas": 1, "currentRevision": "r1", "updateRevision": "r1"}
    live = {("configmap", cm["metadata"]["name"]): cm, ("statefulset", NAME): live_d}
    same = sglang.requests_for(m, live)
    assert [r["action"] for r in same] == ["none", "none"]
    assert same[1]["live"] == {
        "uid": "u",
        "generation": 2,
        "spec_sha256": d["metadata"]["annotations"]["gpubox/spec-sha256"],
    }
    live_d["spec"]["replicas"] = 0  # stopped: a deploy starts it again
    assert [r["action"] for r in sglang.requests_for(m, live)] == ["none", "update"]
    other = copy.deepcopy(cm)
    other["metadata"]["annotations"]["gpubox/bundle"] = "0" * 64
    assert sglang.requests_for(m, {**live, ("configmap", cm["metadata"]["name"]): other})[0]["action"] == "update"


def test_ready_and_workers_read_the_statefulsets_status():
    d = {
        "metadata": {"generation": 3},
        "spec": {"replicas": 2},
        "status": {"observedGeneration": 3, "updatedReplicas": 2},
    }
    assert not sglang.ready(d) and sglang.workers(d) == (2, 0) and not sglang.ready(None)
    d["status"]["readyReplicas"] = 1  # one of its two nodes' pods
    assert not sglang.ready(d)
    d["status"]["readyReplicas"] = 2
    assert sglang.ready(d) and sglang.workers(d) == (2, 2) and sglang.workers(None) is None
    d["status"]["observedGeneration"] = 2  # an update the controller hasn't seen yet
    assert not sglang.ready(d)


def test_the_port_forward_reaches_pod_0():
    kube = Kube("ctx", NS)
    assert render.sglang_target(DEP) == f"pod/{NAME}-0"
    assert portforward.argv(kube, render.sglang_target(DEP))[-2:] == [f"pod/{NAME}-0", f":{render.SERVE_PORT}"]
    assert portforward.argv(kube, render.serve_service(DEP))[-2] == f"svc/{render.serve_service(DEP)}"


def deployed(cfg: AppConfig = CFG) -> dict:
    """A deploy of `cfg`: plan.json and the ledger as the approving process writes them."""
    m = manifests(cfg)
    plan = {
        "deployment": DEP,
        "command": "deploy",
        "plan_hash": "1" * 64,
        **FIELDS,
        "idle": "on",
        "wake": "start",
        "warm_s": None,
        "requests": sglang.requests_for(m, {}),
        "smoke": GENERIC_SMOKE,
        "contract": None,
    }
    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    state.atomic_write_json(state.plan_path(DEP), plan)
    led = Ledger(state.ledger_path(DEP))
    workload.record(led, plan)
    for kind, name in (("configmap", f"{NAME}-code"), ("statefulset", NAME)):
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name, uid=f"uid-{kind}")
    state.update_deployment(DEP, target="eks", state="serving")
    return plan


def test_stop_and_start_set_the_replicas_from_plan_json(gpubox_home):
    deployed()
    st = Ledger(state.ledger_path(DEP)).replay()
    assert sglang.deployed(st)
    stop = sglang.lifecycle_plan(st, state.last_plan(DEP) or {}, "stop")
    (d,) = stop.requests
    assert (d["kind"], d["action"], d["request"]["spec"]["replicas"]) == ("statefulset", "update", 0)
    assert [w["code"] for w in stop.warnings] == ["eks-stop"]
    assert sglang.lifecycle_plan(st, state.last_plan(DEP) or {}, "start").requests == []  # it runs: smoke only
    state.update_deployment(DEP, state="stopped")
    start = sglang.lifecycle_plan(st, state.last_plan(DEP) or {}, "start")
    assert start.requests[0]["request"]["spec"]["replicas"] == 1 and start.warnings[0]["code"] == "eks-start"
    assert sglang.lifecycle_plan(st, state.last_plan(DEP) or {}, "stop").requests == []  # already stopped
    with pytest.raises(GpuboxError, match="no StatefulSet"):
        sglang.lifecycle_plan(st, {"requests": []}, "stop")


def test_down_deletes_the_statefulset_first_and_sweeps_its_pods(gpubox_home):
    deployed()
    reqs = teardown.down_requests(Ledger(state.ledger_path(DEP)).replay(), DEP)
    assert [r["kind"] for r in reqs] == ["statefulset", "configmap"]
    teardown.lint(reqs, DEP)
    swept = teardown.sweep_selectors(DEP, sglang=True)
    assert {("statefulset", f"gpubox/deployment={DEP}"), ("service", f"gpubox/deployment={DEP}")} <= set(swept)
    assert "statefulset" in teardown.BILLABLE
    with pytest.raises(GpuboxError, match="isn't one of"):
        teardown.lint([{**reqs[0], "name": "gpubox-other"}], DEP)


def test_eks_serves_sglang_diffusion_but_not_on_another_engine():
    assert all(preflight.on_eks("sglang", t) for t in ("text-to-video", "image-to-video", "text-to-image"))
    assert not preflight.on_eks("sglang", "chat") and not preflight.on_eks("tei", "embeddings")
    assert preflight.on_eks("ray", "anything") and preflight.on_eks("vllm", "chat")
    rights = dict.fromkeys(preflight.SGLANG_RIGHTS)
    assert ("create", "statefulsets.apps") in rights and ("delete", "pods") in rights
    assert not any("ray.io" in k for _, k in rights)


def test_staging_follows_a_safetensors_index_where_two_sets_of_weights_sit():
    """The trap of a diffusers repo with two shard sets of one DiT, and a single file beside its shards: only the
    index's set is staged; a folder with one set reads no index."""
    names = [
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        "transformer/diffusion_pytorch_model-00001-of-00004.safetensors",
        "transformer/diffusion_pytorch_model-00002-of-00004.safetensors",
        "transformer/diffusion_pytorch_model-00003-of-00004.safetensors",
        "transformer/diffusion_pytorch_model-00004-of-00004.safetensors",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "connectors/diffusion_pytorch_model.safetensors",
        "connectors/diffusion_pytorch_model-00001-of-00001.safetensors",
        "connectors/diffusion_pytorch_model.safetensors.index.json",
        "text_encoder/model-00001-of-00002.safetensors",
        "text_encoder/model-00002-of-00002.safetensors",
        "text_encoder/model.safetensors.index.json",
        "vae/diffusion_pytorch_model.safetensors",
    ]
    assert weights.index_reads(names) == [
        "connectors/diffusion_pytorch_model.safetensors.index.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
    ]
    two = {f"transformer/diffusion_pytorch_model-0000{i}-of-00002.safetensors" for i in (1, 2)}
    docs = {
        "transformer/diffusion_pytorch_model.safetensors.index.json": {
            "weight_map": {f"w{i}": n.rsplit("/", 1)[1] for i, n in enumerate(sorted(two))}
        },
        "connectors/diffusion_pytorch_model.safetensors.index.json": {
            "weight_map": {"a": "diffusion_pytorch_model-00001-of-00001.safetensors"}
        },
        "vae/x.safetensors.index.json": {"weight_map": {}},  # an empty map drops nothing
        "model_index.json": {"_class_name": "P"},
    }
    kept = {n for n, _ in weights.indexed([(n, 1) for n in names], docs)}
    assert kept == set(names) - {
        *(f"transformer/diffusion_pytorch_model-0000{i}-of-00004.safetensors" for i in range(1, 5)),
        "connectors/diffusion_pytorch_model.safetensors",
    }
    assert weights.indexed([(n, 1) for n in names], {}) == [(n, 1) for n in names]


def test_cfg_parallel_splits_half_the_gpus():
    """enable_cfg_parallel: the two guidance branches each run on half of a replica's GPUs, so the user's Ulysses x
    ring makes half of them."""
    lay = wan22_render(engine_args={"enable_cfg_parallel": True, "ulysses_degree": 4}).sglang
    assert lay is not None and lay.split == (4, 1)
    with pytest.raises(GpuboxError, match=r"4 GPUs \(half of 8: CFG parallel\)"):
        wan22_render(engine_args={"enable_cfg_parallel": True, "ulysses_degree": 8})
    env = wan22_render(engine_args={"enable_cfg_parallel": True}).env
    assert '"--enable-cfg-parallel", "true"' in env["GPUBOX_SGLANG_ARGV"]


def test_an_sglang_selection_passes_eks_refusals():
    from gpubox.targets.prepare import DeployPrepared

    p = DeployPrepared(Selection("text-to-video", "sglang", "gpu", "r", "t"), None, None, {}, None, [], 0)  # pyrefly: ignore[bad-argument-type]
    preflight.refusals(CFG, p, gated=True, s3=True)
    with pytest.raises(GpuboxError, match="gated"):
        preflight.refusals(CFG, p, gated=True, s3=False)


def test_the_cli_lines_say_the_pod_runs_until_stop_not_rays_idle(gpubox_home):
    """The deploy and start lines (eks.view.EksView.idle_words) of an SGLang deployment: no Ray head, Serve proxy or idle tail."""
    from gpubox.targets.eks.view import EksView

    deployed()
    text = EksView.idle_words(DEP, "on")
    assert text == sglang.RUNS and "head" not in text and "Serve" not in text


TWO = dataclasses.replace(CFG, eks=EksConfig("ctx", NS, node_selector=P4D, nodes=2))


def test_two_nodes_render_a_headless_service_and_a_pod_a_node_on_efa():
    """[eks] nodes = 2 (human 2026-11-11): pod 0 meets the other ranks by its name in a headless Service; each pod asks
    its node's EFA and IPC_LOCK, and NCCL's EFA env, as the measured run had them."""
    m = manifests(TWO)
    lint(m)
    svc, d = m[-2], m[-1]
    assert [x["kind"] for x in m] == ["ConfigMap", "Service", "StatefulSet"]
    assert svc["spec"]["clusterIP"] == "None" and svc["spec"]["selector"] == {"gpubox/deployment": DEP}
    assert d["spec"]["replicas"] == 2 and d["spec"]["serviceName"] == NAME and render.nodes_of(d) == 2
    (c,) = pod(m)["containers"]
    row = hardware.row_for(P4D)
    assert row is not None and c["resources"]["limits"][render.EFA] == str(row.efa) == "4"
    assert c["securityContext"]["capabilities"] == {"drop": ["ALL"], "add": ["IPC_LOCK"]}
    env = {e["name"]: e["value"] for e in c["env"]}
    assert (
        env["GPUBOX_SGLANG_NODES"] == "2"
        and env["GPUBOX_SGLANG_DIST"] == f"{NAME}-{{head}}.{NAME}.{NS}.svc.cluster.local:5000"
    )
    assert render.SGLANG_EFA_ENV.items() <= env.items()
    assert render.scaled_to(render.scaled_to(d, 0), None)["spec"]["replicas"] == 2
    refused([*m[:-2], m[-1]], "headless Service")  # two nodes without the Service
    refused([*manifests()[:-1], svc, manifests()[-1]], "headless Service")  # one node with it
    bad = copy.deepcopy(m)
    bad[-2]["spec"]["selector"] = {"gpubox/deployment": "other"}
    refused(bad, "headless Service of the deployment's pods")


def test_above_one_node_a_gpubox_cluster_uses_the_deployments_own_efa_node_group():
    """Measured 2026-11-18: Auto Mode's Bottlerocket never configures the EFA interface, and Auto Mode pins no AZ, so
    above one node the pods go on this deployment's own AL2023 node group (efa_pool) instead of a Karpenter pool. That
    group carries the GPU pool's taints, so the tolerations are the one-node ones."""
    eks = EksConfig("ctx", NS, node_selector=P4D, nodes=2, gpubox_cluster=True)
    m = manifests(dataclasses.replace(TWO, eks=eks))
    lint(m, gpubox_cluster=True)
    selector = pod(m)["nodeSelector"]
    assert selector == {**render.AMD64, **P4D, efa.POOL_LABEL: DEP}  # the pool, not render.NODEPOOL
    assert render.NODEPOOL not in selector and sglang._pooled(m[-1])  # stop and start still lint it as pooled
    one = dataclasses.replace(eks, nodes=1)
    assert pod(m)["tolerations"] == pod(manifests(dataclasses.replace(CFG, eks=one)))["tolerations"]
    assert all(t in pod(m)["tolerations"] for t in (render.GPU_TOLERATION, render.pool_toleration("gpu")))
    assert {t["key"] for t in efa_pool.TAINTS} == {t["key"] for t in pod(m)["tolerations"]}  # nothing else lands there


def test_spread_runs_the_nodes_ulysses_in_a_node_and_the_ring_across():
    raw = (
        '["--num-gpus", "8", "--use-fsdp-inference", "true", "--performance-mode", "auto", "--served-model-name", "x"]'
    )
    flags = json.loads(sglang.spread(raw, 2, 8, None))
    got = dict(zip(flags[::2], flags[1::2], strict=True))
    assert got["--num-gpus"] == "16" and (got["--ulysses-degree"], got["--ring-degree"]) == ("8", "2")
    assert (got["--hsdp-shard-dim"], got["--hsdp-replicate-dim"]) == ("8", "2") and got["--served-model-name"] == "x"
    assert sglang.NODE_FLAGS.items() <= got.items()
    no_fsdp = dict(zip(*[iter(json.loads(sglang.spread('["--num-gpus", "8"]', 4, 8, (4, 2))))] * 2, strict=True))
    assert (no_fsdp["--ulysses-degree"], no_fsdp["--ring-degree"]) == ("4", "8") and "--hsdp-shard-dim" not in no_fsdp


@pytest.mark.parametrize(
    ("kw", "code"),
    [
        ({"video": False}, "eks-nodes-video-only"),
        ({"efa": 0}, "eks-nodes-need-efa"),
        ({"lay": sizing.SglangLayout(4, 2, None, False, True, "auto", "")}, "eks-nodes-layout"),
        ({"args": {"ulysses_degree": 4}}, "eks-nodes-layout"),
    ],
)
def test_nodes_refuse_what_the_measured_layout_cant_run(kw, code):
    lay = sizing.SglangLayout(8, 1, None, True, False, "auto", "")
    base = {"video": True, "efa": 4, "lay": lay, "args": {}}
    sglang.refuse_nodes(2, **base)  # pyrefly: ignore[bad-argument-type]
    with pytest.raises(GpuboxError) as e:
        sglang.refuse_nodes(2, **{**base, **kw})  # pyrefly: ignore[bad-argument-type]
    assert e.value.code == code


def test_a_split_over_nodes_is_refused_by_name_before_the_render_measures_one_node(gpubox_home):
    """A user's two-node split reaches the layout first, where a replica is one node, so the measured split over 2 p4d
    ([engine_args] ulysses_degree = 8 x ring_degree = 2) is refused as gpus-dont-split against a replica's 8 GPUs: a
    product they must not set, and a message that reads like a gpubox bug (it sent the montage session's human looking
    for one, 2026-11-17). `plan` asks refuse_layout_args before it renders, so the message names the rule they hit."""
    from gpubox.contracts.diffusion_layout import sglang_layout

    args = {"ulysses_degree": 8, "ring_degree": 2}
    size = sizing.DiffusionSize(20 * 10**9, 10 * 10**9, 24)
    row = hardware.row_for(P4D)  # the node's EC2 label, mapped to its catalog row the way the plan does
    assert row is not None
    with pytest.raises(GpuboxError) as render_err:
        sglang_layout(row.type, size, video=True, goal="balanced", gpus=None, raw_args=args)
    assert render_err.value.code == "gpus-dont-split" and "a replica's 8 GPUs" in render_err.value.cause
    with pytest.raises(GpuboxError) as e:
        sglang.refuse_layout_args(2, args)
    assert e.value.code == "eks-nodes-layout" and "ulysses_degree, ring_degree" in e.value.cause
    assert "Ulysses in a node, ring across them" in e.value.cause
    sglang.refuse_layout_args(1, args)  # on one node the split is the user's to set
    sglang.refuse_layout_args(2, {"model_variant": "Ref2VA"})  # not a layout key


def test_the_card_suggests_two_nodes_and_says_what_they_bill():
    """Opt-in only (human 2026-11-11): one node of a video model on an EFA type gets the suggestion with both measured
    numbers; above one node the card says EFA is in use and what bills, warns that a job over 30 minutes can be
    repaired away, and at 4 that decode is slow."""
    (one,) = sglang.nodes_lines(1, video=True, efa=4, split=None, gpus=8)
    assert "nodes = 2" in one["message"] and sglang.MEASURED in one["message"]
    assert sglang.nodes_lines(1, video=False, efa=4, split=None, gpus=8) == []
    assert sglang.nodes_lines(1, video=True, efa=0, split=None, gpus=8) == []
    assert len(sglang.nodes_lines(2, video=True, efa=4, split=None, gpus=8, made=True)) == 1  # its own node group
    two, repair = sglang.nodes_lines(2, video=True, efa=4, split=None, gpus=8)
    assert "EFA: in use" in two["message"] and "all 2 nodes bill" in two["message"] and "ring 2" in two["message"]
    # measured 2026-11-18: every p4d reports NetworkingReady False (an EFA-only interface takes no IP), and EKS
    # replaces such a node after 30 minutes; only the 20%-unhealthy brake has been saving the runs so far
    assert repair["code"] == "eks-sglang-node-repair" and "over 30 minutes" in repair["message"]
    assert "20% unhealthy" in repair["message"] and "PodDisruptionBudgets" in repair["message"]
    assert [x["code"] for x in sglang.nodes_lines(4, video=True, efa=4, split=None, gpus=8)][
        -1
    ] == "eks-sglang-slow-decode"


def test_every_rank_is_checked_for_efa_not_only_each_copys_head(gpubox_home):
    """2026-11-18: rank 0's log says rank 0 joined on EFA and nothing about the others, and the deadlock that day was
    exactly that shape (rank 0 spinning, rank 1 never in the job) while the check reported "ready, network=efa". So
    `network` reads every pod, and a rank with no NCCL network line at all is refused by name."""
    sts = manifests(TWO)[-1]
    assert sglang.heads(DEP, sts) == [f"pod/{NAME}-0"]  # one copy of 2 nodes: only its rank 0
    assert sglang.ranks(DEP, sts) == [f"pod/{NAME}-0", f"pod/{NAME}-1"]  # both ranks
    one = manifests()[-1]
    assert sglang.ranks(DEP, one) == sglang.heads(DEP, one) == [f"pod/{NAME}-0"]
    copies = copy.deepcopy(sts)  # [scale] max = 2: two copies of two nodes, every pod of both
    copies["metadata"]["annotations"][render.COPIES] = "2"
    assert sglang.ranks(DEP, copies) == [f"pod/{NAME}-{k}" for k in range(4)]
    assert sglang.heads(DEP, copies) == [f"pod/{NAME}-0", f"pod/{NAME}-2"]
    gone = sglang.efa_not_used(None, f"pod/{NAME}-1")
    assert f"{NAME}-1" in gone.cause and "never joined the job's communicator" in gone.cause
    assert "TCP sockets" in sglang.efa_not_used("socket", f"pod/{NAME}-1").cause
    assert sglang.efa_not_used("socket").cause.startswith("NCCL took TCP sockets")  # no pod named


def test_the_nccl_network_comes_from_its_init_lines():
    """EFA only when every communicator took libfabric and its provider is efa; any Socket line is TCP."""
    efa = "h3-0:143:143 [0] NCCL INFO NET/OFI Selected provider is efa, fabric is efa (found 4 nics)\n"
    ofi = "x [0] NCCL INFO Using network Libfabric\n"
    assert sglang.nccl_network(efa + ofi + ofi) == "efa"
    assert sglang.nccl_network(efa + ofi + "x [7] NCCL INFO Using network Socket\n") == "socket"
    assert sglang.nccl_network(ofi) == "socket"  # libfabric on another provider (tcp, shm)
    assert sglang.nccl_network("x [7] NCCL INFO Using network Socket\n") == "socket"
    assert sglang.nccl_network(efa + "Uvicorn running on http://127.0.0.1:30010\n") is None


def sts(replicas=2, updated=2, cur="r1", upd="r1"):
    return {
        "metadata": {"generation": 1},
        "spec": {"replicas": replicas},
        "status": {
            "observedGeneration": 1,
            "readyReplicas": replicas,
            "updatedReplicas": updated,
            "currentRevision": cur,
            "updateRevision": upd,
        },
    }


def test_old_revision_pods_count_as_a_change_and_not_ready():
    """A deploy killed between its apply and its pod delete (OnDelete) leaves old pods: the next plan updates and
    ready() waits for them to be replaced."""
    assert sglang.ready(sts()) and not sglang.stale(sts())
    assert sglang.stale(sts(updated=1)) and not sglang.ready(sts(updated=1))
    assert sglang.ready(sts(upd="r2"))  # OnDelete never moves currentRevision: every pod updated is ready
    m = manifests()
    live_d = {**copy.deepcopy(m[-1]), **sts(1, 0, "r1", "r2")}
    live_d["metadata"] = {**m[-1]["metadata"], "uid": "u", "generation": 1}
    live = {("configmap", m[0]["metadata"]["name"]): m[0], ("statefulset", NAME): live_d}
    assert [r["action"] for r in sglang.requests_for(m, live)] == ["none", "update"]


def test_a_changed_adapter_changes_the_spec_hash():
    """The adapter rides the code ConfigMap: its digest in the pod env restarts the pods when it changes."""
    import dataclasses as dc

    b = bundles.adapter_bundle()
    other = dc.replace(b, file_sha256=((b.file_sha256[0][0], "0" * 64), *b.file_sha256[1:]))
    kw = {"image": SGLANG, "copier": COPIER, "env": {}, "row": hardware.row_for(P4D), "gpus": 8, "fetch": FETCH}
    one, two = (render.sglang_statefulset(CFG, bundle=x, **kw) for x in (b, other))  # pyrefly: ignore[bad-argument-type]
    env = {e["name"]: e["value"] for e in pod([one])["containers"][0]["env"]}
    assert env[render.stamp.ENV] == render.bundle_digest(b)
    assert one["metadata"]["annotations"]["gpubox/spec-sha256"] != two["metadata"]["annotations"]["gpubox/spec-sha256"]


def test_one_node_after_two_deletes_the_headless_service():
    (r,) = sglang.gone_service(NAME, {"kind": "Service"}, False)
    assert (r["kind"], r["action"], r["api"]) == ("service", "delete", "kubectl:delete")
    assert sglang.gone_service(NAME, None, False) == [] and sglang.gone_service(NAME, {"kind": "Service"}, True) == []


def test_an_id_never_switches_engine_while_deployed(gpubox_home):
    deployed()
    st = Ledger(state.ledger_path(DEP)).replay()
    sglang.engine_changed(st, True)
    with pytest.raises(GpuboxError, match="runs SGLang's StatefulSet") as e:
        sglang.engine_changed(st, False)
    # the cheap route comes first: a new ID reuses the staged weights, a down restages them (2026-11-17, a person
    # paid an hour and a p4d pair to change [eks] nodes from 2 to 1)
    assert e.value.code == "engine-changed" and "new deployment ID first" in e.value.fix
    assert e.value.fix.index("new deployment ID") < e.value.fix.index("gpubox down first")
    led = Ledger(state.ledger_path(DEP))
    led.append("intent", resource_kind="rayservice", name=NAME)
    with pytest.raises(GpuboxError, match="runs a RayService"):
        sglang.engine_changed(led.replay(), True)


def test_a_rank_restart_is_a_failure_above_one_node():
    def p(name, n):
        return {"metadata": {"name": name}, "status": {"containerStatuses": [{"restartCount": n}]}}

    assert sglang.restarted([p("a-0", 3)], 1) is None  # one node heals itself
    assert sglang.restarted([p("a-0", 0), p("a-1", 3)], 1) is None  # so does each one-node copy
    assert sglang.restarted([p("a-0", 0), p("a-1", 0)], 2) is None
    e = sglang.restarted([p("a-0", 0), p("a-1", 1)], 2)
    assert e is not None and e.code == "rank-restarted" and "a-1" in e.cause and "gpubox start" in e.fix
    with pytest.raises(GpuboxError, match="restarted"):
        sglang._failed_or([p("a-0", 0), p("a-1", 2)], True, 2)


def test_the_restart_names_how_the_dead_run_ended():
    """2026-11-17: this error named the restart and not the reason, and `--previous` keeps only one container, so by
    the third restart the first reason is gone for good. A real hunt cost ~$70 of p4d time. The shapes here are that
    deployment's own: exit code 1 / reason Error is what a killed SGLang child leaves, since the adapter is pid 1."""
    real = {
        "metadata": {"name": "gpubox-a-1"},
        "status": {
            "containerStatuses": [
                {
                    "name": "sglang",
                    "restartCount": 6,
                    "lastState": {
                        "terminated": {"exitCode": 1, "reason": "Error", "finishedAt": "2026-11-17T21:17:57Z"}
                    },
                }
            ]
        },
    }
    e = sglang.restarted([real], 2)
    assert e is not None and "restarted 6 time(s) (Error, exit code 1)" in e.cause
    # the worst container decides, not the first one listed
    two = {
        "metadata": {"name": "gpubox-a-1"},
        "status": {
            "containerStatuses": [
                {"name": "quiet", "restartCount": 0, "lastState": {}},
                {
                    "name": "sglang",
                    "restartCount": 2,
                    "lastState": {"terminated": {"exitCode": 137, "reason": "OOMKilled"}},
                },
            ]
        },
    }
    assert "(OOMKilled, exit code 137)" in (sglang.restarted([two], 2) or GpuboxError("x", "y", "z", "w")).cause
    # no lastState at all (a first start that never ran): the restart still reports, with no invented reason
    bare = {"metadata": {"name": "gpubox-a-1"}, "status": {"containerStatuses": [{"restartCount": 1}]}}
    assert "restarted 1 time(s), and" in (sglang.restarted([bare], 2) or GpuboxError("x", "y", "z", "w")).cause


def test_a_start_of_a_running_deployment_still_finds_its_heads_to_smoke():
    """Traceback c0d3d96330f4 (2026-11-17), in a person's hands: `gpubox start` on a running nodes = 2 deployment
    crashed with internal-error StopIteration. lifecycle_plan gives such a start no request (there is nothing to
    apply), and _scale smokes a start anyway on purpose, so the lookup of the plan's StatefulSet request found an
    empty list. The heads now come from the plan when it has the request, and from the cluster when it does not."""
    from gpubox.targets.eks.kube import Kube

    body = next(m for m in manifests() if m["kind"] == "StatefulSet")
    sts = {"kind": sglang.KIND, "api": "kubectl:apply", "request": body}  # the plan's own key, lowercase
    never = Kube("no-such-context-gpubox-test", "gpubox-test")  # the request branch must not reach the cluster
    assert sglang.smoke_heads(never, {"deployment": DEP, "requests": [sts]}) == sglang.heads(DEP, body)
    # no request: it reads the deployed StatefulSet, so a bad context is a kubectl error, never StopIteration
    with pytest.raises(GpuboxError) as e:
        sglang.smoke_heads(never, {"deployment": DEP, "requests": []})
    assert e.value.cls == "preflight" and e.value.code != "internal-error"


def test_a_nodes_condition_is_context_and_never_a_gate():
    """Measured 2026-11-17, and it cost a gate that had to come straight back out: every p4d of a gpubox-made
    cluster reports NetworkingReady=False (InterfaceNotUp) while NCCL on those same nodes logs "Using network
    Libfabric" with GDRDMA and a cross-node job runs. An EFA-only interface takes no IP by design, so the node
    agent calls it down and RDMA works over it anyway. gpubox therefore reads the condition, reports it, and
    refuses nothing on it."""
    import inspect

    src = inspect.getsource(sglang)
    assert "def check_nodes_healthy" not in src  # the gate: it would refuse every multi-node GPU deploy here
    assert "node-not-ready" not in src
    pods = [{"metadata": {"name": "a-1"}, "spec": {"nodeName": "i-aaa"}}]
    node = {
        "metadata": {"name": "i-aaa"},
        "status": {"conditions": [{"type": "NetworkingReady", "status": "False", "reason": "InterfaceNotUp"}]},
    }
    err = GpuboxError("health", "rank-restarted", "pod a-1 restarted 6 time(s)", "gpubox stop, then gpubox start")
    got = sglang.with_node_health(err, pods, [node], "")
    assert "its node says NetworkingReady is False (InterfaceNotUp)" in got.cause  # said, not blamed
    assert "may be a red herring" in got.fix and "Using network Libfabric" in got.fix
    assert "Using network Socket" in got.fix  # the one signal that does tell a dead fabric from a working one


def test_an_unhealthy_node_under_the_rank_is_named_with_the_read_that_shows_it():
    """What the ranks' nodes say about themselves rides along with the failure, because no pod status can show it.
    It is said and never blamed: see test_a_nodes_condition_is_context_and_never_a_gate for the measurement that
    settled that. The account never reaches the text, not even the fix's own kubectl line."""
    pods = [{"metadata": {"name": "gpubox-a-1"}, "spec": {"nodeName": "i-0eb0"}}]
    node = {
        "metadata": {"name": "i-0eb0"},
        "status": {
            "conditions": [
                {"type": "Ready", "status": "True", "reason": "KubeletReady"},
                {"type": "AcceleratedHardwareReady", "status": "True", "reason": "NvidiaGPUIsReady"},
                {"type": "NetworkingReady", "status": "False", "reason": "InterfaceNotUp"},
            ]
        },
    }
    err = GpuboxError("health", "rank-restarted", "pod gpubox-a-1 restarted 6 time(s)", "gpubox stop, then start")
    got = sglang.with_node_health(err, pods, [node], "arn:aws:eks:us-east-1:123456789012:cluster/c")
    assert "its node says NetworkingReady is False (InterfaceNotUp)" in got.cause
    # the read is spelled with both flags: KUBECONFIG alone left a person's kubectl on localhost:8080
    assert "--kubeconfig" in got.fix and str(state.kubeconfig_path()) in got.fix
    assert "--context <arn>" in got.fix and "123456789012" not in got.fix  # never the account, even in a fix
    # Ready=True alone is not health, and a node that is fine adds nothing
    fine = {"metadata": {"name": "i-0eb0"}, "status": {"conditions": [{"type": "Ready", "status": "True"}]}}
    clean = GpuboxError("health", "rank-restarted", "pod gpubox-a-1 restarted 1 time(s)", "gpubox stop")
    assert sglang.with_node_health(clean, pods, [fine], "").cause == "pod gpubox-a-1 restarted 1 time(s)"
    assert sglang.unhealthy_node([node], {"other"}) == ""  # only the nodes the ranks are on
    assert sglang.node_health(None) == []  # no kube: the caller's error stands alone


def test_nodes_are_one_to_four(tmp_path):
    from gpubox import config

    text = config.dump_app(TWO)
    assert "nodes = 2" in text and "nodes =" not in config.dump_app(CFG)
    eks = config.load_app_bytes(text.encode(), tmp_path / "gpubox.toml").eks
    assert eks is not None and eks.nodes == 2
    for bad in ("nodes = 5", "nodes = true", "nodes = 0"):
        with pytest.raises(GpuboxError, match=r"eks\.nodes"):
            config.load_app_bytes(text.replace("nodes = 2", bad).encode(), tmp_path / "gpubox.toml")


COPIES = dataclasses.replace(CFG, preset="fixed", scale_max=2)


def test_copies_are_one_statefulset_of_copies_times_nodes_pods():
    """[scale] max copies (2026-11-11): one StatefulSet of copies x nodes pods, copy k's rank 0 at pod k x nodes; above
    one pod the headless Service names them (in-cluster callers pick a copy by it); start brings them all back."""
    m = manifests(COPIES)
    lint(m)
    d = m[-1]
    assert [x["kind"] for x in m] == ["ConfigMap", "Service", "StatefulSet"]
    assert d["spec"]["replicas"] == 2 and d["metadata"]["annotations"][render.COPIES] == "2"
    assert render.scaled_to(render.scaled_to(d, 0), None)["spec"]["replicas"] == 2
    assert sglang.heads(DEP, d) == [f"pod/{NAME}-0", f"pod/{NAME}-1"] and sglang.heads(DEP, None) == [f"pod/{NAME}-0"]
    big = manifests(dataclasses.replace(TWO, preset="fixed", scale_max=2))
    lint(big)
    assert big[-1]["spec"]["replicas"] == 4 and sglang.heads(DEP, big[-1]) == [f"pod/{NAME}-0", f"pod/{NAME}-2"]
    refused([*m[:-2], m[-1]], "headless Service")  # two copies without the Service
    bad = copy.deepcopy(m)
    bad[-1]["spec"]["replicas"] = 3
    refused(bad, "copies")
    live = {**d, "status": {"replicas": 2, "readyReplicas": 1}}
    assert sglang.workers(live) == (2, 1) and sglang.workers({**big[-1], "status": {"readyReplicas": 4}}) == (2, 2)
    line = sglang.copies_line(2, 1)
    assert "2 copies" in line["message"] and "all 2 nodes bill" in line["message"]
    assert sglang.gone_service(NAME, {"kind": "Service"}, render.sglang_headless(COPIES)) == []


def test_tries_send_a_new_job_to_a_free_copy_and_a_jobs_calls_to_its_copy():
    """A submit asks each copy for a free replica first (queue false, the adapter's atomic check), then for a queue
    place; a job's other calls go to the copy whose status knows it; one copy or no JSON object: copy 0 alone."""
    heads = ["pod/a-0", "pod/a-1", "pod/a-2"]
    asked: list[tuple[str, dict]] = []

    def ask(h: str, op: dict) -> int:
        asked.append((h, op))
        return {"pod/a-0": 404, "pod/a-1": 0, "pod/a-2": 200}[h]

    sub = sglang.tries({"op": "submit", "prompt": "x"}, heads, ask)
    assert sub == [(h, {"queue": False}) for h in heads] + [(h, {}) for h in heads] and asked == []
    assert sglang.tries({"op": "status", "id": "j"}, heads, ask) == [("pod/a-2", {})]
    assert asked[0] == ("pod/a-0", {"op": "status", "id": "j"})
    assert sglang.tries({"op": "fetch", "id": "j"}, heads[:2], ask) == [("pod/a-1", {})]  # can't answer: not "gone"
    assert sglang.tries({"op": "delete", "id": "j"}, heads[:1] * 2, ask) == [("pod/a-0", {})]  # gone everywhere
    for doc in ({"op": "ping"}, None, [1]):
        assert sglang.tries(doc, heads, ask) == [("pod/a-0", {})]
    assert sglang.tries({"op": "submit"}, heads[:1], ask) == [("pod/a-0", {})]


def test_configmap_mode_records_the_fetched_files_for_the_card():
    r = sglang.weights_record(NAME, [("model_index.json", 10), ("transformer/config.json", 20)])
    assert (r["kind"], r["action"], r["api"]) == ("weights", "none", "none")
    assert r["request"] == {
        "Files": ["model_index.json", "transformer/config.json"],
        "Sizes": {"model_index.json": 10, "transformer/config.json": 20},
    }


def test_a_failed_step_after_the_apply_says_the_pods_still_bill_once():
    add = sglang.still_runs(DEP)
    err = add(add(GpuboxError("health", "timeout", "the pods didn't run", "kubectl describe the pods")))
    assert err.cause.count("their nodes bill") == 1 and f"gpubox down -d {DEP}" in err.cause


def test_one_node_has_no_nccl_to_check_and_tcp_is_efa_not_used():
    sts = next(x for x in manifests() if x["kind"] == "StatefulSet")
    one = copy.deepcopy(sts)
    one["metadata"]["annotations"][render.NODES] = "1"
    plan = {"deployment": DEP, "requests": [{"kind": "statefulset", "api": "kubectl:apply", "request": one}]}
    assert sglang.network(Kube("ctx", NS), plan) == {}  # returns before any kubectl call
    assert sglang.efa_not_used("tcp").code == "efa-not-used"


def test_a_node_with_no_gpu_is_gpu_unknown_before_the_render():
    from gpubox.config import UserConfig
    from gpubox.targets.base import PlanContext

    cpu = dataclasses.replace(CFG, eks=EksConfig("ctx", NS, node_selector={hardware.INSTANCE_LABEL: "m5.xlarge"}))
    ctx = PlanContext(command="deploy", app=cpu, user=UserConfig(), region=None, detection=None)
    with pytest.raises(GpuboxError) as e:
        sglang.rendered(ctx, None)  # pyrefly: ignore  # the row refuses first, so no prepared deploy is read
    assert e.value.code == "gpu-unknown"
