"""The EKS consent card's lines (pure): the idle, wake, start and redeploy lines and the GPU, fill, spot,
EFA, tracing and ingress notes a plan shows, from the RayService request it renders or replays."""

from __future__ import annotations

from typing import TYPE_CHECKING

import yaml

from gpubox import config
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.targets.cluster import spec as cluster_spec
from gpubox.targets.eks import hardware, render
from gpubox.targets.eks.rayservice_view import RayServiceView

if TYPE_CHECKING:
    from gpubox.config import AppConfig


def _own(rs: dict) -> list[tuple[str, dict]]:
    """Each scaled deployment's (name, autoscaling_config) when they have their own bounds (pure; F1, render.summed),
    else []."""
    doc = yaml.safe_load(rs["spec"]["serveConfigV2"])
    deps = [
        (str(d["name"]), d["autoscaling_config"])
        for a in doc["applications"]
        for d in a.get("deployments") or []
        if "autoscaling_config" in d  # not an SGLang app's Ops, one fixed replica on the head
    ]
    return deps if render.summed([c.get("max_replicas") for _, c in deps], RayServiceView(rs).max_workers) else []


def idle_tail(rs: dict | None = None) -> dict:
    """The plan's idle_tail for the RayService request `rs` (None: the defaults): Serve's downscale_to_zero_delay_s
    ([scale] idle_after) plus the autoscaler's idle timeout; when the node goes is the node pool's."""
    zero = RayServiceView(rs).scale.get("downscale_to_zero_delay_s", render.IDLE_DELAY_S)
    return {"to_zero_copies_s": zero + render.AUTOSCALER_IDLE_S, "to_zero_instances_s": None}


def idle_min(rs: dict | None = None) -> int:
    return idle_tail(rs)["to_zero_copies_s"] // 60


def idle_card(idle: str, rs: dict | None = None) -> dict:
    """The idle line for the RayService request `rs` (pure; None: the defaults): on, the tail; off, the workers its
    [scale] min keeps up (no node count: fill-the-node packs several on one)."""
    if rs and _own(rs):  # F1: the deployments' own min_replicas decide it, whatever gpubox.toml's idle says
        idle = RayServiceView(rs).idle or idle
    if idle == "mixed" and rs:
        zero = ", ".join(shown(n) for n, c in _own(rs) if c["min_replicas"] == 0) or "none"
        kept = ", ".join(f"{shown(n)} {c['min_replicas']}" for n, c in _own(rs) if c["min_replicas"])
        return {
            "code": "eks-idle-mixed",
            "message": f"app/config.yaml's own min_replicas keep replicas up ({kept}), "
            f"so the workers they run on and the head never idle; the other deployments ({zero}) scale to zero "
            f"after {idle_min(rs)} idle minutes; gpubox idle on takes every deployment to zero",
        }
    if idle == "off":
        own = _own(rs) if rs else []
        low = sum(c["min_replicas"] for _, c in own) or RayServiceView(rs).scale.get("min_replicas", 1) * (
            RayServiceView(rs).copy_nodes if rs else 1
        )
        # own floors: a deployment without max_replicas_per_node may share a worker (the real EKS rerun ran 3 on 2)
        kept = "one worker" if low == 1 else f"up to {low} workers" if own else f"{low} workers"
        return {"code": "eks-warm", "message": f"{kept} and the head stay up until gpubox idle on, stop or down"}
    return for_copy(_idle_on(rs), rs)


def _idle_on(rs: dict | None) -> dict:
    zero = RayServiceView(rs).scale.get("downscale_to_zero_delay_s", render.IDLE_DELAY_S)
    head = (
        _ray(rs["spec"]["rayClusterConfig"]["headGroupSpec"])
        if rs
        else {"cpu": render.HEAD_CPU, "memory": render.HEAD_MEMORY}
    )
    return {
        "code": "eks-idle",
        "message": f"workers scale to zero after {idle_min(rs)} idle minutes "
        f"(Serve's {zero} s plus the autoscaler's {render.AUTOSCALER_IDLE_S} s, then your node "
        "pool's consolidateAfter), if app/config.yaml lists every Serve deployment: one it doesn't list keeps a "
        f"replica, and its worker never idles; the head ({head['cpu']} CPU, "
        f"{head['memory']}, plus the autoscaler's {render.AUTOSCALER['cpu']}, "
        f"{render.AUTOSCALER['memory']}) stays up until gpubox stop or down; at zero, a call from any pod in the "
        "cluster brings one worker back, and its node bills: Serve wakes on every call its proxy gets",
    }


def for_copy(card: dict, rs: dict | None) -> dict:
    """`card` with its "one worker" made the copy's workers when one copy spans several nodes (pure;
    RayServiceView.copy_nodes): a wake brings them all."""
    n = RayServiceView(rs).copy_nodes if rs else 1
    return (
        card
        if n == 1
        else {**card, "message": card["message"].replace("one worker", f"one copy's {n} workers, a node each,")}
    )


IDLE = {"on": idle_card("on"), "off": idle_card("off")}  # the defaults' words, for the CLI's one-line results


ONE_WORKER = {"code": "eks-one-worker", "message": "one worker at most; [scale] max lets Serve add workers under load"}


# Ruling 27: Serve's delay plus the autoscaler's; when the node goes is the node pool's (unknown to gpubox)
# A gpubox-made cluster whose stack names no GCS cache (made before M4g, or unreadable): Ray runs without GCS FT
GCS_OFF = {
    "code": "gcs-off",
    "message": "this gpubox cluster's stack has no GCS cache (made before it, or the stack "
    "can't be read), so a Ray head restart takes the app down until it is back; a cluster made by this gpubox has one",
}


# Ruling 37's exposure, in one plain line on every EKS card: no NetworkPolicy, in-cluster is trusted
EXPOSURE = (
    "Any pod in the cluster can reach the Ray head and run a Ray job that reads what the worker's identity can "
    "read (in S3 mode, this deployment's own prefix in the gpubox bucket, bundles/eks/<id>/, and its model's pinned "
    "revision as staged, nothing else of gpubox's)"
)


IN_CLUSTER = {"code": "eks-in-cluster-callers", "message": EXPOSURE}


# wake = "traffic" (gpubox.toml) adds one waker to the in-cluster calls eks-idle names: gpubox invoke (M4b ruling 29)
WAKE_TRAFFIC = {
    "code": "eks-wake-traffic",
    "message": "wake = traffic: gpubox invoke at zero sends its call too, which "
    "brings a worker back, and its node bills; approving this plan approves those wakes",
}


STOP = {
    "code": "eks-stop",
    "message": "removes the head and every worker (the node pool may then release their "
    "nodes); keeps the code ConfigMap; gpubox start brings it back, a cold start of minutes",
}


ALREADY_STOPPED = {
    "code": "already-stopped",
    "message": "nothing to stop: a gpubox stop removed the RayService already; gpubox start brings it back",
}


START = {
    "code": "eks-start",
    "message": "creates the RayService again from the deployed plan: the head and one worker "
    "start (a cold start; a new node pulls the image)",
}


def start_wakes(rs: dict | None = None) -> dict:
    return for_copy(_start_wakes(rs), rs)


def _start_wakes(rs: dict | None) -> dict:
    return {
        "code": "eks-start-wakes",
        "message": "sends the smoke, which wakes one worker; it scales to zero again "
        f"after {idle_min(rs)} idle minutes",
    }


# What a redeploy's card says it does (M4b rulings 30 and 31)
UNCHANGED = {
    "code": "eks-unchanged",
    "message": "nothing to change: the deploy applies nothing and sends its smoke, "
    "which at zero wakes one worker (on GPU, a GPU node)",
}


IN_PLACE = {
    "code": "eks-in-place",
    "message": "in place: Serve restarts the replicas; the pods and nodes stay; a "
    "deployment at zero wakes one worker (on GPU, a GPU node)",
}


def new_cluster(worker: dict, head: dict | None = None) -> dict:
    """The NewCluster card line for a worker and a head of these resources (render.worker_resources' form; no head:
    render.HEAD_CPU's)."""
    req = worker["requests"]
    h = (head or {}).get("requests") or {"cpu": render.HEAD_CPU, "memory": render.HEAD_MEMORY}
    gpus = f", {req[render.GPU]} GPU" if render.GPU in req else ""
    return {
        "code": "eks-new-cluster",
        "message": f"KubeRay builds a second RayCluster (head {h['cpu']}/"
        f"{h['memory']}, autoscaler {render.AUTOSCALER['cpu']}/{render.AUTOSCALER['memory']}, one worker "
        f"{req['cpu']}/{req['memory']}{gpus}) beside the running one, and switches to it once it serves; the "
        "namespace and the cluster need room for both",
    }


NEW_CLUSTER = new_cluster(render.worker_resources(None, 0))


# Ruling 32: a RayService rendered before this gpubox lacks the log env, and the env is in its pod template
LOG_ENV = {
    "code": "eks-log-env",
    "message": "this gpubox sets RAY_LOG_TO_STDERR=1 and a daily "
    "RAY_event_stats_print_interval_ms on the Ray containers so that gpubox logs shows the replicas' prints "
    "(Ray's own records stay in kubectl logs); that changes the pod template, so this redeploy builds a new "
    "cluster",
}


SHOWN_PATHS = 5


def logs_to_stderr(rs: dict) -> bool:
    """Whether a RayService's head container sets render.LOG_ENV as this gpubox renders it (pure; ruling 32)."""
    head = ((rs.get("spec") or {}).get("rayClusterConfig") or {}).get("headGroupSpec") or {}
    containers = ((head.get("template") or {}).get("spec") or {}).get("containers") or []
    return any(
        render.LOG_ENV.items() <= {e.get("name"): e.get("value") for e in c.get("env") or []}.items()
        for c in containers
    )


def _ray(group: dict) -> dict:
    return group["template"]["spec"]["containers"][0]["resources"]["requests"]


def replicas(rs: dict) -> dict:
    """[scale] max's card line past one (pure, from the rendered RayService `rs`): Serve's target and delays, what
    the workers bill, and the head's size for that many (render.head_size)."""
    cluster = rs["spec"]["rayClusterConfig"]
    worker, head = _ray(cluster["workerGroupSpecs"][0]), _ray(cluster["headGroupSpec"])
    c, pp = RayServiceView(rs).scale, RayServiceView(rs).copy_nodes
    most = RayServiceView(rs).max_workers // pp
    each = "workers" if pp == 1 else f"groups of {pp} workers"
    up, down = (
        config.format_duration(c.get(k, d))
        for k, d in (("upscale_delay_s", render.UPSCALE_DELAY_S), ("downscale_delay_s", render.DOWNSCALE_DELAY_S))
    )
    gpus = f", {worker[render.GPU]} GPU" if render.GPU in worker else ""
    own = _own(rs)
    low = sum(o["min_replicas"] for _, o in own) if own else c["min_replicas"]
    bounds = "; ".join(
        f"{shown(n)} {o['min_replicas']} to {o['max_replicas']} replicas at {o['target_ongoing_requests']}"
        for n, o in own
    )
    target = f"each deployment's own target ({bounds})" if own else c["target_ongoing_requests"]
    t = RayServiceView(rs).worker_type
    k = render.per_node({hardware.INSTANCE_LABEL: t} if t else {}, int(worker.get(render.GPU, 0)))[0]
    n = -(-most * pp // k)
    nodes = "each worker runs on a node of its own" if k == 1 else f"{k} workers fit one {t} node"
    return {
        "code": "eks-replicas",
        "message": f"{low} to {most} {each}, one Serve replica on each: "
        f"Serve adds a replica once calls in flight stay above {target} per replica for "
        f"{up}, and removes one after {down} below it; {nodes}, which bills while "
        f"it runs, so {n} node{'s' if n > 1 else ''} at most is the cost cap (the worker asks {worker['cpu']} CPU, "
        f"{worker['memory']}{gpus}; the cluster's node price); the head asks {head['cpu']} CPU, {head['memory']} "
        "for this many workers",
    }


def card(idle: str, wake: str | None, rs: dict | None = None) -> list[dict]:
    """The warnings every EKS deploy and idle card starts with: the idle, the workers (one at most, or replicas' line
    for the RayService request `rs`), the in-cluster callers, and a traffic wake's consent."""
    # past one, llm_render's eks-pipeline-parallel says what a copy spans
    pp = RayServiceView(rs).copy_nodes if rs else 1
    workers = [replicas(rs)] if rs and RayServiceView(rs).max_workers > pp else [ONE_WORKER] if pp == 1 else []
    return [idle_card(idle, rs), *workers, IN_CLUSTER, *([WAKE_TRAFFIC] if wake == "traffic" else [])]


def fill_lines(cfg: AppConfig, rs: dict) -> list[dict]:
    """Fill the node on EKS (pure; 2026-11-02) for a worker [eks] node_selector pins to one GPU type: eks-fill when
    render.filled raised gpubox's own ceiling to the node's copies, instance-billed-whole when GPUs no whole copy can
    use sit idle on it."""
    gpus, t = RayServiceView(rs).worker_gpus, (cfg.eks.node_selector if cfg.eks else {}).get(hardware.INSTANCE_LABEL)
    k, count = render.per_node({hardware.INSTANCE_LABEL: t} if t else {}, gpus)
    out, most = [], RayServiceView(rs).max_workers // RayServiceView(rs).copy_nodes
    if k > 1 and most > config.bounds(cfg)[1] and render.filled(cfg, gpus) is not cfg:
        out.append(
            {
                "code": "eks-fill",
                "message": f"{t} bills whole, its {count} GPUs, so with no [scale] max Serve "
                f"starts all {k} copies ({gpus} GPU each) on it, a worker each, then scales them by load down to "
                f"[scale] min {RayServiceView(rs).scale.get('min_replicas', 0)}; set [scale] max to change that",
            }
        )
    if idle := count - k * gpus:
        what = f"up to {k} copies of {gpus} GPUs fit it" if k > 1 else f"a copy asks {gpus} of its {count} GPUs"
        out.append(
            {
                "code": "instance-billed-whole",
                "message": f"{t} is billed whole while a worker runs on it: "
                f"{what}, and the other {idle} sit idle and are billed too",
            }
        )
    return out


def head_small(eks: config.EksConfig | None, workers: int, *, llm: bool) -> dict | None:
    """eks-head-small (pure): [eks] head_cpu or head_memory below the size gpubox computes for `workers`, and why
    that size; a warning, never a refusal. None when neither is below."""
    cpu, mem = render.head_size(workers, llm=llm)
    low_cpu = bool(eks and eks.head_cpu and config.cpu_cores(eks.head_cpu) < config.cpu_cores(cpu))
    low_mem = bool(eks and eks.head_memory and config.memory_gib(eks.head_memory) < config.memory_gib(mem))
    if not eks or not (low_cpu or low_mem):
        return None
    low = [
        *([f'head_cpu = "{eks.head_cpu}" (computed {cpu})'] if low_cpu else []),
        *([f'head_memory = "{eks.head_memory}" (computed {mem})'] if low_mem else []),
    ]
    why = (
        f"an LLM's head runs the ~7 GB Ray LLM image, and on an 8 or 16 GB node the image's page cache evicts the "
        f"head's own files (GCS timeouts, the head dead in minutes; 2026-10-29 and 2026-11-02), so it asks {cpu} CPU "
        f"and {mem}"
        if llm
        else f"that is the head's step for up to {workers} workers ([scale] max): it runs GCS, "
        "the Serve controller and the autoscaler's view of every worker"
    )
    return {
        "code": "eks-head-small",
        "message": f"[eks] {' and '.join(low)} is below the head's computed size: {why}; gpubox asks what you set",
    }


def spot_note(spot: bool, pooled: bool) -> dict | None:
    """[eks] spot's card line (pure): `pooled`, the worker sits on a gpubox cluster's pools, so it goes on the mixed
    one; elsewhere the cluster's own pools place it and spot does nothing. None when spot is off."""
    if not spot:
        return None
    if pooled:
        return {
            "code": "eks-spot",
            "message": "[eks] spot: the worker runs on spot or on-demand nodes "
            f"({cluster_spec.CPU_MIXED} or {cluster_spec.GPU_MIXED}), billed up to the on-demand rate; AWS may "
            "reclaim a spot node on 2 minutes' notice, and the worker restarts on another; the head stays on "
            "on-demand",
        }
    return {
        "code": "spot-unused",
        "message": "[eks] spot places workers only on a gpubox cluster's pools; on this "
        "cluster (or a HyperPod group) the cluster's own pools decide, so it does nothing here",
    }


def _weights_source(rs: dict | None) -> str | None:
    """The S3 copy's source in a RayService's worker (pure): FETCHER's s3:// path, or None (no copy, no RayService)."""
    groups = (((rs or {}).get("spec") or {}).get("rayClusterConfig") or {}).get("workerGroupSpecs") or [{}]
    inits = ((groups[0].get("template") or {}).get("spec") or {}).get("initContainers") or []
    return next((str(c["command"][-2]) for c in inits if c.get("name") == render.FETCHER and c.get("command")), None)


def weights_moved(live: dict | None, rs: dict) -> dict | None:
    """S3 mode's card line when a redeploy's worker copies weights from elsewhere than the live one's (pure; human
    2026-10-30): a new revision, or a deployment from before the role read the staged weights. Its role reads one
    pinned revision, so its admin re-applies the policy first. None for a first deploy or the same source."""
    old, new = _weights_source(live), _weights_source(rs)
    if live is None or new is None or old == new:
        return None
    return {
        "code": "pod-identity-policy",
        "message": f"the worker now copies {new}, which this deployment's Pod "
        "Identity role reads only once its policy names that revision: before approving, an admin runs again the "
        "put-role-policy line gpubox bootstrap print --eks prints, else the worker fails weights-fetch-failed",
    }


def efa_line(efa: int, hyperpod: bool) -> dict:
    """[eks] efa's card line (pure; human 2026-10-30: an option, though serving measured no gain), or its refusal: the
    worker's type has no EFA (`efa` 0: a CPU worker, a type without, no node_selector type), or the worker is on a
    HyperPod group (not tested there)."""
    if hyperpod:
        raise GpuboxError(
            "preflight", "efa-not-on-hyperpod", "[eks] efa isn't tested on a HyperPod group yet", "remove [eks] efa"
        )
    if not efa:
        raise GpuboxError(
            "preflight",
            "efa-not-on-type",
            "[eks] efa needs a GPU worker on a type with EFA, set by [eks."
            'node_selector] "node.kubernetes.io/instance-type" (p4d.24xlarge has 4, p5.48xlarge 32)',
            "pick a type with EFA, or remove [eks] efa",
        )
    return {
        "code": "eks-efa",
        "message": f"[eks] efa: each worker asks the node's {efa} EFA devices for NCCL between "
        "nodes; EFA bills nothing extra. A gpubox cluster's Auto Mode gives them; another cluster needs AWS's EFA "
        "device plugin, else the worker stays Pending. Measured on p4d: no gain for serving (decode's messages are "
        "small, so latency, not bandwidth, bounds them); it helps large transfers, such as training's",
    }


def tracing_note(tracing: bool, gpubox_cluster: bool) -> dict | None:
    """[eks] tracing's card line (pure): on a gpubox cluster its CloudWatch add-on acts on the annotation; elsewhere
    only if the cluster runs that add-on. None when tracing is off."""
    if not tracing:
        return None
    if gpubox_cluster:
        return {
            "code": "eks-tracing",
            "message": "[eks] tracing (on by default): the cluster's CloudWatch add-on "
            "injects AWS's OpenTelemetry SDK into the head and the worker, one Application Signals service named "
            f"for the deployment; {cluster_spec.TRACING_BILLS}; tracing = false in [eks] turns it off",
        }
    return {
        "code": "eks-tracing-addon",
        "message": "[eks] tracing (on by default) asks the CloudWatch Observability "
        "add-on to inject AWS's OpenTelemetry SDK into the head and the worker; on a cluster without that add-on "
        "the annotation does nothing (gpubox cluster create installs it); where it runs, "
        f"{cluster_spec.TRACING_BILLS}; tracing = false in [eks] turns it off",
    }


def ingress_note(per_copy: float, rs: dict) -> dict | None:
    """[eks] ingress_per_copy's card line (pure): the most OpenAiIngress replicas the LLM's RayService `rs` scales to,
    what they take, and that a change restarts every copy. None at the default."""
    if per_copy == render.INGRESS_PER_COPY:
        return None
    app = yaml.safe_load(rs["spec"]["serveConfigV2"])["applications"][0]
    most = app["args"]["ingress_deployment_config"]["autoscaling_config"]["max_replicas"]
    return {
        "code": "eks-ingress",
        "message": f"[eks] ingress_per_copy {per_copy:g} (default {render.INGRESS_PER_COPY}): up to {most} "
        f"OpenAiIngress replicas, {render.INGRESS_CPUS} CPU each on the GPU nodes and no GPU; a change of it changes "
        "the app's Serve arguments, so Serve restarts every model copy",
    }
