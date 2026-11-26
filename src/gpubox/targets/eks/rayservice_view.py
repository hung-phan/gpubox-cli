"""A RayService read without writing (pure): a plan's request or a live object, what status, idle, the card and the
deploy's waits read from it."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import yaml

from gpubox.serve_runtime import stamp
from gpubox.targets.eks.hardware import INSTANCE_LABEL
from gpubox.targets.eks.kube import K8sObject
from gpubox.targets.eks.render import GPU, HEALTH_AFFINITY, JOBS_IMPORT, PP_MAX, autoscaling_configs


@dataclass(frozen=True)
class RayServiceView:
    """`raw`: a RayService (its request or the live object); None reads as no object where a reader allows it."""

    raw: dict | None

    @cached_property
    def serve_doc(self):
        """serveConfigV2, parsed (None for none); a YAMLError propagates, but `idle` catches it."""
        return yaml.safe_load(((self.raw or {}).get("spec") or {}).get("serveConfigV2") or "")

    @property
    def _worker_pod(self) -> dict:
        groups = self.raw["spec"]["rayClusterConfig"].get("workerGroupSpecs") or [{}]  # pyrefly: ignore[unsupported-operation]  None raises TypeError
        return (groups[0].get("template") or {}).get("spec") or {}

    @property
    def worker_gpus(self) -> int:
        """The GPUs the worker pod's containers ask (an SGLang worker's: its sglang container's): what the HyperPod
        card and receipt count."""
        cs = self._worker_pod.get("containers") or []
        return sum(int(((c.get("resources") or {}).get("requests") or {}).get(GPU, 0)) for c in cs)

    @property
    def jobs(self) -> bool:
        """Whether it serves SGLang's jobs on Ray Serve (render.JOBS_IMPORT): a job is one call held open."""
        apps = (self.serve_doc or {}).get("applications") or []
        return any(isinstance(a, dict) and a.get("import_path") == JOBS_IMPORT for a in apps)

    @property
    def max_workers(self) -> int:
        """The most workers the worker group runs: [scale] max as rendered, 1 without one."""
        groups = self.raw["spec"]["rayClusterConfig"].get("workerGroupSpecs") or [{}]  # pyrefly: ignore[unsupported-operation]  None raises TypeError
        return int(groups[0].get("maxReplicas") or 1)

    @property
    def copy_nodes(self) -> int:
        """The workers one Serve replica spans: an LLM's pipeline_parallel_size, one stage a worker; else 1."""
        apps = (self.serve_doc or {}).get("applications") or []
        configs = [c for a in apps for c in (a.get("args") or {}).get("llm_configs") or []]
        pp = (configs[0].get("engine_kwargs") or {}).get("pipeline_parallel_size") if configs else None
        return pp if type(pp) is int and 1 <= pp <= PP_MAX else 1

    @property
    def worker_type(self) -> str | None:
        """The instance type the worker selects: the HyperPod group `gpubox status` reports."""
        return (self._worker_pod.get("nodeSelector") or {}).get(INSTANCE_LABEL)

    @property
    def scale(self) -> dict:
        """The first gpubox-scaled autoscaling_config ([scale] renders one for all, and its delays for a deployment
        with its own bounds too), or {}."""
        if not self.raw:
            return {}
        return next(iter(autoscaling_configs(self.serve_doc)), {})

    @property
    def idle(self) -> str | None:
        """The idle it runs with: "on" when the Serve deployments gpubox scales (an LLM's llm_configs too) go to zero,
        "off" when they keep one, "mixed" when some keep one (F1: a deployment's own min_replicas); None with none of
        them (a deployment from before M4b) or a serveConfigV2 that isn't YAML."""
        try:
            doc = self.serve_doc
        except yaml.YAMLError:
            return None
        mins = {c.get("min_replicas") for c in autoscaling_configs(doc)}
        if not mins or not all(type(m) is int and m >= 0 for m in mins):
            return None
        return "on" if mins == {0} else "off" if 0 not in mins else "mixed"

    @property
    def on_hyperpod(self) -> bool:
        """Whether its pod templates carry HyperPod's node-health affinity, exactly (ruling 43)."""
        c = ((self.raw or {}).get("spec") or {}).get("rayClusterConfig") or {}
        groups = [c.get("headGroupSpec") or {}, *(c.get("workerGroupSpecs") or [])]
        return any(((g.get("template") or {}).get("spec") or {}).get("affinity") == HEALTH_AFFINITY for g in groups)

    @property
    def target_cluster(self) -> str | None:
        """The RayCluster a deploy waits on (ruling 31): the pending one KubeRay builds, else the active one."""
        st = (self.raw or {}).get("status") or {}
        pending, active = st.get("pendingServiceStatus") or {}, st.get("activeServiceStatus") or {}
        return pending.get("rayClusterName") or active.get("rayClusterName")

    @property
    def reconciled(self) -> bool:
        """Whether KubeRay has seen its generation."""
        rs = self.raw
        return rs is not None and (rs.get("status") or {}).get("observedGeneration") == K8sObject(rs).meta.get(
            "generation"
        )

    @property
    def served_bundles(self) -> set[str]:
        """The GPUBOX_BUNDLE digests serveConfigV2 gives its applications: none for an LLM (it ships no code) or no
        object."""
        envs = (
            ((a.get("runtime_env") or {}).get("env_vars") or {})
            for a in (self.serve_doc or {}).get("applications") or []
        )
        return {str(e[stamp.ENV]) for e in envs if e.get(stamp.ENV)}
