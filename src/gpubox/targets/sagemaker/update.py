"""An update of a serving deployment: in place (update-rolling) or by recreating its inference component, and the
measured minutes plan and consent show for it."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from gpubox import instances
from gpubox.escape import shown
from gpubox.targets.sagemaker import (
    render,
)
from gpubox.targets.sagemaker.aws import (
    ROLLING_MIN_VERSION,
    version_tuple,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


MEASURED_ON = {
    "cpu": "ml.c6i.xlarge",
    "gpu": "ml.g6.xlarge",
}  # the types the tails, cold starts and downtimes were run on


UPDATE_DOWN_ON = {("sglang", "gpu"): "ml.p4d.24xlarge"}  # downtimes run on another type than MEASURED_ON's


def carried(instance: str | None, accelerator: str, on: str | None = None) -> str:
    """ " (an estimate, carried over from <type>)" for a type the measured numbers weren't run on (`on`, else
    MEASURED_ON's), else ""."""
    on = on or MEASURED_ON[accelerator]
    return "" if instance in {None, on} else f" (an estimate, carried over from {on})"


# Minutes, measured: a cold start (an alarm wake from 0 instances: M0 (b) CPU 6.1-7 min, M0 (j) GPU 14.7 min) and an
# update's downtime, which is one whole IC start (an update recreates the IC; Task 10 review I4), by engine and
# accelerator: vLLM the v2.7 T2's swaps on ml.g6.xlarge, median 704.2 s from the deploy's start to the smoke's 200
# (docs/spikes/te/vllm-update.json; M0 (j)'s IC start alone was 381.4 s), TEI CUDA spike V 290.1 s (v.json c.ic_s), Ray CPU M0 (a)
# 198.5 s, Ray CUDA M0 (e) 198.4 s. TEI on CPU has no measured IC start (M0 (g)'s 41 s was a warm copy's): TEI CUDA's
# figure stands in, said as an estimate, until Task 12 or 13 records one. vLLM on Graviton has none either: vLLM's GPU
# figure stands in, said as an estimate.
COLD_START_MIN = {"cpu": 10, "gpu": 15}  # 5-minute marks, up: per family, never under its update downtime


# A deploy's weights phases, measured once on the first real deploy (2026-10-23, about 144 GB): stage-weights (Hub ->
# this machine -> S3, so the staging machine's own link) 29.4 min, about 82 MB/s; bundle (S3's server-side copy into
# the model's own prefix, model_dir) 5.9 min, about 400 MB/s. availability adds their minutes to the start (an
# estimate); a reused staged prefix or model prefix adds none.
STAGE_BYTES_PER_S = 82 * 10**6


COPY_BYTES_PER_S = 400 * 10**6


# Each is the measured start rounded UP to a 5-minute mark (human, 2026-11-23), so the downtime a plan quotes is
# never shorter than a run has seen: vllm 12 -> 15, sglang 13 -> 15, the rest inside the first mark.
UPDATE_DOWN_MIN = {
    ("vllm", "gpu"): 15,
    ("vllm", "cpu"): 15,
    ("tei", "gpu"): 5,
    ("tei", "cpu"): 5,
    ("ray", "cpu"): 5,
    ("ray", "gpu"): 5,
    ("image", "cpu"): 5,
    ("image", "gpu"): 5,
    ("sglang", "gpu"): 15,
}


# SGLang's is the p4d T2's start, video 730.2 s and image 697.2 s (docs/spikes/te/sglang.json start_s), rounded up.
# An own image's start is the image's: Ray's figure stands in, said as an estimate.
UPDATE_DOWN_ESTIMATED = frozenset({("vllm", "cpu"), ("tei", "cpu"), ("image", "cpu"), ("image", "gpu")})


# Task 17A: the surge instance's minutes per update in place. CPU: spike K's one measured update (rolling.json
# phases.B_default.instance_minutes.beyond_one_instance, 16.01; TEI on ml.c6i.xlarge at one copy: the launch, the new
# copy's start, the 245 s to done and the 600 s idle release). GPU: that plus the GPU cold start's 8 extra minutes
# (COLD_START_MIN), an estimate. Plan and consent call both estimates and say what they were measured on: a Ray copy
# starts more slowly, and at 2 or more copies the second instance stays for every batch, neither measured (review
# R1-10: no unmeasured number is added).
SURGE_MIN = {"cpu": 20, "gpu": 30}  # 5-minute marks, up (the card bills them)


# Why a change to a serving IC recreates it instead (update_mode), in the order the checks run
UPDATE_REASONS = (
    "stack-too-old",
    "ic-failed",
    "zero-copies",
    "no-scaling",
    "gpus-changed",
    "quota",
    "no-spare-instance",
)


ZERO_COPIES = (
    "no copy is running, so nothing serving goes down: gpubox replaces the inference component (about "
    "{minutes}); a call in that time fails instead of waking it, and a failed start doesn't roll back"
)


def down_minutes(family: str, accelerator: str, instance: str | None = None) -> str:
    """An update's downtime as plan and consent say it: "5 min", or "5 min (an estimate)" where none is measured."""
    estimate = " (an estimate)" if (family, accelerator) in UPDATE_DOWN_ESTIMATED else ""
    on = UPDATE_DOWN_ON.get((family, accelerator))
    return f"{UPDATE_DOWN_MIN[family, accelerator]} min{estimate}{carried(instance, accelerator, on)}"


def surge_checks(checks: Sequence[dict], *, live_max: int = 0) -> list[dict]:
    """Task 17's quota checks for the chosen type (its endpoint quota and the two account-wide ones, needed = max),
    each needing one instance over the most copies an update can meet (pure): max copies, or the live scalable
    target's max when that is higher (lowering max from 3 to 1 with 3 copies live briefly needs 4; review R1-11)."""
    out = []
    for c in checks:
        needed = max(c["needed"], live_max) + render.SURGE
        out.append({**c, "needed": needed, "ok": c["available"] >= needed})
    return out


def live_per_of(live: render.Live, config: dict) -> int | None:
    """update_mode's `live_per` (pure): the copies an instance of the rendered type holds at the live IC's reservation;
    None with no live Specification, or under another endpoint config, which is a replace (d1), never gpus-changed."""
    if not live.ic_spec or live.endpoint_config != config["request"]["EndpointConfigName"]:
        return None
    instance = render.variant_types(config["request"]["ProductionVariants"][0])[0]
    return render.per_instance(instance, live.ic_spec.get("ComputeResourceRequirements"))


def _recreate(reason: str, why: str) -> dict:
    return {"mode": "recreate", "reason": reason, "why": why}


def update_mode(
    live: render.Live,
    *,
    stack_version: str,
    region: str,
    surge: Sequence[dict],
    max_instances: int,
    max_copies: int,
    per_instance: int = 1,
    live_per: int | None = None,
) -> dict:
    """How a change to this deployment's IC goes (pure; Task 17A): `rolling` (UpdateInferenceComponent through one
    surge instance, serving throughout) or `recreate` with the first reason in UPDATE_REASONS that holds, and its
    words. `surge`: surge_checks (with the live max); `max_instances`: the rendered endpoint config's MaxInstanceCount,
    which must hold the same need. With no live IC (a first deploy) it says what a later update does while the
    deployment has a copy. `max_copies` and the live max are copies, `per_instance` of them to an instance; `live_per`
    is the live IC's (None: a first deploy)."""
    v = version_tuple(stack_version)
    need = render.instances_for(max(max_copies, live.target_max or 0), per_instance) + render.SURGE
    short = next((c for c in surge if not c["ok"]), None)
    if v is None or v < ROLLING_MIN_VERSION:
        return _recreate(
            "stack-too-old",
            f"bootstrap {shown(stack_version)} can't update an inference component in "
            f"place (0.10.0-draft can): an admin updates the stack with the command gpubox bootstrap print "
            f"--region {region} gives",
        )
    if live.ic_model is not None and live.ic_status == "Failed":
        return _recreate("ic-failed", "the inference component failed, so nothing is serving")
    if live.ic_model is not None and ((live.ic_copies or (0, 0))[0] == 0 or live.target_max == 0):
        # review R2-6: a copy still draining under a cap of 0 (a window that just ended) is none; its hold, Min 1 over
        # Max 0, would be refused
        return _recreate("zero-copies", "no copy is running, so nothing serving goes down")
    if live.ic_model is not None and live.target_max is None:
        # review I1: a deploy that ended before arming (a Ctrl-C in its smoke, a failed arming) left a serving IC with
        # no scalable target, which the update's hold and window can't act on; the recreate puts the scaling back
        return _recreate(
            "no-scaling",
            "the inference component has no scalable target (a deploy ended before arming "
            "scale to zero), so the recreate puts its scaling back",
        )
    if live.ic_model is not None and live_per is not None and live_per != per_instance:
        return _recreate(
            "gpus-changed",
            f"the copies an instance holds change from {live_per} to {per_instance}, so "
            "the live copy count and its bounds are in the old size's units",
        )
    if short is not None:
        return _recreate(
            "quota",
            f"a zero-downtime update needs {short['needed']} instances and {short['name']} "
            f"({short['quota_code']}) has {short['available']} free",
        )
    if max_instances < need:
        return _recreate(
            "no-spare-instance",
            f"this endpoint allows {max_instances} instance"
            f"{'' if max_instances == 1 else 's'} and a zero-downtime update needs {need} (it was made "
            "before zero-downtime updates, while the quota was short, or max copies have grown into its "
            "spare): run gpubox down, then deploy, once to get them",
        )
    return {"mode": "rolling", "reason": None, "why": None}


def update_facts(
    mode: dict, *, instance: str, region: str, ic_req: dict, max_copies: int, live_max: int = 0, per_instance: int = 1
) -> dict:
    """`mode` (update_mode) with what plan and consent say of it (pure): the instance type, the copies the update
    rolls (max copies, or the live scalable target's max when that is higher: render._rolled sizes the rolling policy
    on both, review Minor 5), and the surge instance's minutes and dollars per update (SURGE_MIN, an estimate) and at
    most, when the new version can't start (that plus the new copy's whole start, ic_deadline), at the type's list
    price."""
    acc = "gpu" if instances.load()[instance].gpu else "cpu"
    usd = float(instances.price(instance, region)["usd"])
    minutes, fail = SURGE_MIN[acc], SURGE_MIN[acc] + math.ceil(render.ic_deadline(ic_req) / 60)
    return {
        **mode,
        "instance": instance,
        "max_copies": max(max_copies, live_max),
        "per_instance": per_instance,
        "extra_min": minutes,
        "extra_usd": round(usd * minutes / 60, 2),
        "fail_min": fail,
        "fail_usd": round(usd * fail / 60, 2),
    }


def cold_start_min(family: str, accelerator: str) -> int:
    """COLD_START_MIN, never under the family's UPDATE_DOWN_MIN: a cold start holds one IC start (vLLM on Graviton:
    vLLM's, an estimate)."""
    return max(COLD_START_MIN[accelerator], UPDATE_DOWN_MIN.get((family, accelerator), 0))
