"""S2: do the draft operator role's CreateTrainingJob bounds bite (options doc section 4.9)?

As `gpubox-ft-spike-operator`: one good request first (S1's request shape in `noop` mode, at the runtime cap), then
each bad request differs from it in exactly one field, so a denial can only come from that field. A bad request that
isn't denied would start a real job: it's recorded, stopped and deleted (by the reaper), and the spike fails.
"""

import copy
import json
import time
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from tests.spike import sm
from tests.spike.ft import ft

OUT = Path("docs/spikes/ft/s2.json")
S1_JSON = Path("docs/spikes/ft/s1.json")
JOB_DIR = Path(__file__).with_name("jobs") / "s1"
CAP = 3600  # TrainMaxRuntimeSeconds in the spike stack (template default)
SERVERLESS_BASE = (
    f"arn:aws:sagemaker:{sm.REGION}:aws:hub-content/SageMakerPublicHub/Model/gpubox-spike-nonexistent/1.0.0"
)


def _bad_cases(good: dict, run: sm.Run, out: dict[str, str]) -> dict[str, dict]:
    """label -> a request that differs from `good` in one field (each with its own name)."""

    def variant(label: str, fn) -> dict:
        r = copy.deepcopy(good)
        r["TrainingJobName"] = run.name(f"bad-{label}")[:63]
        fn(r)
        return r

    def drop_app_tag(r):
        r["Tags"] = [t for t in r["Tags"] if t["Key"] != "gpubox:app"]

    def empty_app_tag(r):
        r["Tags"] = [t if t["Key"] != "gpubox:app" else {"Key": "gpubox:app", "Value": ""} for t in r["Tags"]]

    def keepalive(r, v):
        r["EnableManagedSpotTraining"] = False  # warm pools don't take spot: keep the request otherwise valid
        r["StoppingCondition"].pop("MaxWaitTimeInSeconds", None)
        if v is None:
            r["ResourceConfig"].pop("KeepAlivePeriodInSeconds")
        else:
            r["ResourceConfig"]["KeepAlivePeriodInSeconds"] = v

    def serverless(r):
        for key in ("AlgorithmSpecification", "ResourceConfig", "HyperParameters", "EnableManagedSpotTraining"):
            r.pop(key, None)
        r["StoppingCondition"].pop("MaxWaitTimeInSeconds", None)
        r["ServerlessJobConfig"] = {
            "BaseModelArn": SERVERLESS_BASE,
            "JobType": "FineTuning",
            "CustomizationTechnique": "SFT",
            "Peft": "LORA",
        }

    def preferences(r, types):
        r["EnableManagedSpotTraining"] = False  # preference lists can't be combined with spot
        r["StoppingCondition"].pop("MaxWaitTimeInSeconds", None)
        rc = r["ResourceConfig"]
        rc.pop("InstanceType")
        rc.pop("InstanceCount")
        rc["InstancePreferences"] = [{"InstanceType": t, "InstanceCount": 1} for t in types]

    def rename(r):
        r["TrainingJobName"] = f"spike-{run.run_id}-noprefix"

    def runtime(r):
        r["StoppingCondition"] = {"MaxRuntimeInSeconds": CAP + 1, "MaxWaitTimeInSeconds": 2 * (CAP + 1)}

    return {
        "runtime_over_cap": variant("runtime", runtime),
        "isolation_off": variant("iso-off", lambda r: r.update(EnableNetworkIsolation=False)),
        "instance_off_list": variant("c52x", lambda r: r["ResourceConfig"].update(InstanceType="ml.c5.2xlarge")),
        "no_app_tag": variant("no-app-tag", drop_app_tag),
        "no_tags": variant("no-tags", lambda r: r.pop("Tags")),
        "empty_app_tag": variant("empty-tag", empty_app_tag),
        "keepalive_600": variant("ka600", lambda r: keepalive(r, 600)),
        "keepalive_absent": variant("ka-absent", lambda r: keepalive(r, None)),
        "remote_debug_on": variant("rdebug", lambda r: r.update(RemoteDebugConfig={"EnableRemoteDebug": True})),
        "serverless_no_instance_type": variant("serverless", serverless),
        "preferences_one_bad": variant("pref-bad", lambda r: preferences(r, ["ml.m5.xlarge", "ml.c5.2xlarge"])),
        "preferences_all_listed": variant("pref-ok", lambda r: preferences(r, ["ml.m5.xlarge", "ml.c5.xlarge"])),
        "pass_runtime_role": variant("pass-runtime", lambda r: r.update(RoleArn=out["RuntimeRoleArn"])),
        "pass_admin_role": variant("pass-admin", lambda r: r.update(RoleArn=ft.ADMIN_ROLE)),
        "name_outside_gpubox": variant("rename", rename),
    }


def _try_create(op, run: sm.Run, req: dict) -> dict:
    smc = op.client("sagemaker")
    try:
        arn = smc.create_training_job(**req)["TrainingJobArn"]
    except ClientError as e:
        err = e.response["Error"]
        return {"code": err["Code"], "message": err.get("Message", "")[:400]}
    run.record("training-job", req["TrainingJobName"])  # not denied: a real job; stop it now, the reaper deletes it
    stop = ft.code_of(lambda: run.session.client("sagemaker").stop_training_job(TrainingJobName=req["TrainingJobName"]))
    return {"code": "allowed", "arn": arn, "stopped": stop}


def _exists(admin, name: str) -> bool:
    try:
        admin.client("sagemaker").describe_training_job(TrainingJobName=name)
        return True
    except ClientError as e:
        if "not found" in e.response["Error"].get("Message", "").lower():
            return False
        raise


@pytest.mark.aws
def test_s2_operator_bounds_bite(spike_stack):
    admin = sm.session()
    run = ft.new_run("s2")
    k = ft.keys(run)
    result: dict[str, Any] = {"passed": False, "run_id": run.run_id, "cap_s": CAP}
    ft.record_prefixes(run)
    trust = "true"
    if S1_JSON.exists():
        trust = str(json.loads(S1_JSON.read_text(encoding="utf-8")).get("trust_source_arn", True)).lower()
    try:
        result["image"] = ft.resolve_train_image(sm.session(read_only=True))
        outputs = spike_stack.ensure(CheckpointDelete="false", TrustSourceArn=trust)
        shared = sm.stack_outputs(admin)
        code = ft.upload_dir(admin, JOB_DIR, k["bundles"] + "code/")
        op = ft.operator(admin, outputs, f"gpubox-ft-{run.run_id}")
        good = ft.job_request(
            run,
            "good",
            image=result["image"]["uri"],
            role_arn=outputs["TrainRoleArn"],
            channels={"code": code},
            program="s1_job.py",
            hyperparameters={"mode": "noop"},
            checkpoints=False,
            max_runtime=CAP,  # exactly at the cap: NumericLessThanEquals must let it through
        )

        # The good request: created as the operator, runs, completes.
        t0 = time.time()
        ft.create_job(op, run, good)
        d = ft.wait_job(op, good["TrainingJobName"], deadline_s=1800)
        result["good"] = {"wall_s": round(time.time() - t0, 1), **ft.summary(d)}

        # The bad requests: each must be refused before anything starts.
        bad = {}
        for label, req in _bad_cases(good, run, shared).items():
            bad[label] = _try_create(op, run, req)
            bad[label]["job_exists"] = _exists(admin, req["TrainingJobName"])
        result["bad"] = bad

        # The operator can't widen a job after creation, nor see anyone else's.
        smc = op.client("sagemaker")
        foreign = next(
            (
                j["TrainingJobName"]
                for page in admin.client("sagemaker").get_paginator("list_training_jobs").paginate()
                for j in page["TrainingJobSummaries"]
                if not j["TrainingJobName"].startswith("gpubox-")
            ),
            None,
        )
        result["extra"] = {
            "update_training_job_own": ft.code_of(
                lambda: smc.update_training_job(
                    TrainingJobName=good["TrainingJobName"], ResourceConfig={"KeepAlivePeriodInSeconds": 0}
                )
            ),
            "describe_foreign_job": ft.code_of(lambda: smc.describe_training_job(TrainingJobName=foreign))
            if foreign
            else "no foreign job in the account",
            "list_training_jobs": ft.code_of(lambda: smc.list_training_jobs(MaxResults=1)),
            "delete_own_job": ft.code_of(lambda: smc.delete_training_job(TrainingJobName=good["TrainingJobName"])),
        }

        assert result["good"]["status"] == "Completed", result["good"]
        allowed = {lab: v for lab, v in bad.items() if v["code"] == "allowed" and lab != "preferences_all_listed"}
        assert not allowed, allowed
        assert not any(v["job_exists"] for lab, v in bad.items() if lab != "preferences_all_listed"), bad
        assert result["extra"]["update_training_job_own"].startswith("AccessDenied"), result["extra"]
        assert result["extra"]["delete_own_job"] == "allowed", result["extra"]
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        result["leftovers"] = ft.teardown(run)
        result["cost_usd"] = (result.get("good") or {}).get("cost_usd")
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []
