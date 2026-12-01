import contextlib
import json
import secrets
import time
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from tests.spike import sm

OUT = Path("docs/spikes/m0/h.json")
A_JSON = Path("docs/spikes/m0/a.json")
APP = Path(__file__).with_name("apps") / "gliner2"
BGE = ("BAAI/bge-small-en-v1.5", "main", ["*.json", "*.safetensors", "*.txt", "1_Pooling/*"])
FAKE_SECRET = f"arn:aws:secretsmanager:{sm.REGION}:{sm.ACCOUNT}:secret:gpubox-spike-nonexistent"


def _code(fn) -> str:
    try:
        fn()
        return "allowed"
    except ClientError as e:
        return e.response["Error"]["Code"]


def _ready(run, ep, ic, body, deadline_s=900) -> tuple[int, bytes]:
    t0, code, out = time.time(), 0, b""
    while time.time() - t0 < deadline_s:
        code, out, _ = sm.invoke(run, ep, ic, body)
        if code == 200:
            break
        time.sleep(15)
    return code, out


@pytest.mark.aws
def test_h_lifecycle_under_scoped_roles():
    admin = sm.session()
    out = sm.stack_outputs(admin)
    run_id = f"m0h-{secrets.token_hex(3)}"
    run = sm.Run(run_id=run_id, session=sm.assume(admin, out["RoleArn"], f"gpubox-spike-{run_id}"))
    use_ray = A_JSON.exists() and json.loads(A_JSON.read_text(encoding="utf-8")).get("passed")
    result: dict[str, Any] = {"passed": False, "app": "gliner2-ray" if use_ray else "tei-cpu", "iam_changes": []}
    foreign = f"spikeforeign-{run_id}"
    smc = run.session.client("sagemaker")
    try:
        if use_ray:
            bundle = sm.upload_bundle(run, APP)
            model = sm.create_model(
                run,
                "model",
                sm.image("ray-cpu"),
                data={"S3Uri": bundle, "S3DataType": "S3Object", "CompressionType": "Gzip"},
            )
            body, cpus, mem = {"text": "Ada Lovelace joined Acme.", "labels": ["person", "company"]}, 2, 4096
        else:
            weights = sm.stage(sm.Run(run_id=run_id, session=admin), *BGE)
            model = sm.create_model(
                run,
                "model",
                sm.image("tei-cpu"),
                env={"HF_MODEL_ID": "/opt/ml/model"},
                data={"S3Uri": weights, "S3DataType": "S3Prefix", "CompressionType": "None"},
            )
            body, cpus, mem = {"inputs": "hello"}, 2, 2048
        ep = sm.create_endpoint(run, sm.create_endpoint_config(run, sm.CPU_INSTANCE))
        sm.wait_endpoint(run, ep)
        ic = sm.create_ic(run, ep, model, cpus=cpus, memory_mb=mem, startup_s=1800)
        sm.wait_ic(run, ic, deadline_s=2400)
        assert _ready(run, ep, ic, body)[0] == 200
        sm.arm_scale_to_zero(run, ic)
        aas, rid = run.session.client("application-autoscaling"), f"inference-component/{ic}"
        t0 = time.time()  # stop: cap at 0, then drain
        aas.register_scalable_target(
            ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=sm.DIM, MinCapacity=0, MaxCapacity=0
        )
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 0})
        while sm.ic_copies(run, ic) > 0 and time.time() - t0 < 1800:
            time.sleep(20)
        sm.settle_ic(run, ic)
        result["stop_s"] = round(time.time() - t0, 1)
        t1 = time.time()  # start: lift the cap, then ask for one copy
        aas.register_scalable_target(
            ServiceNamespace="sagemaker", ResourceId=rid, ScalableDimension=sm.DIM, MinCapacity=0, MaxCapacity=1
        )
        smc.update_inference_component_runtime_config(InferenceComponentName=ic, DesiredRuntimeConfig={"CopyCount": 1})
        assert _ready(run, ep, ic, body, deadline_s=1800)[0] == 200
        result["start_s"] = round(time.time() - t1, 1)
        result["deploy_lifecycle"] = "ok"
        if use_ray:
            code, probe = sm.invoke(
                run,
                ep,
                ic,
                {
                    "probe": "aws",
                    "secret_id": FAKE_SECRET,
                    "bucket": out["BucketName"],
                    "key": run.prefix + "probe.txt",
                },
            )[:2]
            result["exec_role_probe"] = (
                json.loads(probe) if code == 200 else {"status": code, "body": probe[:300].decode()}
            )
        admin.client("sagemaker").create_model(
            ModelName=foreign, ExecutionRoleArn=out["RuntimeRoleArn"], PrimaryContainer={"Image": sm.image("tei-cpu")}
        )
        arn = f"arn:aws:sagemaker:{sm.REGION}:{sm.ACCOUNT}:model/{foreign}"
        result["foreign_add_tags"] = _code(lambda: smc.add_tags(ResourceArn=arn, Tags=run.tags()))
        result["foreign_delete"] = _code(lambda: smc.delete_model(ModelName=foreign))
        iam = admin.client("iam")
        result["exec_role_simulated"] = {
            name: iam.simulate_principal_policy(PolicySourceArn=role, ActionNames=[action], ResourceArns=[res])[
                "EvaluationResults"
            ][0]["EvalDecision"]
            for name, role, action, res in [
                ("runtime_get_secret_value", out["RuntimeRoleArn"], "secretsmanager:GetSecretValue", FAKE_SECRET),
                (
                    "runtime_put_own_bucket",
                    out["RuntimeRoleArn"],
                    "s3:PutObject",
                    f"arn:aws:s3:::{out['BucketName']}/{run.prefix}x",
                ),
                (
                    "runtime_create_model",
                    out["RuntimeRoleArn"],
                    "sagemaker:CreateModel",
                    f"arn:aws:sagemaker:{sm.REGION}:{sm.ACCOUNT}:model/gpubox-x",
                ),
                ("operator_put_other_bucket", out["RoleArn"], "s3:PutObject", "arn:aws:s3:::not-gpubox-bucket/x"),
                (
                    "operator_pass_other_role",
                    out["RoleArn"],
                    "iam:PassRole",
                    sm.ADMIN_ROLE_ARN,
                ),
            ]
        }
        ident = admin.client("sts").get_caller_identity()["Arn"]
        result["require_mfa_with_ada"] = {
            "caller": ident,
            "get_session_token": _code(lambda: admin.client("sts").get_session_token(DurationSeconds=900)),
        }
        assert result["foreign_add_tags"].startswith("AccessDenied")
        assert result["foreign_delete"].startswith("AccessDenied")
        assert set(result["exec_role_simulated"].values()) <= {"implicitDeny", "explicitDeny"}, result[
            "exec_role_simulated"
        ]
        if use_ray:
            assert "AccessDenied" in result["exec_role_probe"]["get_secret_value"]
            assert "AccessDenied" in result["exec_role_probe"]["put_object"]  # runtime role is read-only
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        raise
    finally:
        with contextlib.suppress(ClientError):
            admin.client("sagemaker").delete_model(ModelName=foreign)
        run.session = admin  # teardown and the reaper run as admin (spec section 9.3)
        result["leftovers"] = sm.teardown(run)
        OUT.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    assert result["leftovers"] == []
