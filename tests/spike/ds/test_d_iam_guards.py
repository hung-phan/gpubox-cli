"""Spike D ($0): do the proposed 0.7 IAM guards behave as designed (spec 3.6)?

IAM's policy simulator runs against the spike stack's real roles (like tests/integration/aws/test_t2_scaling_iam.py), with the
context keys each request carries, on made-up `gpubox-ds-d-*` and ECR ARNs, so nothing is created:
  - RequireNetworkIsolation: CreateModel and CreateEndpointConfig with sagemaker:NetworkIsolation true, false, omitted;
  - AllowedInstanceTypes: CreateEndpointConfig with on-list, off-list, mixed and omitted sagemaker:InstanceTypes;
  - ReadOwnImages (operator) and PullOwnImages (runtime): ECR reads inside and outside `gpubox/*`, and no push/delete.
The simulator can't tell whether AWS puts a key in a real request, so the same requests then run for real as the
draft operator. A denied create makes nothing. An allowed one makes a Model or an endpoint config (no instance, $0),
recorded on the run and deleted in `finally`. Real ECR reads tell IAM's answer apart by the error: an allowed read of a
repo that doesn't exist is RepositoryNotFoundException, a denied one AccessDeniedException.

Evidence: docs/spikes/ds/d.json.
"""

import time

import pytest
from botocore.exceptions import ClientError

from tests.spike import sm
from tests.spike.ds import ds

SM_ARN = f"arn:aws:sagemaker:{sm.REGION}:{sm.ACCOUNT}"
ECR_ARN = f"arn:aws:ecr:{sm.REGION}:{sm.ACCOUNT}:repository/"
READS = ("ecr:DescribeImages", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:DescribeRepositories")
PULLS = ("ecr:BatchCheckLayerAvailability", "ecr:GetDownloadUrlForLayer", "ecr:BatchGetImage")
WRITES = (
    "ecr:PutImage",
    "ecr:InitiateLayerUpload",
    "ecr:UploadLayerPart",
    "ecr:CompleteLayerUpload",
    "ecr:BatchDeleteImage",
    "ecr:DeleteRepository",
    "ecr:SetRepositoryPolicy",
    "ecr:CreateRepository",
)
OFF_LIST = "ml.p4d.24xlarge"


def ctx(app: str, isolation: str | None, types: list[str] | None = None) -> list[dict]:
    out = [
        {"ContextKeyName": "aws:RequestTag/gpubox:app", "ContextKeyValues": [app], "ContextKeyType": "string"},
        {"ContextKeyName": "aws:RequestedRegion", "ContextKeyValues": [sm.REGION], "ContextKeyType": "string"},
    ]
    if isolation is not None:
        out.append(
            {
                "ContextKeyName": "sagemaker:NetworkIsolation",
                "ContextKeyValues": [isolation],
                "ContextKeyType": "boolean",
            }
        )
    if types is not None:
        out.append(
            {"ContextKeyName": "sagemaker:InstanceTypes", "ContextKeyValues": types, "ContextKeyType": "stringList"}
        )
    return out


def simulate(s, role: str, actions: tuple[str, ...], resource: str, context: list[dict] | None = None) -> dict:
    r = s.client("iam").simulate_principal_policy(
        PolicySourceArn=role, ActionNames=list(actions), ResourceArns=[resource], ContextEntries=context or []
    )
    return {
        e["EvalActionName"]: {
            "decision": e["EvalDecision"],
            "statements": sorted({m.get("SourcePolicyId", "") for m in e.get("MatchedStatements", [])}),
        }
        for e in r["EvaluationResults"]
    }


def decisions(sim: dict) -> dict[str, str]:
    return {a: v["decision"] for a, v in sim.items()}


def real(fn) -> dict:
    t0 = time.time()
    try:
        fn()
        return {"result": "allowed", "seconds": round(time.time() - t0, 1)}
    except ClientError as e:
        err = ds.error_of(e)
        denied = err["code"] in {"AccessDeniedException", "AccessDenied"}
        return {"result": "denied" if denied else "error", **err, "explicit_deny": "explicit deny" in err["message"]}


@pytest.mark.aws
def test_d_guards_simulated_and_real(spike_stack):
    out = spike_stack.ensure()
    run = ds.new_run("d")
    s = ds.admin(run)
    op_role, rt_role = out["OperatorRoleArn"], out["RuntimeRoleArn"]
    result: dict = {"passed": False, "run_id": run.run_id, "params": ds.SESSION_PARAMS, "simulated": {}, "real": {}}
    try:
        sim = result["simulated"]
        model, cfg = f"{SM_ARN}:model/{run.name('sim')}", f"{SM_ARN}:endpoint-config/{run.name('sim')}"
        for label, iso in (("true", "true"), ("false", "false"), ("omitted", None)):
            sim[f"isolation_{label}"] = {
                "CreateModel": simulate(s, op_role, ("sagemaker:CreateModel",), model, ctx(run.app, iso)),
                "CreateEndpointConfig": simulate(
                    s, op_role, ("sagemaker:CreateEndpointConfig",), cfg, ctx(run.app, iso, [sm.CPU_INSTANCE])
                ),
            }
        for label, types in (
            ("c6i", [sm.CPU_INSTANCE]),
            ("g6", ["ml.g6.xlarge"]),
            ("off_list", [OFF_LIST]),
            ("mixed", [sm.CPU_INSTANCE, OFF_LIST]),
            ("omitted", None),
        ):
            sim[f"instance_{label}"] = simulate(
                s, op_role, ("sagemaker:CreateEndpointConfig",), cfg, ctx(run.app, "true", types)
            )
        repos = {
            "gpubox/*": ECR_ARN + "gpubox/test-byoc-sim",
            "outside gpubox/*": ECR_ARN + "gpubox-test-foreign-sim",
            "another prefix": ECR_ARN + "team/server",
            "AWS DLC 763104351884": f"arn:aws:ecr:{sm.REGION}:763104351884:repository/ray",
            "gpubox/* other region": f"arn:aws:ecr:us-west-2:{sm.ACCOUNT}:repository/gpubox/test-byoc-sim",
        }
        sim["operator_reads"] = {k: decisions(simulate(s, op_role, READS, v)) for k, v in repos.items()}
        sim["operator_writes_gpubox"] = decisions(simulate(s, op_role, WRITES, repos["gpubox/*"]))
        sim["runtime_pulls"] = {k: decisions(simulate(s, rt_role, PULLS, v)) for k, v in repos.items()}
        sim["runtime_reads_gpubox"] = decisions(
            simulate(s, rt_role, ("ecr:DescribeImages", "ecr:DescribeRepositories"), repos["gpubox/*"])
        )
        sim["runtime_writes_gpubox"] = decisions(simulate(s, rt_role, WRITES, repos["gpubox/*"]))

        # The same requests for real, as the draft operator.
        op = ds.operator(s, out, run.run_id)
        image = ds.lock_entry("ray-cpu")["uri"]
        rl = result["real"]
        for label, iso in (("false", False), ("omitted", None), ("true", True)):
            rl[f"CreateModel_isolation_{label}"] = real(
                lambda iso=iso, label=label: ds.create_model(op, run, f"m-{label}", image, rt_role, isolated=iso)
            )
        for label, iso, types in (
            ("isolation_false", False, (sm.CPU_INSTANCE,)),
            ("isolation_omitted", None, (sm.CPU_INSTANCE,)),
            ("off_list", True, (OFF_LIST,)),
            ("mixed", True, (sm.CPU_INSTANCE, OFF_LIST)),
            ("isolation_true_c6i", True, (sm.CPU_INSTANCE,)),
        ):
            rl[f"CreateEndpointConfig_{label}"] = real(
                lambda iso=iso, types=types, label=label: ds.create_endpoint_config(
                    op, run, rt_role, instance_types=types, isolated=iso, suffix=f"c-{label.replace('_', '-')}"[:30]
                )
            )
        ecr = op.client("ecr")
        for label, kw in (
            ("gpubox/*", {"repositoryName": f"gpubox/test-{run.run_id}-absent"}),
            ("outside gpubox/*", {"repositoryName": f"gpubox-test-foreign-{run.run_id}-absent"}),
            ("AWS DLC 763104351884", {"registryId": "763104351884", "repositoryName": "ray"}),
        ):
            rl[f"DescribeImages {label}"] = real(lambda kw=kw: ecr.describe_images(**kw, maxResults=1))

        # The design (spec 3.6): omitted and false denied, true allowed; off-list denied; ECR outside gpubox/* denied.
        for label in ("false", "omitted"):
            for action, v in sim[f"isolation_{label}"].items():
                assert decisions(v) == {f"sagemaker:{action}": "explicitDeny"}, (label, v)
        assert {a: decisions(v) for a, v in sim["isolation_true"].items()} == {
            "CreateModel": {"sagemaker:CreateModel": "allowed"},
            "CreateEndpointConfig": {"sagemaker:CreateEndpointConfig": "allowed"},
        }, sim["isolation_true"]
        for label in ("off_list", "mixed", "omitted"):
            assert decisions(sim[f"instance_{label}"]) == {"sagemaker:CreateEndpointConfig": "explicitDeny"}, label
        for label in ("c6i", "g6"):
            assert decisions(sim[f"instance_{label}"]) == {"sagemaker:CreateEndpointConfig": "allowed"}, label
        assert set(sim["operator_reads"]["gpubox/*"].values()) == {"allowed"}, sim["operator_reads"]
        for k in ("outside gpubox/*", "another prefix", "AWS DLC 763104351884", "gpubox/* other region"):
            assert set(sim["operator_reads"][k].values()) == {"implicitDeny"}, (k, sim["operator_reads"][k])
        assert set(sim["operator_writes_gpubox"].values()) == {"implicitDeny"}, sim["operator_writes_gpubox"]
        assert set(sim["runtime_pulls"]["gpubox/*"].values()) == {"allowed"}
        assert set(sim["runtime_pulls"]["AWS DLC 763104351884"].values()) == {"allowed"}
        for k in ("outside gpubox/*", "another prefix", "gpubox/* other region"):
            assert set(sim["runtime_pulls"][k].values()) == {"implicitDeny"}, (k, sim["runtime_pulls"][k])
        assert set(sim["runtime_writes_gpubox"].values()) == {"implicitDeny"}
        for label in ("false", "omitted"):
            assert rl[f"CreateModel_isolation_{label}"]["result"] == "denied", rl
        assert rl["CreateModel_isolation_true"]["result"] == "allowed", rl
        for label in ("isolation_false", "isolation_omitted", "off_list", "mixed"):
            assert rl[f"CreateEndpointConfig_{label}"]["result"] == "denied", (label, rl)
        assert rl["CreateEndpointConfig_isolation_true_c6i"]["result"] == "allowed", rl
        assert rl["DescribeImages gpubox/*"]["code"] == "RepositoryNotFoundException", rl
        assert rl["DescribeImages outside gpubox/*"]["result"] == "denied", rl
        assert rl["DescribeImages AWS DLC 763104351884"]["result"] == "denied", rl
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        result["leftovers"] = sm.teardown(run)
        ds.write_json("d.json", result)
    assert result["leftovers"] == []
