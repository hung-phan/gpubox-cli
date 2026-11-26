"""The stack tier (M4h, human 2026-10-28: "we can try to deploy and evaluate the template"): the cluster stack
alone, synthesized and deployed with plain CloudFormation as gpubox cluster create does (its zones from the plan's
read-only network_of, the synth in the test account) (Observability "true", so every resource
and output is made), checked read-only against the live resources, then deleted. No nodes, no add-ons, no gpubox
command: about 25 minutes of a NAT network, an empty EKS Auto Mode cluster and a t3.nano. In the SageMaker test account,
us-east-1 only, with GPUBOX_TEST_STACK=1 (`make test-stack`, which runs the verify sweep after it).

The session holds `hyperpod.lock` exclusive (one NAT frame at a time: the Elastic IP quota) and `stack-users.lock`
shared, as the cluster tiers do. The stack is named and tagged as a test run's gpubox-made cluster (gpubox-test-<run>-
<hex6>, gpubox:app test-<run>), so `python -m tests.reaper.reap --run <run> --apply` takes whatever is left; a detached
watchdog runs that reap after WATCHDOG_S whatever became of this process. Modules here set pytestmark network, so the
offline guard leaves its AWS files alone."""

from __future__ import annotations

import contextlib
import fcntl
import secrets
import subprocess
import sys

import pytest

from gpubox import ids
from gpubox.targets.cluster import spec, synth, target
from tests.harness import hyperpod_frame as hf, kube_harness as kh, testenv

WATCHDOG_S = 3 * 3600  # past a create and a delete at their waiters' limits
WAIT = {"Delay": 30, "MaxAttempts": 100}  # 50 min for each of the create and the delete


def skip_reason() -> str | None:
    if testenv.get("GPUBOX_TEST_STACK") != "1":
        return "the stack tier runs only with GPUBOX_TEST_STACK=1 (make test-stack)"
    if reason := testenv.missing(testenv.T2_NEEDS):
        return reason
    if testenv.get("GPUBOX_AWS_REGION", hf.REGION) != hf.REGION or testenv.get("AWS_REGION", hf.REGION) != hf.REGION:
        return f"the stack tier runs in {hf.REGION} only: set GPUBOX_AWS_REGION and AWS_REGION to it"
    return None


@pytest.fixture(scope="session")
def stack(tmp_path_factory):
    """The deployed stack: its session, name, deployment, outputs and {logical ID: physical ID}; deleted, its NAT parts
    checked gone and its run reaped on every exit path."""
    if reason := skip_reason():
        pytest.skip(reason)
    from tests.reaper import reap
    from tests.spike import sm

    locks, work = testenv.locks_dir(), tmp_path_factory.mktemp("stack")
    with (
        (locks / "hyperpod.lock").open("a", encoding="utf-8") as frame,
        (locks / "stack-users.lock").open("a", encoding="utf-8") as users,
    ):
        testenv.wait_flock(frame, "hyperpod.lock", "a cluster tier or another stack session has its NAT frame up")
        testenv.wait_flock(users, "stack-users.lock", "the kept stack is being deleted", mode=fcntl.LOCK_SH)
        s = sm.session()  # the STS pin to GPUBOX_AWS_ACCOUNT, before any other call
        if stops := [x for x in hf.stops(hf.inventory(s), gpu=False, hyperpod=False) if not x.startswith("tool ")]:
            pytest.fail("the stack can't go up: " + "; ".join(stops))
        run = kh.new_run()
        dep = f"test-{run}-{secrets.token_hex(3)}"
        name, cfn = spec.names(dep)["stack"], s.client("cloudformation")
        with (work / "watchdog.log").open("ab") as log:
            watchdog = subprocess.Popen(
                hf.watchdog_argv(testenv.REPO, sys.executable, run, WATCHDOG_S),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        doc = spec.doc_of(f"test-{run}", hf.REGION, False, [], False)
        doc = {**doc, **target.network_of(s, doc, hf.REGION)}
        body = synth.body(doc, sm.ACCOUNT)
        params = {"Id": dep, "Bucket": reap.harness_bucket(sm.ACCOUNT), "Observability": "true"}
        try:
            cfn.create_stack(
                StackName=name,
                TemplateBody=body,
                Tags=ids.aws_tags(f"test-{run}", dep),
                Parameters=[{"ParameterKey": k, "ParameterValue": v} for k, v in params.items()],
                Capabilities=["CAPABILITY_NAMED_IAM"],
            )
            cfn.get_waiter("stack_create_complete").wait(StackName=name, WaiterConfig=WAIT)
            out = cfn.describe_stacks(StackName=name)["Stacks"][0]
            phys = {
                r["LogicalResourceId"]: r["PhysicalResourceId"]
                for r in cfn.describe_stack_resources(StackName=name)["StackResources"]
            }
            yield {
                "s": s,
                "body": body,
                "name": name,
                "dep": dep,
                "app": f"test-{run}",
                "phys": phys,
                "doc": doc,
                "outputs": {o["OutputKey"]: o["OutputValue"] for o in out.get("Outputs", [])},
            }
        finally:
            errors = []
            with contextlib.suppress(Exception):  # a create that never got filed has nothing to delete
                cfn.delete_stack(StackName=name)
            try:
                cfn.get_waiter("stack_delete_complete").wait(StackName=name, WaiterConfig=WAIT)
            except Exception as e:
                errors.append(f"the stack's delete: {e}")
            with (work / "reap.json").open("wb") as o, (work / "reap.err").open("wb") as e:
                code = subprocess.run(
                    [sys.executable, "-m", "tests.reaper.reap", "--run", run, "--apply"],
                    cwd=testenv.REPO,
                    stdin=subprocess.DEVNULL,
                    stdout=o,
                    stderr=e,
                    check=False,
                ).returncode
            if code:
                errors.append(f"reap --run {run} --apply exited {code} (the watchdog stays: {work / 'reap.err'})")
            else:
                watchdog.terminate()  # the process this fixture started, by its handle
            ec2 = s.client("ec2")
            tag = [{"Name": "tag:gpubox:app", "Values": [f"test-{run}"]}]
            nats = [
                n
                for n in hf._count(ec2, "describe_nat_gateways", "NatGateways", Filter=tag)
                if n["State"] not in {"deleted", "failed"}
            ]
            ips = ec2.describe_addresses(Filters=tag)["Addresses"]
            if nats or ips:
                errors.append(f"after the delete: {len(nats)} NAT gateway(s), {len(ips)} Elastic IP(s) left")
            if errors:
                pytest.fail("; ".join(errors))
