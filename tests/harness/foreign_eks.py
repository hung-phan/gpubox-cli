"""The foreign EKS cluster (human 2026-11-17): a private EKS Auto Mode cluster in the test account that gpubox did not
make, set up the way a person's own admin would, so gpubox can be tried on "someone else's" cluster. Kept up between
sessions on purpose (the first-user trial); `delete` takes it down. docs/verification.md, What each cloud tier proves.

    python -m tests.harness.foreign_eks create|status|tunnel|delete     (make foreign-eks-<verb>)

- create: infra/test-foreign's CDK app (synthesized with infra's CDK CLI, created with plain CloudFormation as the
  admin profile, no service role): the VPC (one NAT), the private-API cluster,
  the SSM host, the team role and its access entry (Kubernetes group `ml-team`, no access policy). Then, as admin
  through an SSM port-forward on 127.0.0.1: KubeRay (kube_harness's pinned chart) in `kuberay-system`, the namespace
  `gpubox-test` with the private-only ResourceQuota, and ONE Role there with exactly the rights eks.md lists
  (preflight.RIGHTS + RIGHTS_S3), bound to `ml-team`. Writes the admin and team kubeconfigs (0600) and the team profile
  (TEAM_PROFILE) in your AWS config, between markers. A failed create is torn down and reaped.
- tunnel: holds the SSM port-forward the kubeconfigs point at (127.0.0.1:<port>) until Ctrl-C.
- delete: deletes the stack, checks nothing of the run is left, removes the files and the profile block.

Everything lives in <local_dir>/foreign-eks/ (git-ignored, in the main checkout); `foreign-eks.lock` serialises the
verbs. The reaper takes the stack by its name and tags (reap.foreign_eks_stacks), but never the kept run's."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from gpubox.targets.cluster import spec, tunnel
from gpubox.targets.eks import preflight
from tests.harness import kube_harness as kh, testenv
from tests.harness.helpers import NO_AWS
from tests.integration.aws import t2
from tests.spike import sm

REGION = "us-east-1"
TEAM_PROFILE = "foreign-eks-team"
TEAM_GROUP = "ml-team"  # infra/test-foreign/foreign.ts TEAM_GROUP
OPERATOR_NS = kh.OPERATOR_NAMESPACE_K3D  # kuberay-system, the chart's own namespace
INFRA = testenv.REPO / "infra"
BEGIN, END = "# foreign-eks: begin (tests/harness/foreign_eks.py; its delete removes this)", "# foreign-eks: end"
NAME = re.compile(r"foreign-eks-[0-9a-f]{8}")


def home() -> Path:
    d = testenv.local_dir() / "foreign-eks"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


def state_file() -> Path:
    return home() / "state.json"


def read_state() -> dict | None:
    try:
        return json.loads(state_file().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


@contextlib.contextmanager
def lock(mode: int = fcntl.LOCK_EX):
    """foreign-eks.lock, without waiting: another create, delete or test holds it, so say so and stop."""
    with (testenv.locks_dir() / "foreign-eks.lock").open("a") as fh:
        try:
            fcntl.flock(fh, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("foreign-eks.lock is held: another create, delete or test runs on the foreign cluster")
        yield


def aws_env(profile: str | None = None) -> dict[str, str]:
    """The children's environment: the admin profile (or `profile`) and your AWS files, none of the shell's AWS
    variables, the region pinned, KUBECONFIG at nothing (kh.child_env), caches in home()."""
    env = {k: v for k, v in kh.child_env(home()).items() if k not in NO_AWS}
    return env | {
        "AWS_PROFILE": profile or sm.ADMIN_PROFILE,
        "AWS_CONFIG_FILE": str(testenv.aws_config()),
        "AWS_SHARED_CREDENTIALS_FILE": str(testenv.aws_credentials_file()),
        "AWS_REGION": REGION,
        "AWS_DEFAULT_REGION": REGION,
        "CDK_DISABLE_CLI_TELEMETRY": "true",
    }


def with_profile(text: str, role_arn: str, source: str) -> str:
    """Your AWS config with TEAM_PROFILE between the markers, replacing an earlier block (pure): it assumes the team
    role from the admin profile, as the other test profiles get their credentials."""
    block = f"{BEGIN}\n[profile {TEAM_PROFILE}]\nrole_arn = {role_arn}\nsource_profile = {source}\nregion = {REGION}\n{END}\n"
    rest = without_profile(text)
    return rest + ("" if not rest or rest.endswith("\n") else "\n") + block


def without_profile(text: str) -> str:
    """Your AWS config without the markers' block (pure)."""
    return re.sub(rf"(?ms)^{re.escape(BEGIN)}\n.*?^{re.escape(END)}\n?", "", text)


def kubeconfig(arn: str, host: str, ca: str, port: int, profile: str, aws_config: Path, namespace: str | None) -> dict:
    """gpubox's own cluster kubeconfig (spec.kubeconfig: context and entry named by the ARN, as `aws eks
    update-kubeconfig` names them; the SSM forward on 127.0.0.1), its token as `profile` in `aws_config`, and the
    team's in `namespace` (pure)."""
    doc = spec.kubeconfig(
        arn=arn, host=host, port=port, ca=ca, profile=profile, region=REGION, env={"AWS_CONFIG_FILE": str(aws_config)}
    )
    if namespace:
        doc["contexts"][0]["context"]["namespace"] = namespace
    return doc


def objects(run: str) -> list[dict]:
    """What the admin applies (pure): the namespace, its private-only quota, and one Role with exactly eks.md's rights
    (preflight.RIGHTS, plus S3 mode's ServiceAccounts) bound to the team's Kubernetes group."""
    rbac = "rbac.authorization.k8s.io"
    meta = {"namespace": kh.NAMESPACE, "labels": {"test/foreign-eks": run}}
    return [
        {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": kh.NAMESPACE, "labels": meta["labels"]}},
        {
            "apiVersion": "v1",
            "kind": "ResourceQuota",
            "metadata": {"name": "private-only", **meta},
            "spec": {"hard": dict.fromkeys(preflight.PRIVATE_LIMITS, "0")},
        },
        {
            "apiVersion": f"{rbac}/v1",
            "kind": "Role",
            "metadata": {"name": TEAM_GROUP, **meta},
            "rules": kh.rules_of((*preflight.RIGHTS, *preflight.RIGHTS_S3)),
        },
        {
            "apiVersion": f"{rbac}/v1",
            "kind": "RoleBinding",
            "metadata": {"name": TEAM_GROUP, **meta},
            "subjects": [{"kind": "Group", "name": TEAM_GROUP, "apiGroup": rbac}],
            "roleRef": {"apiGroup": rbac, "kind": "Role", "name": TEAM_GROUP},
        },
    ]


def _private(path: Path, text: str) -> Path:
    path.touch(mode=0o600, exist_ok=True)
    path.chmod(0o600)
    path.write_text(text, encoding="utf-8")
    return path


def _run(argv: list[str], *, env: dict[str, str], cwd: Path | None = None, input: str | None = None) -> str:  # noqa: A002
    r = subprocess.run(argv, env=env, cwd=cwd, input=input, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"{Path(argv[0]).name} {' '.join(argv[1:3])} exited {r.returncode}: {r.stderr[-3000:]}")
    return r.stdout


def synth(run: str) -> str:
    """infra/test-foreign's template, synthesized with infra/'s own CDK CLI (no AWS call) into home()."""
    out = home() / "cdk.out"
    _run(
        [
            str(INFRA / "node_modules" / ".bin" / "cdk"),
            "synth",
            "--app",
            "node test-foreign/app.ts",
            "--context",
            f"run={run}",
            "--context",
            f"admin={sm.ADMIN_ROLE_ARN}",
            "--output",
            str(out),
            "--no-notices",
            "--no-version-reporting",
            "--quiet",
        ],
        env=aws_env(),
        cwd=INFRA,
    )
    return (out / "ForeignEks.template.json").read_text(encoding="utf-8")


def deploy(s, st: dict) -> dict:
    """The stack, created with plain CloudFormation as the admin itself (no service role: `cdk deploy` hands
    CloudFormation the account's CDK bootstrap exec role when there is one, which isn't ours and would become the EKS
    cluster's creator admin), tagged with the harness's tags; its outputs. A standing stack is left as it is."""
    cfn = s.client("cloudformation", region_name=REGION)
    try:
        stack = cfn.describe_stacks(StackName=st["name"])["Stacks"][0]
    except ClientError as e:
        if "does not exist" not in e.response["Error"].get("Message", ""):
            raise
        cfn.create_stack(
            StackName=st["name"],
            TemplateBody=synth(st["run"]),
            Capabilities=["CAPABILITY_NAMED_IAM"],
            Tags=[{"Key": "test:harness", "Value": "foreign-eks"}, {"Key": "test:run", "Value": st["run"]}],
            OnFailure="DELETE",
        )
        cfn.get_waiter("stack_create_complete").wait(
            StackName=st["name"], WaiterConfig={"Delay": 20, "MaxAttempts": 120}
        )
        stack = cfn.describe_stacks(StackName=st["name"])["Stacks"][0]
    if stack["StackStatus"] != "CREATE_COMPLETE":
        raise RuntimeError(f"{st['name']} is {stack['StackStatus']}")
    return {o["OutputKey"]: o["OutputValue"] for o in stack["Outputs"]}


def destroy(s, name: str) -> None:
    """DeleteStack, waited on (a DELETE_FAILED stack is the reaper's: it retries with the frame pre-step)."""
    cfn = s.client("cloudformation", region_name=REGION)
    cfn.delete_stack(StackName=name)
    cfn.get_waiter("stack_delete_complete").wait(StackName=name, WaiterConfig={"Delay": 20, "MaxAttempts": 120})


def eip_room(s) -> None:
    """The one NAT needs one Elastic IP: refuse before the 15-minute create when the account has none left."""
    used = len(s.client("ec2", region_name=REGION).describe_addresses()["Addresses"])
    quota = s.client("service-quotas", region_name=REGION).get_service_quota(ServiceCode="ec2", QuotaCode="L-0263D0A3")
    if used >= quota["Quota"]["Value"]:
        sys.exit(f"no Elastic IP left for the NAT ({used} of {quota['Quota']['Value']:.0f} in use): wait for a frame")


def wait_online(s, instance: str, deadline_s: int = 600) -> None:
    ssm = s.client("ssm", region_name=REGION)
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        info = ssm.describe_instance_information(Filters=[{"Key": "InstanceIds", "Values": [instance]}])
        if any(i["PingStatus"] == "Online" for i in info["InstanceInformationList"]):
            return
        time.sleep(10)
    raise RuntimeError(f"the SSM host {instance} isn't Online after {deadline_s} s")


def forward(st: dict):
    """The SSM port-forward to the private API on 127.0.0.1:<port> (gpubox's own tunnel code, loopback checked)."""
    return tunnel.start(
        instance=st["instance"],
        host=st["host"],
        port=st["port"],
        region=REGION,
        env=aws_env(),
        log=home() / "tunnel.log",
    )


def kubectl(kubeconfig_path: Path, *args: str, input: str | None = None, check: bool = True) -> str:  # noqa: A002
    argv = [kh.KUBECTL, f"--kubeconfig={kubeconfig_path}", *args]
    if check:
        return _run(argv, env=aws_env(), input=input)
    r = subprocess.run(argv, env=aws_env(), input=input, capture_output=True, text=True, check=False)
    return r.stdout + r.stderr


def setup(st: dict) -> None:
    """As admin, through the tunnel: KubeRay, then the namespace, quota, Role and RoleBinding; then the self-check
    that the team identity can create RayServices in gpubox-test and nothing in `default`."""
    admin, team = Path(st["admin_kubeconfig"]), Path(st["team_kubeconfig"])
    kh.install_kuberay(kh.frame_cluster(home(), admin, st["arn"], aws_env()), kh.KUBERAY_VERSION)
    doc = {"apiVersion": "v1", "kind": "List", "items": objects(st["run"])}
    kubectl(admin, "apply", "--filename=-", input=json.dumps(doc))
    can = kubectl(team, "auth", "can-i", "create", "rayservices.ray.io", "--namespace", kh.NAMESPACE, check=False)
    other = kubectl(team, "auth", "can-i", "get", "pods", "--namespace", "default", check=False)
    if can.strip() != "yes" or not other.strip().startswith("no"):
        raise RuntimeError(f"the team's rights aren't as set: gpubox-test {can.strip()!r}, default {other.strip()!r}")


def create(keep: bool = False) -> None:
    """The cluster and its admin setup. A state file whose create didn't finish (a --keep failure) resumes: a standing
    stack is kept as it is. A failure tears it all down, unless `keep` (to debug it by hand)."""
    st: dict[str, Any] | None = read_state()
    if st is not None and st.get("ready"):
        sys.exit(f"{st['name']} is up already (make foreign-eks-status); delete it first")
    s = sm.session()  # the STS pin to GPUBOX_AWS_ACCOUNT, before any other call
    if sm.REGION != REGION:
        sys.exit(f"the foreign cluster runs in {REGION} only: set GPUBOX_AWS_REGION")
    if st is None:
        eip_room(s)
        run = kh.new_run()
        st = {"run": run, "name": f"foreign-eks-{run}", "port": tunnel.free_port()}
        _private(state_file(), json.dumps(st))  # first: the reaper keeps this run, delete finds it
    started = time.monotonic()
    p = None
    try:
        out = deploy(s, st)
        c = s.client("eks", region_name=REGION).describe_cluster(name=out["ClusterName"])["cluster"]
        config = testenv.aws_config()
        config.write_text(with_profile(config.read_text(encoding="utf-8"), out["TeamRoleArn"], sm.ADMIN_PROFILE))
        # the kubeconfigs' exec plugin runs under any HOME: a copy whose credential_process runs under the real one
        wrapped = _private(home() / "aws-config", t2.wrap(config.read_text(encoding="utf-8"), testenv.REAL_HOME))
        st |= {"arn": c["arn"], "host": out["EndpointHost"], "instance": out["SsmInstanceId"]}
        for who, profile, ns in (("admin", sm.ADMIN_PROFILE, None), ("team", TEAM_PROFILE, kh.NAMESPACE)):
            doc = kubeconfig(c["arn"], st["host"], c["certificateAuthority"]["data"], st["port"], profile, wrapped, ns)
            st[f"{who}_kubeconfig"] = str(_private(home() / f"{who}.kubeconfig", json.dumps(doc, indent=2)))
        _private(state_file(), json.dumps(st))
        wait_online(s, st["instance"])
        p = forward(st)
        setup(st)
    except BaseException:
        traceback.print_exc()  # before the teardown's 10 minutes
        if p is not None:
            tunnel.stop(p)
            p = None
        if keep:
            print(f"create failed, {st['name']} kept: debug it, then create again or delete", file=sys.stderr)
            raise
        print("create failed: tearing it down and reaping the run", file=sys.stderr, flush=True)
        teardown(st)
        raise
    finally:
        if p is not None:
            tunnel.stop(p)
    _private(state_file(), json.dumps(st | {"ready": True}))
    print(json.dumps(status_doc(s, st) | {"create_s": round(time.monotonic() - started)}, indent=2))


def status_doc(s, st: dict) -> dict:
    """What a person needs to use the cluster (read-only)."""
    try:
        stack = s.client("cloudformation", region_name=REGION).describe_stacks(StackName=st["name"])["Stacks"][0]
        stack_status = stack["StackStatus"]
    except ClientError:
        stack_status = "absent"
    return {
        "stack": st["name"],
        "stack_status": stack_status,
        "context": st.get("arn"),
        "namespace": kh.NAMESPACE,
        "admin_kubeconfig": st.get("admin_kubeconfig"),
        "team_kubeconfig": st.get("team_kubeconfig"),
        "team_profile": TEAM_PROFILE,
        "aws_config": str(home() / "aws-config"),
        "tunnel": f"127.0.0.1:{st['port']} (make foreign-eks-tunnel, in its own terminal)",
    }


def pod_roles(roles: list[dict], cluster_arn: str | None) -> list[str]:
    """The S3-mode Pod Identity roles an admin made from `gpubox bootstrap print --eks` for this cluster (pure): named
    gpubox-eks-<id>, their trust bound to this cluster's ARN (unique to the run). Outside the stack, so delete takes
    them; never a role that trusts another cluster."""
    return [
        r["RoleName"]
        for r in roles
        if cluster_arn
        and r["RoleName"].startswith("gpubox-eks-")
        and f'"{cluster_arn}"' in json.dumps(r.get("AssumeRolePolicyDocument") or {})
    ]


def _pod_roles(s, st: dict) -> list[str]:
    pages = s.client("iam").get_paginator("list_roles").paginate()
    return pod_roles([r for page in pages for r in page["Roles"]], st.get("arn"))


def delete_role(s, name: str) -> None:
    iam = s.client("iam")
    for policy in iam.list_role_policies(RoleName=name)["PolicyNames"]:
        iam.delete_role_policy(RoleName=name, PolicyName=policy)
    for policy in iam.list_attached_role_policies(RoleName=name)["AttachedPolicies"]:
        iam.detach_role_policy(RoleName=name, PolicyArn=policy["PolicyArn"])
    iam.delete_role(RoleName=name)


def leftovers(s, st: dict) -> list[str]:
    """What of the run is still there after the stack's delete (read-only)."""
    ec2, eks = s.client("ec2", region_name=REGION), s.client("eks", region_name=REGION)
    run, name = st["run"], st["name"]
    left = []
    by_run = [{"Name": "tag:test:run", "Values": [run]}]
    left += [
        f"nat {n['NatGatewayId']}"
        for n in ec2.describe_nat_gateways(Filters=by_run)["NatGateways"]
        if n["State"] not in {"deleted"}
    ]
    left += [f"eip {a['AllocationId']}" for a in ec2.describe_addresses(Filters=by_run)["Addresses"]]
    left += [f"vpc {v['VpcId']}" for v in ec2.describe_vpcs(Filters=by_run)["Vpcs"]]
    for tag in ("tag:test:run", "tag:eks:eks-cluster-name"):
        reservations = ec2.describe_instances(
            Filters=[{"Name": tag, "Values": [run if tag == "tag:test:run" else name]}]
        )
        left += [
            f"instance {i['InstanceId']}"
            for r in reservations["Reservations"]
            for i in r["Instances"]
            if i["State"]["Name"] != "terminated"
        ]
    with contextlib.suppress(eks.exceptions.ResourceNotFoundException):
        left.append(f"eks {eks.describe_cluster(name=name)['cluster']['name']}")
    iam = s.client("iam")
    with contextlib.suppress(iam.exceptions.NoSuchEntityException):
        left.append(f"role {iam.get_role(RoleName=f'{name}-team')['Role']['RoleName']}")
    return left + [f"role {r}" for r in _pod_roles(s, st)]


def teardown(st: dict) -> None:
    """The stack's delete, then the reaper for the run as a backstop, then check nothing is left; then the files."""
    s = sm.session()
    try:
        destroy(s, st["name"])
    except Exception as e:
        print(f"the stack's delete failed, the reaper takes it: {e}", file=sys.stderr)
    for role in _pod_roles(s, st):  # an admin's bootstrap print --eks roles: their associations went with the cluster
        delete_role(s, role)
    subprocess.run([sys.executable, "-m", "tests.reaper.reap", "--run", st["run"], "--apply"], check=False)
    if left := leftovers(s, st):
        sys.exit(f"left after the delete: {left}; run python -m tests.reaper.reap --run {st['run']} --apply")
    config = testenv.aws_config()
    config.write_text(without_profile(config.read_text(encoding="utf-8")))
    for f in ("admin.kubeconfig", "team.kubeconfig", "aws-config", "tunnel.log", "tunnel.pid"):
        (home() / f).unlink(missing_ok=True)
    for d in home().iterdir():  # cdk.out, kubectl's and helm's caches
        if d.is_dir():
            shutil.rmtree(d)
    state_file().unlink(missing_ok=True)  # last: until here the reaper's sweep keeps the run
    print(f"{st['name']} deleted; nothing of run {st['run']} left")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tests.harness.foreign_eks", description=__doc__.split("\n")[0])
    p.add_argument("verb", choices=["create", "status", "tunnel", "delete"])
    p.add_argument("--keep", action="store_true", help="create: keep a failed cluster to debug it (then delete)")
    a = p.parse_args(argv)
    st = read_state()
    if a.verb == "create":
        with lock():
            create(a.keep)
    elif st is None:
        print("no foreign cluster is up (make foreign-eks-create)")
    elif a.verb == "status":
        print(json.dumps(status_doc(sm.session(), st), indent=2))
    elif a.verb == "tunnel":
        print(f"holding 127.0.0.1:{st['port']} to {st['name']}'s API; Ctrl-C ends it", flush=True)
        with contextlib.suppress(KeyboardInterrupt), lock(fcntl.LOCK_SH):
            tunnel.hold(lambda: forward(st), st["port"], st["host"], say=print)
    else:
        with lock():
            teardown(st)
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
