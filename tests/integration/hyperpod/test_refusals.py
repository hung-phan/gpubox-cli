"""The cluster target's refusals from real AWS answers (M4e: `targets/cluster` to 95% from real tests): a region this
account never opted into (its calls fail as a real ClientError), a region that doesn't exist (a real connection
error), the read-only profile (a real AccessDenied on every write), a deployment ID that has nothing, and the live
cluster read as another app's. Nothing here changes the session's cluster: a write is denied, refused, or adopts what
exists. The only things made are a deployment ID's own: a stack whose wait condition times out, and one SSM
parameter the delete's verify must find; each deleted at the end and checked gone."""

from __future__ import annotations

import json
import secrets
import time

import boto3
import pytest

from gpubox import ids
from gpubox.errors import GpuboxError
from gpubox.events import Emitter
from gpubox.ledger import Ledger
from gpubox.targets.cluster import spec, steps, target
from tests.harness import hyperpod_frame as hf
from tests.spike import sm

pytestmark = pytest.mark.network
R = hf.REGION
WAIT_TEMPLATE = json.dumps(
    {
        "Resources": {
            "H": {"Type": "AWS::CloudFormation::WaitConditionHandle"},
            "W": {
                "Type": "AWS::CloudFormation::WaitCondition",
                "Properties": {"Handle": {"Ref": "H"}, "Timeout": "60"},
            },
        }
    }
)


def _fake() -> str:
    return f"edges-{secrets.token_hex(3)}"  # a deployment ID with nothing in AWS


def _in(region: str, s: boto3.Session) -> boto3.Session:
    c = s.get_credentials().get_frozen_credentials()
    return boto3.Session(
        aws_access_key_id=c.access_key,
        aws_secret_access_key=c.secret_key,
        aws_session_token=c.token,
        region_name=region,
    )


@pytest.fixture(scope="module")
def ro():
    return sm.session(read_only=True)


@pytest.fixture(scope="module")
def closed(ro) -> str:
    """A region this account never opted into: AWS answers its calls with a ClientError."""
    regions = ro.client("ec2", region_name=R).describe_regions(AllRegions=True)["Regions"]
    if not (got := [r["RegionName"] for r in regions if r["OptInStatus"] == "not-opted-in"]):
        pytest.skip("every region is opted in here")
    return got[0]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def _ledger(home, dep: str, *live: tuple[str, str], **settings) -> Ledger:
    led = Ledger(home / f"{dep}-{secrets.token_hex(2)}.ndjson")
    led.append("header", deployment=dep, target="cluster", plan_hash="0" * 64, account=sm.ACCOUNT, region=R)
    for kind, name in live:
        led.append("intent", resource_kind=kind, name=name)
        led.append("created", resource_kind=kind, name=name)
    for k, v in settings.items():
        led.append("setting", key=k, value=v)
    return led


def _emit(home, dep: str) -> Emitter:
    return Emitter(dep, path=home / f"{dep}.events.ndjson", json_out=False, echo=False)


def _create(s, dep, home, app, *, ledger=None, body="{}", **doc) -> steps.Create:
    doc = {"region": R, "name": app, "hyperpod": None, "gpu": None, **doc}
    return steps.Create(
        s, dep, doc, ledger or _ledger(home, dep), _emit(home, dep), bucket="unused", profile=None, body=body
    )


def _app(frame) -> str:
    s = frame.s.client("cloudformation", region_name=R).describe_stacks(StackName=spec.names(str(frame.dep))["stack"])
    return {t["Key"]: t["Value"] for t in s["Stacks"][0]["Tags"]}["gpubox:app"]


# --- the plan's reads (no cluster needed) ---


def test_the_plans_reads_name_a_closed_or_unknown_region(ro, closed, home):
    shut, nowhere = _in(closed, ro), _in("xx-nowhere-1", ro)
    for call in (
        lambda: target.found_of(shut, _fake(), closed),
        lambda: target.found_of(ro, "a" * 70, R),  # SageMaker refuses a name over 63 characters
        lambda: target.capacity_reservations(shut, ["cr-0123456789abcdef0"], closed),
        lambda: target.eips_used(nowhere, "xx-nowhere-1"),
        lambda: target.quotas_of(nowhere, [spec.EIP_QUOTA], "xx-nowhere-1"),
        lambda: target.network_of(nowhere, {"vpc": None, "gpu": None, "hyperpod": []}, "xx-nowhere-1"),
        lambda: target.capacity_reservations(nowhere, ["cr-0123456789abcdef0"], "xx-nowhere-1"),
    ):
        with pytest.raises(GpuboxError):
            call()


def test_status_of_a_cluster_in_a_closed_region_is_an_aws_error(closed, home, monkeypatch):
    monkeypatch.setenv("AWS_CONFIG_FILE", str(sm.AWS_CONFIG))  # the profile is the harness's, not the home's
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(sm.AWS_CREDENTIALS))
    dep = _fake()
    spec.save(dep, spec.doc_of("edges", closed, False, [], False, zones=[f"{closed}a", f"{closed}b"]))
    with pytest.raises(GpuboxError, match="read the cluster"):
        target.ClusterTarget().status(dep, profile=sm.RO_PROFILE)


# --- the create's steps ---


def test_a_create_refuses_what_it_cant_read_or_isnt_its_own(frame, ro, home):
    dep, app = str(frame.dep), _app(frame)
    with pytest.raises(GpuboxError, match=r"not-owned|exists without"):  # the live stack, read as another app's
        _create(ro, dep, home, "other")._owned_stack()
    with pytest.raises(GpuboxError):  # no such stack
        _create(ro, _fake(), home, app)._owned_stack()
    with pytest.raises(GpuboxError):  # CreateStack denied
        _create(ro, _fake(), home, app)._stack()
    with pytest.raises(GpuboxError):  # CreateAddon denied
        _create(ro, dep, home, app)._addon(spec.CLOUDWATCH)


def test_a_create_that_finds_the_stack_made_adopts_it(frame, home):
    """CreateStack's AlreadyExists (a create that raced this one): the live stack is adopted and read, unchanged."""
    dep, app, name = str(frame.dep), _app(frame), spec.names(str(frame.dep))["stack"]
    cfn = frame.s.client("cloudformation", region_name=R)
    body = cfn.get_template(StackName=name)["TemplateBody"]
    c = _create(frame.s, dep, home, app, body=body if isinstance(body, str) else json.dumps(body))
    c._stack()
    assert (
        c.ledger.replay().resources["stack", name].ref["arn"]
        == cfn.describe_stacks(StackName=name)["Stacks"][0]["StackId"]
    )
    assert c.out["EksArn"]


def test_a_resume_that_adds_hyperpod_updates_the_stack_denied_here(frame, ro, home):
    dep, name = str(frame.dep), spec.names(str(frame.dep))["stack"]
    s = frame.s.client("cloudformation", region_name=R).describe_stacks(StackName=name)["Stacks"][0]
    if spec.stack_parameter(s, "Observability") == "true":
        pytest.skip("the stack already has the observability parts: no update")
    c = _create(ro, dep, home, _app(frame), ledger=_ledger(home, dep, ("stack", name)), hyperpod=[["ml.m5.xlarge", 1]])
    with pytest.raises(GpuboxError, match="update the stack"):
        c._stack()


def test_an_existing_add_on_is_adopted(frame, home):
    eks = frame.s.client("eks", region_name=R)
    cluster = spec.names(str(frame.dep))["eks"]
    if spec.CLOUDWATCH not in eks.list_addons(clusterName=cluster)["addons"]:
        pytest.skip("this cluster has no CloudWatch add-on to adopt")
    c = _create(frame.s, str(frame.dep), home, _app(frame))
    c._addon(spec.CLOUDWATCH)  # CreateAddon's ResourceInUse: the live one's ARN, recorded
    assert c.ledger.replay().resources["eks-addon", spec.CLOUDWATCH].ref["arn"].startswith("arn:")


def test_application_signals_then_a_bad_template_fails_the_stack(frame, home):
    """discovery first (StartDiscovery repeats: the account has it on), then the stack's CreateStack refuses the
    template; nothing is made."""
    dep = _fake()
    c = _create(frame.s, dep, home, _app(frame), body="not a template")
    c.discovery = True
    with pytest.raises(GpuboxError, match="create stack"):
        c.run()
    assert not [
        x
        for x in frame.s.client("cloudformation", region_name=R).describe_stacks()["Stacks"]
        if x["StackName"] == spec.names(dep)["stack"]
    ]


def test_a_stopped_wait_and_a_failed_stack_are_refused(frame, home):
    """A stack of a deployment ID's own whose wait condition times out: the wait stops when told to while it is in
    progress, and a rolled-back stack is cluster-failed."""
    dep, app = _fake(), f"test-{frame.run}"
    name = spec.names(dep)["stack"]
    cfn = frame.s.client("cloudformation", region_name=R)
    cfn.create_stack(StackName=name, TemplateBody=WAIT_TEMPLATE, Tags=ids.aws_tags(app, dep))
    try:
        c = _create(frame.s, dep, home, app, ledger=_ledger(home, dep, ("stack", name)))
        c.stopping.set()
        with pytest.raises(GpuboxError, match="wait stopped"):
            c._stack()
        end = time.monotonic() + 600  # the condition's 60 s, then CloudFormation's rollback
        while cfn.describe_stacks(StackName=name)["Stacks"][0]["StackStatus"] != "ROLLBACK_COMPLETE":
            assert time.monotonic() < end, "the stack never rolled back"
            time.sleep(10)
        c.stopping.clear()
        with pytest.raises(GpuboxError, match="not complete") as e:
            c._stack()
        assert e.value.code == "cluster-failed"
    finally:
        cfn.delete_stack(StackName=name)
        cfn.get_waiter("stack_delete_complete").wait(StackName=name, WaiterConfig={"Delay": 10, "MaxAttempts": 60})


# --- the delete's steps ---


def test_a_delete_keeps_the_live_stack_of_another_app(frame, ro, home):
    dep, name = str(frame.dep), spec.names(str(frame.dep))["stack"]
    d = steps.Delete(_in(R, ro), dep, "other", _ledger(home, dep, ("stack", name)), _emit(home, dep))
    d._stack()
    assert d.receipt["kept"] == [f"stack {name} (not-owned: not this deployment's name and tags)"]


def test_a_delete_in_a_closed_region_fails_its_step(ro, closed, home):
    dep = _fake()
    hp = ("hyperpod-cluster", spec.names(dep)["hyperpod"])
    arn = f"arn:aws:sagemaker:{closed}:{sm.ACCOUNT}:cluster/abcdef012345"
    for led in (_ledger(home, dep, hp), _ledger(home, dep, hp, hyperpod_arn=arn)):
        with pytest.raises(GpuboxError):
            steps.Delete(_in(closed, ro), dep, "edges", led, _emit(home, dep)).run()
    with pytest.raises(GpuboxError, match="describe the stack"):
        steps.Delete(_in(closed, ro), dep, "edges", _ledger(home, dep), _emit(home, dep))._stack_of()


def test_a_denied_log_group_delete_is_an_aws_error(ro, home):
    dep = _fake()
    with pytest.raises(GpuboxError, match="log groups"):
        steps.Delete(_in(R, ro), dep, "edges", _ledger(home, dep), _emit(home, dep))._logs()


def test_the_verify_reads_each_kind_by_its_describe(ro, home):
    dep, a = _fake(), sm.ACCOUNT
    d = steps.Delete(_in(R, ro), dep, "edges", _ledger(home, dep), _emit(home, dep))
    for arn in (
        f"arn:aws:elasticloadbalancing:{R}:{a}:loadbalancer/net/gpubox-{dep}/0123456789abcdef",
        f"arn:aws:aps:{R}:{a}:workspace/ws-00000000-0000-0000-0000-000000000000",
        f"arn:aws:iam::{a}:role/gpubox-{dep}",
        f"arn:aws:iam::{a}:instance-profile/gpubox-{dep}",
    ):
        assert d._described(arn) is None, arn
    with pytest.raises(Exception, match="ValidationException"):  # an ID longer than AMP takes: not a gone answer
        d._described(f"arn:aws:aps:{R}:{a}:workspace/{'x' * 200}")


def test_the_verify_names_what_is_still_tagged(frame, home):
    """A parameter tagged with a deployment ID and nothing else: delete's verify finds it for its whole 5 min and the
    delete fails left-over, naming it."""
    dep = _fake()
    ssm, name = frame.s.client("ssm", region_name=R), f"/gpubox-test/{dep}"
    ssm.put_parameter(Name=name, Value="x", Type="String", Tags=ids.aws_tags(f"test-{frame.run}", dep))
    try:
        tagging = frame.s.client("resourcegroupstaggingapi", region_name=R)
        end = time.monotonic() + 300
        while not tagging.get_resources(TagFilters=[{"Key": "gpubox:deployment", "Values": [dep]}])[
            "ResourceTagMappingList"
        ]:
            assert time.monotonic() < end, "the tagging API never listed the parameter"
            time.sleep(10)
        with pytest.raises(GpuboxError, match="still tagged") as e:
            steps.Delete(frame.s, dep, f"test-{frame.run}", _ledger(home, dep), _emit(home, dep)).run()
        assert e.value.code == "left-over" and getattr(e.value, "receipt")["leftovers"] == ["ssm parameter"]  # noqa: B009
    finally:
        ssm.delete_parameter(Name=name)


def test_a_create_and_a_delete_the_profile_may_not_make_are_marked(home):
    """`gpubox cluster create`, approved, as a person whose profile only reads: the plan's reads pass, CreateStack is
    denied and the deployment is marked failed; its approved delete is denied at the log groups and marked
    down-incomplete. Nothing is made in AWS."""
    from tests.harness import testenv
    from tests.integration.aws import t2

    person = home / "person"
    (person / ".gpubox").mkdir(parents=True, mode=0o700)
    (person / ".gpubox" / "config.toml").write_text(
        f'[aws]\nprofile = "{sm.RO_PROFILE}"\nregion = "{R}"\nstack = "gpubox"\n', encoding="utf-8"
    )
    g = t2.T2(
        home=person, tmp=home, config=t2.write_config(home / "aws-config", testenv.aws_config()), admin=sm.session()
    )
    code, out = g.pty("cluster", "create", "--name", "rocreate", "--no-gpu", timeout=1800)
    assert code != 0, out[-3000:]
    dep = next(p.name for p in (person / ".gpubox" / "deployments").iterdir())
    get = lambda: json.loads((person / ".gpubox" / "index.json").read_text())["deployments"][dep]  # noqa: E731
    assert get()["state"] == "failed", out[-3000:]
    code, out = g.pty("cluster", "delete", "-d", dep, timeout=1800)
    assert code != 0 and get()["state"] == "down-incomplete", out[-3000:]


def test_a_stack_that_fails_to_delete_twice_is_named(home):
    """A deployment ID's own stack holding an S3 bucket with an object in it (private, CloudFormation's defaults):
    DeleteStack goes DELETE_FAILED, the retry too, and delete names it. The bucket is emptied and the stack deleted
    after."""
    s, dep = sm.session(), _fake()
    run = f"test-edges-{dep}"
    name, cfn, s3 = spec.names(dep)["stack"], s.client("cloudformation", region_name=R), s.client("s3", region_name=R)
    body = json.dumps({"Resources": {"B": {"Type": "AWS::S3::Bucket"}}, "Outputs": {"B": {"Value": {"Ref": "B"}}}})
    cfn.create_stack(StackName=name, TemplateBody=body, Tags=ids.aws_tags(run, dep))
    try:
        cfn.get_waiter("stack_create_complete").wait(StackName=name, WaiterConfig={"Delay": 10, "MaxAttempts": 60})
        bucket = cfn.describe_stacks(StackName=name)["Stacks"][0]["Outputs"][0]["OutputValue"]
        s3.put_object(Bucket=bucket, Key="keep", Body=b"x")
        d = steps.Delete(s, dep, run, _ledger(home, dep, ("stack", name)), _emit(home, dep))
        with pytest.raises(GpuboxError, match="DELETE_FAILED twice"):
            d._stack()
    finally:
        if bucket_of := [o["OutputValue"] for o in cfn.describe_stacks(StackName=name)["Stacks"][0].get("Outputs", [])]:
            s3.delete_object(Bucket=bucket_of[0], Key="keep")
        cfn.delete_stack(StackName=name)
        cfn.get_waiter("stack_delete_complete").wait(StackName=name, WaiterConfig={"Delay": 10, "MaxAttempts": 60})
