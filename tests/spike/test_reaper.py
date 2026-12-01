import contextlib

import pytest
from botocore.exceptions import ClientError

from tests.reaper import reap
from tests.spike import sm

RAY_CPU_TAG = "763104351884.dkr.ecr.us-east-1.amazonaws.com/ray:serve-ml-sagemaker-cpu-v1"


def test_delete_stack_refuses_a_gpubox_stack_the_harness_didnt_make():
    """Fix round 2, N-2 (the human's rule for a shared account: touch, modify or delete nothing you don't know):
    `--delete-stack` deletes the gpubox stack only when it carries gpubox:app=test-fixtures, the tag the harness
    creates it with; any other stack of that name is refused, naming it (delete_stack raises SystemExit with it,
    before the bucket check and the delete: test_stack_lock pins the order)."""
    ours = [{"Key": "gpubox:app", "Value": "test-fixtures"}]
    assert reap.foreign_stack({"StackName": "gpubox", "Tags": ours}) is None
    for tags in ([], [{"Key": "gpubox:app", "Value": "prod"}], [{"Key": "gpubox:app", "Value": "test-fixtures-ft"}]):
        why = reap.foreign_stack({"StackName": "gpubox", "Tags": tags})
        assert why is not None and "gpubox" in why and "gpubox:app=test-fixtures" in why, why
    assert reap.foreign_stack({"StackName": "gpubox"}) is not None


def test_a_fixture_sweep_of_a_foreign_gpubox_stack_is_refused_before_anything_is_found():
    """Fix round 3, R2-1: `--include-fixtures` (the bucket's weights/, bundles/, leases/ and spike/) or
    `--delete-stack` on an account whose gpubox stack isn't the harness's is refused, naming the stack, before any
    find or reap step (main calls fixture_refusal first: test_stack_lock pins the order). An absent stack is no
    refusal: the bucket check (foreign_bucket) still keeps an unknown bucket untouched."""
    ours = {"StackName": "gpubox", "Tags": [{"Key": "gpubox:app", "Value": "test-fixtures"}]}
    theirs = {"StackName": "gpubox", "Tags": [{"Key": "team", "Value": "ml"}]}
    for fixtures, delete in ((True, False), (False, True), (True, True)):
        assert reap.fixture_refusal(fixtures, delete, ours) is None
        assert reap.fixture_refusal(fixtures, delete, None) is None
        why = reap.fixture_refusal(fixtures, delete, theirs)
        assert why is not None and "gpubox stack" in why, why
        # Fix round 4, R3-3: unreadable is refused too: a describe that failed, or tags that aren't there to read
        why = reap.fixture_refusal(fixtures, delete, None, "AccessDenied: not allowed")
        assert why is not None and "couldn't read the gpubox stack" in why and "AccessDenied" in why, why
        for unreadable in (
            {"StackName": "gpubox"},
            {"StackName": "gpubox", "Tags": None},
            {"StackName": "gpubox", "Tags": ["gpubox:app=test-fixtures"]},
        ):
            assert reap.fixture_refusal(fixtures, delete, unreadable) is not None, unreadable
    assert reap.fixture_refusal(False, False, theirs) is None  # a run's or --all-test sweep: the bucket check decides
    assert reap.fixture_refusal(False, False, None, "AccessDenied: not allowed") is None


def test_no_object_is_deleted_from_a_bucket_without_the_test_fixtures_tag():
    """Fix round 3, R2-1: the bucket is picked by name (gpubox-<account>-<region>), so its own tags decide too.
    The stack template gives the bucket no Tags of its own; CloudFormation copies the stack's tags onto it, and the
    harness creates the stack with gpubox:app=test-fixtures. A bucket without that tag (no tag set at all, or another
    owner's) is never listed for a sweep or deleted from (find and _delete call _bucket_refusal: test_stack_lock pins
    the order)."""
    cfn = {"Key": "aws:cloudformation:stack-name", "Value": "gpubox"}
    assert reap.foreign_bucket("gpubox-b", [{"Key": "gpubox:app", "Value": "test-fixtures"}, cfn]) is None
    for tags in ([], [cfn], [{"Key": "gpubox:app", "Value": "x"}]):
        why = reap.foreign_bucket("gpubox-b", tags)
        assert why is not None and "gpubox-b" in why and "gpubox:app=test-fixtures" in why, why


def test_the_verify_sweep_fails_when_it_couldnt_check_the_bucket():
    """Fix round 3, R2-1: a bucket the reaper refuses is one it never looked in, so --verify can't say nothing is
    left there: it fails, naming the refusal (main passes _bucket_refusal's reason to verdict)."""
    code, message = reap.verdict([], [], bucket_refused="s3://gpubox-b doesn't carry gpubox:app=test-fixtures")
    assert code == 1 and "VERIFY FAILED" in message and "s3://gpubox-b" in message, message
    assert reap.verdict([], [], bucket_refused=None) == (0, "verify: no test-* resources left")


BUCKET = "gpubox-123456789012-us-east-1"
TAGGED = [{"Key": "gpubox:app", "Value": "test-fixtures"}, {"Key": "aws:cloudformation:stack-name", "Value": "gpubox"}]


def _bucket_reads() -> dict[str, str | None]:
    """foreign_bucket's answer for each kind of tag read: tagged, untagged (no tag set, or another app's), and
    unreadable (GetBucketTagging failed: the profile may lack s3:GetBucketTagging)."""
    return {
        "tagged": reap.foreign_bucket(BUCKET, TAGGED),
        "untagged": reap.foreign_bucket(BUCKET, []),
        "another app": reap.foreign_bucket(BUCKET, [{"Key": "gpubox:app", "Value": "x"}]),
        "unreadable": reap.foreign_bucket(BUCKET, None, "AccessDenied: Access Denied"),
    }


def test_finds_bucket_listing_comes_only_from_a_bucket_whose_tags_prove_it_is_the_harnesss():
    """Fix round 4, R3-3 and R3-4: find's S3 decision is bucket_sweep (pure): the prefixes it lists and whether it
    lists the leases. A bucket whose tags were read and carry gpubox:app=test-fixtures gets the sweep its flags ask
    for; an untagged one, and one whose tags couldn't be read, get nothing listed at all. A failed tag read refuses
    that bucket only: it names the error, and find still sweeps the endpoints and models (test_stack_lock pins that
    _bucket_refusal never raises on a ClientError and that find lists only what bucket_sweep returns)."""
    reads = _bucket_reads()
    assert reads["tagged"] is None
    assert reap.bucket_sweep(None, "x-0a0a0a", False, ("bundles/k",)) == (
        ["spike/x-0a0a0a/", "leases/spike/x-0a0a0a/", "bundles/k"],
        True,
    )
    # M1c Task 12a: the session sweep takes every test run's outputs too (a training T2's deployment starts test-, so
    # its runs/<id>/ does); one run's own sweep doesn't, and datasets/ is shared like weights/ and bundles/
    assert reap.bucket_sweep(None, None, False, ()) == (["spike/", "leases/spike/", "runs/test-"], True)
    assert reap.bucket_sweep(None, None, True, ()) == (
        ["spike/", "leases/spike/", "runs/test-", "weights/", "bundles/", "datasets/", "leases/"],
        False,
    )
    assert reap.bucket_sweep(None, "x-0a0a0a", True, ()) == (["spike/x-0a0a0a/", "leases/spike/x-0a0a0a/"], True)
    for kind in ("untagged", "another app", "unreadable"):
        why = reads[kind]
        assert why is not None and f"s3://{BUCKET}" in why and "gpubox:app=test-fixtures" in why, (kind, why)
        for run_id, fixtures in ((None, True), (None, False), ("x-0a0a0a", False), ("x-0a0a0a", True)):
            assert reap.bucket_sweep(why, run_id, fixtures, ("bundles/k",)) == ([], False), (kind, run_id)
    unreadable = reads["unreadable"]
    assert unreadable is not None and "AccessDenied: Access Denied" in unreadable
    assert "s3:GetBucketTagging" in unreadable


def test_no_object_is_deleted_unless_its_buckets_tags_prove_it_is_the_harnesss():
    """Fix round 4, R3-3 and R3-4: _delete's decision is delete_refusal (pure), on the bucket an S3 item lives in
    (s3_bucket): an untagged bucket and one whose tags couldn't be read refuse that item, naming it and why; a
    tagged one doesn't, and an item outside S3 is never the bucket check's. reap marks a refused item stuck and goes
    on with the rest, so the verify names it (test_stack_lock pins the raise and the catch)."""
    reads = _bucket_reads()
    prefix = {"kind": "s3-prefix", "name": f"s3://{BUCKET}/spike/x-0a0a0a/"}
    lease = {"kind": "s3-object", "name": f"s3://{BUCKET}/leases/weights/k/x-0a0a0a"}
    endpoint = {"kind": "endpoint", "name": "gpubox-x-0a0a0a"}
    assert reap.s3_bucket(prefix) == BUCKET and reap.s3_bucket(lease) == BUCKET and reap.s3_bucket(endpoint) is None
    for item in (prefix, lease):
        assert reap.delete_refusal(item, reads["tagged"]) is None
        for kind in ("untagged", "another app", "unreadable"):
            why = reap.delete_refusal(item, reads[kind])
            assert why == f"refusing to delete {item['name']}: {reads[kind]}", (kind, why)
    assert reap.delete_refusal(endpoint, reads["untagged"]) is None


def test_the_verify_fails_naming_a_bucket_it_couldnt_read_and_still_names_what_the_run_left():
    """Fix round 4, R3-4: a failed tag read refuses only the bucket, so the sweep still deletes the run's endpoints
    and models, and --verify fails naming the bucket and the error, and every leftover it found too."""
    unreadable = _bucket_reads()["unreadable"]
    model = {"kind": "model", "name": "gpubox-gliner2-base-v1-3fa9c2-0a1b2c3d"}
    code, message = reap.verdict([model], [], bucket_refused=unreadable)
    assert code == 1 and f"s3://{BUCKET}" in message and "AccessDenied" in message, message
    assert f"  model {model['name']}" in message.splitlines(), message
    code, message = reap.verdict([], [], bucket_refused=unreadable)
    assert code == 1 and message.startswith("VERIFY FAILED") and "AccessDenied" in message, message


def test_an_empty_run_id_is_refused_and_every_sweep_without_one_takes_the_session_lock(capsys):
    """Fix round 4, R3-5: `--run ""` (say `--run "$RUN"` with RUN unset) would sweep spike/ whole, every session's,
    with no lock: parse refuses an empty or blank run id. The lock decision is sweep_needs_lock (pure): an apply
    without a run id (its S3 sweep is spike/ whole), or with the fixtures or the stack, takes the session lock; one
    run's own reap doesn't (docs/verification.md); a listing deletes nothing. bucket_sweep refuses an empty run id too."""
    for blank in ("", "  "):
        with pytest.raises(SystemExit) as refused:
            reap.parse(["--run", blank, "--apply"])
        assert refused.value.code == 2 and "--run needs a run id" in capsys.readouterr().err
    assert reap.parse(["--run", "x-0a0a0a"]).run == "x-0a0a0a"
    assert reap.sweep_needs_lock(None, True, False, False)  # --all-test --apply, --verify
    assert reap.sweep_needs_lock("", True, False, False)  # an empty run id that got past parse: spike/ whole
    assert reap.sweep_needs_lock("x-0a0a0a", True, True, False) and reap.sweep_needs_lock("x-0a0a0a", True, False, True)
    assert not reap.sweep_needs_lock("x-0a0a0a", True, False, False)
    assert not reap.sweep_needs_lock(None, False, True, True)
    with pytest.raises(ValueError, match="empty run id"):
        reap.bucket_sweep(None, "", False, ())


def test_reaper_never_touches_non_test_apps():
    assert reap._wanted("test-m0a-123456", None, False)
    assert not reap._wanted("test-fixtures", None, False)
    assert reap._wanted("test-fixtures", None, True)
    assert not reap._wanted("gliner2-base-v1", None, False)
    assert not reap._wanted("test-m0a-123456", "m0b-999999", False)


def test_reaper_takes_only_test_apps_lineage():
    """SageMaker makes a lineage Action and Context per endpoint and IC and copies their gpubox:* tags (Task 9's T2
    run); they outlive the endpoint. The reaper takes those of test apps only, from GetResources' tag mappings."""
    arn = "arn:aws:sagemaker:us-east-1:123456789012"

    def mapping(kind: str, name: str, app: str | None) -> dict:
        tags = [{"Key": "gpubox:deployment", "Value": "m0a-123456"}]
        return {
            "ResourceARN": f"{arn}:{kind}/{name}",
            "Tags": tags + ([{"Key": "gpubox:app", "Value": app}] if app else []),
        }

    mappings = [
        mapping("context", "gpubox-m0a-123456-1791767496-aws-endpoint", "test-m0a-123456"),
        mapping("action", "gpubox-m0a-123456-1791767496-1-aws-endpoint", "test-m0a-123456"),
        mapping("context", "gpubox-hero-0a0a0a-1791767496-aws-endpoint", "gliner2-base-v1"),  # a real app's
        mapping("action", "gpubox-m0a-123456-1791767642-aws-inference-component", None),  # no gpubox:app tag
        mapping("context", "gpubox-fixture-1791767642-aws-inference-component", "test-fixtures"),
        mapping("artifact", "0123456789abcdef", "test-m0a-123456"),  # not a kind the reaper deletes
    ]
    picked = [(i["kind"], i["name"]) for i in reap.tagged(mappings, None, False)]
    assert picked == [
        ("context", "gpubox-m0a-123456-1791767496-aws-endpoint"),
        ("action", "gpubox-m0a-123456-1791767496-1-aws-endpoint"),
    ]
    assert [i["name"] for i in reap.tagged(mappings, "m0a-123456", False)] == [n for _, n in picked]
    assert reap.tagged(mappings, "m0b-999999", False) == []
    assert ("context", "gpubox-fixture-1791767642-aws-inference-component") in {
        (i["kind"], i["name"]) for i in reap.tagged(mappings, None, True)
    }
    assert all(reap.ORDER.index(k) > reap.ORDER.index("model") for k in reap.LINEAGE)


def test_reaper_takes_test_training_jobs_their_streams_and_only_the_spike_stack():
    """The fine-tuning spikes (2026-10-12): training jobs tagged with a test app are reaped (stopped first, then
    deleted), with their trial components and their streams in the account-wide /aws/sagemaker/TrainingJobs group.
    Other apps' jobs, trial components and streams, and the spike stack's fixture tag, are never taken without
    --include-fixtures."""
    arn = "arn:aws:sagemaker:us-east-1:123456789012:training-job"
    tc = "arn:aws:sagemaker:us-east-1:123456789012:experiment-trial-component"
    mappings = [
        {"ResourceARN": f"{arn}/gpubox-ft-s1-abc123-a", "Tags": [{"Key": "gpubox:app", "Value": "test-ft-s1-abc123"}]},
        {"ResourceARN": f"{arn}/gpubox-hero-0a0a0a", "Tags": [{"Key": "gpubox:app", "Value": "gliner2-base-v1"}]},
        {"ResourceARN": f"{arn}/musicsonic-sft-20260402", "Tags": [{"Key": "team", "Value": "musicsonic"}]},
        {"ResourceARN": f"{arn}/gpubox-ft-fixture", "Tags": [{"Key": "gpubox:app", "Value": "test-fixtures-ft"}]},
        {  # SageMaker's own trial component for the job, with the job's tags: it outlives DeleteTrainingJob (S1)
            "ResourceARN": f"{tc}/gpubox-ft-s1-abc123-a-aws-training-job",
            "Tags": [{"Key": "gpubox:app", "Value": "test-ft-s1-abc123"}],
        },
        {
            "ResourceARN": f"{tc}/musicsonic-sft-20260402-aws-training-job",
            "Tags": [{"Key": "team", "Value": "musicsonic"}],
        },
    ]
    assert [(i["kind"], i["name"]) for i in reap.tagged(mappings, None, False)] == [
        ("training-job", "gpubox-ft-s1-abc123-a"),
        ("trial-component", "gpubox-ft-s1-abc123-a-aws-training-job"),
    ]
    assert [i["name"] for i in reap.tagged(mappings, "ft-s1-abc123", False)] == [
        "gpubox-ft-s1-abc123-a",
        "gpubox-ft-s1-abc123-a-aws-training-job",
    ]
    assert reap.tagged(mappings, "ft-s3-999999", False) == []
    assert "gpubox-ft-fixture" in {i["name"] for i in reap.tagged(mappings, None, True)}
    assert not reap._wanted("test-fixtures-ft", None, False)
    assert not reap._wanted("test-fixtures-ft", "ft-s1-abc123", False)

    streams = [
        "gpubox-ft-s1-abc123-a/algo-1-1791800000",
        "gpubox-ft-s1-abc123-b/algo-1-1791800100",  # its job is already deleted, so only a per-run sweep takes it
        "gpubox-ft-s1-abc1234/algo-1-1791800200",  # another run whose ID starts the same
        "gpubox-hero-0a0a0a/algo-1-1791800300",
        "musicsonic-sft-20260402/algo-1-1791800400",
    ]
    assert reap.stream_job(streams[0]) == "gpubox-ft-s1-abc123-a"
    assert reap.training_streams(streams, {"gpubox-ft-s1-abc123-a"}, None) == [streams[0]]
    assert reap.training_streams(streams, set(), "ft-s1-abc123") == streams[:2]
    assert reap.training_streams(streams, set(), None) == []

    spike = {
        "StackName": "gpubox-ft-spike",
        "StackStatus": "CREATE_COMPLETE",
        "Tags": [{"Key": "gpubox:app", "Value": "test-fixtures-ft"}],
    }
    assert reap.spike_stack_wanted(spike, include_fixtures=True)
    assert not reap.spike_stack_wanted(spike, include_fixtures=False)
    assert not reap.spike_stack_wanted({**spike, "StackName": "gpubox"}, include_fixtures=True)  # the shared stack
    assert not reap.spike_stack_wanted({**spike, "Tags": [{"Key": "gpubox:app", "Value": "x"}]}, include_fixtures=True)
    assert not reap.spike_stack_wanted({**spike, "StackStatus": "DELETE_COMPLETE"}, include_fixtures=True)

    order = reap.ORDER.index
    assert order("training-job") < order("trial-component") < order("stack")  # the jobs before the roles they use
    assert order("training-job") < order("log-stream") < order("s3-prefix")


def test_reaper_takes_a_test_runs_own_stack_before_its_roles():
    """The benchmark spike's per-run role stack (gpubox-test-<run>, tagged test-<run>) comes back from the tagging API:
    the reaper takes it, before the roles it holds, so verify never reports a stack it left. The kept gpubox stack and
    the fine-tuning spike stack are never taken this way (their own rules: delete_stack, spike_stack_wanted)."""
    arn = "arn:aws:cloudformation:us-east-1:123456789012:stack"

    def mapping(name: str, app: str) -> dict:
        return {"ResourceARN": f"{arn}/{name}/0a0a0a0a-0000", "Tags": [{"Key": "gpubox:app", "Value": app}]}

    mappings = [
        mapping("gpubox-test-perf-l-0a0a0a", "test-perf-l-0a0a0a"),
        mapping("gpubox", "test-fixtures"),
        mapping("gpubox-ft-spike", "test-fixtures-ft"),
        mapping("someone-elses", "test-perf-l-0a0a0a"),  # not a gpubox test name: never
    ]
    assert [(i["kind"], i["name"]) for i in reap.tagged(mappings, "perf-l-0a0a0a", True)] == [
        ("stack", "gpubox-test-perf-l-0a0a0a")
    ]
    assert reap.tagged(mappings, "perf-l-1b1b1b", False) == []
    assert reap.ORDER.index("stack") < reap.ORDER.index("iam-role")


def test_a_prefix_never_names_the_whole_bucket_or_a_shared_key(capsys):
    """--prefix takes no lock (--run <id> --apply), so it never names the whole bucket or covers or lies in a shared,
    content-addressed prefix (weights/, bundles/, leases/) that parallel sessions hold leases on. A run's own keys, and
    its test-<run> keys under weights/ and bundles/ (the perf and ds spikes'), are still reaped."""
    run = "r-0a0a0a"
    bundle, weights = f"bundles/{'a' * 64}.tar.gz", f"weights/org--model/{'f' * 40}/"
    for p in (
        "",
        "weights",
        "weights/",
        "wei",
        "b",
        "bundles",
        "lea",
        "leases/x",
        bundle,
        weights,
        "weights/test-x/",
        "s",
        "spike/",
        "spike/x-0b0b0b/",
        "d",  # M1c Task 12a: datasets/ is shared, and runs/ holds every run's outputs
        f"datasets/{'c' * 64}/",
        "runs",
        "runs/",
        "runs/test-",
        "runs/test-r-0b0b0b/",
    ):  # another run's spike keys too
        with pytest.raises(SystemExit) as refused:
            reap.parse(["--run", run, "--apply", "--prefix", p])
        assert refused.value.code == 2 and f"--prefix {p!r}" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # the message names what each refused prefix would reach (fix round 1, 12a)
        reap.parse(["--run", run, "--apply", "--prefix", "runs/test-r-0b0b0b/"])
    err = capsys.readouterr().err
    assert "weights/, bundles/, datasets/, leases/" in err and "another run's keys under spike/ or runs/" in err, err
    own = [f"spike/{run}/x.txt", f"weights/test-{run}/", f"bundles/test-{run}/", f"runs/{run}/"]
    assert reap.parse(["--run", run, *(x for p in own for x in ("--prefix", p))]).prefix == own
    with pytest.raises(SystemExit):  # no run: no key under weights/ is its own
        reap.parse(["--all-test", "--prefix", f"weights/test-{run}/"])


def test_reaper_takes_only_test_ecr_repos():
    """Deployment-spec spike C pushes to gpubox/test-byoc-<run> (inside the 0.7 PullOwnImages scope) and to
    gpubox-test-foreign-<run> (outside it). The reaper takes a repository only when its name has one of those test
    prefixes AND its gpubox:app tag is a test app, from either the name sweep's records or the tagging API's mappings.
    A user's gpubox/<name> repo is never taken, even if someone tagged it test-*."""
    arn = "arn:aws:ecr:us-east-1:123456789012:repository/"

    def repo(name: str, app: str | None) -> dict:
        tags = [{"Key": "gpubox:deployment", "Value": "ds-c-111111"}]
        return {"name": name, "arn": arn + name, "tags": tags + ([{"Key": "gpubox:app", "Value": app}] if app else [])}

    repos = [
        repo("gpubox/test-byoc-ds-c-111111", "test-ds-c-111111"),  # this run's: taken
        repo("gpubox-test-foreign-ds-c-111111", "test-ds-c-111111"),  # this run's, outside gpubox/*: taken
        repo("gpubox/test-byoc-ds-c-222222", "test-ds-c-222222"),  # another run's: taken only by --all-test
        repo("gpubox/my-server", "test-ds-c-111111"),  # a user's repo, mis-tagged: never
        repo("gpubox/test-untagged", None),  # no gpubox:app: never
        repo("gpubox/test-real-app", "my-app"),  # a real app's tag: never
        repo("team/test-thing", "test-ds-c-111111"),  # not a gpubox test prefix: never
        repo("gpubox/test-fixture-cache", "test-fixtures"),  # fixtures: only with include_fixtures
    ]
    names = [i["name"] for i in reap.ecr_repos(repos, None, False)]
    assert names == [
        "gpubox/test-byoc-ds-c-111111",
        "gpubox-test-foreign-ds-c-111111",
        "gpubox/test-byoc-ds-c-222222",
    ]
    assert [i["name"] for i in reap.ecr_repos(repos, "ds-c-111111", False)] == names[:2]
    assert "gpubox/test-fixture-cache" in [i["name"] for i in reap.ecr_repos(repos, None, True)]
    assert {i["kind"] for i in reap.ecr_repos(repos, None, True)} == {"ecr-repository"}
    mappings = [{"ResourceARN": r["arn"], "Tags": r["tags"]} for r in repos]
    assert [i["name"] for i in reap.tagged(mappings, None, False)] == names
    # Deleted after the Models and ICs that reference the images, and before the bucket prefixes.
    assert reap.ORDER.index("model") < reap.ORDER.index("ecr-repository") < reap.ORDER.index("s3-prefix")


def test_reaper_takes_only_tagged_test_roles_the_stack_doesnt_name():
    """A test's short-lived IAM role (gpubox-test-<run>, tagged gpubox:app=test-<run>; P6's trust test made one, and
    no test does now, but a crash then could have left one): the reaper takes a gpubox-test-* role only when its tag
    is a test app's, and keeps (and reports) one the kept stack's DeployPrincipals still names: deleting it would make
    every later stack update fail on an invalid principal. Never gpubox's own roles, never an untagged one."""
    roles = [
        {"RoleName": "gpubox-test-p6t-0a1b2c", "Arn": "arn:aws:iam::123456789012:role/gpubox-test-p6t-0a1b2c"},
        {"RoleName": "gpubox-test-p6t-111111", "Arn": "arn:aws:iam::123456789012:role/gpubox-test-p6t-111111"},
        {"RoleName": "gpubox-runtime", "Arn": "arn:aws:iam::123456789012:role/gpubox-runtime"},
        {"RoleName": "gpubox-test-untagged", "Arn": "arn:aws:iam::123456789012:role/gpubox-test-untagged"},
        {"RoleName": "gpubox-test-fixture", "Arn": "arn:aws:iam::123456789012:role/gpubox-test-fixture"},
    ]
    tags = {
        "gpubox-test-p6t-0a1b2c": {"gpubox:app": "test-p6t-0a1b2c"},
        "gpubox-test-p6t-111111": {"gpubox:app": "test-p6t-111111"},
        "gpubox-runtime": {"gpubox:app": "test-p6t-0a1b2c"},
        "gpubox-test-fixture": {"gpubox:app": "test-fixtures"},
    }
    take, keep = reap.test_roles(roles, tags, {roles[1]["Arn"]}, None)
    assert [i["name"] for i in take] == ["gpubox-test-p6t-0a1b2c"]
    assert [i["name"] for i in keep] == ["gpubox-test-p6t-111111"]
    assert {i["kind"] for i in take + keep} == {"iam-role"} and take[0]["arn"] == roles[0]["Arn"]
    assert reap.test_roles(roles, tags, set(), "p6t-0a1b2c")[0] == take
    assert reap.test_roles(roles, tags, set(), "p6t-999999") == ([], [])
    assert reap.ORDER[-1] == "iam-role"  # after everything: nothing else is deleted with it

    # The S3-mode test apps' Pod Identity roles (gpubox-eks-<deployment>, an ID init picks): the run's tag and the
    # harness's marker, both. A person's own gpubox-eks-<id> role never has the marker, so it is never a candidate,
    # whatever its gpubox:app (2026-10-30: the old exact names gpubox-eks-hp-<run>-s3 never matched; 58 leaked).
    arn = "arn:aws:iam::123456789012:role/"
    names = (
        "gpubox-eks-distilbert-ner-0a1b2c",
        "gpubox-eks-qwen3-0-6b-3d4e5f",
        "gpubox-eks-prod-a1b2c3",
        "gpubox-eks-chat-6a7b8c",
    )
    eks = [{"RoleName": n, "Arn": arn + n} for n in names]
    marked = {"gpubox:app": "test-r1", reap.TEST_ROLE[0]: reap.TEST_ROLE[1]}
    eks_tags = {
        names[0]: marked,
        names[1]: {**marked, "gpubox:app": "test-r2"},  # another run's: only a sweep of every run takes it
        names[2]: {"gpubox:app": "test-r1"},  # the tag a person could copy, without the marker: never
        names[3]: {reap.TEST_ROLE[0]: reap.TEST_ROLE[1]},  # the marker without a test tag: never
    }
    assert [i["name"] for i in reap.test_roles(eks, eks_tags, set(), "r1")[0]] == [names[0]]
    assert [i["name"] for i in reap.test_roles(eks, eks_tags, set(), None)[0]] == list(names[:2])


def test_a_stack_mid_change_or_failed_keeps_every_test_role():
    """The kept stack's trust lists decide which test role may go, but only once the stack has settled: an update or
    rollback in flight (or a failed one) may yet name a role, and deleting it then wedges the stack on an invalid
    principal. So while its status ends in _IN_PROGRESS or _FAILED, every test role is kept, saying why. Each list
    entry is stripped, as CloudFormation trims a CommaDelimitedList's items; no stack names none."""
    arn = "arn:aws:iam::123456789012:role/"
    roles = [{"RoleName": f"gpubox-test-p6t-{n}", "Arn": f"{arn}gpubox-test-p6t-{n}"} for n in ("0a1b2c", "111111")]
    tags = {r["RoleName"]: {"gpubox:app": f"test-{r['RoleName'][12:]}"} for r in roles}
    params = {"DeployPrincipals": f"{arn}admin, {roles[1]['Arn']} ", "AllowedRegions": "us-east-1"}
    assert reap.stack_hold("UPDATE_COMPLETE", params) == ({f"{arn}admin", roles[1]["Arn"]}, None)
    assert reap.stack_hold(None, {}) == (set(), None)
    settled = reap.role_items(roles, tags, "UPDATE_ROLLBACK_COMPLETE", params, None)
    assert [(i["name"], i.get("stuck")) for i in settled] == [
        ("gpubox-test-p6t-0a1b2c", None),
        ("gpubox-test-p6t-111111", "named by the gpubox stack's parameters"),
    ]
    for status in (
        "UPDATE_IN_PROGRESS",
        "UPDATE_COMPLETE_CLEANUP_IN_PROGRESS",
        "UPDATE_ROLLBACK_IN_PROGRESS",
        "UPDATE_ROLLBACK_FAILED",
    ):
        items = reap.role_items(roles, tags, status, params, None)
        assert [(i["name"], i["stuck"]) for i in items] == [
            (r["RoleName"], f"the gpubox stack is {status}") for r in roles
        ], status
    assert [i.get("stuck") for i in reap.role_items(roles, tags, None, {}, "p6t-111111")] == [None]


def test_the_verify_names_why_a_kept_role_is_still_there():
    """A role the stack still names is never deleted (reap skips a `stuck` item), so the verify fails, saying why."""
    role = {"kind": "iam-role", "name": "gpubox-test-p6t-111111", "stuck": "named by the gpubox stack's parameters"}
    code, message = reap.verdict([role], [role])
    assert code == 1 and message.splitlines()[-1] == (
        "  iam-role gpubox-test-p6t-111111 (named by the gpubox stack's parameters)"
    )


@pytest.mark.aws
def test_reaper_deletes_tagged_model_alarm_and_prefix():
    run = sm.new_run("r")
    bucket = sm.stack_outputs(run.session)["BucketName"]
    run.session.client("s3").put_object(Bucket=bucket, Key=run.prefix + "x.txt", Body=b"x")
    sm.create_model(
        run,
        "model",
        RAY_CPU_TAG,
        data={"S3Uri": f"s3://{bucket}/{run.prefix}", "S3DataType": "S3Prefix", "CompressionType": "None"},
    )
    run.session.client("cloudwatch").put_metric_alarm(
        AlarmName=run.name("alarm"),
        MetricName="NoCapacityInvocationFailures",
        Namespace="AWS/SageMaker",
        Statistic="Maximum",
        Period=60,
        EvaluationPeriods=1,
        Threshold=1,
        ComparisonOperator="GreaterThanOrEqualToThreshold",
        Tags=run.tags(),
    )
    found = reap.find(run.session, run.run_id)
    assert {i["kind"] for i in found} >= {"model", "alarm", "s3-prefix"}, found
    assert reap.reap(run.session, found, apply=True) == []
    assert reap.find(run.session, run.run_id) == []


@pytest.mark.aws
def test_reaper_name_sweep_finds_untagged_lag():
    run = sm.new_run("r")
    sm.create_model(run, "model", RAY_CPU_TAG)
    swept = reap._by_name(run.session, run.run_id, False)
    assert [(i["kind"], i["name"]) for i in swept] == [("model", run.name("model"))]
    assert sm.teardown(run) == []


@pytest.mark.aws
def test_teardown_runs_on_failure():
    run = sm.new_run("r")
    with pytest.raises(RuntimeError):
        try:
            sm.create_model(run, "model", RAY_CPU_TAG)
            raise RuntimeError("simulated test failure after a create")
        finally:
            left = sm.teardown(run)
    assert left == []
    assert reap.find(run.session, run.run_id) == []


def test_the_reaper_takes_only_test_source_buckets_and_keys_in_the_test_regions():
    """test_t2_local_weights' private buckets (gpubox-test-src-<hex>) and customer-managed keys: each needs the test tag
    (never test-fixtures), a region the tests use, and for a bucket the name prefix; _delete re-checks the item."""
    app = {"gpubox:app": "test-gpubox-test-src-0a1b2c3d"}
    name = "gpubox-test-src-0a1b2c3d"
    for region in ("us-east-1", "us-west-2"):
        assert reap.source_wanted("src-bucket", name, app, region, None, False)
        assert reap.source_wanted("kms-key", "arn:aws:kms:x", {"gpubox:app": "test-kms-src"}, region, None, False)
    assert not reap.source_wanted("src-bucket", name, app, "eu-west-1", None, False)  # another region
    assert not reap.source_wanted("kms-key", "k", {"gpubox:app": "test-kms-src"}, "eu-west-1", None, False)
    assert not reap.source_wanted("src-bucket", "gpubox-prod-data", app, "us-west-2", None, False)  # not the name
    assert not reap.source_wanted("src-bucket", name, {}, "us-west-2", None, False)  # untagged
    for frame_tag in ({"gpubox:deployment": "test-r1-0a1b2c"}, {"aws:cloudformation:stack-name": "gpubox-test-r1"}):
        assert not reap.source_wanted("kms-key", "k", {"gpubox:app": "test-r1", **frame_tag}, "us-east-1", None, False)
    assert not reap.source_wanted("src-bucket", name, {"gpubox:app": "prod"}, "us-west-2", None, False)  # not a test
    fixtures = {"gpubox:app": "test-fixtures"}
    assert not reap.source_wanted("kms-key", "k", fixtures, "us-east-1", None, False)
    assert reap.source_wanted("kms-key", "k", fixtures, "us-east-1", None, True)
    assert not reap.source_wanted("src-bucket", name, app, "us-west-2", "other-run", False)
    bucket = {"kind": "src-bucket", "name": name, "region": "us-west-2", "app": app["gpubox:app"]}
    assert reap.source_refusal(bucket) is None
    for bad in ({"name": "gpubox-other"}, {"region": "eu-west-1"}, {"app": "prod"}, {"app": "test-fixtures"}):
        assert "refusing to delete" in (reap.source_refusal({**bucket, **bad}) or "")
    assert reap.source_refusal({"kind": "model", "name": "m"}) is None
    assert reap.ORDER.index("s3-object") < reap.ORDER.index("src-bucket") < reap.ORDER.index("kms-key")


@pytest.mark.aws
def test_reaper_empties_a_test_source_bucket_and_schedules_its_key_and_touches_no_other():
    """One tagged versioned bucket (a version and a delete marker in it) in us-west-2 and one tagged key in us-east-1
    are found, emptied and deleted, and scheduled for deletion (a key pending deletion counts as gone); a bucket with
    the right name and a non-test tag, and one with a test tag and another name, are not found and survive."""
    run = sm.new_run("src")
    s3 = run.session.client("s3", region_name="us-west-2")
    kms = run.session.client("kms", region_name="us-east-1")
    where = {"CreateBucketConfiguration": {"LocationConstraint": "us-west-2"}}
    ours, foreign_tag, foreign_name = (
        f"gpubox-test-src-{run.run_id}",
        f"gpubox-test-src-f{run.run_id}",
        f"gpubox-x-{run.run_id}",
    )
    key = ""
    try:
        for bucket, app in ((ours, run.app), (foreign_tag, "prod"), (foreign_name, run.app)):
            s3.create_bucket(Bucket=bucket, **where)
            s3.put_bucket_tagging(Bucket=bucket, Tagging={"TagSet": [{"Key": "gpubox:app", "Value": app}]})
        s3.put_bucket_versioning(Bucket=ours, VersioningConfiguration={"Status": "Enabled"})
        s3.put_object(Bucket=ours, Key="a", Body=b"x")
        s3.delete_object(Bucket=ours, Key="a")  # a delete marker over a version
        key = kms.create_key(Description="gpubox reaper test", Tags=[{"TagKey": "gpubox:app", "TagValue": run.app}])[
            "KeyMetadata"
        ]["Arn"]
        found = reap.find(run.session, run.run_id)
        assert [(i["kind"], i["name"]) for i in found if i["kind"] in reap.SRC_KINDS] == [
            ("src-bucket", ours),
            ("kms-key", key),
        ], found
        assert reap.reap(run.session, found, apply=True) == []
        assert kms.describe_key(KeyId=key)["KeyMetadata"]["KeyState"] == "PendingDeletion"
        assert reap.find(run.session, run.run_id) == []  # a key pending deletion is no longer found
        names = {b["Name"] for b in s3.list_buckets(Prefix="gpubox-", BucketRegion="us-west-2")["Buckets"]}
        assert ours not in names and {foreign_tag, foreign_name} <= names
    finally:
        with contextlib.suppress(ClientError):  # only when the reap above failed: the reaper's own emptying
            reap._delete(run.session, {"kind": "src-bucket", "name": ours, "region": "us-west-2", "app": run.app})
        for bucket in (foreign_tag, foreign_name):
            with contextlib.suppress(ClientError):
                s3.delete_bucket(Bucket=bucket)
        if key and kms.describe_key(KeyId=key)["KeyMetadata"]["KeyState"] == "Enabled":
            kms.schedule_key_deletion(KeyId=key, PendingWindowInDays=7)


def test_reaper_takes_only_reaped_deployments_leases():
    """Leases (`leases/<blob key>/<deployment>`) of live non-test deployments are never reaped: a per-run reap takes
    that deployment's own lease and its fake `test-<run>-*` ones, an --all-test reap the leases of the deployments it
    found plus `test-*` ones, and only --include-fixtures takes the whole leases/ prefix."""
    w = "leases/weights/fastino--gliner2-base-v1/f9634218e53580c56edf0de97ca1a7d3f1c2354e"
    run = "gliner2-base-v1-3fa9c2"
    assert reap.lease_owned(f"{w}/{run}", run, set())
    assert reap.lease_owned(f"{w}/test-{run}-other", run, set())
    assert not reap.lease_owned(f"{w}/gliner2-base-v1-0b0b0b", run, set())  # a live non-test deployment's
    assert not reap.lease_owned(f"{w}/{run}0", run, set()) and not reap.lease_owned(f"{w}/test-x-other", run, set())
    assert reap.lease_owned(f"{w}/{run}", None, {run}) and reap.lease_owned(f"{w}/test-x-other", None, set())
    assert not reap.lease_owned(f"{w}/gliner2-base-v1-0b0b0b", None, {run})
    assert reap.ORDER.index("s3-object") > reap.ORDER.index("model")


HOLD_USERS = """import fcntl, pathlib, sys
d = pathlib.Path(sys.argv[1]); d.mkdir(exist_ok=True)
fh = open(d / "stack-users.lock", "w")
fcntl.flock(fh, fcntl.LOCK_SH)      # a live test session holds stack-users.lock shared
print("held", flush=True)
sys.stdin.read()                     # until the parent closes our stdin
"""


@pytest.mark.parametrize(
    "flags",
    [
        ("--all-test", "--apply"),
        ("--run", "x-0a0a0a", "--include-fixtures", "--apply"),
        ("--all-test", "--apply", "--delete-stack"),
    ],
)
def test_the_reaper_cli_refuses_a_sweep_while_another_session_runs(tmp_path, flags):
    """Item 9: a sweep (--apply with --all-test, --include-fixtures or --delete-stack) takes stack-setup.lock and
    probes stack-users.lock exactly as aws_stack does; while another session holds it, the reaper refuses before any
    AWS call (this test's environment has no AWS config at all). The lock folder is the test's own
    (GPUBOX_TEST_LOCAL); the reaper writes nothing into HOME."""
    import subprocess
    import sys
    from pathlib import Path

    home, locks, repo = tmp_path / "home", tmp_path / "locks", Path(__file__).resolve().parents[2]
    home.mkdir()
    env = {
        "HOME": str(home),
        "PATH": "/usr/bin:/bin",
        "GPUBOX_TEST_LOCAL": str(tmp_path),
        "AWS_CONFIG_FILE": str(tmp_path / "no-aws-config"),
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "no-credentials"),
        "AWS_EC2_METADATA_DISABLED": "true",
    }
    other = subprocess.Popen(
        [sys.executable, "-c", HOLD_USERS, str(locks)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert other.stdout is not None and other.stdout.readline().strip() == "held"
        r = subprocess.run(
            [sys.executable, "-m", "tests.reaper.reap", *flags],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
        )
        assert r.returncode != 0 and "another test session is running" in r.stderr, (r.returncode, r.stderr)
        assert str(locks / "stack-users.lock") in r.stderr and "--force" in r.stderr and r.stdout == ""
        assert (locks / "stack-setup.lock").exists() and list(home.iterdir()) == []
    finally:
        if other.stdin is not None:
            other.stdin.close()
        other.wait(10)


def test_the_reapers_sweep_locks_default_to_the_shared_integration_folder(tmp_path, monkeypatch):
    """A sweep takes the same lock files as aws_stack: tests/harness/testenv.py locks_dir(), shared by every worktree. With no
    session running, it holds both until the sweep ends."""
    monkeypatch.setenv("GPUBOX_TEST_LOCAL", str(tmp_path / "local"))
    held = reap.sweep_locks(force=False)
    try:
        assert sorted(p.name for p in (tmp_path / "local" / "locks").iterdir()) == [
            "stack-setup.lock",
            "stack-users.lock",
        ]
    finally:
        for fh in held:
            fh.close()


def test_the_verify_sweep_fails_on_anything_a_run_left_but_lineage():
    """After `make test-aws`, whether it passed or failed: anything a test's own teardown and the last session's sweep
    missed fails the verify, by kind and name, once the sweep has deleted what it could. SageMaker's lineage entities
    don't (they outlive `down` by design, and the tagging index lists them late), and a clean account passes."""
    model = {"kind": "model", "name": "gpubox-gliner2-base-v1-3fa9c2-0a1b2c3d"}
    alarm = {"kind": "alarm", "name": "gpubox-gliner2-base-v1-3fa9c2-wake-alarm"}
    spike = {"kind": "s3-prefix", "name": "s3://gpubox-123456789012-us-east-1/spike/"}
    lineage = {"kind": "context", "name": "gpubox-gliner2-base-v1-3fa9c2-1791767496-aws-endpoint"}
    assert reap.verdict([], []) == (0, "verify: no test-* resources left")
    assert reap.verdict([lineage], []) == (0, "verify: no test-* resources left (1 lineage entities removed)")
    ghost = {**model, "present": False}  # deleted by its test's down a minute ago, still in the tagging index
    late = "1 already deleted, listed late by the tagging index"
    assert reap.verdict([ghost, lineage], []) == (
        0,
        f"verify: no test-* resources left (1 lineage entities removed; {late})",
    )
    code, message = reap.verdict([model, alarm, spike, lineage], [])
    assert code == 1 and message.splitlines() == [
        "VERIFY FAILED: the test run left 3 test-* resource(s); the sweep deleted what it could:",
        f"  model {model['name']}",
        f"  alarm {alarm['name']}",
        f"  s3-prefix {spike['name']}",
    ]
    stuck = {**model, "delete_error": "ResourceInUse: busy"}
    code, message = reap.verdict([stuck], [stuck])
    assert code == 1 and message.splitlines()[-2:] == [
        "STILL THERE after the sweep (1): delete these by hand (reap --all-test --apply):",
        f"  model {model['name']} (ResourceInUse: busy)",
    ]
    assert reap.verdict([lineage], [lineage])[0] == 1  # what the sweep couldn't delete fails it, whatever its kind


@pytest.mark.parametrize("flag", [["--include-fixtures"], ["--delete-stack"], ["--force"], ["--prefix", "weights/"]])
def test_the_verify_never_takes_fixtures_the_stack_or_a_live_sessions_resources(flag, capsys):
    """--verify is --all-test --apply: every test-* resource, never the kept stack, its weights/ and bundles/ caches,
    the fixtures or the leases' prefix, and never under a live session (no --force)."""
    a = reap.parse(["--verify"])
    assert (a.verify, a.all_test, a.apply, a.include_fixtures, a.delete_stack, a.force) == (
        True,
        True,
        True,
        False,
        False,
        False,
    )
    with pytest.raises(SystemExit) as refused:
        reap.parse(["--verify", *flag])
    assert refused.value.code == 2 and f"--verify takes no {flag[0]}" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        reap.parse(["--verify", "--run", "x-0a0a0a"])  # one run or the whole sweep, not both


def _reaper_env(tmp_path, account: str = "123456789012") -> dict:
    """An environment for the reaper CLI that names a test account and a profile `.env` can't override, with a
    credential_process that fails: no step here can reach AWS. Its lock folder is tmp_path/locks."""
    config = tmp_path / "aws-config"
    config.write_text("[profile test-admin]\ncredential_process = /bin/false\n", encoding="utf-8")
    (tmp_path / "home").mkdir(exist_ok=True)
    return {
        "HOME": str(tmp_path / "home"),
        "PATH": "/usr/bin:/bin",
        "GPUBOX_TEST_LOCAL": str(tmp_path),
        "GPUBOX_AWS_ACCOUNT": account,
        "GPUBOX_AWS_PROFILE": "test-admin",
        "GPUBOX_AWS_CONFIG_FILE": str(config),
        "GPUBOX_AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "no-credentials"),
        "AWS_EC2_METADATA_DISABLED": "true",
    }


def test_the_verify_refuses_while_another_session_runs(tmp_path):
    """The verify sweep takes the sweep locks like any --all-test --apply: while another session holds
    stack-users.lock it deletes nothing, fails loudly, and says when to run it again (before any AWS call)."""
    import subprocess
    import sys
    from pathlib import Path

    locks, repo = tmp_path / "locks", Path(__file__).resolve().parents[2]
    other = subprocess.Popen(
        [sys.executable, "-c", HOLD_USERS, str(locks)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert other.stdout is not None and other.stdout.readline().strip() == "held"
        r = subprocess.run(
            [sys.executable, "-m", "tests.reaper.reap", "--verify"],
            cwd=repo,
            env=_reaper_env(tmp_path),
            capture_output=True,
            text=True,
        )
        assert r.returncode == 1 and r.stderr.startswith("VERIFY NOT RUN: another test session is running"), r.stderr
        assert (
            str(locks / "stack-users.lock") in r.stderr
            and "`python -m tests.reaper.reap --verify` once it ends" in r.stderr
        )
        assert r.stdout == "" and list((tmp_path / "home").iterdir()) == []
    finally:
        if other.stdin is not None:
            other.stdin.close()
        other.wait(10)


def test_the_verify_skips_when_no_test_account_is_set(tmp_path):
    """No account in `.env`: no AWS test could have run, so there's nothing to verify (and no lock is taken)."""
    import subprocess
    import sys
    from pathlib import Path

    r = subprocess.run(
        [sys.executable, "-m", "tests.reaper.reap", "--verify"],
        cwd=Path(__file__).resolve().parents[2],
        env=_reaper_env(tmp_path, account=""),
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0 and "verify: skipped, no test account to check" in r.stderr, r.stderr
    assert "GPUBOX_AWS_ACCOUNT" in r.stderr and not (tmp_path / "locks").exists()


def test_verify_names_the_model_prefixes_no_lease_holds():
    """Review E-14: a T2 that fails before down leaves bundles/models/<digest>/, a second copy of the weights, which
    the shared-prefix rule keeps from every per-test reap. The verify sweep names it (storage, not compute)."""
    held, left = "a" * 64, "b" * 64
    prefixes = [f"bundles/models/{held}/", f"bundles/models/{left}/"]
    lease_keys = [f"leases/bundles/models/{held}/gpubox-x"]
    assert reap.unleased_models(prefixes, lease_keys) == [f"bundles/models/{left}/"]
    assert reap.unleased_models([], lease_keys) == []
    # M1c Task 12a: a training T2 that fails before down leaves datasets/<digest>/ the same way: named, never deleted
    assert reap.UNLEASED == ("bundles/models/", "datasets/", "bundles/eks/")
    # M4b Task 9 fix round 1: an EKS deployment's own copy, bundles/eks/<id>/<digest>/, leased under its own path
    eks = ["bundles/eks/test-a-0a0a0a/", "bundles/eks/test-b-0b0b0b/"]
    assert reap.unleased_models(eks, [f"leases/bundles/eks/test-a-0a0a0a/{held}/test-a-0a0a0a"]) == [eks[1]]
    data = [f"datasets/{held}/", f"datasets/{left}/"]
    assert reap.unleased_models(data, [f"leases/datasets/{held}/test-r-0a0a0a"]) == [f"datasets/{left}/"]
    # final review M9: one deployment's superseded copy is named too, each <digest>/ checked against its own lease
    tree = {
        "bundles/eks/": ["bundles/eks/test-a-0a0a0a/"],
        "bundles/eks/test-a-0a0a0a/": [f"bundles/eks/test-a-0a0a0a/{held}/", f"bundles/eks/test-a-0a0a0a/{left}/"],
        "datasets/": [f"datasets/{held}/"],
    }
    found = reap.prefixes_at(lambda prefix: tree.get(prefix, []), "bundles/eks/")
    assert reap.unleased_models(found, [f"leases/bundles/eks/test-a-0a0a0a/{held}/test-a-0a0a0a"]) == [
        f"bundles/eks/test-a-0a0a0a/{left}/"
    ]
    assert reap.prefixes_at(lambda prefix: tree.get(prefix, []), "datasets/") == [f"datasets/{held}/"]


def test_the_reaper_takes_a_training_t2s_job_trial_streams_and_leases_and_no_other_runs():
    """M1c Task 12a: a training T2's deployment starts test- (t2.init_train), its app is test-<deployment>, its job
    gpubox-<deployment>-<hash8>, the trial component <job>-aws-training-job, its streams <job>/algo-1-<epoch>, and its
    leases leases/<blob>/<deployment>. One run's reap (run id: the deployment) takes those, never another run's whose
    ID starts the same, nor a non-test app's."""
    dep, other = "test-cli-0a0a0a", "test-cli-0a0a0a1"
    job, theirs = f"gpubox-{dep}-1a2b3c4d", f"gpubox-{other}-5e6f7a8b"
    arn = "arn:aws:sagemaker:us-east-1:123456789012"

    def mapping(kind: str, name: str, app: str) -> dict:
        return {"ResourceARN": f"{arn}:{kind}/{name}", "Tags": [{"Key": "gpubox:app", "Value": app}]}

    mappings = [
        mapping("training-job", job, f"test-{dep}"),
        mapping("experiment-trial-component", f"{job}-aws-training-job", f"test-{dep}"),
        mapping("training-job", theirs, f"test-{other}"),
        mapping("training-job", "gpubox-my-run-0a0a0a-1a2b3c4d", "my-run-0a0a0a"),  # a real run's: never
    ]
    assert [(i["kind"], i["name"]) for i in reap.tagged(mappings, dep, False)] == [
        ("training-job", job),
        ("trial-component", f"{job}-aws-training-job"),
    ]
    assert {i["name"] for i in reap.tagged(mappings, None, False)} == {job, f"{job}-aws-training-job", theirs}
    streams = [f"{job}/algo-1-1791800000", f"{theirs}/algo-1-1791800100", "gpubox-my-run-0a0a0a-1a2b3c4d/algo-1-1"]
    assert reap.training_streams(streams, set(), dep) == streams[:1]
    assert reap.training_streams(streams, {job, theirs}, None) == streams[:2]
    blob = f"leases/datasets/{'c' * 64}"
    assert reap.lease_owned(f"{blob}/{dep}", dep, set())
    assert not reap.lease_owned(f"{blob}/{other}", dep, set()) and not reap.lease_owned(
        f"{blob}/my-run-0a0a0a", None, set()
    )


# ---- M4e ruling 70: Auto Mode's instances (`auto-node`) ----------------------------------------------------------


def test_auto_node_found_only_for_an_owned_frame():
    tag = reap.spec.AUTO_TAG
    pages = [
        {
            "Reservations": [
                {
                    "Instances": [
                        {
                            "InstanceId": "i-1",
                            "State": {"Name": "running"},
                            "Tags": [{"Key": tag, "Value": "gpubox-test-ab12cd34-3f9a1c"}],
                        },
                        {
                            "InstanceId": "i-2",
                            "State": {"Name": "running"},
                            "Tags": [{"Key": tag, "Value": "someone-else"}],
                        },
                        {
                            "InstanceId": "i-3",
                            "State": {"Name": "terminated"},
                            "Tags": [{"Key": tag, "Value": "gpubox-test-ab12cd34-3f9a1c"}],
                        },
                        {
                            "InstanceId": "i-4",
                            "State": {"Name": "stopped"},
                            "Tags": [{"Key": tag, "Value": "gpubox-test-ffffffff-000000"}],
                        },
                    ]
                }
            ]
        }
    ]
    assert reap.auto_node_ids(pages, ["gpubox-test-ab12cd34-3f9a1c"]) == ["i-1"]
    items = reap.auto_node_items(pages, ["gpubox-test-ab12cd34-3f9a1c"])
    assert items == [
        {"kind": "auto-node", "name": "i-1", "arn": "i-1"},
        {"kind": "auto-node", "name": "i-4", "arn": "i-4", "stuck": reap.UNPROVEN},
    ]
    assert reap.ORDER.index("auto-node") == reap.ORDER.index("stack") + 1


def test_the_session_sweep_reads_the_marks_tests_leave(tmp_path, monkeypatch):
    """2026-11-02: a dead EKS test deployment's leases and bundles/eks/<id>/ copies carry no test prefix or tag;
    T2.cli marks each deployment a test made, and only the session sweep reads the marks."""
    monkeypatch.setenv("GPUBOX_TEST_LOCAL", str(tmp_path))
    assert reap.marked_deployments() == set()
    (reap.testenv.deployments_dir() / "qwen3-0-6b-a6921a").touch()
    assert reap.marked_deployments() == {"qwen3-0-6b-a6921a"}
    assert oct(reap.testenv.deployments_dir().stat().st_mode)[-3:] == "700"


def test_the_foreign_eks_stack_is_taken_by_name_and_tags_never_the_kept_run():
    """2026-11-17: tests/harness/foreign_eks.py's stack is the reaper's only as foreign-eks-<run> with both harness
    tags agreeing; the sweep keeps the run the harness keeps up (its state file), --run takes it; each is a frame stack
    (the pre-step, and its Auto Mode nodes by exact name)."""
    tags = [{"Key": "test:harness", "Value": "foreign-eks"}, {"Key": "test:run", "Value": "0a1b2c3d"}]
    ours = {"StackName": "foreign-eks-0a1b2c3d", "StackId": "sid", "StackStatus": "CREATE_COMPLETE", "Tags": tags}
    item = {"kind": "stack", "name": "foreign-eks-0a1b2c3d", "arn": "sid", "frame": True}
    assert reap.foreign_eks_stacks([ours], None, set()) == [item]
    assert reap.foreign_eks_stacks([ours], "0a1b2c3d", {"0a1b2c3d"}) == [item]
    assert reap.foreign_eks_stacks([ours], None, {"0a1b2c3d"}) == []
    assert reap.foreign_eks_stacks([ours], "ffffffff", set()) == []
    for bad in (
        {**ours, "StackName": "foreign-eks-0a1b2c3d-x"},
        {**ours, "Tags": tags[:1]},
        {**ours, "Tags": [tags[0], {"Key": "test:run", "Value": "ffffffff"}]},
        {**ours, "Tags": [{"Key": "test:harness", "Value": "other"}, tags[1]]},
        {**ours, "StackStatus": "DELETE_COMPLETE"},
    ):
        assert reap.foreign_eks_stacks([bad], None, set()) == [], bad
    node = {
        "InstanceId": "i-9",
        "State": {"Name": "running"},
        "Tags": [{"Key": "eks:eks-cluster-name", "Value": "foreign-eks-0a1b2c3d"}],
    }
    pages = [{"Reservations": [{"Instances": [node]}]}]
    assert reap.auto_node_items(pages, ["foreign-eks-0a1b2c3d"]) == [{"kind": "auto-node", "name": "i-9", "arn": "i-9"}]
    assert reap.auto_node_items(pages, []) == []


def test_the_kept_foreign_run_is_the_harness_state_file(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUBOX_TEST_LOCAL", str(tmp_path))
    assert reap.foreign_eks_kept() == set()
    (tmp_path / "foreign-eks").mkdir()
    (tmp_path / "foreign-eks" / "state.json").write_text('{"run": "0a1b2c3d"}')
    assert reap.foreign_eks_kept() == {"0a1b2c3d"}
