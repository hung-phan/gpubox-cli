import inspect

import pytest

from gpubox.targets.eks import kube

ZEROS = "0" * 12  # a placeholder account in API-shaped text, never a real one


def test_every_call_names_the_context_and_the_namespace_as_one_token_each():
    k = kube.Kube("ctx", "ns")
    assert k.argv("get", "rayservice", "gpubox-a-1") == [
        "kubectl",
        "--context=ctx",
        "--namespace=ns",
        "get",
        "rayservice",
        "gpubox-a-1",
    ]


@pytest.mark.parametrize(("ctx", "ns"), [("", "ns"), ("ctx", ""), ("a b", "ns"), ("ctx", "Bad_NS")])
def test_a_runner_without_both_is_refused(ctx, ns):
    with pytest.raises(ValueError):
        kube.Kube(ctx, ns)


@pytest.mark.parametrize(
    ("stderr", "code"),
    [
        (
            (
                'Error from server (Forbidden): rayservices.ray.io "x" is forbidden: User '
                f'"arn:aws:sts::{ZEROS}:assumed-role/admin/me" cannot get resource "rayservices"'
            ),
            "forbidden",
        ),
        ("Error from server (Forbidden): denied", "forbidden"),
        ("Unable to connect to the server: dial tcp 10.0.0.1:443: i/o timeout", "cluster-unreachable"),
        ('error: context "nope" does not exist', "context-missing"),
        ("getting credentials: exec: executable aws failed with exit code 255", "kube-credentials"),
        ("error: EOF\n", "kube-credentials"),  # kubectl's login prompt for a user with none, on a closed stdin
        ("W1023 12:00:00.000 warnings.go:70] a deprecation\nerror: EOF\n", "kube-credentials"),  # review M9
        ("Unable to connect to the server: EOF", "cluster-unreachable"),
        ("something else", "kubectl-failed"),
    ],
)
def test_kubectl_failures_have_one_code_each_and_no_arn(stderr, code):
    e = kube.classify(stderr, what="get the RayService", kube=kube.Kube("ctx", "ns"))
    assert (e.cls, e.code) == ("preflight", code)
    assert "arn:aws" not in e.cause and ZEROS not in e.cause
    assert "gpubox " not in e.fix.replace("a gpubox bug", "")  # a fix never names a gpubox command


def test_the_forbidden_fix_names_the_verb_the_resource_and_the_namespace():
    e = kube.classify('... (Forbidden) cannot get resource "rayservices" ...', what="x", kube=kube.Kube("ctx", "ns"))
    assert "can't get rayservices in ns" in e.fix


def test_the_region_comes_from_an_eks_arn_only():
    assert kube.region_of(f"arn:aws:eks:us-west-2:{ZEROS}:cluster/c") == "us-west-2"
    assert kube.region_of("k3d-gpubox-test") is None


def test_kubectl_is_named_only_by_argv_cluster_of_and_client_version():
    own = sum(
        inspect.getsource(f).count("KUBECTL")
        for f in (kube.Kube.argv, kube.cluster_of, kube.client_version, kube.check_context)
    )
    assert inspect.getsource(kube).count("KUBECTL") == own + 1  # +1: its definition


ARN_CTX = f"arn:aws:eks:us-west-2:{ZEROS}:cluster/c"


@pytest.mark.parametrize(
    "stderr",
    ['Forbidden: cannot get resource "pods"', "Unable to connect", 'error: context "x" does not exist', "other"],
)
def test_an_arn_named_context_is_scrubbed_from_every_cause_and_fix(stderr):
    e = kube.classify(stderr, what="x", kube=kube.Kube(ARN_CTX, "ns"))
    assert ZEROS not in e.cause + e.fix
    assert ZEROS not in kube.classify(stderr, what="x", kube=ARN_CTX).fix


def test_the_context_missing_fix_suggests_a_short_alias():
    e = kube.classify('error: context "x" does not exist', what="x", kube=kube.Kube(ARN_CTX, "ns"))
    assert "--alias <short-name>" in e.fix


def test_the_bare_context_wording_names_no_namespace():
    assert "-n " not in kube.classify("Unable to connect", what="x", kube="ctx").fix


def test_a_fix_names_the_context_as_typed_and_an_arn_context_scrubbed():
    """Review M7: scrub's resource-name rule turned a context named gpubox-... into <name>, so the fix couldn't be
    copied; only ARNs and account IDs are scrubbed from a context."""
    e = kube.classify("Unable to connect to the server", what="x", kube=kube.Kube("gpubox-test", "ns"))
    assert e.fix == "check the context: kubectl --context gpubox-test get rayservices -n ns"
    arn = f"arn:aws:eks:us-east-1:{ZEROS}:cluster/c"
    assert kube.shown_context(arn) == "<arn>" and kube.shown_context("team-ctx") == "team-ctx"


@pytest.mark.parametrize("kind", ["RayService", "ConfigMap"])
def test_only_the_rayservice_is_forced_and_every_apply_ends_its_requests_in_time(kind):
    """Ruling 38: --force-conflicts on the RayService's apply and diff only; ruling 39: --request-timeout=50s under
    teardown.LANDS_S, on the argv Kube.apply runs."""
    argv = kube.Kube("ctx", "ns").argv(*kube.apply_args(kind))
    assert "--request-timeout=50s" in argv and argv[-2:] == ["-f", "-"]
    forced = kind == "RayService"
    assert ("--force-conflicts" in argv, "--force-conflicts" in kube.diff_args(kind)) == (forced, forced)
    assert "--dry-run=server" in kube.apply_args(kind, dry_run=True)


def test_manifests_go_one_call_per_kind_in_order():
    cm, rs, cm2 = {"kind": "ConfigMap", "n": 1}, {"kind": "RayService"}, {"kind": "ConfigMap", "n": 2}
    assert kube.by_kind([cm, rs, cm2]) == [("ConfigMap", [cm, cm2]), ("RayService", [rs])]
