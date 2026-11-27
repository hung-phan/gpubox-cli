import json

import pytest

from tests.harness import kube_harness as kh

NS = "gpubox-test"


def test_a_protected_or_other_k3d_cluster_is_refused_by_name():
    with pytest.raises(kh.Refused, match="not-ours"):
        kh.refuse_protected_k3d("not-ours", ("not-ours", "other"))
    with pytest.raises(kh.Refused):
        kh.refuse_protected_k3d("some-cluster", ())
    kh.refuse_protected_k3d("gpubox-test", ("not-ours",))  # ours passes


def cluster(tmp_path, owned, confined=None):
    return kh.Cluster(
        kubeconfig=tmp_path / "k",
        admin_context="admin",
        cluster_name="c",
        protected=("team-a",),
        owned=owned,
        confined=confined,
    )


def refused(rule, *args, data=None, ns=NS):
    """`args` refused by the grammar (no cluster needed: check_words runs before any child), naming `rule`."""
    with pytest.raises(kh.Refused, match=f"rule '{rule}'"):
        kh.check_words(args, ns, data)


def doc(kind, name="x", **meta):
    return {"apiVersion": "v1", "kind": kind, "metadata": {"name": name, **meta}}


def items(*docs):
    return json.dumps({"apiVersion": "v1", "kind": "List", "items": list(docs)}).encode()


def test_only_gpubox_test_is_ever_a_test_namespace(tmp_path):
    for owned_ in (True, False):
        c = cluster(tmp_path, owned_)
        for ns in ("default", "kube-system", "team-a", "gpubox-test-2", ""):
            with pytest.raises(kh.Refused):
                kh.refuse_namespace(ns, c)
        kh.refuse_namespace("gpubox-test", c)


def test_the_operator_namespace_only_on_our_own_k3d_cluster(tmp_path):
    kh.refuse_namespace("kuberay-system", cluster(tmp_path, True), operator=True)
    with pytest.raises(kh.Refused):  # an operator on a cluster the harness doesn't own is never touched
        kh.refuse_namespace("kuberay-system", cluster(tmp_path, False), operator=True)
    with pytest.raises(kh.Refused):
        kh.refuse_namespace("kuberay-system", cluster(tmp_path, True))


@pytest.mark.parametrize(
    ("labels", "verdict"),
    [
        ({"gpubox.test/owner": "harness", "gpubox.test/run": "r1"}, "ours"),
        ({"gpubox.test/owner": "harness", "gpubox.test/run": "r0"}, "leftover"),
        ({}, "foreign"),
        ({"gpubox.test/owner": "someone", "gpubox.test/run": "r1"}, "foreign"),
    ],
)
def test_namespace_ownership_reads_both_labels(labels, verdict):
    assert kh.owned({"metadata": {"labels": labels}}, "r1") == verdict


# Every way the review and the re-review got past the old deny lists, and the old cases (Task 1 fix rounds 1 and 2)
@pytest.mark.parametrize(
    ("rule", "args"),
    [
        # moving off the namespace or context: no short flags at all, and these long ones are no verb's
        ("flag-form", ("get", "pods", "-A")),
        ("flag", ("get", "pods", "--all-namespaces=true")),
        ("flag-form", ("get", "pods", "-n", "default")),
        ("flag", ("get", "pods", "--namespace=default")),
        ("flag-form", ("get", "pods", "-ndefault")),
        ("flag-form", ("get", "pods", "--context", "other")),
        ("flag", ("get", "pods", "--kubeconfig=/elsewhere")),
        ("flag-form", ("get", "pods", "-wA")),
        ("flag-form", ("get", "pods", "-Aw")),
        ("flag-form", ("get", "pods", "-wn", "other")),
        ("flag-form", ("logs", "-fn", "other", "p")),
        ("flag", ("get", "pods", "--as=system:admin")),
        # a value given as its own argument, read as the target (re-review 2)
        ("flag-form", ("delete", "-l", "pod", "namespace", "kube-system")),
        ("flag-form", ("delete", "--selector", "pod", "namespace", "kube-system")),
        ("verb", ("label", "--field-manager", "pod", "namespace", "kube-system", "a=b")),
        ("flag-form", ("patch", "--field-manager", "pod", "ns", "kube-system", "--patch={}")),
        # every positional is checked, not only the first (re-review 1)
        ("positionals", ("delete", "pod/x", "namespace/kube-system")),
        ("positionals", ("delete", "pod/x", "node/n1")),
        ("positionals", ("delete", "pod", "x", "y")),
        ("positionals", ("delete", "namespace", "kube-system")),
        ("positionals", ("delete", "ns", NS)),
        ("positionals", ("delete", "pod,ns", "x")),
        ("positionals", ("delete", "crd", "rayservices.ray.io")),
        ("positionals", ("delete", "service", "x")),  # Services are KubeRay's: read, never written
        ("positionals", ("patch", "clusterrole", "x", "--type=merge", "--patch={}")),
        ("positionals", ("get", "nodes")),
        ("positionals", ("get", "namespace", NS)),  # only namespace_doc reads it, with its own argv
        ("positionals", ("logs", "a", "b")),
        ("positionals", ("logs", "node/n1")),
        ("positionals", ("exec", "p", "q", "--", "true")),
        ("positionals", ("port-forward", "--address=127.0.0.1", "svc/x", ":8000", ":8265")),
        ("positionals", ("port-forward", "--address=127.0.0.1", "deployment/x", ":8000")),
        ("positionals", ("create", "token", "x")),  # Task 8's confinement setup has its own argv
        ("positionals", ("delete", "ingresses.networking.k8s.io/x")),  # read only: the harness never writes them
        ("positionals", ("patch", "gateway", "x", "--type=merge", "--patch={}")),
        # the last --raw or --filename wins in kubectl: each flag at most once (re-review 3)
        ("flag-once", ("get", "--raw=/api/v1/namespaces/gpubox-test/pods", "--raw=/api/v1/namespaces/kube-system")),
        ("flag-form", ("get", "--raw", "/api/v1/namespaces/gpubox-test/pods", "--raw", "/api/v1/namespaces/x")),
        ("flag-once", ("apply", "--filename=-", "--filename=evil.yaml")),
        ("flag-form", ("apply", "-f", "-", "-f", "evil.yaml")),
        ("stdin", ("apply", "--filename=evil.yaml")),
        ("stdin", ("apply", "--filename=https://example.com/x.yaml")),
        # prune, recursion, --all (re-review 4)
        ("flag", ("apply", "--filename=-", "--prune=true", "--selector=a=b")),
        ("flag", ("apply", "--filename=-", "--prune-allowlist=core/v1/Namespace")),
        ("flag-form", ("apply", "--filename=-", "-R")),
        ("flag", ("apply", "--filename=-", "--recursive=true")),
        ("flag", ("delete", "pods", "--all=true")),
        ("flag-form", ("apply", "-k", "dir")),
        # --raw: a plain path under the namespace only, for get and delete (re-review 5)
        ("raw", ("get", "--raw=/api/v1/namespaces/gpubox-test/%2e%2e/kube-system")),
        ("raw", ("get", "--raw=/api/v1/namespaces/gpubox-test/../kube-system/pods")),
        ("raw", ("get", "--raw=/api/v1/namespaces/gpubox-test//pods")),
        ("raw", ("get", "--raw=/api/v1/namespaces/gpubox-test/")),
        ("raw", ("get", "--raw=/api/v1/namespaces/gpubox-test/pods?watch=1")),
        ("raw", ("get", "--raw=/api/v1/secrets")),
        ("raw", ("get", "--raw=/api/v1/namespaces/gpubox-test-2/pods")),
        ("raw", ("delete", "--raw=/api/v1/namespaces/kube-system")),
        ("raw", ("delete", "--raw=/api/v1/namespaces/gpubox-test")),  # the namespace itself: delete_namespace's alone
        ("raw", ("delete", "--raw=/api/v1/namespaces/gpubox-test/")),
        ("raw", ("get", "pods", "--raw=/api/v1/namespaces/gpubox-test/pods")),
        ("flag", ("patch", "--raw=/api/v1/namespaces/gpubox-test/pods/x")),
        # verbs outside the grammar (re-review 6 and the old refused verbs)
        ("verb", ("drain", "node-1")),
        ("verb", ("cordon", "node-1")),
        ("verb", ("run", "x", "--image=y")),
        ("verb", ("expose", "pod", "x")),
        ("verb", ("debug", "node/n")),
        ("verb", ("proxy",)),
        ("verb", ("cp", "kube-system/pod:/etc/x", "x")),
        ("verb", ("config", "use-context", "other")),
        ("verb", ("config", "set-context", "--current", "--namespace=x")),
        ("verb", ("auth", "reconcile", "--filename=-")),
        ("verb", ("scale", "deployment/x", "--replicas=0")),
        ("verb", ("replace", "--filename=-")),
        ("verb", ("my-plugin", "x")),
        ("verb", ("--v=5", "delete", "namespace", "x")),
        ("flag", ("get", "pods", "--proxy-url=http://x")),
        # `--` only before exec's command: after it kubectl reads positionals
        ("separator", ("get", "--", "namespace", "kube-system")),
        ("separator", ("delete", "--", "namespace", "kube-system")),
        # port-forward on loopback only
        ("loopback", ("port-forward", "svc/x", ":8000")),
        ("loopback", ("port-forward", "--address=0.0.0.0", "svc/x", ":8000")),
    ],
)
def test_the_grammar_refuses_naming_its_rule(rule, args):
    refused(rule, *args)


@pytest.mark.parametrize(
    "manifest",
    [
        doc("Namespace", "kube-system"),
        doc("Namespace", NS),  # only create_namespace writes the namespace object
        doc("ClusterRole"),
        doc("ClusterRoleBinding"),
        doc("CustomResourceDefinition"),
        doc("ConfigMap", namespace="kube-system"),
        doc("Service"),
        {"apiVersion": "v1", "kind": "List", "items": [doc("ConfigMap"), doc("ClusterRoleBinding")]},
        {"apiVersion": "v1", "kind": "List", "items": [doc("ConfigMap"), doc("Role", namespace="default")]},
    ],
)
def test_a_stdin_manifest_item_cluster_scoped_or_elsewhere_is_refused(manifest):
    if manifest["kind"] == "Service":  # only a server-side dry run may name one
        refused("manifest", "apply", "--dry-run=client", "--filename=-", data=json.dumps(manifest).encode())
    for verb in ("create", "apply", "delete", "diff"):
        refused("manifest", verb, "--filename=-", data=json.dumps(manifest).encode())


@pytest.mark.parametrize("data", [b"kind: Namespace\nmetadata: {name: x}\n", None, b"[]", b'{"kind": "List"}'])
def test_a_manifest_the_guards_cant_read_is_refused(data):
    refused("manifest", "apply", "--filename=-", data=data)


def test_a_write_verb_without_its_stdin_manifest_is_refused():
    refused("positionals", "apply")
    refused("positionals", "create", "configmap", "x", "--filename=-")


def test_a_port_forward_command_line_cant_carry_a_manifest(tmp_path):
    with pytest.raises(kh.Refused, match="rule 'manifest'"):  # kubectl_argv sees no input
        kh.kubectl_argv(cluster(tmp_path, True), "create", "--filename=-", namespace=NS)


@pytest.mark.parametrize(
    ("args", "data"),
    [
        (("create", "--filename=-", "--output=json"), items(doc("ConfigMap"), doc("RayService", namespace=NS))),
        (
            ("apply", "--server-side=true", "--dry-run=server", "--filename=-"),
            items(doc("ConfigMap"), doc("RayService")),
        ),
        (
            ("create", "--filename=-"),
            items(
                doc("Pod"),
                doc("ServiceAccount"),
                doc("Role"),
                doc("RoleBinding"),
                doc("ResourceQuota"),
                doc("NetworkPolicy"),
            ),
        ),
        (
            ("apply", "--dry-run=server", "--filename=-"),
            items(doc("Service")),
        ),  # gpubox expose's check: nothing is made
        (("diff", "--server-side=true", "--filename=-"), items(doc("ConfigMap"))),
        (("delete", "--filename=-"), items(doc("ConfigMap"))),
        (("delete", "pod", "x", "--wait=false"), None),
        (("delete", "rayservices.ray.io/x"), None),
        (("patch", "configmap", "x", "--type=merge", '--patch={"data": {}}'), None),
        (("delete", "--raw=/api/v1/namespaces/gpubox-test/pods/x"), None),
        (("get", "--raw=/api/v1/namespaces/gpubox-test"), None),
        (("get", "--raw=/api/v1/namespaces/gpubox-test/pods/x/log"), None),
        (("get", "pods", "--selector=ray.io/group=cpu", "--output=json"), None),
        (("get", "rayservice", "gpubox-x", "--output=json"), None),
        (("get", "svc", "--output=json"), None),
        (("get", "events", "--output=json"), None),
        (("get", "endpointslices", "--selector=kubernetes.io/service-name=x", "--output=json"), None),
        (("get", "ingresses.networking.k8s.io", "--output=json"), None),
        (("get", "gateways.gateway.networking.k8s.io", "--output=json"), None),
        (("get", "httproutes.gateway.networking.k8s.io", "--output=json"), None),
        (("describe", "pod/x"), None),
        (("wait", "rayservice/x", "--for=condition=Ready", "--timeout=60s"), None),
        (("logs", "p", "--container=ray-head", "--previous=true"), None),
        (("logs", "pod/p", "--tail=50"), None),
        (
            (
                "exec",
                "p",
                "--container=ray-head",
                "--stdin=true",
                "--",
                "bash",
                "-c",
                "kubectl delete ns kube-system -A",
            ),
            None,
        ),
        (("top", "pod", "--containers=true", "--no-headers=true"), None),
        (("port-forward", "--address=127.0.0.1", "svc/x-serve-svc", ":8000"), None),
        (("explain", "rayservice.spec"), None),
        (("auth", "can-i", "delete", "namespaces"), None),
        (("config", "view", "--minify=true", "--output=json"), None),
    ],
)
def test_what_the_tiers_do_in_the_namespace_still_passes(tmp_path, args, data):
    assert kh._argv(cluster(tmp_path, True), args, NS, input=data)[4:] == list(args)


def test_the_operator_deployment_is_read_only_on_our_own_cluster(tmp_path):
    args = ("get", "deployment", "kuberay-operator", "--output=json")
    kh._argv(cluster(tmp_path, True), args, "kuberay-system", operator=True)
    with pytest.raises(kh.Refused):
        kh._argv(cluster(tmp_path, False, confined=tmp_path / "confined"), args, "kuberay-system", operator=True)


def test_a_shared_cluster_runs_the_generic_kubectl_only_with_the_confined_kubeconfig(tmp_path):
    args = ("get", "pods", "--output=json")
    with pytest.raises(kh.Refused, match="rule 'credentials'"):  # no confined kubeconfig yet: nothing runs
        kh.kubectl_argv(cluster(tmp_path, False), *args, namespace=NS)
    with pytest.raises(kh.Refused, match="rule 'credentials'"):
        kh.kubectl(cluster(tmp_path, False), *args, namespace=NS)
    confined = tmp_path / "confined"
    argv = kh.kubectl_argv(cluster(tmp_path, False, confined=confined), *args, namespace=NS)
    assert argv[1:4] == [f"--kubeconfig={confined}", f"--context={NS}", f"--namespace={NS}"]


def test_our_own_cluster_uses_admin_until_a_confined_kubeconfig_is_there(tmp_path):
    args = ("get", "pods")
    assert kh.kubectl_argv(cluster(tmp_path, True), *args, namespace=NS)[1:3] == [
        f"--kubeconfig={tmp_path / 'k'}",
        "--context=admin",
    ]
    confined = tmp_path / "confined"
    owned = cluster(tmp_path, True, confined=confined)
    assert kh.kubectl_argv(owned, *args, namespace=NS)[1] == f"--kubeconfig={confined}"
    assert (
        kh.kubectl_argv(owned, *args, namespace="kuberay-system", operator=True)[1] == f"--kubeconfig={tmp_path / 'k'}"
    )


def test_admin_credentials_serve_only_the_namespace_lifecycle_with_their_own_argv(tmp_path):
    shared = cluster(tmp_path, False)  # no confined kubeconfig: the generic kubectl is refused, the lifecycle isn't
    argv = kh._admin_argv(shared, "get", "namespace", NS, "--output=json")
    assert argv[1:] == [
        f"--kubeconfig={tmp_path / 'k'}",
        "--context=admin",
        f"--namespace={NS}",
        "get",
        "namespace",
        NS,
        "--output=json",
    ]
    protected = kh.Cluster(
        kubeconfig=tmp_path / "k", admin_context="admin", cluster_name="c", protected=(NS,), owned=False
    )
    with pytest.raises(kh.Refused, match="protected"):
        kh._admin_argv(protected, "get", "namespace", NS)


@pytest.mark.parametrize(
    ("ports", "ok"),
    [
        ("6443/tcp -> 127.0.0.1:41234\n", True),
        ("6443/tcp -> 0.0.0.0:41234\n", False),
        ("6443/tcp -> 127.0.0.1:41234\n6443/tcp -> [::]:41234\n", False),
        ("", False),  # nothing published: no API to reach, so not the cluster k3d_up asked for
    ],
)
def test_the_node_publishes_on_loopback_only(ports, ok):
    assert kh.loopback_only(ports) is ok


def test_admin_reads_name_only_what_the_runner_cant_read(tmp_path):
    with pytest.raises(kh.Refused, match="reads only"):
        kh.admin_names(cluster(tmp_path, False), "secrets")


def test_the_eks_admin_env_drops_the_shell_s_aws_credentials(tmp_path, monkeypatch):
    """With an admin's profile and files, no shell credential or role variable reaches its `aws` (botocore takes
    those over AWS_PROFILE); k3d's admin env is child_env as it was."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "shell-key")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "shell-token")
    monkeypatch.setenv("AWS_PROFILE", "shell-profile")
    aws = {"AWS_PROFILE": "eks-test", "AWS_CONFIG_FILE": "/c", "AWS_SHARED_CREDENTIALS_FILE": "/k"}
    env = kh._aws_env(tmp_path, aws)
    assert aws.items() <= env.items() and not {"AWS_ACCESS_KEY_ID", "AWS_SESSION_TOKEN"} & env.keys()
    assert env["KUBECONFIG"] == kh.os.devnull
    assert kh._aws_env(tmp_path, {}) == kh.child_env(tmp_path)


def test_the_runner_s_role_can_t_touch_the_quota_the_policy_or_rbac():
    """Fix round 1's ruling: the runner reads the namespace's quotas and writes only what gpubox and the tier write."""
    writable = {
        (g, r)
        for rule in kh.RUNNER_RULES
        if {"create", "patch", "delete"} & set(rule["verbs"])
        for g in rule["apiGroups"]
        for r in rule["resources"]
    }
    assert writable == {("", "configmaps"), ("", "pods"), ("", "pods/portforward"), ("ray.io", "rayservices")}
    assert all("*" not in rule["resources"] + rule["verbs"] for rule in kh.RUNNER_RULES)


@pytest.mark.parametrize(
    ("args", "data", "rule"),
    [
        (("create", "--filename=-"), {"kind": "ConfigMap", "metadata": "x"}, "manifest"),  # no AttributeError
        (("create", "--filename=-"), {"kind": "Pod.x", "metadata": {"name": "p"}}, "manifest"),  # kubectl rejects it
        (("get", f"--raw=/api/v1/namespaces/{NS}/secrets"), None, "raw"),
        (("get", f"--raw=/api/v1/namespaces/{NS}/secrets/s"), None, "raw"),
        (("get", "pod", "--output=go-template-file=/etc/passwd"), None, "output"),
        (("get", "pod", "--output=jsonpath-file=/x"), None, "output"),
    ],
)
def test_the_grammar_refuses_review_m6s_shapes_by_rule(args, data, rule):
    """Review M6: each fails closed, naming its rule; a typed get of Secrets was already refused."""
    refused(rule, *args, data=json.dumps(data).encode() if data else None)


def test_rules_of_grants_exactly_the_rights_named():
    rights = (
        ("get", "rayservices.ray.io"),
        ("list", "rayservices.ray.io"),
        ("create", "pods/portforward"),
        ("get", "services"),
    )
    assert kh.rules_of(rights) == [
        {"apiGroups": ["ray.io"], "resources": ["rayservices"], "verbs": ["get", "list"]},
        {"apiGroups": [""], "resources": ["pods/portforward"], "verbs": ["create"]},
        {"apiGroups": [""], "resources": ["services"], "verbs": ["get"]},
    ]


def test_the_admin_node_read_refuses_a_name_that_isnt_one(tmp_path):
    for name in ("", "a b", "x/../y", "--all-namespaces", "A"):
        with pytest.raises(kh.Refused, match="not an object name"):
            kh.node(cluster(tmp_path, False), name)


def test_label_node_runs_only_on_our_own_k3d_cluster_with_plain_labels(tmp_path):
    labels = {"sagemaker.amazonaws.com/node-health-status": "Schedulable"}
    # before any call: a cluster the harness doesn't own never has its nodes labelled
    with pytest.raises(kh.Refused, match="own k3d cluster"):
        kh.label_node(cluster(tmp_path, False), kh.K3D_NODE, labels)
    for name, bad in ((kh.K3D_NODE, {"a=b": "c"}), (kh.K3D_NODE, {"k": "v,w=x"}), ("Node;x", labels)):
        with pytest.raises(kh.Refused, match="not an object name"):
            kh.label_node(cluster(tmp_path, True), name, bad)


def test_node_capacity_runs_only_on_our_own_k3d_cluster_with_extended_resources(tmp_path):
    fake = {"nvidia.com/mig-1g.5gb": 2}
    with pytest.raises(kh.Refused, match="own k3d cluster"):
        kh.node_capacity(cluster(tmp_path, False), kh.K3D_NODE, fake)
    for name, bad in (
        (kh.K3D_NODE, {"cpu": 2}),
        (kh.K3D_NODE, {"a/b": "2"}),
        (kh.K3D_NODE, {"a/b c": 1}),
        ("N;x", fake),
    ):
        with pytest.raises(kh.Refused, match="not an object name"):
            kh.node_capacity(cluster(tmp_path, True), name, bad)  # pyrefly: ignore[bad-argument-type]
