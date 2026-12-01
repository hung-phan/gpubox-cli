"""A gpubox-made HyperPod cluster's plan and card (M4d Task 3): pure, $0, no AWS call."""

from pathlib import Path

import pytest

from gpubox import plan
from gpubox.card import view as card_view
from gpubox.config import AppConfig, TargetName, UserConfig
from gpubox.errors import GpuboxError
from gpubox.ledger import Resource
from gpubox.targets.base import TargetPlan
from gpubox.targets.cluster import spec

DEP = "hyperpod-3f9a1c"
DOC = spec.doc_of("hyperpod", "us-east-1", True, [("ml.m5.xlarge", 2), ("ml.g5.xlarge", 1)], False)
TAGS = {"gpubox:deployment": DEP, "gpubox:app": "hyperpod"}


def test_rates_sum_every_billed_part():
    lines, total = spec.rate_lines(DOC)
    whats = [x["what"] for x in lines]
    assert whats == [
        "HyperPod group ml-m5-xlarge: 2 x ml.m5.xlarge",
        "HyperPod group ml-g5-xlarge: 1 x ml.g5.xlarge",
        "EKS control plane",
        "3 NAT gateways (1 per AZ), each with its Elastic IP",
        "SSM instance t3.nano",
        "GCS cache (ElastiCache Serverless Valkey), its reserved floor",
        "an on-demand gpubox-cpu node for the KubeRay operator (Auto Mode picks it)",
    ]
    assert round(total, 4) == round(2 * 0.23 + 1.408 + 0.10 + 3 * (0.045 + 0.005) + 0.0052 + 0.0923 + 0.10, 4)
    price = spec.price_of(DOC)
    assert price["usd"] == round(total, 4) and price["as_of"] == "2026-10-26"


def test_fresh_create_requests_everything():
    reqs = spec.requests_for(DEP, DOC, found={}, body="")
    assert [r["kind"] for r in reqs if r["action"] == "create"][:2] == ["stack", "lifecycle-script"]
    assert not any(r["kind"] == "eks-addon" and r["name"].endswith("taskgovernance") for r in reqs)
    assert reqs[-1] == {"kind": "cluster-spec", "name": DEP, "action": "none", "request": DOC}
    governed = spec.requests_for(DEP, {**DOC, "task_governance": True}, found={}, body="")
    assert [r["name"] for r in governed if r["kind"] == "eks-addon"][-1] == spec.TASK_GOVERNANCE


def test_resume_marks_existing_none():
    found = {
        "stack": {
            "StackStatus": "CREATE_COMPLETE",
            "Tags": TAGS,
            "Parameters": [{"ParameterKey": "Observability", "ParameterValue": "true"}],
        }
    }
    reqs = {r["kind"]: r["action"] for r in spec.requests_for(DEP, DOC, found, body="")}
    assert reqs["stack"] == "none" and reqs["hyperpod-cluster"] == "create"
    found["hyperpod-cluster"] = {"ClusterStatus": "InService", "Tags": TAGS}
    assert {r["kind"]: r["action"] for r in spec.requests_for(DEP, DOC, found, body="")}["hyperpod-cluster"] == "none"
    found["stack"]["StackStatus"] = "CREATE_IN_PROGRESS"  # the apply waits for it
    assert {r["kind"]: r["action"] for r in spec.requests_for(DEP, DOC, found, body="")}["stack"] == "create"


def test_foreign_resource_is_not_owned():
    assert not spec.owned({"gpubox:deployment": "other-111111", "gpubox:app": "hyperpod"}, DEP, "hyperpod")
    assert not spec.owned({}, DEP, "hyperpod")
    assert spec.owned(TAGS, DEP, "hyperpod")
    with pytest.raises(GpuboxError, match="not-owned"):
        spec.requests_for(DEP, DOC, {"hyperpod-cluster": {"ClusterStatus": "InService", "Tags": {}}}, body="")


def test_failed_stack_refused():
    with pytest.raises(GpuboxError, match="cluster delete"):
        spec.requests_for(DEP, DOC, {"stack": {"StackStatus": "ROLLBACK_COMPLETE", "Tags": TAGS}}, body="")
    with pytest.raises(GpuboxError, match="cluster-failed"):
        spec.requests_for(DEP, DOC, {"hyperpod-cluster": {"ClusterStatus": "Failed", "Tags": TAGS}}, body="")


def test_quota_checks_name_each_short_quota():
    quotas = {
        "ml.m5.xlarge for cluster usage": ("L-1", 1.0),
        "ml.g5.xlarge for cluster usage": ("L-2", 4.0),
        spec.TOTAL_QUOTA: ("L-3", 2.0),
    }
    checks = spec.quota_checks(DOC, quotas, "us-east-1")
    assert [(c["name"], c["needed"], c["ok"]) for c in checks] == [
        ("ml.m5.xlarge for cluster usage", 2, False),
        ("ml.g5.xlarge for cluster usage", 1, True),
        (spec.TOTAL_QUOTA, 3, False),
    ]
    unread = spec.quota_checks(DOC, {}, "us-east-1")
    assert unread == [] and spec.quota_names(DOC) == [
        "Running On-Demand G and VT instances",
        "Running On-Demand P instances",
        *quotas,
    ]


def test_down_requests_are_the_ledgers_live_resources():
    live = [
        Resource("stack", "gpubox-hyperpod-3f9a1c", "created", {"arn": "a"}),
        Resource("hyperpod-cluster", "gpubox-hyperpod-3f9a1c", "created", {"arn": "b"}),
    ]
    assert spec.down_requests(live) == [
        {"kind": "hyperpod-cluster", "name": "gpubox-hyperpod-3f9a1c", "action": "delete", "request": {"arn": "b"}},
        {"kind": "stack", "name": "gpubox-hyperpod-3f9a1c", "action": "delete", "request": {"arn": "a"}},
    ]
    # trial 22: the delete drops gpubox's kubeconfig entry last, so the plan lists it
    assert spec.down_requests(live, "gpubox-hyperpod-3f9a1c")[-1] == {
        "kind": "kubeconfig-entry",
        "name": "gpubox-hyperpod-3f9a1c",
        "action": "delete",
        "request": {"file": "~/.gpubox/kubeconfig"},
    }


def _doc(command: str, reqs: list[dict]) -> dict:
    app = AppConfig(
        deployment=DEP,
        app="hyperpod",
        model="",
        revision="",
        template="",
        target=TargetName.CLUSTER,
        region="us-east-1",
        cluster=DOC,
    )
    tp = TargetPlan(
        target_fields={"account": "123456789012", "region": "us-east-1"},
        requests=reqs,
        instance_type=None,
        price_per_hour=spec.price_of(DOC),
        idle_tail="unknown",
    )
    return plan.build_plan(command=command, app=app, revision_sha="", tp=tp)


def test_the_create_card_says_what_bills_and_how():
    lines, recap = card_view.card_lines(_doc("deploy", spec.requests_for(DEP, DOC, found={}, body="")), None)
    text = "\n".join(lines)
    for want in [
        spec.CARD_PRIVATE,
        spec.CARD_SESSION,
        spec.CARD_FETCH,
        "bills until gpubox cluster delete -d hyperpod-3f9a1c, whether or not anything runs on it: about $2.32/h",
        spec.CARD_FEE,
        spec.CARD_GPU_POOLS,
        "HyperPod group ml-m5-xlarge: 2 x ml.m5.xlarge: $0.46/h",
        "HyperPod group ml-g5-xlarge: 1 x ml.g5.xlarge: $1.408/h",
        "EKS control plane: $0.10/h",
        "3 NAT gateways (1 per AZ), each with its Elastic IP: $0.15/h",
        spec.CARD_OBSERVABILITY,
        spec.CARD_CLOUDWATCH.format(days=30),
        "SSM instance t3.nano: $0.0052/h",
        spec.CARD_NAT_DATA,
        spec.CARD_POOLS,
        spec.CARD_CACHE,
        "GCS cache (ElastiCache Serverless Valkey), its reserved floor: $0.0923/h",
        "takes about 25 minutes",
    ]:
        assert want in text, want
    assert spec.CARD_PRIVATE == (
        "no node reachable from outside: nodes in private subnets, out to the internet through one NAT gateway per AZ "
        "(each alone with its Elastic IP in a NAT-only subnet), no public IP on any node, no inbound rule from outside "
        "the VPC; the EKS API is EKS's default, public (IAM-authenticated) and private, and gpubox reaches it through "
        "an SSM tunnel on 127.0.0.1"
    )
    assert spec.CARD_SESSION == "runs as your own AWS session ([aws] profile); gpubox's deploy role is not changed"
    assert spec.CARD_FETCH == (
        "the nodes pull the KubeRay operator (quay.io) and NVIDIA device plugin (nvcr.io) images, pinned by digest; "
        "this machine clones github.com/aws/sagemaker-hyperpod-cli at c550d82"
    )
    assert "warm window" not in text and "a private cluster at $2.3155/h" in recap


def test_the_delete_card_lists_the_delete_order():
    live = [Resource("stack", "gpubox-hyperpod-3f9a1c", "created", {"arn": "a"})]
    text = "\n".join(card_view.card_lines(_doc("down", spec.down_requests(live)), None)[0])
    assert "task-governance" not in text and "HyperPod cluster" not in text and "the cluster's log group" not in text
    assert "deletes the lifecycle bucket's objects, then the stack (gpubox's VPC with its NAT gateways" in text
    assert "keeps the Pod Identity roles you made" in text
    # trial 16: what goes with the stack without a kubectl delete: the helm release, the namespaces, the node pools
    assert "helm release kuberay-operator in kuberay-system" in text and "every namespace with everything in it" in text
    assert "a namespace gpubox made for a deploy included (down never deletes one)" in text
    hp = [*live, Resource("hyperpod-cluster", "gpubox-hyperpod-3f9a1c", "created", {"arn": "b"})]
    text = "\n".join(card_view.card_lines(_doc("down", spec.down_requests(hp)), None)[0])
    assert "deletes the cluster's task-governance policies and allocations" in text
    assert "then the HyperPod cluster, then the lifecycle bucket's objects" in text
    assert (
        "then the log groups left after the stack (HyperPod's, any CloudWatch one written again), and its "
        "~/.gpubox/kubeconfig entry"
    ) in text
    assert (
        "bills until" not in text
        and "cost:      a private cluster at $2.3155/h" in text
        and "(delete) stack gpubox-hyperpod-3f9a1c" in text
    )


def test_config_for_reads_cluster_json_and_other_commands_are_refused(tmp_path, monkeypatch):
    from gpubox import targets
    from gpubox.targets.base import PlanContext

    monkeypatch.setenv("HOME", str(tmp_path))
    spec.save(DEP, DOC)
    t = targets.get("cluster")
    cfg = t.config_for("deploy", DEP)
    assert (cfg.target, cfg.app, cfg.region, cfg.cluster) == ("cluster", "hyperpod", "us-east-1", DOC)
    with pytest.raises(GpuboxError, match="not-for-cluster"):
        t.plan(
            PlanContext(command="stop", app=cfg, user=UserConfig(), region=None, detection=None)
        )  # before any AWS read


# --- M4d Task 6: the create apply's pure parts --------------------------------------------------------------------


def test_create_cluster_request_has_both_groups():
    out = {"NodeRoleArn": "r", "FrameSg": "sg", "ClusterSg": "csg", "PrivateSubnets": "s1,s2,s3", "EksArn": "e"}
    req = spec.create_cluster_request(DEP, DOC, out)
    assert [(g["InstanceGroupName"], g["InstanceType"], g["InstanceCount"]) for g in req["InstanceGroups"]] == [
        ("ml-m5-xlarge", "ml.m5.xlarge", 2),
        ("ml-g5-xlarge", "ml.g5.xlarge", 1),
    ]
    assert req["InstanceGroups"][0]["LifeCycleConfig"] == {
        "SourceS3Uri": "s3://sagemaker-gpubox-hyperpod-3f9a1c/hp/",
        "OnCreate": "on_create.sh",
    }
    assert {"Key": "gpubox:deployment", "Value": DEP} in req["Tags"]
    assert req["NodeProvisioningMode"] == "Continuous" and req["NodeRecovery"] == "Automatic"
    assert req["ClusterName"] == "gpubox-hyperpod-3f9a1c" and req["VpcConfig"] == {
        "SecurityGroupIds": ["sg", "csg"],
        "Subnets": ["s1", "s2", "s3"],
    }
    assert spec.zone_types(DOC) == ("m5.xlarge", "g5.xlarge", "t3.nano")  # the GPU pools narrow no zone


def _node(itype, ready=True, gpus="0"):
    return {
        "metadata": {"labels": {spec.INSTANCE_LABEL: itype}},
        "status": {
            "conditions": [{"type": "Ready", "status": "True" if ready else "False"}],
            "allocatable": {spec.GPU_RESOURCE: gpus},
        },
    }


def test_ready_nodes_and_gpus():
    nodes = [_node("ml.m5.xlarge"), _node("ml.m5.xlarge", ready=False), _node("ml.g5.xlarge", gpus="0")]
    assert len(spec.ready_nodes(nodes, "ml.m5.xlarge")) == 1
    assert not spec.gpus_ready(nodes, "ml.g5.xlarge", 1)
    assert spec.gpus_ready([*nodes, _node("ml.g5.xlarge", gpus="1")], "ml.g5.xlarge", 1)


def test_the_post_renderer_pins_the_operator(tmp_path):
    import subprocess
    import sys

    script = tmp_path / "post-render"
    script.write_text(spec.post_render_script(sys.executable))
    script.chmod(0o700)
    got = subprocess.run(
        [str(script)], input="image: quay.io/kuberay/operator:v1.7.0\n", capture_output=True, text=True, check=True
    ).stdout
    assert got == f"image: {spec.pinned(spec.OPERATOR)}\n"


# --- M4d Task 7: the delete's pure parts --------------------------------------------------------------------------


def test_in_use_refused():
    index = {
        "deployments": {"web-aaaaaa": {"target": "eks"}, DEP: {"target": "cluster"}, "x-bbbbbb": {"target": "eks"}}
    }
    headers = {"web-aaaaaa": {"cluster_arn": "E", "last_command": "deploy"}, "x-bbbbbb": {"cluster_arn": "F"}}
    assert spec.in_use(index, "E", headers) == ["web-aaaaaa"]
    headers["web-aaaaaa"]["last_command"] = "down"
    assert spec.in_use(index, "E", headers) == []


def test_name_without_tag_is_kept():
    n = "gpubox-hyperpod-3f9a1c"
    assert spec.keep_or_delete(n, TAGS, DEP, "hyperpod", recorded=n)
    assert not spec.keep_or_delete(n, {}, DEP, "hyperpod", recorded=n)
    assert not spec.keep_or_delete(n + "x", TAGS, DEP, "hyperpod", recorded=n)


def test_left_over_names_each():
    tagged = [
        {"ResourceARN": "arn:aws:ec2:us-east-1:123456789012:vpc/vpc-1"},
        {"ResourceARN": "arn:aws:sagemaker:us-east-1:123456789012:cluster/abc"},
        {"ResourceARN": "arn:aws:s3:::sagemaker-gpubox-hyperpod-3f9a1c"},
    ]
    assert spec.left_over(tagged) == ["ec2 vpc", "sagemaker cluster", "s3 bucket"]  # no ID or account shown


def test_stack_prestep_is_best_effort():
    from botocore.exceptions import ClientError

    resources = [
        {"ResourceType": "AWS::EKS::Cluster", "PhysicalResourceId": "c"},
        {"ResourceType": "AWS::EC2::VPC", "PhysicalResourceId": "v"},
    ]
    enis = [{"NetworkInterfaceId": "eni-1", "Status": "available"}, {"NetworkInterfaceId": "eni-2", "Status": "in-use"}]
    done = []

    asked = []

    def delete(kind, owner, ident):
        if ident == "a-2":
            raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "Delete")
        if ident == "sg-live":  # the cluster still holds it: skipped, not an error
            raise ClientError({"Error": {"Code": "DependencyViolation", "Message": ""}}, "Delete")
        done.append((kind, owner, ident))

    def groups(by):
        asked.append(by)
        return [{"GroupId": "sg-1"}, {"GroupId": "sg-live"}]

    errors = spec.stack_prestep(resources, lambda _c: ["a-1", "a-2"], lambda _v: enis, delete, groups)
    assert done == [
        ("pod-identity-association", "c", "a-1"),
        ("network-interface", "v", "eni-1"),
        ("security-group", "v", "sg-1"),
    ]
    assert asked == [[{"Name": "vpc-id", "Values": ["v"]}, {"Name": "tag:aws:eks:cluster-name", "Values": ["c"]}]]
    assert len(errors) == 1 and "AccessDeniedException" in errors[0]

    def gone(_c):
        raise ClientError({"Error": {"Code": "ResourceNotFoundException", "Message": ""}}, "List")

    assert spec.stack_prestep(resources, gone, lambda _v: [], delete, lambda _f: []) == []
    assert spec.available_enis(enis) == ["eni-1"]


def test_a_failed_tool_call_is_named_and_scrubbed():
    from gpubox.targets.cluster import steps

    assert steps.sh(["sh", "-c", "printf ok"]) == b"ok"
    with pytest.raises(GpuboxError, match="hyperpod-step-failed") as e:
        steps.sh(["sh", "-c", "echo 'denied for 123456789012' >&2; exit 3"])
    assert "exited 3" in e.value.cause and "<account>" in e.value.cause and "123456789012" not in e.value.cause
    with pytest.raises(GpuboxError, match="hyperpod-step-failed"):
        steps.sh(["/nonexistent/tool", "x"])


# --- M4d Task 9: status and doctor --------------------------------------------------------------------------------


def test_tools_check():
    from gpubox import doctor

    assert doctor.cluster_tools_check([], has_cluster=False).status == "ok"
    assert doctor.cluster_tools_check(["helm"], has_cluster=False).status == "skip"
    c = doctor.cluster_tools_check(["session-manager-plugin"], has_cluster=True)
    assert c.status == "fail" and "session-manager-plugin" in c.detail and "install-plugin" in c.fix


def test_tunnel_check():
    from gpubox import doctor

    up, c = doctor.tunnel_check(41000, True, DEP), doctor.tunnel_check(41000, False, DEP)
    assert up is not None and up.status == "ok" and c is not None
    assert c.status == "ok" and "each gpubox command opens its own" in c.detail  # trial 15: kube.reach
    assert doctor.tunnel_check(None, False, None) is None  # not a gpubox-made cluster: no line


def test_tunnel_port_of_and_the_index(gpubox_home, monkeypatch):
    from gpubox import state
    from gpubox.ledger import Ledger

    assert spec.tunnel_port_of("https://127.0.0.1:41000 (tls-server-name x.eks.amazonaws.com)") == 41000
    assert spec.tunnel_port_of("https://127.0.0.1:41000") == 41000
    assert spec.tunnel_port_of("https://x.eks.amazonaws.com") is None
    monkeypatch.setenv("HOME", str(gpubox_home))
    state.put_deployment(DEP, {"target": "cluster", "app": "hyperpod", "state": "ready"})
    state.put_deployment("gone-111111", {"target": "cluster", "app": "gone", "state": "deleted"})
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header", deployment=DEP, target="cluster", plan_hash="0" * 64, account="123456789012", region="us-east-1"
    )
    led.append("setting", key="tunnel_port", value=41000)
    assert spec.clusters() == {DEP: 41000}


def _routed_cluster(port: int) -> str:
    """A gpubox-made cluster in this HOME's index, ledger and ~/.gpubox/kubeconfig, at the tunnel `port`; its ARN."""
    import base64

    from gpubox import state
    from gpubox.ledger import Ledger

    arn = f"arn:aws:eks:us-east-1:123456789012:cluster/gpubox-{DEP}"
    state.put_deployment(DEP, {"target": "cluster", "app": "hyperpod", "state": "ready"})
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header", deployment=DEP, target="cluster", plan_hash="0" * 64, account="123456789012", region="us-east-1"
    )
    for key, value in (("eks_arn", arn), ("tunnel_port", port), ("ssm_instance", "i-0abc"), ("eks_host", "localhost")):
        led.append("setting", key=key, value=value)
    ca = base64.b64encode(b"ca").decode()
    entry = spec.kubeconfig(arn=arn, host="localhost", port=port, ca=ca, profile=None, region="us-east-1")
    spec.add_entry(state.kubeconfig_path(), entry)
    return arn


def test_a_gpubox_cluster_s_context_routes_to_its_tunnel(gpubox_home, monkeypatch, tmp_path):
    """Trial 15: a command reaches a gpubox-made cluster through a tunnel that answers (kube.reach); its
    cluster-unreachable fix names gpubox's own commands, and another cluster's says why its ARN shows as <arn>."""
    import ssl

    from gpubox.targets.cluster import tunnel
    from gpubox.targets.eks import kube
    from tests.unit.test_cluster_tunnel import _cert, _serve

    monkeypatch.setenv("HOME", str(gpubox_home))
    crt, pem = _cert(tmp_path)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(crt, pem)

    def tls(conn):
        try:
            with ctx.wrap_socket(conn, server_side=True) as t:
                t.recv(1)
        except (OSError, ssl.SSLError):
            pass

    live, port = _serve(tls)  # the cluster's API through a tunnel that answers
    arn = _routed_cluster(port)
    kube._ROUTES.clear()
    tunnel._SEEN.clear()
    r = kube.route(arn)
    assert r == tunnel.Route(DEP, port, "localhost", "i-0abc", "us-east-1")
    kube.reach(arn)  # it answers: nothing is started
    assert port in tunnel._SEEN and port not in tunnel._OWN
    live.close()
    assert kube.route("no-such-context") is None
    down = "Unable to connect to the server: net/http: TLS handshake timeout"
    e = kube.classify(down, what="run kubectl get", kube=kube.Kube(arn, "gpubox-test"))
    assert e.code == "cluster-unreachable" and f"gpubox status -d {DEP} --json" in e.fix and "<arn>" not in e.fix
    theirs = "arn:aws:eks:us-east-1:123456789012:cluster/theirs"
    e = kube.classify(down, what="run kubectl get", kube=kube.Kube(theirs, "team-a"))
    assert "kubectl --context <arn> get rayservices -n team-a" in e.fix and "keeps out of its events" in e.fix


def test_a_route_needs_the_recorded_port(gpubox_home, monkeypatch):
    from gpubox.targets.cluster import tunnel

    monkeypatch.setenv("HOME", str(gpubox_home))
    arn = _routed_cluster(41000)
    assert tunnel.Route.of(arn, "https://127.0.0.1:41001") is None  # another port
    assert tunnel.Route.of(arn, "https://x.eks.amazonaws.com") is None  # not through a tunnel
    assert tunnel.Route.of("arn:aws:eks:us-east-1:123456789012:cluster/other", "https://127.0.0.1:41000") is None


def test_the_doctor_namespace_check():
    from gpubox import doctor

    ok = doctor.namespace_check(None, "gpubox-test")
    assert ok.status == "ok" and "gpubox-test" in ok.detail
    missing = GpuboxError("preflight", "namespace-missing", "the namespace gpubox-test doesn't exist", "create it")
    bad = doctor.namespace_check(missing, "gpubox-test")
    assert bad.status == "fail" and bad.fix == "create it"
    made = doctor.namespace_check(missing, "gpubox-test", made=True)  # trial 16: the plan lists the create
    assert made.status == "ok" and "lists its create" in made.detail


def test_status_doc_counts_running_nodes():
    from gpubox.events import validate_doc
    from gpubox.targets.cluster import target
    from gpubox.views import status_lines

    doc = spec.doc_of("hyperpod", "us-east-1", False, [("ml.m5.xlarge", 2)], False)
    hp = {"ClusterStatus": "InService"}
    nodes = [{"InstanceGroupName": "ml-m5-xlarge", "InstanceStatus": {"Status": "Running"}}] * 2
    arn = "arn:aws:eks:us-east-1:123456789012:cluster/gpubox-hyperpod-3f9a1c"
    d = target.status_doc(
        {"StackStatus": "CREATE_COMPLETE"},
        {"status": "ACTIVE"},
        hp,
        nodes,
        True,
        doc,
        dep=DEP,
        context=arn,
        observability="ACTIVE",
        cloudwatch="CREATING",
    )
    validate_doc("status", d)
    assert d["hyperpod"]["groups"][0]["running"] == 2 and d["tunnel"] == "up" and d["state"] == "ready"
    assert d["hyperpod"]["observability"] == "ACTIVE"
    lines = status_lines(d)
    assert "observability add-on: ACTIVE" in lines and "CloudWatch add-on: CREATING" in lines
    assert "cloudwatch" not in target.status_doc(None, None, None, [], False, doc, dep=DEP)
    assert "group ml-m5-xlarge: 2 of 2 x ml.m5.xlarge running" in lines and "kube context: --context <arn>" in lines
    one = target.status_doc(
        {"StackStatus": "CREATE_COMPLETE"}, {"status": "ACTIVE"}, hp, nodes[:1], False, doc, dep=DEP
    )
    assert one["state"] == "creating" and f"gpubox cluster tunnel -d {DEP}" in status_lines(one)[-1]
    assert (
        target.status_doc({"StackStatus": "ROLLBACK_COMPLETE"}, None, None, [], False, doc, dep=DEP)["state"]
        == "failed"
    )
    gone = target.status_doc(None, None, None, [], False, doc, dep=DEP, context=arn)
    assert gone["state"] == "deleted" and gone["usd_per_hour"] == 0
    assert "context" not in gone  # trial 16: a deleted cluster has no context to use
    assert not any("gpubox cluster tunnel" in x or "kube context" in x for x in status_lines(gone))
    # trial 16: no stack yet is the apply's phase, not a deleted cluster
    making = target.status_doc(None, None, None, [], False, doc, dep=DEP, phase="creating")
    assert making["state"] == "creating" and making["usd_per_hour"] > 0
    validate_doc("status", making)
    # trial 17: while creating, the status reports the approved plan's rate (the saved spec has no zones yet: three NATs)
    planned = target.status_doc(None, None, None, [], False, doc, dep=DEP, phase="creating", planned_usd=0.3975)
    assert planned["usd_per_hour"] == 0.3975 and planned["usd_per_hour"] < making["usd_per_hour"]
    ready = target.status_doc(
        {"StackStatus": "CREATE_COMPLETE"}, {"status": "ACTIVE"}, hp, nodes, True, doc, dep=DEP, planned_usd=0.3975
    )
    assert (
        ready["state"] == "ready" and ready["usd_per_hour"] == spec.price_of(doc)["usd"]
    )  # the plan's only while creating
    assert target.status_doc(None, None, None, [], False, doc, dep=DEP, phase="not-deployed")["state"] == "not-deployed"
    rolled = {"StackStatus": "ROLLBACK_COMPLETE"}  # a stack beats the phase: it is only for no stack yet
    assert target.status_doc(rolled, None, None, [], True, doc, dep=DEP, phase="creating")["state"] == "failed"


def test_a_cluster_with_no_stack_is_in_the_phase_the_apply_lock_and_the_ledger_say(gpubox_home, monkeypatch):
    """Trial 16: status printed `deleted` right after the create's approval, before the apply made its stack."""
    from gpubox import consent, state
    from gpubox.events import Emitter
    from gpubox.ledger import Ledger
    from gpubox.targets.cluster import target

    monkeypatch.setenv("HOME", str(gpubox_home))
    state.put_deployment(DEP, {"target": "cluster", "app": "hyperpod", "state": "initialized"})
    assert target.apply_phase(DEP) == "not-deployed"  # nothing applied yet: no ledger header
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    em.emit("plan", "started", {"command": "deploy"})
    with consent.ApplyLock(DEP):
        assert target.apply_phase(DEP) == "creating"
        em.emit("plan", "started", {"command": "down"})
        assert target.apply_phase(DEP) == "deleting"  # the delete has removed the stack and is verifying
    Ledger(state.ledger_path(DEP)).append(
        "header", deployment=DEP, target="cluster", plan_hash="h", account="1", region="r"
    )
    assert target.apply_phase(DEP) is None  # an applied, finished cluster with no stack was deleted


def test_the_delete_plan_names_the_namespaces_that_go_with_the_cluster(gpubox_home, monkeypatch):
    from gpubox import state
    from gpubox.targets.cluster import target

    monkeypatch.setenv("HOME", str(gpubox_home))
    arn = "arn:aws:eks:us-east-1:123456789012:cluster/gpubox-hyperpod-3f9a1c"
    assert target.namespaces_note(arn) == [] and target.namespaces_note(None) == []
    state.put_deployment(
        "a-111111", {"target": "eks", "state": "deleted", "cluster_arn": arn, "namespace": "gpubox-test"}
    )
    state.put_deployment("b-222222", {"target": "eks", "state": "serving", "cluster_arn": "other", "namespace": "x"})
    (note,) = target.namespaces_note(arn)
    assert (
        note["code"] == "cluster-namespaces" and "namespace gpubox-test on this cluster goes with it" in note["message"]
    )
    assert "never deletes a namespace" in note["message"]
    state.put_deployment("c-333333", {"target": "eks", "state": "serving", "cluster_arn": arn, "namespace": "team"})
    assert "namespaces gpubox-test, team on this cluster go with it" in target.namespaces_note(arn)[0]["message"]


# --- the pre-run review's fixes -----------------------------------------------------------------------------------


def test_another_account_is_refused_once_a_ledger_header_exists():
    """Review item 1: a cluster lives in the account and region its ledger header records; a plan, an apply or a
    tunnel under another account's profile is refused before any write."""
    header = {"account": "123456789012", "region": "us-east-1"}
    spec.check_identity(None, "000000000000", "us-east-1")  # nothing made yet: any account
    spec.check_identity(header, "123456789012", "us-east-1")
    with pytest.raises(GpuboxError, match="identity-mismatch"):
        spec.check_identity(header, "000000000000", "us-east-1")
    with pytest.raises(GpuboxError, match="identity-mismatch"):
        spec.check_identity(header, "123456789012", "us-west-2")


def test_a_resume_with_other_groups_is_refused():
    """Review item 2: the live cluster's groups are what bills; a plan for others is hyperpod-groups-changed."""
    live = {
        "ClusterStatus": "InService",
        "Tags": TAGS,
        "InstanceGroups": [
            {"InstanceGroupName": "ml-m5-xlarge", "InstanceType": "ml.m5.xlarge", "TargetCount": 2},
            {"InstanceGroupName": "ml-g5-xlarge", "InstanceType": "ml.g5.xlarge", "TargetCount": 1},
        ],
    }
    assert {r["kind"]: r["action"] for r in spec.requests_for(DEP, DOC, {"hyperpod-cluster": live}, body="")}[
        "hyperpod-cluster"
    ] == "none"
    cpu_only = spec.doc_of("hyperpod", "us-east-1", False, [("ml.m5.xlarge", 2)], False)
    with pytest.raises(GpuboxError, match="hyperpod-groups-changed") as e:
        spec.requests_for(DEP, cpu_only, {"hyperpod-cluster": live}, body="")
    assert "delete" in e.value.fix
    assert spec.groups_live(live) == [("ml-m5-xlarge", "ml.m5.xlarge", 2), ("ml-g5-xlarge", "ml.g5.xlarge", 1)]


def test_status_says_deleting_while_it_still_bills():
    from gpubox.targets.cluster import target

    doc = spec.doc_of("hyperpod", "us-east-1", False, [("ml.m5.xlarge", 2)], False)
    d = target.status_doc(
        {"StackStatus": "CREATE_COMPLETE"}, {"status": "ACTIVE"}, {"ClusterStatus": "Deleting"}, [], False, doc, dep=DEP
    )
    assert d["state"] == "deleting" and d["usd_per_hour"] > 0
    d = target.status_doc({"StackStatus": "DELETE_IN_PROGRESS"}, None, None, [], False, doc, dep=DEP)
    assert d["state"] == "deleting"


def test_the_parallel_phase_stops_the_other_and_joins_both():
    """Review item 4: the charts' failure stops the stack's wait (it checks the event), and both have ended before
    the failure is raised; real threads, real callables."""
    import threading
    import time

    from gpubox.targets.cluster import steps

    stop, ended = threading.Event(), []

    def waits():
        stop.wait(30)
        ended.append("waiter")

    def fails():
        time.sleep(0.1)
        raise RuntimeError("charts broke")

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="charts broke"):
        steps.parallel([waits, fails], stop)
    assert ended == ["waiter"] and stop.is_set() and time.monotonic() - t0 < 10
    stop2 = threading.Event()
    steps.parallel([lambda: None, lambda: None], stop2)
    assert not stop2.is_set()
    stop3 = threading.Event()

    def stops():  # as the stack's wait: it fails because the charts' failure set `stop`, and is listed first
        stop3.wait(30)
        raise RuntimeError("the stack's wait stopped")

    with pytest.raises(RuntimeError, match="charts broke"):  # the real failure (2026-11-09 run), not the reaction
        steps.parallel([stops, fails], stop3)


def test_a_delete_failure_is_a_teardown_error_that_says_run_it_again():
    from botocore.exceptions import ClientError

    from gpubox.targets.cluster import steps

    e = steps.teardown_error(
        ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "DeleteCluster"), "cluster", DEP
    )
    assert (
        e.cls == "teardown" and e.code == "AccessDeniedException" and f"gpubox cluster delete -d {DEP} again" in e.fix
    )
    same = GpuboxError("teardown", "delete-timeout", "x", "y")
    assert steps.teardown_error(same, "stack", DEP) is same
    assert steps.teardown_error(GpuboxError("capacity", "c", "x"), "stack", DEP).cls == "teardown"


def test_images_are_pulled_by_their_pinned_digests():
    assert spec.pinned("quay.io/kuberay/operator:v1.7.0") == (
        "quay.io/kuberay/operator:v1.7.0@" + spec.IMAGE_DIGESTS["quay.io/kuberay/operator:v1.7.0"]
    )
    with pytest.raises(GpuboxError, match="hasn't pinned"):
        spec.pinned("docker.io/other:1")
    assert len(spec.KUBERAY_SHA256) == 64


# --- real try 1: the tagging API lags deletes --------------------------------------------------------------------


@pytest.mark.parametrize(
    "arn,answer,left",
    [
        ("arn:aws:ec2:us-east-1:123456789012:vpc-endpoint/vpce-1", None, False),  # Describe: not found
        ("arn:aws:ec2:us-east-1:123456789012:vpc-endpoint/vpce-1", {"State": "deleting"}, False),
        ("arn:aws:ec2:us-east-1:123456789012:vpc-endpoint/vpce-1", {"State": "deleted"}, False),
        ("arn:aws:ec2:us-east-1:123456789012:vpc-endpoint/vpce-1", {"State": "available"}, True),
        ("arn:aws:ec2:us-east-1:123456789012:instance/i-1", {"State": {"Name": "terminated"}}, False),
        ("arn:aws:ec2:us-east-1:123456789012:instance/i-1", {"State": {"Name": "shutting-down"}}, False),
        ("arn:aws:ec2:us-east-1:123456789012:instance/i-1", {"State": {"Name": "running"}}, True),
        ("arn:aws:ec2:us-east-1:123456789012:vpc/vpc-1", {"State": "available"}, True),
        ("arn:aws:ec2:us-east-1:123456789012:vpc/vpc-1", None, False),
        ("arn:aws:sagemaker:us-east-1:123456789012:cluster/abc", {"ClusterStatus": "Deleting"}, False),
        ("arn:aws:sagemaker:us-east-1:123456789012:cluster/abc", {"ClusterStatus": "InService"}, True),
        ("arn:aws:eks:us-east-1:123456789012:cluster/gpubox-x", {"status": "DELETING"}, False),
        ("arn:aws:cloudformation:us-east-1:123456789012:stack/gpubox-x/1", {"StackStatus": "DELETE_COMPLETE"}, False),
        ("arn:aws:cloudformation:us-east-1:123456789012:stack/gpubox-x/1", {"StackStatus": "CREATE_COMPLETE"}, True),
        ("arn:aws:s3:::sagemaker-gpubox-x", {}, True),
        ("arn:aws:s3:::sagemaker-gpubox-x", None, False),
    ],
)
def test_a_tagged_hit_is_left_only_when_its_describe_says_it_still_stands(arn, answer, left):
    """Real try 1: right after every delete step, the tagging API still listed the endpoints, the cluster, the SSM
    instance and the VPC, which a Describe a moment later found gone. A hit counts only once its Describe confirms it."""
    assert spec.still_there(arn, answer) is left


def test_the_describe_of_each_kind_is_known():
    assert spec.describe_of("arn:aws:ec2:us-east-1:123456789012:vpc-endpoint/vpce-1") == (
        "ec2",
        "vpc-endpoint",
        "vpce-1",
    )
    assert spec.describe_of("arn:aws:s3:::b") == ("s3", "bucket", "b")
    assert spec.describe_of("arn:aws:sagemaker:us-east-1:123456789012:cluster/abc")[:2] == ("sagemaker", "cluster")
    assert spec.describe_of("arn:aws:iam::123456789012:role/gpubox-x-node") == ("iam", "role", "gpubox-x-node")
    assert spec.describe_of("arn:aws:logs:us-east-1:123456789012:log-group:/aws/sagemaker/Clusters/x/y:*") == (
        "logs",
        "log-group",
        "/aws/sagemaker/Clusters/x/y:*",
    )


def test_eks_doctor_has_the_hyperpod_tools_line():
    """Real try 2: `gpubox doctor --context <arn> -n <ns>` (run_eks) carried no cluster-tools line; it does, as plain
    doctor's does (ruling 58). Offline: kubectl's own checks fail here, the tools line is still there."""
    from gpubox import doctor

    doc = doctor.run_eks("no-such-context", "gpubox-test", port=0).to_dict()
    assert "cluster-tools" in [c["name"] for c in doc["checks"]]


# --- M4e Task 7: the create apply -------------------------------------------------------------------------------


def test_steps_of_default_and_hyperpod():
    from gpubox.targets.cluster import steps

    # the classes and pools before the operator, whose pod names gpubox-head and lands on gpubox-cpu
    assert steps.steps_of(spec.doc_of("c", "us-east-1", True, [], False)) == (
        "ssm",
        "forward",
        "priority_classes",
        "nodepool",
        "kuberay",
        "cloudwatch",
        "kubeconfig",
    )
    assert steps.steps_of(spec.doc_of("c", "us-east-1", False, [], False)) == (
        "ssm",
        "forward",
        "priority_classes",
        "nodepool",
        "kuberay",
        "cloudwatch",
        "kubeconfig",
    )
    assert steps.steps_of(spec.doc_of("c", "us-east-1", False, [("ml.g5.xlarge", 1)], True)) == (
        "lifecycle",
        "ssm",
        "forward",
        "addons",
        "namespace",
        "hyperpod_chart",
        "hyperpod",
        "observability",
        "priority_classes",
        "nodepool",
        "kuberay",
        "cloudwatch",
        "task_governance",
        "kubeconfig",
    )


def test_hyperpod_nodes_join_the_cluster_security_group():
    out = {
        "NodeRoleArn": "r",
        "FrameSg": "sg-frame",
        "ClusterSg": "sg-cluster",
        "PrivateSubnets": "s1,s2,s3",
        "EksArn": "e",
    }
    req = spec.create_cluster_request(DEP, DOC, out)
    assert req["VpcConfig"]["SecurityGroupIds"] == ["sg-frame", "sg-cluster"]


def test_vpc_cni_floor():
    assert spec.version_at_least("v1.18.3-eksbuild.1", spec.VPC_CNI_MIN)
    assert spec.version_at_least("v1.22.4-eksbuild.8", spec.VPC_CNI_MIN)
    assert not spec.version_at_least("v1.18.2-eksbuild.9", spec.VPC_CNI_MIN)


# --- M4e Task 8: delete and verify --------------------------------------------------------------------------------


def test_auto_nodes_left_counts_only_live_instances():
    res = [
        {
            "Instances": [
                {"InstanceType": "g6.xlarge", "State": {"Name": "running"}},
                {"InstanceType": "c6a.large", "State": {"Name": "terminated"}},
                {"InstanceType": "c6a.large", "State": {"Name": "shutting-down"}},
            ]
        }
    ]
    assert spec.auto_nodes_left(res) == ["ec2 instance (Auto Mode) g6.xlarge"]
    assert spec.AUTO_TAG == "eks:eks-cluster-name"


def test_delete_skips_unrecorded_hyperpod_steps():
    from gpubox.targets.cluster import steps

    assert steps.delete_steps({("stack", "gpubox-cluster-3f9a1c"), ("nodepool", "gpubox-gpu")}) == (
        "bucket",
        "stack",
        "logs",
        "verify",
    )
    assert steps.delete_steps({("hyperpod-cluster", "gpubox-cluster-3f9a1c")}) == (
        "quotas",
        "cluster",
        "bucket",
        "stack",
        "logs",
        "verify",
    )


def test_guardduty_endpoints_are_left_alone():
    eps = [
        {
            "VpcEndpointId": "vpce-1",
            "ServiceName": "com.amazonaws.us-east-1.guardduty-data",
            "Tags": [{"Key": "GuardDutyManaged", "Value": "true"}],
        },
        {"VpcEndpointId": "vpce-2", "ServiceName": "com.amazonaws.us-east-1.sts", "Tags": []},
    ]
    kept = "vpc-endpoint com.amazonaws.us-east-1.guardduty-data (GuardDuty's: left alone)"
    assert spec.guardduty_kept(eps) == [kept]


def test_the_down_card_names_the_auto_mode_nodes():
    text = "\n".join(spec.card_lines({"command": "down"}))
    assert (
        "the stack (gpubox's VPC with its NAT gateways, Elastic IPs and S3 endpoint unless you gave --vpc, the EKS Auto "
        "Mode cluster with its nodes, node pools and add-ons, roles, SSM instance, CloudWatch log groups, GCS cache, with "
        "--hyperpod the Prometheus "
        "workspace)"
    ) in text
    assert "GuardDuty" in text


# --- M4e Task 10: status ------------------------------------------------------------------------------------------


def test_status_counts_auto_instances():
    from gpubox.events import validate_doc
    from gpubox.targets.cluster import target
    from gpubox.views import status_lines

    default = spec.doc_of("c", "us-east-1", True, [], False)
    inst = [{"InstanceType": "c6a.large", "State": {"Name": "running"}}] * 2 + [
        {"InstanceType": "g6.xlarge", "State": {"Name": "pending"}},
        {"InstanceType": "g6.xlarge", "State": {"Name": "terminated"}},
    ]
    d = target.status_doc(
        {"StackStatus": "CREATE_COMPLETE"}, {"status": "ACTIVE"}, None, [], True, default, inst, dep=DEP
    )
    validate_doc("status", d)
    assert d["auto"] == {
        "pools": ["gpubox-cpu", "gpubox-cpu-mixed", "gpubox-gpu", "gpubox-gpu-mixed"],
        "instances": {"c6a.large": 2, "g6.xlarge": 1},
    }
    assert "hyperpod" not in d and d["state"] == "ready"
    from gpubox import instances

    g6 = instances.ec2_rate("g6.xlarge", "us-east-1")["usd"]  # pyrefly: ignore[unsupported-operation]
    assert d["usd_per_hour"] == round(spec.price_of(default)["usd"] + g6 * (1 + spec.AUTO_MODE_FEE), 4)  # c6a: no GPU
    assert (
        "gpubox pools: gpubox-cpu, gpubox-cpu-mixed, gpubox-gpu (any g or p type), "
        "gpubox-gpu-mixed (any g or p type); running: 2 x c6a.large, 1 x g6.xlarge"
    ) in status_lines(d)
    assert "gpu_pool" not in d  # no cap to show
    bare = target.status_doc(
        {"StackStatus": "CREATE_COMPLETE"},
        {"status": "ACTIVE"},
        None,
        [],
        False,
        {**default, "gpu": False},
        [],
        dep=DEP,
    )
    assert bare["auto"] == {"pools": ["gpubox-cpu", "gpubox-cpu-mixed"], "instances": {}}
    assert "gpubox pools: gpubox-cpu, gpubox-cpu-mixed; running: none" in status_lines(bare)
    gone = target.status_doc(None, None, None, [], False, default, [], dep=DEP)
    assert gone["state"] == "deleted" and "auto" not in gone  # trial 22: nothing live after the delete
    validate_doc("status", gone)
    assert not any("gpubox pools" in x for x in status_lines(gone))


def test_cluster_tools_check_needs_git_only_for_hyperpod():
    from gpubox import doctor

    assert doctor.cluster_tools_check(["git"], has_cluster=True, has_hyperpod=False).status == "ok"
    assert doctor.cluster_tools_check(["git"], has_cluster=True, has_hyperpod=True).status == "fail"


def test_doctor_asks_git_for_a_cluster_with_groups(tmp_path, monkeypatch):
    from gpubox import doctor, state

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/nonexistent")
    state.put_deployment("c-111111", {"target": "cluster", "app": "c", "state": "ready"})
    spec.save("c-111111", spec.doc_of("c", "us-east-1", False, [], False))
    assert "git" not in doctor._tools().detail
    state.put_deployment("v1-222222", {"target": "cluster", "app": "v1", "state": "ready"})  # no cluster.json
    assert "git" in doctor._tools().detail


# --- M4e Task 11: the ladder's test-only switch -----------------------------------------------------------------


def test_the_ladder_switch_drops_the_hyperpod_add_ons(monkeypatch):
    monkeypatch.delenv(spec.ADDONS_SWITCH, raising=False)
    assert spec.hyperpod_addons() == spec.ADDONS
    assert [r["kind"] for r in spec.requests_for(DEP, DOC, {}, body="")].count(
        "eks-addon"
    ) == 6  # with observability and CloudWatch
    monkeypatch.setenv(spec.ADDONS_SWITCH, "none")
    assert spec.hyperpod_addons() == ()
    assert "eks-addon" not in [r["kind"] for r in spec.requests_for(DEP, DOC, {}, body="")]
    monkeypatch.setenv(spec.ADDONS_SWITCH, "all")
    assert spec.hyperpod_addons() == spec.ADDONS


def test_a_resumed_create_reapplies_the_nodepool_and_keeps_its_record(gpubox_home, monkeypatch):
    """Spike try 2's resume: the ledger already had `created nodepool gpubox-gpu`, and a second intent was refused."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.cluster.steps import Create

    monkeypatch.setenv("HOME", str(gpubox_home))
    led = Ledger(state.ledger_path(DEP))
    led.append(
        "header", deployment=DEP, target="cluster", plan_hash="0" * 64, account="123456789012", region="us-east-1"
    )
    c = Create(None, DEP, DOC, led, print, bucket="b", profile=None, body="")  # pyrefly: ignore[bad-argument-type]
    applied: list[int] = []
    for _ in range(2):
        c._applied("nodepool", spec.POOL, lambda: applied.append(1))
    assert len(applied) == 2 and c._ref("nodepool", spec.POOL) == {}
    kinds = [r["kind"] for r in led.records() if r.get("resource_kind") == "nodepool"]
    assert kinds == ["intent", "created"], kinds


# --- review fixes (M4e) ---------------------------------------------------------------------------------------------


def test_a_no_gpu_resume_deletes_the_live_pool():
    """Review item 1: a resume with --no-gpu over a create that made the GPU pools plans and runs their delete."""
    from gpubox.targets.cluster import steps

    bare = {**DOC, "gpu": False}
    live = [
        Resource("stack", "gpubox-hyperpod-3f9a1c", "created", {"arn": "a"}),
        Resource("nodepool", spec.CPU_MIXED, "created", {}),
    ]
    assert not spec.pool_live(live)  # a CPU pool isn't a GPU pool
    assert all(spec.pool_live([*live, Resource("nodepool", name, "created", {})]) for name in spec.GPU_POOLS)
    pool = [r for r in spec.requests_for(DEP, bare, {}, pool_live=True, body="") if r["kind"] == "nodepool"]
    assert pool[2:] == [
        {"kind": "nodepool", "name": name, "action": "delete", "request": {}} for name in spec.GPU_POOLS
    ]
    assert [r["name"] for r in spec.requests_for(DEP, bare, {}, body="") if r["kind"] == "nodepool"] == [
        spec.CPU_POOL,
        spec.CPU_MIXED,
    ]
    assert [
        r["action"] for r in spec.requests_for(DEP, DOC, {}, pool_live=True, body="") if r["kind"] == "nodepool"
    ] == ["create"] * 4
    assert "nodepool" in steps.steps_of(bare)  # gpubox-cpu always; Create._nodepool deletes the live GPU pool


def test_verify_reads_auto_mode_leftovers_by_eks_tag():
    """Review item 2: a PVC's volume and a Service's NLB carry only EKS's cluster tag; instances are counted apart."""
    vol = "arn:aws:ec2:us-east-1:123456789012:volume/vol-1"
    nlb = "arn:aws:elasticloadbalancing:us-east-1:123456789012:loadbalancer/net/k8s-x/abc"
    inst = "arn:aws:ec2:us-east-1:123456789012:instance/i-1"
    fleet = "arn:aws:ec2:us-east-1:123456789012:fleet/fleet-1"
    lt = "arn:aws:ec2:us-east-1:123456789012:launch-template/lt-1"
    hits = spec.not_instances([{"ResourceARN": a} for a in (vol, nlb, inst, fleet, lt)])
    assert spec.left_over(hits) == ["ec2 volume", "elasticloadbalancing loadbalancer"]
    sir = "arn:aws:ec2:us-east-1:123456789012:spot-instances-request/sir-1"
    assert spec.no_spot_requests([{"ResourceARN": a} for a in (vol, sir)]) == [{"ResourceARN": vol}]
    assert spec.not_instances([{"ResourceARN": sir}]) == []
    assert spec.describe_of(nlb) == ("elasticloadbalancing", "loadbalancer", "net/k8s-x/abc")
    assert spec.still_there(vol, {"State": "available"}) and not spec.still_there(vol, {"State": "deleting"})
    assert spec.still_there(nlb, {"State": {"Code": "active"}}) and not spec.still_there(nlb, None)


def test_down_loads_an_m4d_v1_spec(gpubox_home, monkeypatch):
    """Review item 3: an M4d cluster.json (v1) is refused for create and status, but delete takes it."""
    import json

    from gpubox import state

    monkeypatch.setenv("HOME", str(gpubox_home))
    v1 = {
        "v": 1,
        "name": "hp",
        "region": "us-east-1",
        "cpu": ["ml.m5.xlarge", 1],
        "gpu": None,
        "task_governance": False,
    }
    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    state.cluster_spec_path(DEP).write_text(json.dumps(v1))
    with pytest.raises(GpuboxError, match="isn't version 2"):
        spec.load(DEP)
    doc = spec.load(DEP, "down")
    assert (doc["name"], doc["region"], doc["hyperpod"], doc["gpu"]) == ("hp", "us-east-1", [], False)
    assert spec.price_of(doc)["usd"] > 0


def test_a_hyperpod_placement_is_not_the_pools():
    """Review item 4: eks place() narrowed the selector to a HyperPod ml. type; the pool check doesn't apply."""
    on_hp = {spec.INSTANCE_LABEL: "ml.g5.xlarge"}
    assert spec.pool_excludes(DOC, on_hp, 1) is None
    assert spec.pool_excludes({**DOC, "gpu": False}, on_hp, 1) is None


def test_an_unapproved_resume_leaves_cluster_json(gpubox_home, monkeypatch):
    """Review item 7: a resume's spec waits beside cluster.json until its plan is approved."""
    from gpubox import state

    monkeypatch.setenv("HOME", str(gpubox_home))
    spec.save(DEP, DOC)  # a first create: nothing to keep yet
    assert spec.load(DEP) == DOC
    bare = {**DOC, "gpu": False}
    spec.save(DEP, bare)  # filed, not approved (or declined)
    assert spec.load(DEP) == DOC and spec.load(DEP, "deploy") == bare and spec.load(DEP, "down") == DOC
    spec.save(DEP, bare, approved=True)  # the apply, after the approval
    assert spec.load(DEP) == bare and not state.cluster_spec_path(DEP).with_name("cluster.next.json").exists()


# --- M4e: the HyperPod observability add-on (human 2026-10-27) ----------------------------------------------------

WS = "ws-0a1b2c3d-0000-4000-8000-000000000000"
OUT = {
    "AmpWorkspaceArn": f"arn:aws:aps:us-east-1:123456789012:workspace/{WS}",
    "AmpEndpoint": f"https://aps-workspaces.us-east-1.amazonaws.com/workspaces/{WS}/",
    "ObservabilityRoleArn": "arn:aws:iam::123456789012:role/gpubox-hyperpod-3f9a1c-obs",
}


def test_only_hyperpod_asks_for_observability_after_its_cluster(monkeypatch):
    monkeypatch.delenv(spec.ADDONS_SWITCH, raising=False)
    reqs = spec.requests_for(DEP, DOC, found={}, body="")
    keys = [(r["kind"], r["name"]) for r in reqs]
    obs = keys.index(("eks-addon", spec.OBSERVABILITY))
    assert keys.index(("eks-addon", "eks-pod-identity-agent")) < keys.index(("hyperpod-cluster", f"gpubox-{DEP}")) < obs
    assert reqs[obs]["request"] == {
        "clusterName": f"gpubox-{DEP}",
        "addonName": spec.OBSERVABILITY,
        "podIdentity": spec.OBSERVABILITY_SA,
    }
    assert reqs[0]["request"]["Parameters"]["Observability"] == "true"
    plain = spec.requests_for(DEP, {**DOC, "hyperpod": []}, found={}, body="")
    assert not any(r["name"] == spec.OBSERVABILITY for r in plain)
    assert plain[0]["request"]["Parameters"]["Observability"] == "false"
    monkeypatch.setenv(spec.ADDONS_SWITCH, "none")  # the ladder adds it itself
    assert not any(r["name"] == spec.OBSERVABILITY for r in spec.requests_for(DEP, DOC, found={}, body=""))


def test_a_resume_adding_hyperpod_updates_the_stack():
    """A stack made without --hyperpod (or before the observability parts) is updated, once: then it is `none`."""
    stack = {
        "StackStatus": "CREATE_COMPLETE",
        "Tags": TAGS,
        "Parameters": [{"ParameterKey": "Observability", "ParameterValue": "false"}],
    }
    assert spec.requests_for(DEP, DOC, {"stack": stack}, body="")[0]["action"] == "update"
    assert spec.requests_for(DEP, DOC, {"stack": {**stack, "Parameters": []}}, body="")[0]["action"] == "update"
    assert spec.requests_for(DEP, {**DOC, "hyperpod": []}, {"stack": stack}, body="")[0]["action"] == "none"
    done = {**stack, "Parameters": [{"ParameterKey": "Observability", "ParameterValue": "true"}]}
    assert spec.requests_for(DEP, DOC, {"stack": done}, body="")[0]["action"] == "none"
    assert spec.stack_parameter(done, "Observability") == "true" and spec.stack_parameter({}, "Id") is None


def test_the_observability_request_names_the_stacks_workspace_and_role_and_no_grafana():
    import json

    req = spec.observability_addon(f"gpubox-{DEP}", OUT)
    assert req["clusterName"] == f"gpubox-{DEP}" and req["addonName"] == "amazon-sagemaker-hyperpod-observability"
    assert json.loads(req["configurationValues"]) == {
        "ampWorkspace": {"arn": OUT["AmpWorkspaceArn"], "prometheusEndpoint": OUT["AmpEndpoint"]}
    }
    assert req["podIdentityAssociations"] == [
        {"serviceAccount": "hyperpod-observability-operator-otel-collector", "roleArn": OUT["ObservabilityRoleArn"]}
    ]
    assert "amg" not in req["configurationValues"].lower()


def test_the_observability_line_is_on_the_hyperpod_card_only():
    hp = "\n".join(card_view.card_lines(_doc("deploy", spec.requests_for(DEP, DOC, found={}, body="")), None)[0])
    assert spec.CARD_OBSERVABILITY in hp and "no Grafana" in spec.CARD_OBSERVABILITY
    assert (
        spec.card_lines(
            {"requests": [{"kind": "cluster-spec", "request": {**DOC, "hyperpod": []}}], "deployment": DEP}
        ).count(spec.CARD_OBSERVABILITY)
        == 0
    )


def test_the_prestep_leaves_an_add_ons_association_to_it():
    found = [
        {"associationId": "a-1"},
        {"associationId": "a-2", "ownerArn": "arn:aws:eks:us-east-1:123456789012:addon/x"},
    ]
    assert spec.own_associations(found) == ["a-1"]


def test_a_deleting_prometheus_workspace_is_not_left_over():
    arn = f"arn:aws:aps:us-east-1:123456789012:workspace/{WS}"
    assert spec.describe_of(arn) == ("aps", "workspace", WS)
    assert not spec.still_there(arn, {"status": {"statusCode": "DELETING"}})
    assert spec.still_there(arn, {"status": {"statusCode": "ACTIVE"}}) and not spec.still_there(arn, None)


# --- the CloudWatch add-on on every cluster (human 2026-10-27, the maintainer's production setup) ---------------------------------

CW_SCHEMA = (
    Path(__file__).parents[1] / "fixtures/hyperpod/amazon-cloudwatch-observability-v8.0.0-eksbuild.1.schema.json"
)


def test_the_cloudwatch_request_is_pinned_overwrites_and_its_values_fit_the_add_ons_schema():
    """Its configurationValues validate against DescribeAddonConfiguration's schema for the pinned version (snapshot
    read 2026-11-26): Fluent Bit's HTTP server on loopback only, auto-instrumentation off, and the scheduling that
    lets it run beside gpubox's tainted pools."""
    import json

    import jsonschema

    req = spec.cloudwatch_addon(f"gpubox-{DEP}")
    assert {k: v for k, v in req.items() if k != "configurationValues"} == {
        "clusterName": f"gpubox-{DEP}",
        "addonName": "amazon-cloudwatch-observability",
        "addonVersion": "v8.0.0-eksbuild.1",
        "resolveConflicts": "OVERWRITE",
    }
    assert CW_SCHEMA.name.startswith(f"{spec.CLOUDWATCH}-{spec.CLOUDWATCH_VERSION}.")
    schema = json.loads(CW_SCHEMA.read_text())
    values = json.loads(req["configurationValues"])
    jsonschema.validators.validator_for(schema)(schema).validate(values)
    assert list(jsonschema.validators.validator_for(schema)(schema).iter_errors({**values, "typo": 1}))  # it is strict
    fb = values["containerLogs"]["fluentBit"]
    assert "HTTP_Listen               127.0.0.1" in fb["config"]["service"]
    assert all(
        values["manager"]["autoInstrumentationConfiguration"][lang]["runtime_metrics"]["enabled"] is False
        for lang in ("python", "java", "dotnet")
    )
    # only the pods gpubox annotates ([eks] tracing): no namespace or workload list, and Auto-monitor off, its default on
    assert values["manager"]["applicationSignals"] == {"autoMonitor": {"monitorAllServices": False}}
    assert all(v == [] for lang in values["manager"]["autoAnnotateAutoInstrumentation"].values() for v in lang.values())
    # DaemonSets on every node, gpubox-gpu's and the system pool's too; the operator and kube-state-metrics on gpubox-cpu
    assert values["tolerations"] == fb["tolerations"] == [{"operator": "Exists"}]
    assert (
        values["manager"]["tolerations"] == values["kubeStateMetrics"]["tolerations"] == [spec.pool_toleration("cpu")]
    )
    # on on-demand gpubox-cpu, never the spot gpubox-cpu-mixed that shares the taint (human 2026-10-28), do-not-disrupt
    for part in (values["manager"], values["kubeStateMetrics"]):
        assert part["nodeSelector"] == {spec.NODEPOOL: spec.CPU_POOL, spec.CAPACITY: "on-demand"}
        assert part["podAnnotations"] == {"karpenter.sh/do-not-disrupt": "true"}
    assert "auto_create_group" in fb["config"]["extraFiles"]["application-log.conf"]
    assert "dcgmExporter" not in values  # plain Auto Mode: CloudWatch's own GPU exporter
    hp = json.loads(spec.cloudwatch_addon(f"gpubox-{DEP}", hyperpod=True)["configurationValues"])
    jsonschema.validators.validator_for(schema)(schema).validate(hp)
    # HyperPod observability runs its own hyp-obs-dcgm-exporter, so CloudWatch's GPU exporter goes; its Neuron
    # exporter stays, because that namespace has none of its own (read on a live cluster 2026-11-26)
    assert hp["dcgmExporter"] == {"enabled": False} and "neuronMonitor" not in hp


def test_every_cluster_asks_for_cloudwatch_after_the_operator(monkeypatch):
    monkeypatch.delenv(spec.ADDONS_SWITCH, raising=False)
    for doc in (DOC, {**DOC, "hyperpod": [], "task_governance": False}):
        keys = [(r["kind"], r["name"]) for r in spec.requests_for(DEP, doc, found={}, body="")]
        cw = keys.index(("eks-addon", spec.CLOUDWATCH))
        assert keys.index(("helm-release", "kuberay-operator")) == cw - 1, keys
    monkeypatch.setenv(spec.ADDONS_SWITCH, "none")  # the ladder's bare cluster stays bare
    assert ("eks-addon", spec.CLOUDWATCH) not in [
        (r["kind"], r["name"]) for r in spec.requests_for(DEP, DOC, {}, body="")
    ]


def test_the_cloudwatch_line_is_on_every_create_card_and_its_groups_on_the_delete_card():
    plain = spec.card_lines(
        {"requests": [{"kind": "cluster-spec", "request": {**DOC, "hyperpod": []}}], "deployment": DEP}
    )
    assert spec.CARD_CLOUDWATCH.format(days=30) in plain and "no hourly fee" in spec.CARD_CLOUDWATCH
    assert "kept 30 days" in spec.CARD_CLOUDWATCH.format(days=30) and "per GB" in spec.CARD_CLOUDWATCH
    week = spec.card_lines(
        {
            "requests": [{"kind": "cluster-spec", "request": {**DOC, "hyperpod": [], "log_retention_days": 7}}],
            "deployment": DEP,
        }
    )
    assert spec.CARD_CLOUDWATCH.format(days=7) in week
    down = spec.card_lines({"command": "down", "requests": []})[0]
    assert "CloudWatch log groups" in down and "the log groups left after the stack" in down
    assert spec.cw_log_groups("gpubox-x") == [
        f"/aws/containerinsights/gpubox-x/{k}" for k in ("application", "dataplane", "performance", "host")
    ]


def test_pod_reasons_say_what_a_pod_waits_on():
    from gpubox.targets.cluster import steps

    pods = [
        {
            "metadata": {"name": "kuberay-operator-x"},
            "status": {
                "phase": "Pending",
                "containerStatuses": [{"state": {"waiting": {"reason": "ImagePullBackOff", "message": "pull failed"}}}],
            },
        }
    ]
    events = [
        {
            "type": "Warning",
            "involvedObject": {"name": "kuberay-operator-x"},
            "reason": "FailedScheduling",
            "message": "0/1 nodes",
            "lastTimestamp": "2026-10-28T04:20:00Z",
        },
        {
            "type": "Warning",
            "involvedObject": {"name": "kuberay-operator-x"},
            "reason": "Failed",
            "message": "ErrImagePull",
            "lastTimestamp": "2026-10-28T04:25:00Z",
        },
        {"type": "Normal", "involvedObject": {"name": "kuberay-operator-x"}, "reason": "Pulling", "message": "x"},
    ]
    got = steps.pod_reasons(pods, events)
    assert (
        "kuberay-operator-x Pending" in got and "ImagePullBackOff: pull failed" in got and "Failed: ErrImagePull" in got
    )
    assert "FailedScheduling" not in got and steps.pod_reasons([], []) == ""


def test_a_deleted_clusters_status_carries_the_deletes_receipt(gpubox_home):
    """Trial 17: the receipt event had counts only. The delete writes receipt.json, and the status of the deleted
    cluster lists what was deleted, as a model's does; a live cluster's status carries none."""
    from gpubox import state
    from gpubox.targets.cluster import target

    state.dep_dir(DEP).mkdir(parents=True, exist_ok=True)
    gone = {"state": "deleted", "deployment": DEP}
    assert target.with_receipt(gone, DEP) == gone  # no receipt yet
    receipt = {"deleted": ["stack gpubox-x", "eks-cluster gpubox-x"], "kept": [], "leftovers": [], "billable": 0}
    state.atomic_write_json(state.receipt_path(DEP), receipt)
    assert target.with_receipt(gone, DEP) == {**gone, "receipt": receipt}
    ready = {"state": "ready", "deployment": DEP}
    assert target.with_receipt(ready, DEP) == ready
