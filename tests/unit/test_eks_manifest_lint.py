"""The EKS manifests' linter (manifest_lint, through render.lint): every field outside gpubox's shape, and every value
it pins, is refused, with the object and the field named."""

import copy

import pytest

from gpubox.engines import images
from gpubox.targets.eks import render
from tests.unit.test_eks_render import (
    DEP,
    HF_SHAPED,
    IMAGE,
    NS,
    WC,
    W,
    _fetching,
    build,
    cfg,
    deployment_env,
    head,
    pod,
    ray,
    rc,
    refused,
    serve,
    spec,
    token,
    volume,
    worker_env,
)


@pytest.fixture
def bundle(tmp_path):
    return build(tmp_path)


@pytest.fixture
def rendered(bundle):
    return render.manifests(cfg(), image=IMAGE, bundle=bundle, env={}, fetch=None)


BREAKERS = {
    # kinds, names, the namespace and the labels (review M1)
    "service": (
        lambda m: m.append({"apiVersion": "v1", "kind": "Service", "metadata": {"name": "gpubox-app-a1b2c3-x"}}),
        "metadata.name isn't",
    ),
    "endpoint-access": (
        lambda m: m.append(
            {
                "apiVersion": "sagemaker.amazonaws.com/v1",
                "kind": "HyperpodRayEndpointAccessStrategy",
                "metadata": {"name": "gpubox-app-a1b2c3-y"},
            }
        ),
        "renders exactly",
    ),
    "ingress": (lambda m: m.append({"apiVersion": "networking.k8s.io/v1", "kind": "Ingress"}), "renders exactly"),
    "gateway": (lambda m: m.append({"apiVersion": "gateway.networking.k8s.io/v1", "kind": "Gateway"}), "renders"),
    "httproute": (lambda m: m.append({"apiVersion": "gateway.networking.k8s.io/v1", "kind": "HTTPRoute"}), "renders"),
    "secret": (lambda m: m.append({"apiVersion": "v1", "kind": "Secret"}), "renders exactly"),
    "role": (lambda m: m.append({"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "Role"}), "renders exactly"),
    "rolebinding": (
        lambda m: m.append({"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "RoleBinding"}),
        "renders exactly",
    ),
    "dashboard-connection": (lambda m: m.append({"apiVersion": "x/v1", "kind": "RayDashboardConnection"}), "renders"),
    "network-policy-object": (
        lambda m: m.insert(1, {"apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy"}),
        "NetworkPolicy None: gpubox renders exactly",
    ),
    "second-rayservice": (lambda m: m.append(copy.deepcopy(m[-1])), "renders exactly"),
    "no-rayservice": (lambda m: m.pop(), "lack the RayService"),
    "foreign-rayservice-api": (lambda m: m[-1].update(apiVersion="other.io/v1"), "renders exactly"),
    "name": (lambda m: m[0]["metadata"].update(name="other-code"), "metadata.name isn't gpubox-app-a1b2c3-code"),
    "configmap-named-like-the-rayservice": (
        lambda m: m[0]["metadata"].update(name="gpubox-app-a1b2c3"),
        "metadata.name isn't gpubox-app-a1b2c3-code",
    ),
    "namespace": (lambda m: m[0]["metadata"].update(namespace="other"), "metadata.namespace isn't the plan's team-a"),
    "label": (lambda m: m[-1]["metadata"]["labels"].pop("gpubox/deployment"), "metadata.labels lack"),
    "extra-label": (lambda m: m[-1]["metadata"]["labels"].update(x="y"), "sets metadata.labels.x"),
    "extra-annotation": (
        lambda m: head(m)["template"]["metadata"]["annotations"].update({"sidecar.istio.io/inject": "true"}),
        "template.metadata.annotations.sidecar.istio.io/inject",
    ),
    "pod-label": (lambda m: head(m)["template"]["metadata"]["labels"].pop("gpubox/app"), "template.metadata.labels"),
    # Karpenter: exactly do-not-disrupt "true" on the pod templates, nothing else of karpenter.sh/ anywhere
    "karpenter-other-key": (
        lambda m: head(m)["template"]["metadata"]["annotations"].update({"karpenter.sh/do-not-evict": "true"}),
        "template.metadata.annotations.karpenter.sh/do-not-evict",
    ),
    "karpenter-may-disrupt": (
        lambda m: m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["metadata"][
            "annotations"
        ].update({"karpenter.sh/do-not-disrupt": "false"}),
        'workerGroupSpecs[0].template.metadata.annotations.karpenter.sh/do-not-disrupt isn\'t "true"',
    ),
    "karpenter-on-the-rayservice": (
        lambda m: m[-1]["metadata"]["annotations"].update({"karpenter.sh/do-not-disrupt": "true"}),
        "sets metadata.annotations.karpenter.sh/do-not-disrupt",
    ),
    "metadata-extra": (lambda m: m[0]["metadata"].update(ownerReferences=[]), "sets metadata.ownerReferences"),
    # what makes KubeRay create something exposed, or hand the object elsewhere (review I1)
    "serve-loadbalancer": (
        lambda m: spec(m).update(serveService={"spec": {"type": "LoadBalancer"}}),
        "sets spec.serveService",
    ),
    "serve-nodeport": (lambda m: spec(m).update(serveService={"spec": {"type": "NodePort"}}), "spec.serveService"),
    "serve-clusterip-annotated": (
        lambda m: spec(m).update(
            serveService={
                "metadata": {"name": "x", "annotations": {"tailscale.com/expose": "true"}},
                "spec": {"type": "ClusterIP"},
            }
        ),
        "sets spec.serveService",
    ),
    "external-ips": (lambda m: spec(m).update(serveService={"spec": {"externalIPs": ["10.0.0.1"]}}), "serveService"),
    "managed-by": (lambda m: spec(m).update(managedBy="kueue.x-k8s.io/multikueue"), "sets spec.managedBy"),
    "cluster-managed-by": (
        lambda m: rc(m).update(managedBy="kueue.x-k8s.io/multikueue"),
        "sets spec.rayClusterConfig.managedBy",
    ),
    "network-policy": (
        lambda m: rc(m).update(networkPolicy={"ingressRules": [{"from": []}]}),
        "rayClusterConfig.networkPolicy",
    ),
    "history-server": (
        lambda m: rc(m).update(
            historyServerOptions={"collectorOptions": {"image": "x", "env": [{"name": "HF_TOKEN", "value": "x"}]}}
        ),
        "rayClusterConfig.historyServerOptions",
    ),
    "gcs-ft": (
        lambda m: rc(m).update(
            gcsFaultToleranceOptions={"redisAddress": "redis.example.com:6379", "redisPassword": {"value": "p"}}
        ),
        "rayClusterConfig.gcsFaultToleranceOptions",
    ),
    "tls": (lambda m: rc(m).update(tlsOptions={"enabled": True}), "rayClusterConfig.tlsOptions"),
    "incremental": (
        lambda m: spec(m).update(
            upgradeStrategy={
                "type": "NewClusterWithIncrementalUpgrade",
                "clusterUpgradeOptions": {"gatewayClassName": "istio"},
            }
        ),
        "spec.upgradeStrategy.clusterUpgradeOptions",
    ),
    "gateway-ref": (
        lambda m: spec(m)["upgradeStrategy"].update(clusterUpgradeOptions={"gatewayRef": {"name": "g"}}),
        "spec.upgradeStrategy.clusterUpgradeOptions",
    ),
    "incremental-type": (
        lambda m: spec(m).update(upgradeStrategy={"type": "NewClusterWithIncrementalUpgrade"}),
        "isn't exactly {type: NewCluster}",
    ),
    "no-upgrade-strategy": (lambda m: spec(m).pop("upgradeStrategy"), "isn't exactly {type: NewCluster}"),
    "head-service": (lambda m: head(m).update(headService={"spec": {"type": "NodePort"}}), "headGroupSpec.headService"),
    "head-service-type": (lambda m: head(m).update(serviceType="NodePort"), "headGroupSpec.serviceType"),
    "ingress-flag": (lambda m: head(m).update(enableIngress=True), "headGroupSpec.enableIngress"),
    "head-annotations": (lambda m: rc(m).update(headServiceAnnotations={"a": "b"}), "headServiceAnnotations"),
    "ray-auth": (lambda m: rc(m).update(authOptions={"mode": "token"}), "rayClusterConfig.authOptions"),
    "autoscaler-off": (lambda m: rc(m).update(enableInTreeAutoscaling=False), "autoscaler isn't gpubox's"),
    # ruling 27's one shape and ruling 28's token (review M8: every pin has its breaker)
    "max-replicas": (lambda m: rc(m)["workerGroupSpecs"][0].update(maxReplicas=65), "isn't one worker group that"),
    "replicas": (lambda m: rc(m)["workerGroupSpecs"][0].update(replicas=1), "isn't one worker group that scales to"),
    "no-scale-strategy": (lambda m: rc(m)["workerGroupSpecs"][0].pop("scaleStrategy"), "scaleStrategy {}"),
    "idle-timeout": (lambda m: rc(m)["autoscalerOptions"].update(idleTimeoutSeconds=5), "autoscaler isn't gpubox's"),
    "upscaling-mode": (lambda m: rc(m)["autoscalerOptions"].update(upscalingMode="Aggressive"), "autoscaler isn't"),
    "autoscaler-image": (
        lambda m: rc(m)["autoscalerOptions"].update(image="x"),
        "sets spec.rayClusterConfig.autoscalerOptions.image",
    ),
    "autoscaler-env": (
        lambda m: rc(m)["autoscalerOptions"].update(env=[{"name": "A", "value": "b"}]),
        "autoscaler isn't gpubox's",
    ),
    "autoscaler-mount-elsewhere": (
        lambda m: rc(m)["autoscalerOptions"]["volumeMounts"][0].update(mountPath="/x"),
        "autoscaler isn't gpubox's",
    ),
    "token-in-ray-head": (
        lambda m: ray(m, "head")["volumeMounts"].append(
            {"name": render.TOKEN_VOLUME, "mountPath": render.SA_PATH, "readOnly": True}
        ),
        "container ray-head mounts autoscaler-token; only the autoscaler does",
    ),
    "token-fourth-source": (
        lambda m: token(m)["projected"]["sources"].append({"secret": {"name": "s"}}),
        "projected.sources[3].secret",
    ),
    "token-for-aws": (
        lambda m: token(m)["projected"]["sources"][0]["serviceAccountToken"].update(audience="sts.amazonaws.com"),
        "serviceAccountToken.audience",
    ),
    "token-longer": (
        lambda m: token(m)["projected"]["sources"][0]["serviceAccountToken"].update(expirationSeconds=86400),
        "projects what only the head's autoscaler-token does",
    ),
    "token-on-the-worker": (
        lambda m: pod(m)["volumes"].append(render._token_volume()),
        "projects what only the head's autoscaler-token does",
    ),
    "serve-num-replicas": (
        lambda m: serve(m, deployments=[{"name": "App", "num_replicas": 2, "autoscaling_config": render.scaling()}]),
        "deployment App doesn't scale as gpubox renders it",
    ),
    "serve-fast-zero": (
        lambda m: serve(
            m,
            deployments=[{"name": "App", "autoscaling_config": {**render.scaling(), "downscale_to_zero_delay_s": 1}}],
        ),
        "deployment App doesn't scale",
    ),
    "serve-no-scaling": (lambda m: serve(m, deployments=[{"name": "App"}]), "deployment App doesn't scale"),
    "ray-start-param": (
        lambda m: head(m)["rayStartParams"].update({"dashboard-host": "0.0.0.0"}),
        "rayStartParams.dashboard-host",
    ),
    "ray-version": (lambda m: rc(m).update(rayVersion="2.9.0"), "rayVersion isn't the lock's 2.59.0"),
    # host-level pod settings, the ServiceAccount, and every other pod field gpubox doesn't render
    "host-network": (lambda m: pod(m, "head").update(hostNetwork=True), "headGroupSpec.template.spec.hostNetwork"),
    "host-pid": (lambda m: pod(m).update(hostPID=True), f"{W}.hostPID"),
    "host-ipc": (lambda m: pod(m).update(hostIPC=True), f"{W}.hostIPC"),
    "host-port": (lambda m: ray(m).update(ports=[{"containerPort": 8000, "hostPort": 8000}]), f"{WC}.ports"),
    "head-ports": (
        lambda m: ray(m, "head").update(ports=[{"name": "serve", "containerPort": 8000}]),
        "headGroupSpec.template.spec.containers[0].ports",
    ),
    "pod-security-context": (lambda m: pod(m).update(securityContext={"runAsUser": 0}), f"{W}.securityContext"),
    "service-account": (lambda m: pod(m, "head").update(serviceAccountName="x"), "spec.serviceAccountName"),
    "service-account-alias": (lambda m: pod(m).update(serviceAccount="x"), f"{W}.serviceAccount"),
    "automount": (lambda m: pod(m).update(automountServiceAccountToken=True), "automountServiceAccountToken isn't"),
    "automount-missing": (lambda m: pod(m, "head").pop("automountServiceAccountToken"), "isn't false"),
    "ephemeral": (
        lambda m: pod(m).update(ephemeralContainers=[{"name": "e", "image": "busybox"}]),
        f"{W}.ephemeralContainers",
    ),
    "pull-secrets": (lambda m: pod(m).update(imagePullSecrets=[{"name": "r"}]), f"{W}.imagePullSecrets"),
    # ruling 31: a toleration only on the worker, and only one its placement hash holds; the cluster hash pinned
    "head-tolerations": (lambda m: pod(m, "head").update(tolerations=[{"operator": "Exists"}]), "only the worker"),
    "toleration-key": (lambda m: pod(m).update(tolerations=[{"operator": "Exists", "x": 1}]), f"{W}.tolerations[0].x"),
    "untracked-toleration": (
        lambda m: pod(m).update(tolerations=[{"key": "spot", "operator": "Exists"}]),
        "placement hash",
    ),
    # fix round 1: a CPU worker never tolerates the GPU taint, by its key or by a keyless Exists
    "cpu-gpu-toleration": (lambda m: pod(m).update(tolerations=[render.GPU_TOLERATION]), "a CPU worker tolerates"),
    "cpu-exists-everything": (lambda m: pod(m).update(tolerations=[{"operator": "Exists"}]), "a CPU worker tolerates"),
    "head-placement": (
        lambda m: head(m)["template"]["metadata"]["annotations"].update({render.PLACEMENT: "x"}),
        "placement hash",
    ),
    "cluster-hash": (
        lambda m: m[-1]["metadata"]["annotations"].update({render.CLUSTER: "0" * 64}),
        "isn't the hash of spec.rayClusterConfig",
    ),
    # ruling 34: the user's selector on the worker only, amd64 on both
    "head-node-selector": (lambda m: pod(m, "head")["nodeSelector"].update(zone="a"), "the head's is exactly that"),
    "worker-arch": (lambda m: pod(m)["nodeSelector"].update({"kubernetes.io/arch": "arm64"}), "isn't amd64"),
    "node-selector-not-strings": (lambda m: pod(m)["nodeSelector"].update(zone={"a": 1}), f"{W}.nodeSelector"),
    # volumes
    "host-path": (lambda m: volume(m, {"name": "h", "hostPath": {"path": "/"}}), f"{W}.volumes[3].hostPath"),
    "csi": (lambda m: volume(m, {"name": "c", "csi": {"driver": "x"}}), f"{W}.volumes[3].csi"),
    "pvc": (lambda m: volume(m, {"name": "p", "persistentVolumeClaim": {"claimName": "x"}}), "persistentVolumeClaim"),
    "projected-token": (
        lambda m: volume(m, {"name": "t", "projected": {"sources": [{"serviceAccountToken": {}}]}}),
        "volume t projects what only the head's autoscaler-token does",
    ),
    "secret-volume": (lambda m: volume(m, {"name": "s", "secret": {"secretName": "s"}}), f"{W}.volumes[3].secret"),
    "foreign-configmap": (
        lambda m: volume(m, {"name": "f", "configMap": {"name": "other"}}),
        "mounts a ConfigMap other than gpubox-app-a1b2c3-code",
    ),
    "empty-dir-medium": (lambda m: pod(m)["volumes"][1]["emptyDir"].update(medium="Memory"), "emptyDir.medium"),
    "sub-path": (lambda m: ray(m)["volumeMounts"][0].update(subPath="x"), f"{WC}.volumeMounts[0].subPath"),
    # the containers' security context
    "privileged": (lambda m: ray(m)["securityContext"].update(privileged=True), f"{WC}.securityContext.privileged"),
    "escalation": (
        lambda m: ray(m, "head")["securityContext"].update(allowPrivilegeEscalation=True),
        "container ray-head's allowPrivilegeEscalation isn't false",
    ),
    "escalation-missing": (lambda m: ray(m)["securityContext"].pop("allowPrivilegeEscalation"), "isn't false"),
    "cap-add": (lambda m: ray(m)["securityContext"]["capabilities"].update(add=["NET_ADMIN"]), "capabilities.add"),
    "seccomp": (lambda m: ray(m)["securityContext"].update(seccompProfile={"type": "Unconfined"}), "seccompProfile"),
    "run-as-root": (lambda m: ray(m)["securityContext"].update(runAsUser=0), f"{WC}.securityContext.runAsUser"),
    "proc-mount": (lambda m: ray(m)["securityContext"].update(procMount="Unmasked"), "securityContext.procMount"),
    "ray-command": (lambda m: ray(m).update(args=["sleep"]), f"{WC}.args"),
    # images
    "image": (lambda m: ray(m).update(image="docker.io/rayproject/ray:2.59.0"), "ray-worker's image isn't one"),
    "init-image": (lambda m: pod(m).update(initContainers=[{"name": "i", "image": "busybox"}]), "i's image isn't"),
    # secrets, in env (names and values) and anywhere else (review I2)
    "hf-token": (lambda m: worker_env(m, {"name": "HF_TOKEN", "value": "hf_x"}), "sets HF_TOKEN, which looks like"),
    "hub-token": (lambda m: worker_env(m, {"name": "HUGGING_FACE_HUB_TOKEN", "value": "x"}), "HUGGING_FACE_HUB_TOKEN"),
    "token-value": (lambda m: worker_env(m, {"name": "NOTE", "value": HF_SHAPED}), f"{WC}.env[9].value holds"),
    "secret-ref": (
        lambda m: worker_env(m, {"name": "X", "valueFrom": {"secretKeyRef": {"name": "s", "key": "k"}}}),
        f"{WC}.env[9].valueFrom",
    ),
    "config-map-key-ref": (
        lambda m: worker_env(m, {"name": "X", "valueFrom": {"configMapKeyRef": {"name": "c"}}}),
        f"{WC}.env[9].valueFrom",
    ),
    "env-from": (lambda m: ray(m).update(envFrom=[{"secretRef": {"name": "s"}}]), f"{WC}.envFrom"),
    "init-token": (
        lambda m: pod(m).update(
            initContainers=[
                {
                    "name": "i",
                    "image": IMAGE,
                    "securityContext": {"allowPrivilegeEscalation": False},
                    "env": [{"name": "HF_TOKEN", "value": "x"}],
                }
            ]
        ),
        "container i sets HF_TOKEN",
    ),
    "token-in-command": (
        lambda m: pod(m).update(
            initContainers=[{"name": "i", "image": IMAGE, "command": ["hf", "download", "--token", HF_SHAPED]}]
        ),
        f"{W}.initContainers[0].command[3] holds",
    ),
    "token-in-annotation": (
        lambda m: m[-1]["metadata"]["annotations"].update({"gpubox/spec-sha256": HF_SHAPED}),
        "metadata.annotations.gpubox/spec-sha256 holds",
    ),
    "token-in-configmap": (lambda m: m[0]["data"].update({"f-0": f"TOKEN = '{HF_SHAPED}'\n"}), "data.f-0 holds"),
    # serveConfigV2
    "serve-env-token": (lambda m: serve(m, runtime_env={"env_vars": {"HF_TOKEN": "x"}}), "HF_TOKEN looks like"),
    "serve-env-value": (lambda m: serve(m, runtime_env={"env_vars": {"NOTE": HF_SHAPED}}), "serveConfigV2 holds"),
    "serve-deployment-token": (
        lambda m: serve(m, **deployment_env("HF_TOKEN")),
        "deployments[0].ray_actor_options.runtime_env.env_vars.HF_TOKEN looks like a secret",
    ),
    "serve-deployment-gpubox-name": (
        lambda m: serve(m, **deployment_env("GPUBOX_WEIGHTS")),
        "would override gpubox's own GPUBOX_WEIGHTS",
    ),
    "serve-args-token": (lambda m: serve(m, args={"key": HF_SHAPED}), "spec.serveConfigV2 holds"),
    "serve-working-dir": (lambda m: serve(m, runtime_env={"working_dir": "s3://b/x.zip"}), "runtime_env working_dir"),
    "serve-deployment-pip": (
        lambda m: serve(m, deployments=[{"name": "d", "ray_actor_options": {"runtime_env": {"pip": ["x"]}}}]),
        "runtime_env pip",
    ),
    "serve-runtime-env-not-a-mapping": (lambda m: serve(m, runtime_env="x"), "runtime_env runtime_env"),
    "serve-not-yaml": (lambda m: spec(m).update(serveConfigV2="applications: ["), "isn't a Serve config"),
    "serve-apps-mapping": (lambda m: spec(m).update(serveConfigV2="applications: {a: 1}"), "isn't a Serve config"),
    # a value of the wrong kind where the shape expects a mapping, a list or a scalar
    "groups-not-a-list": (lambda m: rc(m).update(workerGroupSpecs={"a": 1}), "sets spec.rayClusterConfig.workerGroup"),
    "template-not-a-mapping": (lambda m: head(m).update(template="x"), "sets spec.rayClusterConfig.headGroupSpec.temp"),
    "data-not-strings": (lambda m: m[0]["data"].update({"f-0": {"a": 1}}), "sets data"),
    "serve-config-not-a-string": (lambda m: spec(m).update(serveConfigV2={"applications": []}), "spec.serveConfigV2"),
}


@pytest.mark.parametrize(("breaker", "fragment"), BREAKERS.values(), ids=BREAKERS.keys())
def test_the_linter_refuses_every_field_outside_gpuboxs_shape_and_every_value_it_pins(rendered, breaker, fragment):
    breaker(rendered)
    refused(rendered, fragment)


def test_a_refusal_names_the_object_and_the_field(rendered):
    pod(rendered).update(hostNetwork=True)
    cause = refused(rendered, "hostNetwork").cause
    assert cause.startswith(f"RayService gpubox-app-a1b2c3 sets spec.rayClusterConfig.{W}.hostNetwork")


def test_a_serve_config_env_name_hf_token_from_the_caller_is_refused(bundle):
    m = render.manifests(cfg(), image=IMAGE, bundle=bundle, env={"HF_TOKEN": "x"}, fetch=None)
    refused(m, "HF_TOKEN looks like a secret")


def test_every_lock_region_digest_passes(bundle):
    for region in images.lock()["regions"]:
        uri = images.in_region(images.engine("ray-cpu"), region).uri
        render.lint(render.manifests(cfg(), image=uri, bundle=bundle, env={}, fetch=None), DEP, NS)


# ---- review M8: types first, the values the shape alone doesn't pin, and the user's config.yaml ---------------------


def _second(m):
    pod(m)["containers"].append(dict(ray(m)))


def _init(m, **change):
    pod(m)["initContainers"][0].update(change)


PINNED = {
    "metadata-not-a-mapping": (lambda m: m[0].update(metadata="x"), "ConfigMap None sets metadata"),
    "labels-not-a-mapping": (lambda m: m[-1]["metadata"].update(labels="x"), "sets metadata.labels"),
    "a-list-not-a-manifest": (lambda m: m.__setitem__(0, ["x"]), "list None: gpubox renders exactly"),
    "head-start-params": (lambda m: head(m)["rayStartParams"].update({"num-cpus": "0; curl x"}), "rayStartParams"),
    "worker-start-params": (
        lambda m: rc(m)["workerGroupSpecs"][0]["rayStartParams"].update({"num-cpus": "64"}),
        "rayStartParams aren't gpubox's",
    ),
    "no-workers": (lambda m: rc(m)["workerGroupSpecs"][0].update(maxReplicas=0), "isn't one worker group that"),
    "two-containers": (_second, "exactly one Ray container"),
    "pre-stop": (lambda m: ray(m)["lifecycle"]["preStop"]["exec"].update(command=["sh", "-c", "x"]), "preStop"),
    "probe": (lambda m: ray(m)["readinessProbe"]["exec"].update(command=["true"]), "readiness probe"),
    "head-probe": (lambda m: ray(m, "head").update(readinessProbe=dict(ray(m)["readinessProbe"])), "readiness probe"),
    "serve-app-pythonpath": (
        lambda m: serve(m, runtime_env={"env_vars": {"PYTHONPATH": "/x"}}),
        "would override gpubox's own PYTHONPATH",
    ),
}
FETCH_PINNED = {
    "init-name": (lambda m: _init(m, name="other"), "only gpubox-weights's fetch"),
    "init-command": (lambda m: _init(m, command=["sh", "-c", "hf download x"]), "only gpubox-weights's fetch"),
    "init-revision": (lambda m: pod(m)["initContainers"][0]["command"].__setitem__(3, "main"), "at a commit sha"),
    "init-two": (lambda m: pod(m)["initContainers"].append(dict(pod(m)["initContainers"][0])), "only gpubox-weights"),
}


@pytest.mark.parametrize(("breaker", "fragment"), PINNED.values(), ids=PINNED.keys())
def test_the_linter_checks_types_first_and_pins_what_the_shape_alone_doesnt(rendered, breaker, fragment):
    breaker(rendered)
    refused(rendered, fragment)


@pytest.mark.parametrize(("breaker", "fragment"), FETCH_PINNED.values(), ids=FETCH_PINNED.keys())
def test_the_only_init_container_is_the_weights_fetch_at_a_commit(bundle, breaker, fragment):
    m = _fetching(bundle)
    render.lint(m, DEP, NS)  # as rendered: passes
    breaker(m)
    refused(m, fragment)
