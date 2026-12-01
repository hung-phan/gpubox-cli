"""Plain-boto3 and docker helpers for the deployment-spec spikes A-D (docs/research/2026-10-12-deployment-spec.md
section 9). Imports nothing from gpubox (like tests/spike/sm.py).

Names and tags: a run is `ds-<item>-<hex6>`, so its SageMaker resources are `gpubox-ds-...` and tagged
`gpubox:app=test-ds-...`, apart from every other session's. Bucket keys: `bundles/test-ds-<run>/` only (bundles, the
vendored `deps` artifacts and wheelhouses). ECR: `gpubox/test-byoc-<run>` (inside the 0.7 `gpubox/*` scope) and
`gpubox-test-foreign-<run>` (deliberately outside it). Everything is recorded on the run and removed by
`sm.teardown` (the reaper, as admin) in `finally`.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import re
import secrets
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

from botocore.exceptions import ClientError

from tests.spike import sm

if TYPE_CHECKING:
    import boto3

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "docs" / "spikes" / "ds"
TEMPLATE = HERE / "ds-spike.yaml"
LOCK = REPO / "src" / "gpubox" / "engines.lock.json"
SPIKE_STACK = "gpubox-ds-spike"
SPIKE_TAGS = [{"Key": "gpubox:app", "Value": "test-fixtures-ds"}, {"Key": "gpubox:version", "Value": "spike"}]
SPIKE_ROLES = ("gpubox-ds-spike-operator", "gpubox-ds-spike-runtime")
ADMIN_ROLE = sm.ADMIN_ROLE_ARN
ALLOWED_TYPES = "ml.c6i.xlarge,ml.c7i.xlarge,ml.g6.xlarge"  # interfaces 5.8's allowlist
SESSION_PARAMS = {"RequireNetworkIsolation": "true", "AllowedInstanceTypes": ALLOWED_TYPES}
WAIT = {"Delay": 10, "MaxAttempts": 90}
RATE = {"ml.c6i.xlarge": 0.204}  # us-east-1 on-demand $/h (interfaces 5.8)
PUBLIC_RAY = "public.ecr.aws/deep-learning-containers/ray"
HERO = ("fastino/gliner2-base-v1", "f9634218e53580c56edf0de97ca1a7d3f1c2354e")
HERO_BODY = {"text": "Ada Lovelace joined Acme in London.", "labels": ["person", "company", "location"]}
AMDS = "/opt/ml/additional-model-data-sources"
MEDIA = [
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.oci.image.index.v1+json",
]
INDEX_MEDIA = {"application/vnd.docker.distribution.manifest.list.v2+json", "application/vnd.oci.image.index.v1+json"}

RUNS: list[str] = []  # every run id this session made, for the session-end sweep of this session's own resources


def new_run(item: str) -> sm.Run:
    run = sm.Run(run_id=f"ds-{item}-{secrets.token_hex(3)}", session=sm.session())
    RUNS.append(run.run_id)
    return run


def admin(run: sm.Run) -> boto3.Session:
    if run.session is None:
        raise RuntimeError("run has no session")
    return run.session


def bucket(s: boto3.Session) -> str:
    return sm.stack_outputs(s)["BucketName"]


def prefix(run: sm.Run) -> str:
    return f"bundles/{run.app}/"


def record_prefix(run: sm.Run) -> None:
    item = ("s3-prefix", f"s3://{bucket(admin(run))}/{prefix(run)}")
    if item not in run.created:
        run.created.append(item)


def write_json(name: str, obj: Any) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def read_json(name: str) -> Any:
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def lock_entry(key: str) -> dict:
    return json.loads(LOCK.read_text(encoding="utf-8"))["sagemaker"][key]


def digest_of(uri: str) -> str:
    return uri.split("@", 1)[1]


# --- the spike stack (draft 0.7 IAM) --------------------------------------------------------------------------------


def _stack(cfn) -> dict | None:
    try:
        st = cfn.describe_stacks(StackName=SPIKE_STACK)["Stacks"][0]
    except ClientError as e:
        if "does not exist" in e.response["Error"].get("Message", ""):
            return None
        raise
    return None if st["StackStatus"] == "DELETE_COMPLETE" else st


def ensure_spike_stack(s: boto3.Session, **params: str) -> dict[str, str]:
    """Create the spike stack, or update it to exactly these parameters (the rest take the template defaults)."""
    cfn = s.client("cloudformation")
    values = {"AdminPrincipal": ADMIN_ROLE, "BucketName": bucket(s), **params}
    kw = {
        "StackName": SPIKE_STACK,
        "TemplateBody": TEMPLATE.read_text(encoding="utf-8"),
        "Capabilities": ["CAPABILITY_NAMED_IAM"],
        "Parameters": [{"ParameterKey": k, "ParameterValue": v} for k, v in values.items()],
        "Tags": SPIKE_TAGS,
    }
    st = _stack(cfn)
    if why := spike_stack_refusal(st):  # never change a stack of this name the spike didn't make (R2-4, R3-3)
        raise RuntimeError(why)
    step = spike_stack_step(st)
    if step == "replace":
        delete_spike_stack(s)
    if step in {"create", "replace"}:
        cfn.create_stack(**kw)
        cfn.get_waiter("stack_create_complete").wait(StackName=SPIKE_STACK, WaiterConfig=WAIT)
    else:
        try:
            cfn.update_stack(**kw)
            cfn.get_waiter("stack_update_complete").wait(StackName=SPIKE_STACK, WaiterConfig=WAIT)
        except ClientError as e:
            if "No updates are to be performed" not in e.response["Error"].get("Message", ""):
                raise
    time.sleep(10)  # IAM is eventually consistent: give a new or changed role policy a moment
    st = cfn.describe_stacks(StackName=SPIKE_STACK)["Stacks"][0]
    return {o["OutputKey"]: o["OutputValue"] for o in st.get("Outputs", [])}


def spike_stack_refusal(st: dict | None) -> str | None:
    """Why the spike won't update or delete this stack (its describe_stacks entry), or None: one of its name without
    its fixture tag (SPIKE_TAGS' gpubox:app), or whose tags can't be read, isn't the spike's (fix round 3, R2-4). No
    stack (None) is nothing to refuse: ensure_spike_stack creates it."""
    if st is None:
        return None
    tags = {t.get("Key"): t.get("Value") for t in st.get("Tags") or [] if isinstance(t, dict)}
    want = next(t["Value"] for t in SPIKE_TAGS if t["Key"] == "gpubox:app")
    if tags.get("gpubox:app") == want:
        return None
    return f"refusing to change {SPIKE_STACK}: it doesn't carry gpubox:app={want} (tags {tags}), so the spike didn't make it"


def spike_stack_step(st: dict | None) -> str:
    """What ensure_spike_stack does with the spike stack it found, once spike_stack_refusal let it (pure, fix round 4,
    R3-3): create it (none), replace it (rolled back: delete, then create) or update it."""
    if st is None:
        return "create"
    return "replace" if st["StackStatus"] in {"ROLLBACK_COMPLETE", "ROLLBACK_FAILED"} else "update"


def delete_spike_stack(s: boto3.Session) -> dict:
    """Delete the spike stack and verify it and its roles are gone (only this stack, by name and its fixture tag)."""
    cfn = s.client("cloudformation")
    st = _stack(cfn)
    if st is None:
        return {"stack": "absent"}
    if why := spike_stack_refusal(st):
        raise RuntimeError(why)
    cfn.delete_stack(StackName=SPIKE_STACK)
    cfn.get_waiter("stack_delete_complete").wait(StackName=SPIKE_STACK, WaiterConfig=WAIT)
    if _stack(cfn) is not None:
        raise RuntimeError(f"{SPIKE_STACK} still exists after delete")
    iam, left = s.client("iam"), []
    for role in SPIKE_ROLES:
        try:
            iam.get_role(RoleName=role)
            left.append(role)
        except ClientError as e:
            if e.response["Error"]["Code"] != "NoSuchEntity":
                raise
    if left:
        raise RuntimeError(f"roles left after deleting {SPIKE_STACK}: {left}")
    return {"stack": "deleted", "roles_left": left}


def operator(s: boto3.Session, outputs: dict[str, str], name: str) -> boto3.Session:
    """Assume the draft operator role (retrying while a just-created role propagates)."""
    for n in range(12):
        try:
            return sm.assume(s, outputs["OperatorRoleArn"], name)
        except ClientError as e:
            if e.response["Error"]["Code"] != "AccessDenied" or n == 11:
                raise
            time.sleep(10)
    raise AssertionError("unreachable")


def error_of(e: ClientError) -> dict:
    err = e.response["Error"]
    return {"code": err.get("Code"), "message": err.get("Message", "")[:500]}


# --- SageMaker as a given principal (the draft operator) ------------------------------------------------------------


def create_model(
    s: boto3.Session,
    run: sm.Run,
    suffix: str,
    image: str,
    role_arn: str,
    *,
    env: dict[str, str] | None = None,
    data: dict | None = None,
    extra: list[dict] | None = None,
    isolated: bool | None = True,
) -> str:
    """`isolated=None` omits EnableNetworkIsolation from the request (the guard's "omitted" case)."""
    name = run.name(suffix)
    container: dict = {"Image": image, "Environment": env or {}}
    if data:
        container["ModelDataSource"] = {"S3DataSource": data}
    if extra:
        container["AdditionalModelDataSources"] = extra
    kw: dict[str, Any] = {
        "ModelName": name,
        "ExecutionRoleArn": role_arn,
        "PrimaryContainer": container,
        "Tags": run.tags(),
    }
    if isolated is not None:
        kw["EnableNetworkIsolation"] = isolated
    run.record("model", name)  # recorded first: a create that fails late still gets swept
    s.client("sagemaker").create_model(**kw)
    return name


def create_endpoint_config(
    s: boto3.Session,
    run: sm.Run,
    role_arn: str,
    *,
    instance_types: tuple[str, ...] = (sm.CPU_INSTANCE,),
    isolated: bool | None = True,
    suffix: str = "cfg",
    ami: str | None = None,
) -> str:
    """`ami` sets each variant's InferenceAmiVersion (a GPU image's, as sm.endpoint_config_request does); None leaves
    the request as it was (spike B's calls)."""
    name = run.name(suffix)
    variants = [
        {
            "VariantName": "AllTraffic" if n == 0 else f"V{n}",
            "InstanceType": t,
            "InitialInstanceCount": 1,
            "ManagedInstanceScaling": {"Status": "ENABLED", "MinInstanceCount": 0, "MaxInstanceCount": 1},
            "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
            **({"InferenceAmiVersion": ami} if ami else {}),
        }
        for n, t in enumerate(instance_types)
    ]
    kw: dict[str, Any] = {
        "EndpointConfigName": name,
        "ExecutionRoleArn": role_arn,
        "ProductionVariants": variants,
        "Tags": run.tags(),
    }
    if isolated is not None:
        kw["EnableNetworkIsolation"] = isolated
    run.record("endpoint-config", name)
    s.client("sagemaker").create_endpoint_config(**kw)
    return name


def create_endpoint(s: boto3.Session, run: sm.Run, config: str) -> str:
    name = run.name()
    run.record("endpoint", name)
    s.client("sagemaker").create_endpoint(EndpointName=name, EndpointConfigName=config, Tags=run.tags())
    return name


def create_ic(
    s: boto3.Session,
    run: sm.Run,
    endpoint: str,
    model: str,
    suffix: str,
    *,
    cpus: float,
    memory_mb: int,
    startup_s: int,
    data_cache: bool = False,
    gpus: int = 0,
) -> str:
    """`gpus` sets NumberOfAcceleratorDevicesRequired (as sm.ic_request does); 0 leaves the request as it was."""
    name = run.name(suffix)
    resources: dict[str, Any] = {"NumberOfCpuCoresRequired": cpus, "MinMemoryRequiredInMb": memory_mb}
    if gpus:
        resources["NumberOfAcceleratorDevicesRequired"] = gpus
    spec: dict[str, Any] = {
        "ModelName": model,
        "ComputeResourceRequirements": resources,
        "StartupParameters": {
            "ModelDataDownloadTimeoutInSeconds": startup_s,
            "ContainerStartupHealthCheckTimeoutInSeconds": startup_s,
        },
    }
    if data_cache:
        spec["DataCacheConfig"] = {"EnableCaching": True}
    run.record("inference-component", name)
    s.client("sagemaker").create_inference_component(
        InferenceComponentName=name,
        EndpointName=endpoint,
        VariantName="AllTraffic",
        Specification=spec,
        RuntimeConfig={"CopyCount": 1},
        Tags=run.tags(),
    )
    return name


def wait_ic(s: boto3.Session, name: str, deadline_s: int) -> dict:
    """Poll an IC to InService or Failed; returns the status, seconds and failure reason (never raises on Failed)."""
    smc, t0 = s.client("sagemaker"), time.time()
    status, d = "", {}
    while time.time() - t0 < deadline_s:
        d = smc.describe_inference_component(InferenceComponentName=name)
        status = d["InferenceComponentStatus"]
        if status in {"InService", "Failed"}:
            break
        time.sleep(10)
    return {"status": status, "seconds": round(time.time() - t0, 1), "failure_reason": d.get("FailureReason")}


def delete_ic(s: boto3.Session, name: str, deadline_s: int = 600) -> float:
    smc, t0 = s.client("sagemaker"), time.time()
    smc.delete_inference_component(InferenceComponentName=name)
    while time.time() - t0 < deadline_s:
        try:
            smc.describe_inference_component(InferenceComponentName=name)
        except ClientError:
            return round(time.time() - t0, 1)
        time.sleep(10)
    raise TimeoutError(f"{name} still there after {deadline_s}s")


def drop_stuck_endpoints(s: boto3.Session, run: sm.Run) -> list[dict]:
    """Before the reaper: an IC still Creating refuses DeleteInferenceComponent (M0 (f)), and the reaper would retry it
    for 15 min while the endpoint bills. So delete the endpoint itself first (M0 (f)'s teardown rule), as admin."""
    smc, stuck = s.client("sagemaker"), []
    for kind, name in run.created:
        if kind != "inference-component":
            continue
        try:
            status = smc.describe_inference_component(InferenceComponentName=name)["InferenceComponentStatus"]
        except ClientError:
            continue
        if status == "Creating":
            stuck.append({"ic": name, "status": status})
    if stuck:
        for kind, name in run.created:
            if kind == "endpoint":
                try:
                    smc.delete_endpoint(EndpointName=name)
                except ClientError as e:
                    stuck.append({"endpoint": name, "delete_error": error_of(e)})
    return stuck


def invoke(
    s: boto3.Session,
    endpoint: str,
    ic: str,
    body: bytes | dict,
    *,
    content_type: str = "application/json",
    attrs: str | None = None,
) -> tuple[int, bytes, dict]:
    rt = s.client("sagemaker-runtime")
    payload = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()
    kw: dict[str, Any] = {
        "EndpointName": endpoint,
        "InferenceComponentName": ic,
        "Body": payload,
        "ContentType": content_type,
    }
    if attrs:
        kw["CustomAttributes"] = attrs
    try:
        r = rt.invoke_endpoint(**kw)
        return 200, r["Body"].read(), {"ContentType": r.get("ContentType")}
    except ClientError as e:
        err = e.response["Error"]
        return e.response["ResponseMetadata"]["HTTPStatusCode"], err.get("Message", "").encode(), err


def invoke_until_ok(s: boto3.Session, endpoint: str, ic: str, body, attrs: str, deadline_s: int = 600) -> dict:
    t0, first_error, code, out = time.time(), None, 0, b""
    while time.time() - t0 < deadline_s:
        code, out, err = invoke(s, endpoint, ic, body, attrs=attrs)
        if code == 200:
            break
        first_error = first_error or {
            "status": code,
            "error": err.get("Code"),
            "body": out.decode(errors="replace")[:300],
        }
        time.sleep(10)
    return {"status": code, "body": out, "seconds": round(time.time() - t0, 1), "first_error": first_error}


def log_events(s: boto3.Session, groups: list[str], limit: int = 2000) -> list[str]:
    logs, out = s.client("logs"), []
    for group in groups:
        kw: dict[str, Any] = {"logGroupName": group}
        try:
            for page in logs.get_paginator("filter_log_events").paginate(**kw):
                out += [e["message"].rstrip() for e in page["events"]]
                if len(out) >= limit:
                    break
        except ClientError:
            continue
    return out


# pip reaching an index: the DLC's own "Installing packages from ..." line and pip's "Processing <local wheel>" are not.
PYPI = re.compile(r"pypi\.org|pythonhosted|Downloading |Collecting |Looking in indexes", re.I)


def pypi_lines(lines: list[str]) -> list[str]:
    return [line[:300] for line in lines if PYPI.search(line)]


# --- ECR and docker -------------------------------------------------------------------------------------------------


DOCKER = shutil.which("docker") or "/usr/bin/docker"


def docker(*args: str, env: dict | None = None, timeout: int = 1800, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [DOCKER, *args], capture_output=True, text=True, timeout=timeout, check=check, env=env or dict(os.environ)
    )


def docker_ok() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        return docker("info", "--format", "{{.ServerVersion}}", timeout=30, check=False).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def image_present(ref: str) -> bool:
    return docker("image", "inspect", ref, check=False, timeout=60).returncode == 0


def create_repo(s: boto3.Session, run: sm.Run, name: str) -> str:
    """A private, tag-immutable repo tagged with the run (spec 3.4 recommends tag-immutable repos)."""
    run.record("ecr-repository", name)
    r = s.client("ecr").create_repository(
        repositoryName=name,
        imageTagMutability="IMMUTABLE",
        imageScanningConfiguration={"scanOnPush": False},
        encryptionConfiguration={"encryptionType": "AES256"},
        tags=[{"Key": t["Key"], "Value": t["Value"]} for t in run.tags()],
    )
    return r["repository"]["repositoryUri"]


def push(s: boto3.Session, local_ref: str, remote_ref: str) -> dict:
    """docker push with a throwaway DOCKER_CONFIG, so ~/.docker/config.json never gets the registry token."""
    auth = s.client("ecr").get_authorization_token()["authorizationData"][0]
    user, password = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)
    registry = auth["proxyEndpoint"]
    with tempfile.TemporaryDirectory(prefix="ds-docker-") as cfg:
        env = {**os.environ, "DOCKER_CONFIG": cfg}
        subprocess.run(
            [DOCKER, "login", "--username", user, "--password-stdin", registry],
            input=password,
            capture_output=True,
            text=True,
            check=True,
            env=env,
            timeout=120,
        )
        docker("tag", local_ref, remote_ref)
        t0 = time.time()
        out = docker("push", remote_ref, env=env)
        seconds = round(time.time() - t0, 1)
        docker("logout", registry, env=env, check=False)
    digest = re.search(r"digest: (sha256:[0-9a-f]{64})", out.stdout)
    return {"ref": remote_ref, "push_s": seconds, "pushed_digest": digest.group(1) if digest else None}


def push_index(s: boto3.Session, repo_uri: str, child_digest: str, tag: str) -> dict:
    """A one-entry manifest list over an already pushed child (what a multi-arch build pushes), with
    `docker manifest create/push` and a throwaway DOCKER_CONFIG."""
    auth = s.client("ecr").get_authorization_token()["authorizationData"][0]
    user, password = base64.b64decode(auth["authorizationToken"]).decode().split(":", 1)
    registry = auth["proxyEndpoint"]
    with tempfile.TemporaryDirectory(prefix="ds-docker-") as cfg:
        env = {**os.environ, "DOCKER_CONFIG": cfg}
        subprocess.run(
            [DOCKER, "login", "--username", user, "--password-stdin", registry],
            input=password,
            capture_output=True,
            text=True,
            check=True,
            env=env,
            timeout=120,
        )
        docker("manifest", "create", f"{repo_uri}:{tag}", f"{repo_uri}@{child_digest}", env=env)
        out = docker("manifest", "push", "--purge", f"{repo_uri}:{tag}", env=env)
        docker("logout", registry, env=env, check=False)
    digest = re.search(r"sha256:[0-9a-f]{64}", out.stdout)
    return {"ref": f"{repo_uri}:{tag}", "digest": digest.group(0) if digest else None}


def build(context: Path, tag: str, build_args: dict[str, str]) -> dict:
    args = [arg for k, v in build_args.items() for arg in ("--build-arg", f"{k}={v}")]
    t0 = time.time()
    docker("build", "--pull", "--platform", "linux/amd64", "-t", tag, *args, str(context))
    size = docker("image", "inspect", tag, "--format", "{{.Size}}").stdout.strip()
    return {"tag": tag, "build_s": round(time.time() - t0, 1), "local_bytes": int(size)}


def plan_image(s: boto3.Session, repo: str, tag: str) -> dict:
    """What `plan` does for `image = <repo>:<tag>` (spec 3.3, 3.4), read-only as `s`: tag to digest with
    DescribeImages, the manifest with BatchGetImage (an index resolves to its linux/amd64 child), and the config blob
    with GetDownloadUrlForLayer, then the contract checks."""
    ecr, steps = s.client("ecr"), {}
    d = ecr.describe_images(repositoryName=repo, imageIds=[{"imageTag": tag}])["imageDetails"][0]
    steps["describe_images"] = {
        "imageDigest": d["imageDigest"],
        "imageSizeInBytes": d.get("imageSizeInBytes"),
        "imagePushedAt": d.get("imagePushedAt"),
        "imageManifestMediaType": d.get("imageManifestMediaType"),
    }
    pinned = d["imageDigest"]
    got = ecr.batch_get_image(repositoryName=repo, imageIds=[{"imageDigest": pinned}], acceptedMediaTypes=MEDIA)
    manifest = json.loads(got["images"][0]["imageManifest"])
    media = got["images"][0].get("imageManifestMediaType") or manifest.get("mediaType")
    steps["batch_get_image"] = {"mediaType": media}
    if media in INDEX_MEDIA:
        children = manifest.get("manifests", [])
        amd64 = [
            m
            for m in children
            if m.get("platform", {}).get("architecture") == "amd64" and m.get("platform", {}).get("os") == "linux"
        ]
        steps["index"] = {
            "index_digest": pinned,
            "children": [{"digest": m["digest"], "platform": m.get("platform")} for m in children],
        }
        if not amd64:
            return {"steps": steps, "result": "stop", "reason": "no linux/amd64 manifest in the index"}
        pinned = amd64[0]["digest"]
        got = ecr.batch_get_image(repositoryName=repo, imageIds=[{"imageDigest": pinned}], acceptedMediaTypes=MEDIA)
        manifest = json.loads(got["images"][0]["imageManifest"])
    config_digest = manifest["config"]["digest"]
    url = ecr.get_download_url_for_layer(repositoryName=repo, layerDigest=config_digest)["downloadUrl"]
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310  an ECR presigned https URL
        blob = r.read()
    if "sha256:" + hashlib.sha256(blob).hexdigest() != config_digest:
        raise RuntimeError("config blob digest mismatch")
    config = json.loads(blob)
    steps["get_download_url_for_layer"] = {"config_digest": config_digest, "bytes": len(blob)}
    c = config.get("config", {})
    checks = contract_checks(config)
    return {
        "steps": steps,
        "pinned_digest": pinned,
        "compressed_bytes": sum(layer.get("size", 0) for layer in manifest.get("layers", [])),
        "config": {
            "architecture": config.get("architecture"),
            "os": config.get("os"),
            "User": c.get("User", ""),
            "Entrypoint": c.get("Entrypoint"),
            "Cmd": c.get("Cmd"),
            "ExposedPorts": sorted((c.get("ExposedPorts") or {}).keys()),
        },
        "checks": checks,
        "result": "stop" if any(v["result"] == "stop" for v in checks.values()) else "ok",
    }


def contract_checks(config: dict) -> dict:
    """Spec 3.3's static checks on an image config (pure)."""
    c = config.get("config", {})
    entry, cmd = c.get("Entrypoint") or [], c.get("Cmd") or []
    ports = set((c.get("ExposedPorts") or {}).keys())
    user = (c.get("User") or "").split(":", 1)[0]
    return {
        "amd64": {
            "result": "ok" if (config.get("architecture"), config.get("os")) == ("amd64", "linux") else "stop",
            "value": f"{config.get('os')}/{config.get('architecture')}",
        },
        "entrypoint": {"result": "ok" if entry else "warn", "value": entry or cmd},
        "port_8080": {"result": "ok" if not ports or "8080/tcp" in ports else "warn", "value": sorted(ports)},
        "root": {"result": "ok" if user in {"", "root", "0"} else "warn", "value": c.get("User", "")},
        "not_tini": {"result": "warn" if entry and Path(entry[0]).name.startswith("tini") else "ok"},
    }


# --- vendoring on this host (spec 4.2) -------------------------------------------------------------------------------


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_freeze(lines: list[str]) -> dict[str, str]:
    out = {}
    for line in lines:
        if "==" in line and not line.startswith("#"):
            n, v = line.strip().split("==", 1)
            out[norm(n)] = v
    return out


def split_lock(lock_text: str, freeze: dict[str, str]) -> tuple[list[str], list[str]]:
    """A hashed `uv pip compile` output split into the requirement blocks to vendor (not in the image's freeze at the
    same version) and the names the image already provides (pure)."""
    keep, image = [], []
    for block in re.split(r"\n(?=\S)", lock_text.strip()):
        m = re.match(r"([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?==([^\s\\;]+)", block)
        if not m:
            continue
        name, version = norm(m.group(1)), m.group(2)
        if freeze.get(name) == version:
            image.append(f"{name}=={version}")
        else:
            keep.append(block.strip())
    return keep, image


def run_tool(cmd: list[str], cwd: Path | None = None, timeout: int = 900) -> dict:
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd, timeout=timeout, check=False)
    res = {"cmd": " ".join(cmd), "rc": p.returncode, "seconds": round(time.time() - t0, 1)}
    if p.returncode:
        res["stderr"] = p.stderr[-2000:]
        raise RuntimeError(json.dumps(res))
    return res


def vendor(work: Path, requirements: list[str], freeze_lines: list[str], python: str, platform: str) -> dict:
    """Resolve against the engine's freeze, then build both shapes of the vendored layer on this host, wheels only:
    the `deps` tree (uv pip install --target) and a wheelhouse (pip download). Returns paths and the record."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "requirements.in").write_text("\n".join(requirements) + "\n", encoding="utf-8")
    (work / "freeze.txt").write_text("\n".join(freeze_lines) + "\n", encoding="utf-8")
    uv = shutil.which("uv") or "uv"
    rec: dict[str, Any] = {"python": python, "platform": platform, "requirements": requirements}
    rec["compile"] = run_tool(
        [
            *(uv, "pip", "compile", "requirements.in", "-c", "freeze.txt", "--python-version", python),
            *("--python-platform", platform, "--generate-hashes", "--no-header", "--no-annotate", "-o", "lock.txt"),
        ],
        cwd=work,
    )
    keep, image = split_lock((work / "lock.txt").read_text(encoding="utf-8"), parse_freeze(freeze_lines))
    (work / "vendored.txt").write_text("\n".join(keep) + "\n", encoding="utf-8")
    rec["vendored"] = [re.match(r"\S+", b).group(0) for b in keep]  # pyrefly: ignore[missing-attribute]  every block starts with name==version
    rec["from_image"] = image
    tree = work / "deps"
    rec["install_tree"] = run_tool(
        [
            *(uv, "pip", "install", "--target", str(tree), "--python-platform", platform, "--python-version", python),
            *("--no-deps", "--only-binary", ":all:", "--require-hashes", "--link-mode", "copy", "-r", "vendored.txt"),
        ],
        cwd=work,
    )
    wheels = work / "wheels"
    abi = "cp" + python.replace(".", "")
    pip = shutil.which("pip") or "pip"
    rec["download_wheels"] = run_tool(
        [
            *(pip, "download", "--only-binary=:all:", "--no-deps", "--require-hashes", "--implementation", "cp"),
            *("--python-version", python, "--abi", abi, "--abi", "abi3", "--abi", "none"),
            *(a for p in pip_platforms(platform) for a in ("--platform", p)),
            *("-d", str(wheels), "-r", "vendored.txt", "--quiet"),
        ],
        cwd=work,
    )
    rec["wheels"] = sorted(p.name for p in wheels.glob("*.whl"))
    rec["non_wheels"] = sorted(p.name for p in wheels.iterdir() if p.suffix != ".whl")  # a source build if any
    rec["tree_bytes"] = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
    rec["wheel_bytes"] = sum(p.stat().st_size for p in wheels.glob("*.whl"))
    rec["tree_pth"] = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*.pth"))
    rec["tree_shebangs"] = {
        p.relative_to(tree).as_posix(): p.read_text(encoding="utf-8", errors="replace").splitlines()[0][:120]
        for p in sorted((tree / "bin").glob("*"))
        if p.is_file()
    }
    rec["paths"] = {"tree": str(tree), "wheels": str(wheels), "lock": str(work / "lock.txt")}
    return rec


def pip_platforms(uv_platform: str) -> list[str]:
    """pip's --platform takes exact tags (it expands only the legacy manylinux2014/2010 aliases), so a container with
    glibc 2.N needs every manylinux_2_M tag for M <= N spelled out, unlike uv's --python-platform (pure)."""
    m = re.fullmatch(r"x86_64-manylinux_2_(\d+)", uv_platform)
    if not m:
        raise ValueError(f"not an x86_64 manylinux platform: {uv_platform}")
    top = int(m.group(1))
    return [f"manylinux_2_{n}_x86_64" for n in range(top, 4, -1)] + [
        "manylinux2014_x86_64",
        "manylinux2010_x86_64",
        "manylinux1_x86_64",
        "any",
    ]


def offline_requirements(vendored_blocks: list[str], find_links: str) -> str:
    """The fallback's generated code/requirements.txt (spec 4.2): offline, wheels only, hash-checked."""
    head = ["--no-index", f"--find-links {find_links}", "--only-binary=:all:", "--require-hashes"]
    return "\n".join(head + [" ".join(b.replace("\\\n", " ").split()) for b in vendored_blocks]) + "\n"


def det_targz(root: Path, skip: tuple[str, ...] = (".lock",)) -> bytes:
    """ship/bundle.py's rules: regular files only, sorted, zeroed times and owners, exec bits kept, symlinks refused."""
    buf = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tar,
    ):
        for p in sorted(root.rglob("*")):
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                raise RuntimeError(f"symlink in vendored tree: {rel}")
            if not p.is_file() or rel in skip or "__pycache__" in p.parts:
                continue
            data = p.read_bytes()
            info = tarfile.TarInfo(rel)
            info.size, info.mtime, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0, 0, "", ""
            info.mode = 0o755 if p.stat().st_mode & 0o111 else 0o644
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def put(s: boto3.Session, run: sm.Run, key: str, data: bytes) -> str:
    record_prefix(run)
    s.client("s3").put_object(Bucket=bucket(s), Key=prefix(run) + key, Body=data)
    return f"s3://{bucket(s)}/{prefix(run)}{key}"


def put_dir(s: boto3.Session, run: sm.Run, key: str, local: Path) -> str:
    record_prefix(run)
    b, s3 = bucket(s), s.client("s3")
    for p in sorted(local.rglob("*")):
        if p.is_file():
            s3.upload_file(str(p), b, prefix(run) + key + p.relative_to(local).as_posix())
    return f"s3://{b}/{prefix(run)}{key}"


# The files in the shared weights/ cache for the hero (its gpubox-manifest.json, M1a's default selection).
HERO_FILES = (
    "added_tokens.json",
    "config.json",
    "encoder_config/config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "spm.model",
    "tokenizer.json",
    "tokenizer_config.json",
)


class EnvironmentFaultError(RuntimeError):
    """A staged object vanished under the spike (another session's `gpubox down` emptied a shared prefix)."""


def weights_prefix(run: sm.Run) -> str:
    return f"weights/{run.app}/{HERO[0].replace('/', '--')}/{HERO[1]}/"


def local_hero() -> Path:
    from huggingface_hub import snapshot_download

    dest = Path(tempfile.gettempdir()) / "gpubox-ds-spike-weights" / HERO[1]
    if not (dest / "model.safetensors").exists():
        snapshot_download(HERO[0], revision=HERO[1], local_dir=dest, allow_patterns=list(HERO_FILES))
    return dest


def stage_hero(s: boto3.Session, run: sm.Run) -> dict:
    """Stage the hero weights under this run's own `weights/test-ds-<run>/` prefix. Other sessions' `gpubox down` can
    empty the shared cache (coordinator, 2026-10-12), so the spike never mounts it: a server-side copy from it when
    it's complete, else an upload from a local Hub snapshot at the pinned sha. Deleted with the run."""
    b, s3 = bucket(s), s.client("s3")
    item = ("s3-prefix", f"s3://{b}/weights/{run.app}/")
    if item not in run.created:
        run.created.append(item)
    dest, cache = weights_prefix(run), f"weights/{HERO[0].replace('/', '--')}/{HERO[1]}/"
    tags = {"Tagging": f"gpubox:app={run.app}"}
    t0 = time.time()
    try:
        for f in HERO_FILES:
            s3.copy({"Bucket": b, "Key": cache + f}, b, dest + f, ExtraArgs={**tags, "TaggingDirective": "REPLACE"})
        source = "server-side copy of the shared cache"
    except ClientError:
        local = local_hero()
        for f in HERO_FILES:
            s3.upload_file(str(local / f), b, dest + f, ExtraArgs=tags)
        source = "upload from a local Hub snapshot"
    return {"uri": f"s3://{b}/{dest}", "source": source, "seconds": round(time.time() - t0, 1)}


def check_staged(s: boto3.Session, uris: list[str]) -> None:
    """Right before a SageMaker create: every staged object (or prefix) still exists, else an EnvironmentFaultError."""
    s3 = s.client("s3")
    for uri in uris:
        b, key = uri[5:].split("/", 1)
        if key.endswith("/"):
            got = s3.list_objects_v2(Bucket=b, Prefix=key).get("KeyCount", 0)
            if key.startswith("weights/") and got < len(HERO_FILES):
                raise EnvironmentFaultError(f"{uri} has {got} of {len(HERO_FILES)} files")
            if not got:
                raise EnvironmentFaultError(f"{uri} is empty")
        else:
            try:
                s3.head_object(Bucket=b, Key=key)
            except ClientError as e:
                raise EnvironmentFaultError(f"{uri} is gone") from e


def endpoint_cost(seconds: float, instance: str = sm.CPU_INSTANCE) -> float:
    return round(seconds / 3600 * RATE[instance], 4)
