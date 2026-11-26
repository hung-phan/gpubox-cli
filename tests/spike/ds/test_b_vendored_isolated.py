"""Spike B (~$0.15): do vendored deps serve on a Ray CPU IC under network isolation, and how should they mount?

The GLiNER2 hero (M1a's template, plus a spike-only /probe route) with no code/requirements.txt. Its one requirement,
`gliner2[local]==2.1.0`, is resolved on this host against the Ray CPU DLC's own freeze (spike A: Python 3.13, glibc
2.34 -> x86_64-manylinux_2_34) and vendored wheels-only. Two variants on one isolated ml.c6i.xlarge endpoint, one IC
after the other, deployed as the draft 0.7 operator (RequireNetworkIsolation and AllowedInstanceTypes on):
  v1: the `deps` tree as a Gzip `S3Object` AMDS channel plus PYTHONPATH in the Model's Environment;
  v2: a wheelhouse `S3Prefix` channel plus a generated offline `code/requirements.txt` (--no-index, --find-links,
      --only-binary, --require-hashes) that the DLC's own pip installs at start (spec 4.2's fallback).
Both Models and the endpoint config set EnableNetworkIsolation, with 20 env entries and both IC startup timeouts at
600 s. Then one mismatched create: a non-isolated Model (made by the admin, since the operator's guard refuses it) as an
IC on the isolated endpoint.

`test_b_local_preflight` runs the same artifacts in the Ray CPU image on this host first ($0): `--network none`, the
bundle, deps and weights mounted read-only at SageMaker's paths.

Evidence: docs/spikes/ds/b.json, b-local.json (failed attempts as b-attempt<n>.json).
"""

import hashlib
import io
import json
import secrets
import tarfile
import time
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from tests.spike import sm
from tests.spike.ds import ds

APP = Path(__file__).with_name("apps") / "gliner2"
REQUIREMENTS = ["gliner2[local]==2.1.0"]  # the M1a template's pin; torch and transformers come from the image
STARTUP_S = 600
DEPS = f"{ds.AMDS}/deps"
WEIGHTS = f"{ds.AMDS}/weights"
M0_A = ds.REPO / "docs" / "spikes" / "m0" / "a.json"
PTH_PROBE = 'import os; os.environ.setdefault("GPUBOX_PTH_PROBE", "processed")\n'
EXEC_PROBE = "#!/bin/sh\necho exec-ok\n"


def engine() -> dict:
    """Spike A's measured facts for the Ray CPU digest: the freeze to vendor against and the platform tag."""
    a = ds.read_json("a.json")
    freeze = ds.read_json("a-freeze-ray-cpu.json")
    cpu = (a or {}).get("images", {}).get("ray-cpu")
    if not (cpu and freeze and freeze["digest"] == ds.digest_of(ds.lock_entry("ray-cpu")["uri"])):
        pytest.skip("blocked: spike A has not recorded the Ray CPU digest's freeze")
    return {"freeze": freeze["freeze"], "platform": cpu["uv_python_platform"], "python": "3.13"}


def env(variant: str) -> dict[str, str]:
    """20 entries either way (above the 16 of the IC container docs, below CreateModel's 100)."""
    base = {
        "GPUBOX_MODEL_ID": ds.HERO[0],
        "GPUBOX_REVISION": ds.HERO[1],
        "GPUBOX_WEIGHTS": WEIGHTS,
        "HF_HUB_OFFLINE": "1",
    }
    if variant == "v1":
        base["PYTHONPATH"] = DEPS
    n = 20 - len(base)
    return {**base, **{f"GPUBOX_ENV_{i:02d}": f"value-{i}" for i in range(1, n + 1)}}


def artifacts(work: Path) -> dict:
    """Vendor on this host and build every artifact both variants ship. Pure local work, no AWS."""
    e = engine()
    rec = ds.vendor(work / "vendor", REQUIREMENTS, e["freeze"], e["python"], e["platform"])
    tree, wheels = Path(rec["paths"]["tree"]), Path(rec["paths"]["wheels"])
    (tree / "gpubox_pth_probe.pth").write_text(PTH_PROBE, encoding="utf-8")
    probe = tree / "gpubox_exec_probe.sh"
    probe.write_text(EXEC_PROBE, encoding="utf-8")
    probe.chmod(0o755)
    deps = ds.det_targz(tree)
    app = work / "app"
    (app / "code").mkdir(parents=True)
    for name in ("config.yaml", "deployment.py"):
        (app / name).write_bytes((APP / name).read_bytes())
    bundle_v1 = ds.det_targz(app)
    lock = (work / "vendor" / "lock.txt").read_text(encoding="utf-8")
    reqs = ds.offline_requirements(ds.split_lock(lock, ds.parse_freeze(e["freeze"]))[0], DEPS)
    (app / "code" / "requirements.txt").write_text(reqs, encoding="utf-8")
    bundle_v2 = ds.det_targz(app)
    with tarfile.open(fileobj=io.BytesIO(deps)) as tar:
        entries = len(tar.getnames())
    return {
        "vendor": rec,
        "deps_tgz": deps,
        "deps_sha256": hashlib.sha256(deps).hexdigest(),
        "bundle_v1": bundle_v1,
        "bundle_v2": bundle_v2,
        "requirements_v2": reqs,
        "wheels": wheels,
        "summary": {
            "deps_tgz_bytes": len(deps),
            "deps_tree_files": entries,
            "bundle_v1_bytes": len(bundle_v1),
            "bundle_v2_bytes": len(bundle_v2),
            "vendored": rec["vendored"],
            "from_image": len(rec["from_image"]),
        },
    }


def same_entities(body: bytes) -> dict:
    """M1a's body shape ({"entities": [...]}) and M0 (a)'s entities for the hero sentence."""
    got = json.loads(body)
    want = json.loads(M0_A.read_text(encoding="utf-8"))["sample"]
    key = [(e["label"], e["text"], e["start"], e["end"]) for e in want]
    have = [(e["label"], e["text"], e["start"], e["end"]) for e in got["entities"]]
    return {"keys": sorted(got), "entities": got["entities"], "same_as_m0_a": have == key}


# --- the $0 local preflight -------------------------------------------------------------------------------------------


def extract(data: bytes, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")
    return dest


def run_local(ref: str, variant: str, model_dir: Path, deps_dir: Path, weights: Path, network: str) -> dict:
    name = f"gpubox-ds-b-local-{variant}-{secrets.token_hex(3)}"
    envs = [a for k, v in env(variant).items() for a in ("-e", f"{k}={v}")]
    ds.docker(
        "run",
        "-d",
        "--name",
        name,
        "--network",
        network,
        "-v",
        f"{model_dir}:/opt/ml/model:ro",
        "-v",
        f"{deps_dir}:{DEPS}:ro",
        "-v",
        f"{weights}:{WEIGHTS}:ro",
        *envs,
        ref,
        "serve",
    )
    rec: dict = {"container": name, "network": network}
    t0 = time.time()
    try:

        def call(attrs: str, body: dict) -> tuple[str, str]:
            p = ds.docker(
                "exec",
                name,
                "curl",
                "-s",
                "-w",
                "\n%{http_code}",
                "-X",
                "POST",
                "localhost:8080/invocations",
                "-H",
                "Content-Type: application/json",
                "-H",
                f"X-Amzn-SageMaker-Custom-Attributes: {attrs}",
                "-d",
                json.dumps(body),
                check=False,
            )
            out, _, code = p.stdout.rpartition("\n")
            return code.strip(), out

        ping = ""
        while time.time() - t0 < 600:
            ping = ds.docker(
                "exec", name, "curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "localhost:8080/ping", check=False
            ).stdout.strip()
            if ping == "200":
                break
            if ds.docker("inspect", "-f", "{{.State.Running}}", name, check=False).stdout.strip() != "true":
                break
            time.sleep(5)
        rec["ping"], rec["ping_s"] = ping, round(time.time() - t0, 1)
        code, body = "", ""
        while ping == "200" and time.time() - t0 < 900:
            code, body = call("route=/predict", ds.HERO_BODY)
            if code == "200":
                break
            time.sleep(5)
        rec["predict_status"], rec["first_200_s"] = code, round(time.time() - t0, 1)
        if code == "200":
            rec["predict"] = same_entities(body.encode())
            rec["probe"] = json.loads(call("route=/probe", {})[1])
    finally:
        logs = ds.docker("logs", name, check=False)
        lines = (logs.stdout + logs.stderr).splitlines()
        rec["log_tail"] = [line[:300] for line in lines[-40:]]
        rec["pypi_lines"] = ds.pypi_lines(lines)
        rec["pip_lines"] = [line[:300] for line in lines if "pip" in line.lower() or "requirements" in line.lower()][
            :20
        ]
        ds.docker("rm", "-f", name, check=False)
    return rec


@pytest.mark.local_docker
def test_b_local_preflight(tmp_path):
    result: dict = {"passed": False, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ref = f"{ds.PUBLIC_RAY}@{ds.digest_of(ds.lock_entry('ray-cpu')['uri'])}"
    pulled = not ds.image_present(ref)
    net = f"gpubox-ds-b-internal-{secrets.token_hex(3)}"
    try:
        if pulled:
            ds.docker("pull", ref, timeout=3600)
        art = artifacts(tmp_path / "work")
        result["artifacts"] = art["summary"] | {"vendor": {k: v for k, v in art["vendor"].items() if k != "paths"}}
        result["requirements_v2"] = art["requirements_v2"].splitlines()
        weights = ds.local_hero()
        v1_model = extract(art["bundle_v1"], tmp_path / "v1" / "model")
        v1_deps = extract(art["deps_tgz"], tmp_path / "v1" / "deps")
        v2_model = extract(art["bundle_v2"], tmp_path / "v2" / "model")
        # --network none leaves only loopback; an --internal network gives an interface but no route out, closer to
        # SageMaker's isolation (the container still serves /invocations on its own interface).
        ds.docker("network", "create", "--internal", net)
        result["v1"] = run_local(ref, "v1", v1_model, v1_deps, weights, net)
        result["v2"] = run_local(ref, "v2", v2_model, art["wheels"], weights, net)
        for v in ("v1", "v2"):
            assert result[v]["predict_status"] == "200", result[v]
            assert result[v]["predict"]["same_as_m0_a"], result[v]["predict"]
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        ds.docker("network", "rm", net, check=False)
        if pulled:
            ds.docker("image", "rm", ref, check=False)
        result["image_pulled_and_removed"] = pulled
        ds.write_json("b-local.json", result)


# --- the real run -----------------------------------------------------------------------------------------------------


def serve_variant(op, s, run: sm.Run, ep: str, model: str, variant: str) -> dict:
    ic = ds.create_ic(op, run, ep, model, variant, cpus=2, memory_mb=4096, startup_s=STARTUP_S)
    rec: dict = {"ic": ic, **ds.wait_ic(s, ic, deadline_s=STARTUP_S * 2 + 300)}
    if rec["status"] == "InService":
        inv = ds.invoke_until_ok(op, ep, ic, ds.HERO_BODY, "route=/predict")
        rec["predict_status"], rec["first_200_s"], rec["loading"] = inv["status"], inv["seconds"], inv["first_error"]
        if inv["status"] == 200:
            rec["predict"] = same_entities(inv["body"])
        code, body, _ = ds.invoke(op, ep, ic, {}, attrs="route=/probe")
        rec["probe"] = (
            json.loads(body) if code == 200 else {"status": code, "body": body.decode(errors="replace")[:500]}
        )
    lines = ds.log_events(s, [f"/aws/sagemaker/InferenceComponents/{ic}"])
    rec["log_lines"] = len(lines)
    rec["pypi_lines"] = ds.pypi_lines(lines)
    rec["pip_lines"] = [line[:300] for line in lines if "requirements" in line.lower() or "pip" in line.lower()][:30]
    rec["start_lines"] = [line[:300] for line in lines if "Ray Serve" in line or "Detected" in line][:10]
    if rec["status"] in {"InService", "Failed"}:
        rec["delete_s"] = ds.delete_ic(op, ic)
    return rec


def upload(s, run: sm.Run, art: dict) -> dict[str, str]:
    """Every object the Models mount, under this run's own prefixes (idempotent: a re-stage writes the same keys)."""
    return {
        "weights": ds.stage_hero(s, run)["uri"],
        "deps": ds.put(s, run, f"deps/{art['deps_sha256']}.tar.gz", art["deps_tgz"]),
        "wheels": ds.put_dir(s, run, f"wheels/{art['deps_sha256']}/", art["wheels"]),
        "bundle_v1": ds.put(s, run, "bundle-v1.tar.gz", art["bundle_v1"]),
        "bundle_v2": ds.put(s, run, "bundle-v2.tar.gz", art["bundle_v2"]),
    }


def staged(s, run: sm.Run, art: dict, uris: dict, result: dict) -> None:
    """Right before each SageMaker create: the objects still exist. If one vanished (another session's `down`), it's an
    environment fault, not a spike failure: record it, re-stage once and go on."""
    try:
        ds.check_staged(s, list(uris.values()))
    except ds.EnvironmentFaultError as e:
        result.setdefault("environment_faults", []).append({"at": time.time(), "fault": str(e)})
        if len(result["environment_faults"]) > 1:
            raise
        uris.update(upload(s, run, art))
        ds.check_staged(s, list(uris.values()))


@pytest.mark.aws
def test_b_vendored_deps_isolated(spike_stack, tmp_path):
    out = spike_stack.ensure()
    run = ds.new_run("b")
    s = ds.admin(run)
    result: dict = {"passed": False, "run_id": run.run_id, "params": ds.SESSION_PARAMS}
    t_ep = None
    try:
        art = artifacts(tmp_path / "work")
        result["artifacts"] = art["summary"] | {"vendor": {k: v for k, v in art["vendor"].items() if k != "paths"}}
        result["requirements_v2"] = art["requirements_v2"].splitlines()
        op = ds.operator(s, out, run.run_id)
        role, image = out["RuntimeRoleArn"], ds.lock_entry("ray-cpu")["uri"]
        uris = upload(s, run, art)
        result["staged"] = uris
        gz = {"S3DataType": "S3Object", "CompressionType": "Gzip"}
        prefix = {"S3DataType": "S3Prefix", "CompressionType": "None"}
        weights = {"ChannelName": "weights", "S3DataSource": {"S3Uri": uris["weights"], **prefix}}
        channels = {
            "v1": {"data": {"S3Uri": uris["bundle_v1"], **gz}, "deps": {"S3Uri": uris["deps"], **gz}},
            "v2": {"data": {"S3Uri": uris["bundle_v2"], **gz}, "deps": {"S3Uri": uris["wheels"], **prefix}},
        }
        staged(s, run, art, uris, result)
        models = {
            v: ds.create_model(
                op,
                run,
                v,
                image,
                role,
                env=env(v),
                data=c["data"],
                extra=[weights, {"ChannelName": "deps", "S3DataSource": c["deps"]}],
            )
            for v, c in channels.items()
        }
        result["env_entries"] = {v: len(env(v)) for v in models}
        smc = s.client("sagemaker")
        result["model_isolation"] = {
            v: smc.describe_model(ModelName=m).get("EnableNetworkIsolation") for v, m in models.items()
        }
        cfg = ds.create_endpoint_config(op, run, role, isolated=True)
        result["config_isolation"] = smc.describe_endpoint_config(EndpointConfigName=cfg).get("EnableNetworkIsolation")
        t_ep = time.time()
        ep = ds.create_endpoint(op, run, cfg)
        result["endpoint_s"] = sm.wait_endpoint(run, ep)
        for v, m in models.items():
            staged(s, run, art, uris, result)
            result[v] = serve_variant(op, s, run, ep, m, v)
        # The mismatch: a non-isolated Model as an IC on the isolated endpoint. The admin makes the Model (the operator's
        # guard refuses it; spike D records that), the operator makes the IC.
        staged(s, run, art, uris, result)
        open_model = ds.create_model(
            s,
            run,
            "open",
            image,
            role,
            env=env("v1"),
            data=channels["v1"]["data"],
            extra=[weights, {"ChannelName": "deps", "S3DataSource": channels["v1"]["deps"]}],
            isolated=False,
        )
        mm: dict = {
            "model": open_model,
            "model_isolation": smc.describe_model(ModelName=open_model).get("EnableNetworkIsolation"),
        }
        t0 = time.time()
        try:
            ic = ds.create_ic(op, run, ep, open_model, "mismatch", cpus=2, memory_mb=4096, startup_s=STARTUP_S)
            mm["create"] = "accepted"
            mm.update(ds.wait_ic(s, ic, deadline_s=STARTUP_S + 300))
            if mm["status"] == "InService":
                code, body, _ = ds.invoke(op, ep, ic, {}, attrs="route=/probe")
                probe = json.loads(body) if code == 200 else {"status": code}
                keys = ("dns", "tcp_1_1_1_1_443", "credentials_chain", "ecs_credentials_endpoint", "aws_env_names")
                mm["probe_network"] = {k: probe.get(k) for k in keys}
            if mm["status"] in {"InService", "Failed"}:
                mm["delete_s"] = ds.delete_ic(op, ic)
        except ClientError as e:
            mm["create"] = "refused"
            mm["error"] = ds.error_of(e)
            mm["seconds"] = round(time.time() - t0, 1)
        result["mismatch"] = mm
        for v in models:
            r = result[v]
            assert r["status"] == "InService", r
            assert r.get("predict_status") == 200 and r["predict"]["same_as_m0_a"], r
            assert r["pypi_lines"] == [], r["pypi_lines"]
        result["passed"] = True
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"[:3000]
        raise
    finally:
        result["stuck"] = ds.drop_stuck_endpoints(s, run)
        result["leftovers"] = sm.teardown(run)
        if t_ep:
            result["endpoint_billed_s"] = round(time.time() - t_ep, 1)
            result["cost_usd"] = ds.endpoint_cost(result["endpoint_billed_s"])
        ds.write_json("b.json", result)
    assert result["leftovers"] == []
