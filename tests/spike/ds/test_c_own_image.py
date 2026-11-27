"""Spike C (~$0.15, ECR under $0.01): does an own image work end to end with the scoped 0.7 grant?

A ~120 MB `python:3.13-slim` image with a stdlib server (byoc/), built on this host, pushed by the harness (admin, with
a throwaway DOCKER_CONFIG) to a new private, tag-immutable `gpubox/test-byoc-<run>`, plus a copy in
`gpubox-test-foreign-<run>`, which is outside the 0.7 `gpubox/*` scope. Then, as the draft operator:
  plan by tag (spec 3.4): DescribeImages, BatchGetImage, and the config blob through GetDownloadUrlForLayer, with the
  contract checks of spec 3.3; the same for a one-entry manifest list (an index), which plan resolves to its amd64
  child; and the foreign repo, which ReadOwnImages should refuse;
  deploy with `model` set and no `[code].dir`, so the weights are the primary S3Prefix ModelDataSource at
  /opt/ml/model (spec 3.3), isolated (own images default to isolated, human 2026-10-12), on one ml.c6i.xlarge
  endpoint. ICs one after another: root (DataCacheConfig on), the `USER 1000` + `EXPOSE 7860` variant, the index
  digest itself, and the foreign repo's image.
Recorded: DataCacheConfig accepted or not, the DescribeModel/DescribeInferenceComponent image readback, the staged
file listing, request bodies of 6,291,456 B, 6,291,457 B and 20 MB, the non-root result, and the foreign repo's error
text and time spent Creating (for the classifier). The reaper deletes both repos with the rest of the run.

Evidence: docs/spikes/ds/c.json (failed attempts as c-attempt<n>.json).
"""

import json
import time
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from tests.spike import sm
from tests.spike.ds import ds
from tests.spike.ds.byoc.server import PROBE

CTX = Path(__file__).with_name("byoc")
SIZES = (6_291_456, 6_291_457, 20_000_000)
STARTUP_S = 600


def deploy_ic(op, s, run: sm.Run, ep: str, model: str, suffix: str, *, data_cache: bool, deadline_s: int) -> dict:
    t0 = time.time()
    cpus, memory_mb = (0.5, 512) if suffix in {"index", "foreign"} else (1.0, 1024)
    rec: dict = {"data_cache_requested": data_cache}
    try:
        ic = ds.create_ic(
            op, run, ep, model, suffix, cpus=cpus, memory_mb=memory_mb, startup_s=STARTUP_S, data_cache=data_cache
        )
    except ClientError as e:
        rec.update(create="refused", error=ds.error_of(e), seconds=round(time.time() - t0, 1))
        return rec
    rec.update(ic=ic, create="accepted", **ds.wait_ic(s, ic, deadline_s=deadline_s))
    d = s.client("sagemaker").describe_inference_component(InferenceComponentName=ic)
    spec = d.get("Specification", {})
    rec["readback"] = {
        "ModelName": spec.get("ModelName"),
        "DataCacheConfig": spec.get("DataCacheConfig"),
        "Container": spec.get("Container"),
        "keys": sorted(spec),
    }
    lines = ds.log_events(s, [f"/aws/sagemaker/InferenceComponents/{ic}"])
    rec["log_head"] = [line[:300] for line in lines[:15]]
    if rec["status"] == "InService":
        code, body, _ = ds.invoke(op, ep, ic, PROBE)
        rec["probe"] = (
            json.loads(body) if code == 200 else {"status": code, "body": body.decode(errors="replace")[:500]}
        )
    return rec


@pytest.mark.aws
def test_c_own_image(spike_stack):
    out = spike_stack.ensure()
    run = ds.new_run("c")
    s = ds.admin(run)
    result: dict = {"passed": False, "run_id": run.run_id, "params": ds.SESSION_PARAMS}
    local: list[str] = []
    t_ep = None
    try:
        op = ds.operator(s, out, run.run_id)
        role = out["RuntimeRoleArn"]
        lt = f"gpubox-ds-byoc:{run.run_id}"
        result["build"] = {
            "root": ds.build(CTX, f"{lt}-root", {}),
            "nonroot": ds.build(CTX, f"{lt}-nonroot", {"RUN_AS": "1000", "PORT_HINT": "7860"}),
        }
        local += [f"{lt}-root", f"{lt}-nonroot"]
        repo, foreign = f"gpubox/test-byoc-{run.run_id}", f"gpubox-test-foreign-{run.run_id}"
        uri, furi = ds.create_repo(s, run, repo), ds.create_repo(s, run, foreign)
        result["repos"] = {
            r["repositoryName"]: {"mutability": r["imageTagMutability"], "encryption": r["encryptionConfiguration"]}
            for r in s.client("ecr").describe_repositories(repositoryNames=[repo, foreign])["repositories"]
        }
        pushes = {
            "root": ds.push(s, f"{lt}-root", f"{uri}:v1"),
            "nonroot": ds.push(s, f"{lt}-nonroot", f"{uri}:v1-nonroot"),
            "foreign": ds.push(s, f"{lt}-root", f"{furi}:v1"),
        }
        local += [p["ref"] for p in pushes.values()]
        result["push"] = pushes

        # plan by tag, as the operator
        plans = {"root": ds.plan_image(op, repo, "v1"), "nonroot": ds.plan_image(op, repo, "v1-nonroot")}
        index = ds.push_index(s, uri, plans["root"]["pinned_digest"], "v1-index")
        result["index_push"] = index
        plans["index"] = ds.plan_image(op, repo, "v1-index")
        try:
            ds.plan_image(op, foreign, "v1")
            result["plan_foreign"] = {"result": "allowed"}
        except ClientError as e:
            result["plan_foreign"] = {"result": "denied", **ds.error_of(e)}
        result["plans"] = plans

        # deploy, as the operator
        weights = ds.stage_hero(s, run)
        result["weights"] = weights
        primary = {"S3Uri": weights["uri"], "S3DataType": "S3Prefix", "CompressionType": "None"}
        env = {"GPUBOX_MODEL_ID": ds.HERO[0], "GPUBOX_REVISION": ds.HERO[1], "GPUBOX_WEIGHTS": "/opt/ml/model"}
        ds.check_staged(s, [weights["uri"]])
        images = {
            "root": f"{uri}@{plans['root']['pinned_digest']}",
            "nonroot": f"{uri}@{plans['nonroot']['pinned_digest']}",
            "index": f"{uri}@{index['digest']}",
            "foreign": f"{furi}@{pushes['foreign']['pushed_digest']}",
        }
        result["images"] = images
        models, model_errors = {}, {}
        for k, img in images.items():
            t0 = time.time()
            try:
                weighted = k in {"root", "nonroot"}
                models[k] = ds.create_model(
                    op, run, k, img, role, env=env if weighted else {}, data=primary if weighted else None
                )
            except ClientError as e:
                model_errors[k] = {**ds.error_of(e), "seconds": round(time.time() - t0, 1)}
        result["create_model_errors"] = model_errors
        smc = s.client("sagemaker")
        result["describe_model_image"] = {
            k: smc.describe_model(ModelName=m)["PrimaryContainer"].get("Image") for k, m in models.items()
        }
        cfg = ds.create_endpoint_config(op, run, role, isolated=True)
        t_ep = time.time()
        ep = ds.create_endpoint(op, run, cfg)
        result["endpoint_s"] = sm.wait_endpoint(run, ep)

        ds.check_staged(s, [weights["uri"]])
        root = deploy_ic(op, s, run, ep, models["root"], "root", data_cache=True, deadline_s=STARTUP_S * 2 + 300)
        if root["create"] == "refused":  # DataCacheConfig refused: record it and deploy without
            result["root_with_data_cache"] = root
            root = deploy_ic(op, s, run, ep, models["root"], "root2", data_cache=False, deadline_s=STARTUP_S * 2 + 300)
        result["root"] = root
        cache = root.get("data_cache_requested", False)
        if root.get("status") == "InService":
            payloads = {}
            for n in SIZES:
                code, body, err = ds.invoke(op, ep, root["ic"], b"\0" * n, content_type="application/octet-stream")
                payloads[str(n)] = (
                    {"status": code, "received_bytes": json.loads(body)["received_bytes"]}
                    if code == 200
                    else {"status": code, "error": err.get("Code"), "message": body.decode(errors="replace")[:300]}
                )
            result["payloads"] = payloads
        ds.check_staged(s, [weights["uri"]])
        result["nonroot"] = deploy_ic(op, s, run, ep, models["nonroot"], "nonroot", data_cache=cache, deadline_s=1500)
        if "index" in models:
            result["index"] = deploy_ic(op, s, run, ep, models["index"], "index", data_cache=False, deadline_s=1500)
        if "foreign" in models:
            result["foreign"] = deploy_ic(
                op, s, run, ep, models["foreign"], "foreign", data_cache=False, deadline_s=900
            )

        result["criteria"] = {
            "plan_pins_pushed_digest": plans["root"]["pinned_digest"] == pushes["root"]["pushed_digest"],
            "config_read_via_get_download_url_for_layer": "get_download_url_for_layer" in plans["root"]["steps"],
            "index_resolves_to_amd64_child": plans["index"]["pinned_digest"] == plans["root"]["pinned_digest"],
            "root_serves": root.get("status") == "InService",
            "data_cache_accepted": "root_with_data_cache" not in result,
            "ic_deployed_image_readback": (root.get("readback") or {}).get("Container"),
            "nonroot_serves": result["nonroot"].get("status") == "InService",
            "index_digest_serves": result.get("index", {}).get("status") == "InService",
            "foreign_plan": result["plan_foreign"]["result"],
            "foreign_model": "refused" if "foreign" in model_errors else "created",
            "foreign_ic": result.get("foreign", {}).get("status"),
            "payloads": {n: v["status"] for n, v in result.get("payloads", {}).items()},
        }
        assert plans["root"]["pinned_digest"] == pushes["root"]["pushed_digest"], (plans["root"], pushes["root"])
        assert plans["index"]["pinned_digest"] == plans["root"]["pinned_digest"], plans["index"]
        assert root.get("status") == "InService", root
        listed = {f["path"] for f in root["probe"]["model_dir"]}
        assert set(ds.HERO_FILES) <= listed, listed
        foreign_denied = result["plan_foreign"]["result"] == "denied" and (
            "foreign" in model_errors or result.get("foreign", {}).get("status") != "InService"
        )
        assert foreign_denied, (result["plan_foreign"], model_errors, result.get("foreign"))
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
        for ref in local:
            ds.docker("image", "rm", ref, check=False)
        result["local_images_removed"] = local
        ds.write_json("c.json", result)
    assert result["leftovers"] == []
