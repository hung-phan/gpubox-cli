"""T2: the GLiNER2 fixture as own code with its deps vendored, on the v 3 default network (scope map A3; moved here
from Task 6 so it checks isolation from its first version). The deployment has no egress, so an invoke that returns the
fixture's entities proves the vendored deps loaded with nothing fetched; the container log has no pip line. A second
holder's lease on the model prefix, which carries the deps tree (Task 15), keeps it at `down` (Review Focus 2's S3
half) until that lease is gone. Cost: one ml.c6i.xlarge ($0.204/h) for about 15 minutes, $0.05-0.10."""

import json
import re

import pytest

from gpubox import ids, targets
from gpubox.card.view import ConsentView
from gpubox.config import UserConfig
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import SageMakerCaller
from gpubox.ship import leases, model_dir
from tests.integration.aws import t2 as harness
from tests.spike.ds.ds import log_events, pypi_lines


def _card(doc: dict) -> str:
    return "\n".join(ConsentView({"plan": doc}, None).summary_lines())


@pytest.mark.aws
def test_vendored_deps_load_with_no_egress_and_a_second_holder_keeps_the_blob(t2, approve_plan):
    dep, app_dir = t2.init_hero()
    sm, prefixes = targets.get("sagemaker"), ()
    try:
        doc = harness.plan("deploy", app_dir)
        prefixes = harness.blob_prefixes(doc)
        kinds = [r["kind"] for r in doc["resources"]]
        assert "model-dir" in kinds and "deps" not in kinds, kinds  # the deps ride the model's one prefix
        mreq = next(r["request"] for r in doc["requests"] if r["kind"] == "model-dir")
        assert re.fullmatch(r"[0-9a-f]{64}", mreq["Deps"]) and mreq["DepsLock"], mreq  # the fixture's vendored sha
        assert "network isolated (no egress)" in _card(doc)
        sm.apply(doc, approve_plan(doc), harness.emitter(dep))
        model = harness.model_request(doc)["ModelName"]
        described = t2.admin.client("sagemaker").describe_model(ModelName=model)
        assert described["EnableNetworkIsolation"] is True
        container = described["PrimaryContainer"]
        assert container["ModelDataSource"]["S3DataSource"]["S3Uri"].endswith(mreq["Prefix"]), container
        assert "AdditionalModelDataSources" not in container  # one source (perf 8.1)
        ic = t2.admin.client("sagemaker").describe_inference_component(InferenceComponentName=ids.endpoint_name(dep))
        assert not (ic["Specification"].get("DataCacheConfig") or {}).get("EnableCaching"), ic  # no IC caches (K2)
        reply = SageMakerCaller.connect(
            dep, user=UserConfig.load(), region=harness.REGION, account=harness.ACCOUNT
        ).call(InvokeRequest(json.dumps(harness.HERO_BODY).encode(), route="/predict"))
        entities = json.loads(reply.body)["entities"]
        assert any(e["label"] == "person" and "Ada" in e["text"] for e in entities), entities
        groups = [f"/aws/sagemaker/Endpoints/gpubox-{dep}", f"/aws/sagemaker/InferenceComponents/gpubox-{dep}"]
        assert pypi_lines(log_events(t2.admin, groups)) == []  # nothing installed or fetched at start
        # A second holder: a made-up deployment's lease on the model prefix, as one that reused it but has no Model
        # yet (a second live deployment would hold a second instance slot under the shared cap).
        bucket, s3 = f"gpubox-{harness.ACCOUNT}-{harness.REGION}", t2.admin.client("s3")
        deps_key = mreq["Prefix"]  # the model-dir key (bundles/models/<digest>/), which holds the deps tree
        other = f"test-{dep}-other"
        leases.LeaseStore(s3, bucket).put(leases.lease_key(deps_key, other), other, "0" * 64)
        down = harness.plan("down", app_dir)
        rec = sm.teardown(down, approve_plan(down), harness.emitter(dep))["receipt"]
        kept = [k for k in rec["kept"] if deps_key in k["name"]]
        assert kept and other in kept[0]["reason"], rec["kept"]
        assert s3.head_object(Bucket=bucket, Key=deps_key + model_dir.MANIFEST)
        assert not s3.list_objects_v2(Bucket=bucket, Prefix=leases.lease_key(deps_key, dep)).get("Contents")
        assert s3.list_objects_v2(Bucket=bucket, Prefix=leases.lease_key(deps_key, other)).get("Contents")
        # The second holder goes, and down again (spec 9.3 case 3): no object is left under the key, or it is kept only
        # for another live holder (the hero T2s running in parallel ship the same code, deps and weights, so they may
        # share the digest), never for `other`.
        s3.delete_object(Bucket=bucket, Key=leases.lease_key(deps_key, other))
        again = harness.plan("down", app_dir)
        rec2 = sm.teardown(again, approve_plan(again), harness.emitter(dep))["receipt"]
        kept2 = [k for k in rec2["kept"] if deps_key in k["name"]]
        assert all(other not in k["reason"] for k in kept2), kept2
        if not kept2:
            assert not s3.list_objects_v2(Bucket=bucket, Prefix=deps_key).get("Contents")
    finally:
        assert t2.model_dir_left(dep, prefixes) == []  # review E-14: gone, or another live lease holds it
        assert t2.reap(dep) == []
