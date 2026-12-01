"""One prefix per Ray model (Task 15): its digest, its render, its blob rules."""

import dataclasses

import pytest

from gpubox import ledger, plan
from gpubox.card import view as card_view
from gpubox.card.view import ConsentView
from gpubox.events import PhaseDetail
from gpubox.ship import leases, model_dir
from gpubox.targets import blobs
from gpubox.targets.sagemaker import card as sm_card, render
from tests.harness.helpers import BLANK, sample_doc

OIDS: dict[str, str] = {"model.safetensors": "a" * 64}


def test_the_digest_covers_code_deps_and_weights():
    base = model_dir.ModelDirSpec("b" * 64, None, "weights/org--m/" + "c" * 40 + "/", OIDS).digest()
    assert len(base) == 64
    assert model_dir.ModelDirSpec("b" * 64, "d" * 64, "weights/org--m/" + "c" * 40 + "/", OIDS).digest() != base
    assert model_dir.ModelDirSpec("e" * 64, None, "weights/org--m/" + "c" * 40 + "/", OIDS).digest() != base
    assert (
        model_dir.ModelDirSpec(
            "b" * 64, None, "weights/org--m/" + "c" * 40 + "/", {"model.safetensors": "f" * 64}
        ).digest()
        != base
    )


def test_a_prefix_without_a_run_keeps_its_digest_and_a_run_changes_it():
    from gpubox.ids import content_hash

    base = model_dir.ModelDirSpec("a" * 64, None, "weights/o--n/" + "0" * 40 + "/", {"m.safetensors": "1"}).digest()
    # today's digest: every live prefix keeps its name
    assert base == content_hash(
        {
            "v": 1,
            "bundle": "a" * 64,
            "deps": None,
            "weights": "weights/o--n/" + "0" * 40 + "/",
            "oids": {"m.safetensors": "1"},
        }
    )
    ran = model_dir.ModelDirSpec(
        "a" * 64,
        None,
        "weights/o--n/" + "0" * 40 + "/",
        {"m.safetensors": "1"},
        run={"prefix": "runs/t-0a1b2c/j/output/model/", "etags": {"a.bin": '"e1"'}},
    ).digest()
    assert ran != base


def test_one_prefix_is_the_only_data_source():
    d = model_dir.ModelDirSpec("ab" * 32, None, None, {}).digest()
    inp = dataclasses.replace(BLANK, one_prefix=d)
    reqs = render.deploy_requests(inp)
    c = next(r for r in reqs if r["kind"] == "model")["request"]["PrimaryContainer"]
    assert c["ModelDataSource"]["S3DataSource"] == {
        "S3Uri": f"s3://{BLANK.bucket}/bundles/models/{d}/",
        "S3DataType": "S3Prefix",
        "CompressionType": "None",
    }
    assert "AdditionalModelDataSources" not in c
    ic = next(r for r in reqs if r["kind"] == "inference-component")["request"]["Specification"]
    assert ic["DataCacheConfig"] == {"EnableCaching": False}  # spike K2: the cache breaks an update in place
    assert [r["kind"] for r in reqs if r["kind"] in leases.BLOB_KINDS] == ["model-dir"]  # no bundle object any more


def test_the_model_dir_request_carries_the_bundle_s_dir_and_files_for_the_card_and_the_rebuild():
    """Task 4's bundle request carried `Dir`, `Files` and `FileSha256`: the apply re-makes the bundle from `Dir`
    (checked against its sha), the card lists and diffs the files, and deployed.json keeps them. Under one prefix the
    bundle request is gone, so the model-dir request carries them (`BundleFiles`: its own `Files` are the weights')."""
    files, sha = ("config.yaml", "serve.py"), {"config.yaml": "11" * 32, "serve.py": "22" * 32}
    inp = dataclasses.replace(
        BLANK,
        one_prefix=model_dir.ModelDirSpec("ab" * 32, None, None, {}).digest(),
        code_dir="src",
        bundle_files=files,
        bundle_file_sha256=tuple(sha.items()),
    )
    m = next(r for r in render.deploy_requests(inp) if r["kind"] == "model-dir")["request"]
    assert (m["Dir"], m["BundleFiles"], m["FileSha256"]) == ("src", list(files), sha)
    assert (
        "Dir"
        not in next(
            r for r in render.deploy_requests(dataclasses.replace(inp, code_dir="app")) if r["kind"] == "model-dir"
        )["request"]
    )
    reqs = render.deploy_requests(inp)
    # what _code lists and diffs, and (M1c Task 8) the sha its card line names: no code section without it
    assert card_view._bundle_of(reqs) == {"Sha256": "ab" * 32, "Files": list(files), "FileSha256": sha}
    lines = ConsentView({"plan": sample_doc(requests=reqs)}, None).summary_lines()  # an M1b Ray deploy's card
    code = next(x for x in lines if x.startswith("  code:"))
    assert code.startswith("  code:      bundle abababababab, 2 files;") and "+2 ~0 -0" in code, code
    assert "    + serve.py" in lines


def test_model_dir_is_a_shared_blob():
    assert "model-dir" in leases.BLOB_KINDS and plan.SHARED_BLOBS == leases.BLOB_KINDS


def test_a_removed_model_prefix_is_named_when_a_reuse_finds_it_gone():
    import pytest

    from gpubox.errors import GpuboxError

    with pytest.raises(GpuboxError) as e:  # still_there's map has a key per BLOB_KINDS entry: no KeyError
        blobs.still_there("model-dir", False)
    assert e.value.code == "plan-changed" and "shared model prefix" in e.value.cause


def test_two_deployments_of_the_same_code_share_the_prefix_each_with_its_own_lease():
    """Review Focus 2 on the one prefix (review E-9): the digest has no deployment in it, so two deployments of the
    same code, deps and weights name one prefix, and each holds it by its own lease under that prefix's lease path."""
    d = model_dir.ModelDirSpec("ab" * 32, "cd" * 32, None, {}).digest()

    def blob(dep):
        reqs = render.deploy_requests(dataclasses.replace(BLANK, deployment=dep, one_prefix=d))
        return next(r for r in reqs if r["kind"] == "model-dir")

    a, b = blob(BLANK.deployment), blob("other-1")
    assert a["name"] == b["name"] and a["request"]["Prefix"] == b["request"]["Prefix"] == model_dir.prefix(d)
    assert a["request"]["Lease"] == leases.lease_key(model_dir.prefix(d), BLANK.deployment)
    assert b["request"]["Lease"] == leases.lease_key(model_dir.prefix(d), "other-1")


def test_a_top_level_gpubox_name_in_app_is_refused_under_the_one_prefix():
    import pytest

    from gpubox.errors import GpuboxError

    model_dir.check_files(("config.yaml", "deployment.py", "gpubox_serve/ingress.py"))  # the runtime's package: "_"
    for name in ("gpubox-deps/x.py", "gpubox-weights", "gpubox-manifest.json", "gpubox-notes/a.txt"):
        with pytest.raises(GpuboxError) as e:
            model_dir.check_files(("config.yaml", name))
        assert e.value.code == "bundle-reserved-name" and f"app/{name.split('/')[0]}" in e.value.cause


# --- the safety properties of the shared blobs, on the fourth kind --------------------------------------------------

DIGEST = model_dir.ModelDirSpec("ab" * 32, "cd" * 32, "weights/org--m/" + "c" * 40 + "/", OIDS).digest()
KEY = model_dir.prefix(DIGEST)


def test_the_hero_shaped_render_puts_weights_and_deps_under_the_one_prefix():
    from tests.harness.stand_in import shared_inputs

    inp = shared_inputs(
        "hero-0a1b2c",
        engine=BLANK.engine,
        deps=("cd" * 32, 1_000, "ef" * 32),
        one_prefix=DIGEST,
        instance_type=BLANK.instance_type,
    )
    reqs = render.deploy_requests(inp)
    assert [r["kind"] for r in reqs if r["kind"] in leases.BLOB_KINDS] == ["weights", "model-dir"]  # weights first
    m = next(r for r in reqs if r["kind"] == "model-dir")["request"]
    assert (m["Bundle"], m["Deps"], m["DepsLock"]) == ("a" * 64, "cd" * 32, "ef" * 32)
    assert m["Weights"].startswith("weights/") and m["Files"] == ["config.json", "model.safetensors"]
    assert m["Oids"] and "Dir" not in m
    env = next(r for r in reqs if r["kind"] == "model")["request"]["PrimaryContainer"]["Environment"]
    assert env["GPUBOX_WEIGHTS"] == "/opt/ml/model/gpubox-weights"
    assert env["PYTHONPATH"] == "/opt/ml/model/gpubox-deps"
    render.lint(reqs)
    render.validate(reqs)


def test_a_render_without_one_prefix_keeps_the_separate_bundle_and_refuses_deps():
    """A v 1 or v 2 file (no one prefix) keeps its Gzip bundle. Vendored deps exist only for a v 3 Ray app, which
    always renders the one prefix (target.wants_one_prefix), so deps without it are a caller's bug: refused, never a
    separate deps blob that no apply uploads any more."""
    reqs = render.deploy_requests(BLANK)
    assert [r["kind"] for r in reqs if r["kind"] in leases.BLOB_KINDS] == ["bundle"]
    with pytest.raises(ValueError, match="one prefix"):
        render.deploy_requests(dataclasses.replace(BLANK, deps=("cd" * 32, 1, "ef" * 32)))


def test_a_model_dirs_create_and_reuse_hash_the_same_and_another_digest_does_not():
    mk = lambda d: render.deploy_requests(dataclasses.replace(BLANK, one_prefix=d))  # noqa: E731
    reqs = mk(DIGEST)
    reused = [{**r, "action": "none"} if r["kind"] == "model-dir" else r for r in reqs]
    assert plan.hashed_requests(reqs) == plan.hashed_requests(reused)  # two pending plans don't invalidate each other
    assert plan.hashed_requests(mk(model_dir.ModelDirSpec("ee" * 32, None, None, {}).digest())) != plan.hashed_requests(
        reqs
    )


def test_down_may_delete_exactly_one_whole_model_prefix():
    from gpubox.errors import GpuboxError
    from gpubox.targets.sagemaker import names_lint

    where = {"account": "123456789012", "region": "us-east-1"}
    dep = BLANK.deployment
    names_lint.check([names_lint._blob("model-dir", BLANK.bucket, KEY, dep)], dep, **where)
    for bad in (
        model_dir.PREFIX,
        f"{model_dir.PREFIX}{'a' * 63}/",
        f"{KEY}gpubox-weights/",
        KEY.rstrip("/"),
        f"bundles/{DIGEST}/",
        f"weights/{DIGEST}/",
    ):
        with pytest.raises(GpuboxError):  # a parent, a short digest, a sub-prefix, no slash, another family's key
            names_lint.check([names_lint._blob("model-dir", BLANK.bucket, bad, dep)], dep, **where)


def test_the_manifest_goes_first_and_an_app_file_named_like_it_does_not():
    from gpubox.targets.blobs import blob_batches, blob_request

    req = blob_request("model-dir", BLANK.bucket, KEY, BLANK.deployment)
    keys = [
        f"{KEY}config.yaml",
        f"{KEY}{model_dir.MANIFEST}",
        f"{KEY}sub/{model_dir.MANIFEST}",
        f"{KEY}{model_dir.WEIGHTS}/m.safetensors",
    ]
    first, *rest = blob_batches(req, keys)
    assert first == [f"{KEY}{model_dir.MANIFEST}"]  # an app's sub/gpubox-manifest.json is just a file in the rest
    assert sorted(rest[0]) == sorted(k for k in keys if k != first[0])
    assert blob_batches(req, []) == []


def test_down_keeps_a_model_prefix_another_deployment_leases_or_a_model_reads():
    from datetime import datetime, timezone

    from gpubox.targets.blobs import blob_request, split_blobs

    now = datetime(2026, 10, 16, tzinfo=timezone.utc)
    a, b = "app-a-0a1b2c", "app-b-0a1b2c"
    first = blob_request("model-dir", BLANK.bucket, KEY, a)
    drop, keep, _ = split_blobs([first], {}, {first["name"]: [(b, now)]}, a, now)
    assert drop == [] and f"gpubox deployment {b} holds a lease on it" in keep[0]["reason"]
    # another gpubox-* Model whose only data source is this prefix holds it too, lease or not
    reads = {f"gpubox-{b}-0a1b2c3d": {f"s3://{BLANK.bucket}/{KEY}"}}
    drop, keep, _ = split_blobs([first], reads, {first["name"]: []}, a, now)
    assert drop == [] and f"gpubox-{b}-0a1b2c3d" in keep[0]["reason"]
    second = blob_request("model-dir", BLANK.bucket, KEY, b)
    drop, keep, _ = split_blobs([second], {}, {second["name"]: []}, b, now)  # a's lease went with a's down
    assert [d["name"] for d in drop] == [second["name"]] and keep == []


def test_the_model_dir_is_deleted_after_the_bundle_and_before_the_weights_it_copies():
    from gpubox.targets.sagemaker.teardown import ORDER

    assert ORDER.index("bundle") < ORDER.index("model-dir") < ORDER.index("weights")
    assert set(leases.BLOB_KINDS) <= set(ORDER)


def test_an_old_layout_deployment_is_still_torn_down_by_down(gpubox_home):
    """A deployment made before Task 15 (M1a's layout) has `bundle` and `weights` blobs in its ledger: down renders and
    lints their deletes (every kind still in names_lint and ORDER), in order, and a new-layout ledger adds the model
    prefix."""
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker import names_lint
    from gpubox.targets.sagemaker.teardown import down_requests

    dep, bucket = BLANK.deployment, BLANK.bucket
    old_w, old_b = f"weights/org--m/{'f' * 40}/", f"bundles/{'a' * 64}.tar.gz"
    led = Ledger(state.ledger_path(dep))
    led.append(
        "header", deployment=dep, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    for role, key in (("weights", old_w), ("bundle", old_b), ("model-dir", KEY)):
        led.append("blob", bucket=bucket, prefix=key, content_hash="c" * 40, role=role)
    reqs = down_requests(led.replay(), dep)
    assert [r["kind"] for r in reqs] == ["bundle", "model-dir", "weights"]
    names_lint.check(reqs, dep, account="123456789012", region="us-east-1")
    assert {r["request"]["Lease"] for r in reqs} == {leases.lease_key(k, dep) for k in (old_w, old_b, KEY)}


def test_the_reuse_of_a_deleted_model_prefix_is_refused_before_any_write():
    import pytest

    from gpubox.errors import GpuboxError
    from gpubox.targets.sagemaker import apply

    reqs = render.deploy_requests(dataclasses.replace(BLANK, one_prefix=DIGEST))
    approved = {"requests": [{**r, "action": "none"} if r["kind"] in leases.BLOB_KINDS else r for r in reqs]}
    apply.reuse_holds(approved, approved)  # still there: passes
    fresh = {"requests": [{**r, "action": "create"} if r["kind"] == "model-dir" else r for r in approved["requests"]]}
    with pytest.raises(GpuboxError) as e:
        apply.reuse_holds(approved, fresh)
    assert e.value.code == "plan-changed" and "model prefix" in e.value.cause


def test_the_card_keeps_its_code_list_and_diff_under_either_layout(gpubox_home):
    """card_view._code reads a bundle or a model-dir request, for the new plan, plan.json's last one and deployed.json, so a
    deployment made under one layout diffs against a plan under the other, and apply.record_deployed keeps either."""
    from gpubox import state
    from gpubox.targets.sagemaker import apply

    files = {"config.yaml": "11" * 32, "serve.py": "22" * 32}
    new = dataclasses.replace(
        BLANK, one_prefix=DIGEST, bundle_files=tuple(files), bundle_file_sha256=tuple(files.items())
    )
    old = dataclasses.replace(
        BLANK, bundle_files=tuple(files), bundle_file_sha256=(("config.yaml", "11" * 32), ("serve.py", "33" * 32))
    )
    new_reqs, old_reqs = render.deploy_requests(new), render.deploy_requests(old)
    code = card_view._code({}, new_reqs, {"command": "deploy", "requests": old_reqs})
    assert (code["files"], code["against"], code["diff"]["changed"]) == (2, "deployed", ["serve.py"])
    assert code["listed"]  # the code list is not lost
    # after a stop, plan.json holds no code: deployed.json (record_deployed) does, whichever layout wrote it
    doc = {"deployment": BLANK.deployment, "plan_hash": "0" * 64, "requests": new_reqs}
    apply.record_deployed(doc)
    kept = state.last_deploy(BLANK.deployment)
    assert kept is not None
    assert [r["kind"] for r in kept["requests"]] == ["model-dir"]
    stop = {"command": "stop", "requests": []}
    after = card_view._code({}, old_reqs, stop, kept)
    assert (after["against"], after["diff"]["changed"]) == ("deployed", ["serve.py"])
    apply.record_deployed({**doc, "requests": old_reqs})
    again = state.last_deploy(BLANK.deployment)
    assert again is not None and [r["kind"] for r in again["requests"]] == ["bundle"]


def test_the_layout_copy_warning_says_the_gb_and_the_rate():
    from gpubox.targets.sagemaker.plan_warnings import layout_copy_warning

    w = {"kind": "weights", "request": {"Sizes": {"a": 2 * 10**9, "b": 10**9}}}
    m = {"kind": "model-dir", "request": {}}
    got = layout_copy_warning([w, m])
    assert (
        got and got["code"] == "layout-copy" and "3.0 GB" in got["message"] and "$0.023 per GB-month" in got["message"]
    )
    assert layout_copy_warning([w]) is None  # the old layout stores no copy
    assert layout_copy_warning([m]) is None  # a blank app has no weights


# --- fix round 1 ------------------------------------------------------------------------------------------------


def _app(tmp_path, files: dict[str, tuple[str, bool]]):
    """A real app dir whose app/ holds `files` (name -> (text, executable)), bundled by the real bundle builder."""
    from gpubox.ship import bundle as bundles

    root = tmp_path / "proj" / "app"
    for name, (text, exe) in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        p.chmod(0o755 if exe else 0o644)
    return bundles.build(root)


def _tree(tmp_path, files: dict[str, bool]):
    from gpubox.ship import deps

    tree = tmp_path / "tree"
    for name, exe in files.items():
        p = tree / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
        p.chmod(0o755 if exe else 0o644)
    return deps.pack(tree, tmp_path / "deps.tar.gz")


def test_executable_files_in_the_code_and_the_deps_are_named_but_not_shared_objects(tmp_path):
    b = _app(tmp_path, {"deployment.py": ("x = 1\n", False), "run.sh": ("echo hi\n", True)})
    packed = _tree(tmp_path, {"pkg/__init__.py": False, "pkg/tool": True, "pkg/_ext.so": True, "pkg/libx.so.1": True})
    assert model_dir.executables(b, packed.path) == ["run.sh", "gpubox-deps/pkg/tool"]
    assert model_dir.executables(b, None) == ["run.sh"]
    plain = _app(tmp_path / "p2", {"deployment.py": ("x = 1\n", False)})
    assert model_dir.executables(plain, None) == [] and model_dir.exec_warning([]) is None
    w = model_dir.exec_warning(["run.sh", "gpubox-deps/pkg/tool"])
    assert w and w["code"] == "exec-bit-lost" and "run.sh" in w["message"] and "gpubox-deps/pkg/tool" in w["message"]
    assert "python x.py" in w["message"] and "sh x.sh" in w["message"] and "without +x" in w["message"]


def test_the_key_layout_and_manifest_are_pure_and_match_the_real_tarballs(tmp_path):
    import tarfile

    b = _app(tmp_path, {"deployment.py": ("x = 1\n", False), "sub/m.py": ("y = 2\n", False)})
    packed = _tree(tmp_path, {"pkg/__init__.py": False, "pkg/data/a.txt": False})
    root = model_dir.prefix(DIGEST)
    import io

    with tarfile.open(fileobj=io.BytesIO(b.data), mode="r:gz") as t:
        names = model_dir.tar_files(t)
    assert names == list(b.files) and [model_dir.bundle_key(root, n) for n in names][1] == f"{root}sub/m.py"
    with tarfile.open(packed.path, mode="r:gz") as t:
        dn = model_dir.tar_files(t)
    assert dn == ["pkg/__init__.py", "pkg/data/a.txt"]
    assert model_dir.deps_key(root, dn[1]) == f"{root}gpubox-deps/pkg/data/a.txt"
    assert model_dir.weight_pair(root, "weights/org--m/" + "c" * 40 + "/", "model.safetensors") == (
        "weights/org--m/" + "c" * 40 + "/model.safetensors",
        f"{root}gpubox-weights/model.safetensors",
    )
    import json

    assert json.loads(model_dir.manifest(DIGEST, 7)) == {"v": 1, "digest": DIGEST, "objects": 7}


def test_the_s3_client_pool_holds_every_copy_s_part_threads():
    """Final review supply.3: run_copies' COPIES copies share one client, each s3.copy up to 10 part threads (boto3's
    TransferConfig default), so the pool never discards connections ("Connection pool is full")."""
    from gpubox.targets.aws_session import CONFIG

    assert CONFIG.max_pool_connections >= model_dir.COPIES * 10


def test_the_one_prefix_gate_is_v3_ray_only():
    from gpubox.targets.sagemaker import target

    assert target.wants_one_prefix(3, "ray-cpu") and target.wants_one_prefix(3, "ray-cuda")
    assert not target.wants_one_prefix(2, "ray-cpu") and not target.wants_one_prefix(1, "ray-cuda")
    assert not target.wants_one_prefix(3, "image") and not target.wants_one_prefix(3, "vllm")


def test_a_failed_copy_cancels_the_ones_not_started_and_does_not_wait_for_the_running_one():
    import threading
    import time

    started, release = [], threading.Event()

    def copy(pair):
        started.append(pair)
        if pair == 0:
            raise RuntimeError("stop")
        release.wait(5)  # a running copy that takes 5 s: waiting for it would take the call past 2 s

    t0 = time.monotonic()
    with pytest.raises(RuntimeError):
        model_dir.run_copies(copy, list(range(100)), workers=1)
    took = time.monotonic() - t0
    release.set()
    assert took < 2, took  # shutdown(wait=True) would sit here for the running copy
    assert len(started) < 10  # one worker: the failure cancelled the queue


def test_a_redeploy_releases_only_the_model_prefixes_it_superseded():
    from gpubox.targets.sagemaker import teardown

    cur, old, w = KEY, model_dir.prefix("ee" * 32), "weights/org--m/" + "c" * 40 + "/"
    blobs = [
        {"bucket": BLANK.bucket, "prefix": p, "role": r, "content_hash": "c" * 40}
        for p, r in ((w, "weights"), (cur, "model-dir"), (old, "model-dir"), (old, "model-dir"))
    ]
    got = teardown.superseded(blobs, {cur}, BLANK.deployment)
    assert [(r["kind"], r["name"]) for r in got] == [("model-dir", f"s3://{BLANK.bucket}/{old}")]
    assert got[0]["request"]["Lease"] == leases.lease_key(old, BLANK.deployment)
    assert teardown.superseded(blobs, {cur, old}, BLANK.deployment) == []
    # this deployment's own Models (the old one a redeploy keeps) are not holders; another deployment's are
    models = {f"gpubox-{BLANK.deployment}-0a1b2c3d": {"s3://x/old"}, "gpubox-other-1-0a1b2c3d": {"s3://x/y"}}
    assert set(teardown.without_own(models, BLANK.deployment)) == {"gpubox-other-1-0a1b2c3d"}


def test_the_layout_copy_text_says_what_is_stored_and_when_it_goes():
    from gpubox.targets.sagemaker.plan_warnings import layout_copy_warning

    w = {"kind": "weights", "request": {"Sizes": {"a": 10**9}}}
    got = layout_copy_warning([w, {"kind": "model-dir", "request": {}}])
    assert got is not None
    msg = got["message"]
    for part in ("1.0 GB", "$0.023", "old code version", "down", "another deployment"):
        assert part in msg, (part, msg)
    assert "cache" not in msg  # no IC caches since spike K2


# --- fix round 2: the release is a rendered, hashed, approved request ---------------------------------------------

OLD = model_dir.prefix("ee" * 32)


def _ledger_blobs(*prefixes):
    return [{"bucket": BLANK.bucket, "prefix": p, "role": "model-dir", "content_hash": "c" * 40} for p in prefixes]


def _release_plan(reqs):
    return {"deployment": BLANK.deployment, "account": "123456789012", "region": "us-east-1", "requests": reqs}


def test_the_plan_hash_changes_when_the_set_of_superseded_prefixes_changes():
    from gpubox.targets.sagemaker import teardown

    base = render.deploy_requests(dataclasses.replace(BLANK, one_prefix=DIGEST))
    one = [*base, *teardown.superseded(_ledger_blobs(OLD), {KEY}, BLANK.deployment)]
    two = [*one, *teardown.superseded(_ledger_blobs(model_dir.prefix("ff" * 32)), {KEY}, BLANK.deployment)]
    hashes = {plan.plan_hash({"requests": r}) for r in (base, one, two)}
    assert len(hashes) == 3
    rel = one[-1]
    assert (rel["kind"], rel["action"], rel["step"]) == ("model-dir", "delete", "release-prefix")


def test_the_card_says_what_the_release_removes_and_that_a_holder_keeps_it():
    from gpubox.targets.sagemaker import teardown
    from gpubox.targets.sagemaker.plan_warnings import release_warning

    w = {"kind": "weights", "request": {"Sizes": {"a": 2 * 10**9}}, "action": "create"}
    rel = teardown.superseded(_ledger_blobs(OLD), {KEY}, BLANK.deployment)
    got = release_warning([w, *rel])
    assert got is not None and got["code"] == "release-prefix"
    for part in ("previous version's stored copy", "2.0 GB", "unless another deployment uses it"):
        assert part in got["message"], got
    assert release_warning([w]) is None


def test_the_apply_runs_only_the_approved_release_requests():
    from gpubox.targets.sagemaker import teardown

    approved = teardown.superseded(_ledger_blobs(OLD), {KEY}, BLANK.deployment)
    reqs = [*render.deploy_requests(dataclasses.replace(BLANK, one_prefix=DIGEST)), *approved]
    assert teardown.release_requests(_release_plan(reqs)) == approved
    # a ledger prefix the plan never named is not deleted: with no approved release, nothing is touched (aws=None)
    out = teardown.run_release(_release_plan(reqs[:-1]), [lambda: None], holders=lambda _: pytest.fail("touched"))
    assert out == {"removed": [], "kept": [], "left": []}


def test_a_release_refused_by_the_lint_or_failing_its_holder_check_is_left_and_named():
    from gpubox.errors import GpuboxError
    from gpubox.targets.sagemaker import teardown

    plan_doc = _release_plan(teardown.superseded(_ledger_blobs(OLD), {KEY}, BLANK.deployment))
    calls = []

    def holders(aws):
        calls.append(aws)
        raise GpuboxError("teardown", "AccessDenied", "the Model listing was refused", "retry")

    out = teardown.run_release(plan_doc, [lambda: "first", lambda: "second"], holders=holders)
    assert calls == ["first", "second"]  # the reconnect session was tried, as arming does
    assert out["removed"] == [] and out["kept"] == []
    assert [x["name"] for x in out["left"]] == [f"s3://{BLANK.bucket}/{OLD}"]
    assert "refused" in out["left"][0]["why"]
    foreign = _release_plan(teardown.superseded(_ledger_blobs("bundles/models/x/"), {KEY}, BLANK.deployment))
    out = teardown.run_release(foreign, [lambda: None], holders=lambda _: pytest.fail("lint first"))
    assert len(out["left"]) == 1 and "isn't exactly" in out["left"][0]["why"]


def test_a_releases_delete_is_not_part_of_the_ic_recreate_deletes_and_deployed_json_skips_it(gpubox_home):
    from gpubox import state
    from gpubox.targets.sagemaker import apply, teardown

    rel = teardown.superseded(_ledger_blobs(OLD), {KEY}, BLANK.deployment)
    reqs = [*render.deploy_requests(dataclasses.replace(BLANK, one_prefix=DIGEST)), *rel]
    assert apply.ic_deletes(reqs, []) == []
    apply.record_deployed({"deployment": BLANK.deployment, "plan_hash": "0" * 64, "requests": reqs})
    kept = state.last_deploy(BLANK.deployment)
    assert kept is not None and [(r["kind"], r["action"]) for r in kept["requests"]] == [("model-dir", "create")]


# --- fix round 3 ------------------------------------------------------------------------------------------------


def _redeploy_reqs(*, hold: bool, prefixes=(OLD,)):
    """A redeploy plan's requests: the real deploy render, the N5 hold release render.reconcile adds when a killed
    start left its hold, and the prefix releases plan renders from the ledger."""
    from gpubox.targets.sagemaker import teardown

    reqs = render.deploy_requests(dataclasses.replace(BLANK, one_prefix=DIGEST))
    if hold:
        target = next(r for r in reqs if r["kind"] == "scalable-target")
        reqs.append(render.target_update(target["name"], min_copies=0, step=render.RELEASE))
    return [*reqs, *teardown.superseded(_ledger_blobs(*prefixes), {KEY}, BLANK.deployment)]


def test_the_prefix_release_has_its_own_step_and_the_n5_hold_is_still_the_scalable_target():
    from gpubox.targets.sagemaker import apply, teardown

    assert render.RELEASE_PREFIX != render.RELEASE
    reqs = _redeploy_reqs(hold=True)
    plan_doc = {**_release_plan(reqs), "command": "deploy", "wake": "start"}
    held = apply.PendingRelease.of(plan_doc, hold="held")  # the ledger records a killed start's hold
    assert held.pending and held.req is not None and held.req["kind"] == "scalable-target"
    # no hold left by a killed start: the prefix release is not taken for one (a first deploy's own hold through the
    # idle tail, render.tail_hold, is pending only once sent)
    assert not apply.PendingRelease.of({**plan_doc, "requests": _redeploy_reqs(hold=False)}).pending
    # the phases' selection: create-ic deletes none of the prefix releases; the after-ready step runs only them
    assert apply.ic_deletes(reqs, []) == []
    assert [r["kind"] for r in teardown.release_requests(plan_doc)] == ["model-dir"]
    assert all(r["step"] == render.RELEASE_PREFIX for r in teardown.release_requests(plan_doc))


def test_the_card_prints_a_hold_line_only_for_a_real_hold_and_counts_only_prefix_releases():
    from gpubox.targets.sagemaker.plan_warnings import release_warning

    def resources(reqs):
        return {"resources": [plan.resource(r) for r in reqs]}

    only_prefix = _redeploy_reqs(hold=False, prefixes=(OLD, model_dir.prefix("ff" * 32)))
    # the prefix releases add no hold line: the render's own is the hold through the idle tail (2026-10-17)
    assert sm_card.hold_line(resources(only_prefix)) == sm_card.hold_line(
        resources(_redeploy_reqs(hold=False, prefixes=()))
    )
    assert "prefix" not in (sm_card.hold_line(resources(only_prefix)) or "prefix")
    got = release_warning(only_prefix)
    assert got is not None and "2 earlier model prefix" in got["message"]
    both = _redeploy_reqs(hold=True)
    assert sm_card.hold_line(resources(both)) is not None  # the real hold keeps its line
    both_w = release_warning(both)
    assert both_w is not None and "1 earlier model prefix" in both_w["message"]
    only_hold = _redeploy_reqs(hold=True, prefixes=())
    assert release_warning(only_hold) is None  # N5's release is not a stored copy


def test_a_completed_release_is_recorded_and_not_rendered_again_but_a_left_one_is(gpubox_home):
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker import teardown

    dep = BLANK.deployment
    led = Ledger(state.ledger_path(dep))
    led.append(
        "header", deployment=dep, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    for p in (OLD, KEY):
        led.append("blob", bucket=BLANK.bucket, prefix=p, content_hash="c" * 40, role="model-dir")

    def render_now():
        return teardown.plan_releases(led.replay(), model_dir.prefix(DIGEST), dep, "123456789012", "us-east-1")

    first = render_now()
    assert [r["name"] for r in first] == [f"s3://{BLANK.bucket}/{OLD}"]
    # a release that left the prefix (or one a holder kept) is not recorded: the next plan renders it again
    teardown.record_release(
        led, {"removed": [], "kept": [{"kind": "model-dir", "name": first[0]["name"]}], "left": []}, first
    )
    assert len(render_now()) == 1
    teardown.record_release(
        led, {"removed": [{"kind": "model-dir", "name": first[0]["name"]}], "kept": [], "left": []}, first
    )
    assert render_now() == []  # the unchanged second redeploy renders no release
    # the same code deployed again records its blob again: if it is superseded later, it is rendered again
    led.append("blob", bucket=BLANK.bucket, prefix=OLD, content_hash="c" * 40, role="model-dir")
    assert len(render_now()) == 1


def test_a_planted_ledger_record_fails_the_plan_time_release_lint(gpubox_home):
    from gpubox import state
    from gpubox.errors import GpuboxError
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker import teardown

    dep = BLANK.deployment
    led = Ledger(state.ledger_path(dep))
    led.append(
        "header", deployment=dep, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    led.append("blob", bucket=BLANK.bucket, prefix="bundles/models/not-a-digest/", content_hash="c", role="model-dir")
    with pytest.raises(GpuboxError) as e:
        teardown.plan_releases(led.replay(), KEY, dep, "123456789012", "us-east-1")
    assert e.value.code == "foreign-resource"


def test_a_release_that_crashes_is_left_and_named_not_a_failed_deploy(gpubox_home):
    from gpubox import state
    from gpubox.ledger import Ledger
    from gpubox.targets.sagemaker import teardown

    dep = BLANK.deployment
    led = Ledger(state.ledger_path(dep))
    led.append(
        "header", deployment=dep, target="sagemaker", account="123456789012", region="us-east-1", plan_hash="0" * 64
    )
    plan_doc = _release_plan(teardown.superseded(_ledger_blobs(OLD), {KEY}, dep))
    out = PhaseDetail()
    warnings = blobs.release_prefixes(plan_doc, out, aws=None, ledger=led)  # no session at all: a real fault
    assert out == {"released": 0, "kept": 0, "left": 1} and [w["code"] for w in warnings] == ["release-left"]
    assert OLD in warnings[0]["message"] and "gpubox down" in warnings[0]["message"]
    assert not any(r.get("key", "").startswith("released:") for r in led.records())  # nothing recorded as done


def test_a_garbled_blob_or_setting_line_does_not_crash_the_fold_or_the_released_set():
    """Task 15 re-review 3, Minor 1: a blob line with no string prefix, or a setting with a non-string key, folds
    without a raw TypeError (down's names lint still refuses the blob, as before Task 15)."""
    st = ledger.LedgerState.fold(
        [
            {"kind": "blob", "prefix": 7},
            {"kind": "blob"},
            {"kind": "setting", "key": 3, "value": "done"},
            {"kind": "setting", "key": ledger.RELEASED + "bundles/models/" + "a" * 64 + "/", "value": "done"},
        ]
    )
    assert len(st.blobs) == 2
    assert st.released() == {"bundles/models/" + "a" * 64 + "/"}


def test_a_build_with_no_aws_credentials_is_a_ship_error_before_any_write(tmp_path):
    """build's non-ClientError branch on a real client: the offline suite has no credentials, so the manifest's HEAD
    fails in botocore itself (NoCredentialsError) and the build is exit 17's no-credentials, naming the step."""
    import boto3

    from gpubox.errors import GpuboxError

    s3 = boto3.client("s3", region_name="us-east-1")
    b = _app(tmp_path, {"deployment.py": ("x = 1\n", False)})
    with pytest.raises(GpuboxError) as e:
        model_dir.ModelDir(s3, "gpubox-test", model_dir.prefix("ab" * 32)).build(
            digest="ab" * 32,
            bundle=b,
            deps_path=None,
            weights_prefix=None,
            files=[],
        )
    assert (e.value.cls, e.value.code) == ("ship", "no-credentials")
    assert e.value.cause.startswith("build the model's prefix: ")
