"""Shared blobs in the consent hash (worker's ruling, 2026-10-16; docs/product-decisions.md): the plan hash binds each
content-addressed weights prefix and bundle by its kind, its name (the destination, which is its digest: the model
and sha, or the bundle's sha256), its request (the files, their oids, the lease) but not whether the render found it
staged (`create`) or reused it (`none`). So two pending plans of one model don't invalidate each other when one of
them stages the blob. Safety rests on two facts these tests pin: what an apply runs is the approving process's own
fresh render, never the filed record (consent.rendered, aws.approve_operator), and blobs.blob_step never skips
an upload the state at apply time needs (a planned `create` always uploads; a planned `none` re-checks and refuses
plan-changed before any Model when the blob is gone)."""

import pytest

from gpubox import consent, state, targets
from gpubox.card import view as card_view
from gpubox.config import AppConfig, TargetName
from gpubox.consent import Approval
from gpubox.errors import GpuboxError
from gpubox.events import Emitter, read_events
from gpubox.plan import build_plan, plan_hash
from gpubox.targets.blobs import REUSE, UPLOAD, blob_step
from gpubox.targets.sagemaker import render
from gpubox.targets.sagemaker.aws import approve_operator
from tests.harness.helpers import DEP, OTHER, SHA
from tests.harness.stand_in import BLOB_BUCKET, LocalCloud, SharedBlobsTarget, file_plan, shared_inputs, target_plan

APP = AppConfig(DEP, "gliner2-base-v1", "fastino/gliner2-base-v1", "main", "gliner2", TargetName.SAGEMAKER, "us-east-1")


def _reqs(dep: str = DEP, staged: frozenset[str] = frozenset(), **kw) -> list[dict]:
    """The real render's request set, reconciled against a bucket that holds the blobs named in `staged`."""
    return render.reconcile(render.deploy_requests(shared_inputs(dep, **kw)), render.Live(blobs=set(staged)))


def _blob_names(dep: str = DEP) -> dict[str, str]:
    return {r["kind"]: r["name"] for r in _reqs(dep) if r["kind"] in {"weights", "bundle"}}


def _plan(reqs: list[dict]) -> dict:
    return build_plan(command="deploy", app=APP, revision_sha=SHA, tp=target_plan(requests=reqs))


def _actions(doc: dict) -> dict[str, str]:
    return {r["kind"]: r["action"] for r in doc["resources"] if r["kind"] in {"weights", "bundle"}}


def test_a_shared_blobs_create_or_reuse_is_not_hashed_and_the_plan_still_shows_it():
    names = _blob_names()
    unstaged = _plan(_reqs())
    staged = _plan(_reqs(staged=frozenset(names.values())))
    half = _plan(_reqs(staged=frozenset({names["weights"]})))
    assert _actions(unstaged) == {"weights": "create", "bundle": "create"}
    assert _actions(staged) == {"weights": "none", "bundle": "none"}
    assert _actions(half) == {"weights": "none", "bundle": "create"}
    assert unstaged["plan_hash"] == staged["plan_hash"] == half["plan_hash"]
    assert consent._differs(staged, unstaged) == []  # no field to name: it is the same plan
    for doc in (unstaged, staged):  # the requests themselves keep the action the render found: the card shows it
        assert {r["kind"]: r["action"] for r in doc["requests"] if r["kind"] in names} == _actions(doc)


def test_the_card_shows_the_fresh_renders_create_or_reuse():
    names = _blob_names()
    for staged, action in ((frozenset(), "create"), (frozenset(names.values()), "none")):
        lines, _ = card_view.card_lines(_plan(_reqs(staged=staged)), None)
        rows = [x for x in lines if x.strip().startswith(action) and any(n in x for n in names.values())]
        assert len(rows) == 2, lines


def test_every_other_part_of_a_blob_request_is_hashed():
    """The blob's destination and digest (its name: the model and sha's prefix, the bundle's sha256 key), its kind,
    its files and oids, its lease and a delete all still change the hash."""
    base = _plan(_reqs())["plan_hash"]
    others = [
        _reqs(revision="0" * 40),  # another sha: another weights prefix
        _reqs(bundle_sha256="c" * 64),  # another bundle: another key and Sha256
        _reqs(weights_oids=(("config.json", "git-blob:" + "3" * 40), ("model.safetensors", "sha256:" + "2" * 64))),
        _reqs(weights_files=("config.json",), weights_oids=(("config.json", "git-blob:" + "1" * 40),)),
    ]
    for kind, edit in (
        ("weights", lambda r: r["request"].update(Lease="leases/weights/elsewhere")),
        ("weights", lambda r: r["request"].update(Bucket="gpubox-another-bucket")),
        ("bundle", lambda r: r["request"].update(Sha256="d" * 64)),
        ("bundle", lambda r: r.update(name=r["name"] + "x")),
        ("bundle", lambda r: r.update(kind="weights")),
        ("weights", lambda r: r.update(action="delete")),  # a delete is no create-or-reuse: it stays hashed
    ):
        reqs = _reqs()
        edit(next(r for r in reqs if r["kind"] == kind))
        others.append(reqs)
    hashes = [_plan(reqs)["plan_hash"] for reqs in others]
    assert base not in hashes and len(set(hashes)) == len(hashes)


def test_any_non_blob_requests_action_is_still_hashed():
    base = _reqs()
    for kind in {r["kind"] for r in base} - {"weights", "bundle"}:
        reqs = _reqs()
        r = next(r for r in reqs if r["kind"] == kind)
        r["action"] = "none" if r["action"] != "none" else "create"
        assert _plan(reqs)["plan_hash"] != _plan(base)["plan_hash"], kind


def test_a_records_blob_actions_carry_no_weight_of_their_own():
    """The hash covers the request set with every blob's create or reuse made one value (plan.hashed_requests), so a
    record whose blob actions were flipped is still intact under its hash, and nothing ever applies a record: the
    approving process applies its own render (the next test)."""
    doc = _plan(_reqs())
    flipped = {
        **doc,
        "requests": [{**r, "action": "none"} if r["kind"] in {"weights", "bundle"} else r for r in doc["requests"]],
    }
    assert plan_hash(flipped) == doc["plan_hash"]
    assert plan_hash({**flipped, "requests": "not a list"}) != doc["plan_hash"]  # a damaged record isn't intact


@pytest.fixture
def cloud(gpubox_home, tmp_path):
    """The stand-in that plans with the real render against a LocalCloud bucket (tests/harness/stand_in.py)."""
    (gpubox_home / ".gpubox").mkdir()
    (gpubox_home / ".gpubox" / "config.toml").write_text('[aws]\nregion = "us-east-1"\n')
    c = LocalCloud(tmp_path / "cloud")
    targets.register(SharedBlobsTarget(c))
    try:
        yield c
    finally:
        targets.unregister("sagemaker")


def _approved_through_the_hash(rec: dict) -> dict:
    """What `gpubox approve` and gpubox ui do before they apply: the fresh render, compared with the filed hash
    (consent.rendered), then the apply's own render again (aws.approve_operator), which goes on to the operator
    assume and fails there only because the test has no credentials. Returns the render they would apply."""
    fresh = consent.rendered(rec, via="approve")
    em = Emitter(rec["deployment"], path=state.events_path(rec["deployment"]), json_out=False, echo=False)
    approval = Approval(rec["deployment"], rec["plan_hash"], "approve", "2026-10-16T10:00:00.000Z")
    with pytest.raises(GpuboxError) as e:
        approve_operator(fresh, approval, em)
    assert e.value.code == "no-credentials", e.value.to_dict()
    return fresh


def test_two_pending_plans_of_one_model_both_approve_after_one_stages_the_blobs(cloud):
    """The T2 finding (2026-10-16): filed A, filed B, apply A (it stages the shared weights and bundle), then approve
    B. B's approval renders the blobs `none` where B was filed with `create`, and it is the same plan: it passes both
    hash checks, and its card says the blobs are reused."""
    a, b = file_plan(dep=DEP), file_plan(dep=OTHER)
    assert _actions(a["plan"]) == _actions(b["plan"]) == {"weights": "create", "bundle": "create"}
    names = _blob_names(DEP)
    assert names == _blob_names(OTHER)  # one weights prefix and one bundle, shared
    fresh_a = _approved_through_the_hash(a)
    SharedBlobsTarget(cloud).apply(fresh_a, None, Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    assert cloud.blobs() == set(names.items())
    fresh_b = _approved_through_the_hash(b)
    assert fresh_b["plan_hash"] == b["plan_hash"] and _actions(fresh_b) == {"weights": "none", "bundle": "none"}
    lines, _ = card_view.card_lines(fresh_b, None)
    assert sum(1 for x in lines if x.strip().startswith("none") and BLOB_BUCKET in x) == 2, lines


def test_a_blob_deleted_after_filing_is_uploaded_by_the_apply(cloud):
    """Filed while the blobs were staged (`none`); another deployment's down then removed them. The approval's fresh
    render says `create`, the hash still matches, and the render the approval applies uploads them (blob_step)."""
    names = _blob_names()
    for kind, name in names.items():
        cloud.create(kind, name)
    rec = file_plan(dep=DEP)
    assert _actions(rec["plan"]) == {"weights": "none", "bundle": "none"}
    for kind, name in names.items():
        cloud.delete(kind, name)
    fresh = _approved_through_the_hash(rec)
    assert _actions(fresh) == {"weights": "create", "bundle": "create"}
    SharedBlobsTarget(cloud).apply(fresh, None, Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False))
    assert cloud.blobs() == set(names.items())


def test_a_reused_blob_removed_after_the_card_is_refused_by_the_approval_itself(cloud):
    """Round 1, consent-1: the card's render reuses the staged blobs (`none`); they are removed before "yes". The
    approval's own re-render (aws.approve_operator, through aws.fresh_check) finds them `create` where the
    approved plan reuses them: plan-changed with still_there's cause, before the operator assume and so before any
    write, with its one `consent failed` event. A plan that creates what is staged meanwhile still passes (the
    two-plans test above)."""
    names = _blob_names()
    for kind, name in names.items():
        cloud.create(kind, name)
    rec = file_plan(dep=DEP)
    fresh = consent.rendered(rec, via="approve")
    assert _actions(fresh) == {"weights": "none", "bundle": "none"}
    cloud.delete("bundle", names["bundle"])  # one is enough
    em = Emitter(DEP, path=state.events_path(DEP), json_out=False, echo=False)
    with pytest.raises(GpuboxError) as e:
        approve_operator(fresh, Approval(DEP, rec["plan_hash"], "approve", "t"), em)
    assert (e.value.code, e.value.cause) == (
        "plan-changed",
        "the shared code bundle this plan reuses was removed after the plan was approved",
    ), e.value.to_dict()
    assert not state.plan_path(DEP).exists() and not state.ledger_path(DEP).exists()
    events = [x for x in read_events(state.events_path(DEP)) if x["status"] == "failed"]
    assert [(x["phase"], x["error"]["code"]) for x in events] == [("consent", "plan-changed")]


def test_a_non_blob_change_or_a_digest_change_is_still_plan_changed(cloud):
    """The narrow ruling only: another model sha, another bundle, or any other request's action (here the endpoint
    the render now finds) still refuses plan-changed, naming the requests, which differ."""
    rec = file_plan(dep=DEP)
    for change in ({"revision": "0" * 40}, {"bundle_sha256": "c" * 64}):
        targets.register(SharedBlobsTarget(cloud, **change))
        with pytest.raises(GpuboxError) as e:
            consent.rendered(rec)
        assert e.value.code == "plan-changed" and e.value.cause.endswith(": its requests differ"), e.value.cause

    class EndpointLive(SharedBlobsTarget):
        def plan(self, ctx):
            out = super().plan(ctx)
            for r in out.requests:
                if r["kind"] == "model":
                    r["action"] = "none"
            return out

    targets.register(EndpointLive(cloud))
    with pytest.raises(GpuboxError) as e:
        consent.rendered(rec)
    assert e.value.code == "plan-changed" and e.value.cause.endswith(": its requests differ"), e.value.cause


def test_blob_step_never_skips_an_upload_the_state_at_apply_needs():
    """Every planned action against every state at apply time: a planned `create` uploads without asking (the upload
    is idempotent: the weights' manifest verdict, the bundle's IfNoneMatch); a planned `none` re-checks, reuses a blob
    that is there, and refuses plan-changed for one that is gone, before any Model. No pair skips a needed upload."""

    def never() -> bool:
        raise AssertionError("a planned create never asks whether the blob is there")

    for kind in ("weights", "bundle"):
        assert blob_step(kind, "create", never) == UPLOAD
        assert blob_step(kind, "none", lambda: True) == REUSE
        with pytest.raises(GpuboxError) as e:
            blob_step(kind, "none", lambda: False)
        assert (e.value.cls, e.value.code) == ("preflight", "plan-changed")
        assert "removed after the plan was approved" in e.value.cause


def test_one_field_differs_and_several_differ_read_as_english():
    assert consent._its(["price_per_hour"]) == "its price_per_hour differs"
    assert consent._its(["requests"]) == "its requests differ"  # a plural field
    assert consent._its(["price_per_hour", "requests"]) == "its price_per_hour and requests differ"
