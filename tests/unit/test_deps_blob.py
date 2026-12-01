"""One constant for the shared blob kinds. A v 3 Ray app's deps ride the model's one prefix (Task 15, test_model_dir),
so there is no deps blob kind: no released ledger ever held one (M1b final review supply.5). The plan's and the card's
deps block."""

from pathlib import Path

from gpubox import plan
from gpubox.card.lines import EngineCard
from gpubox.config import TargetName
from gpubox.ship import leases


def test_one_constant_names_every_shared_blob_kind():
    assert leases.BLOB_KINDS == ("weights", "bundle", "model-dir", "dataset")
    assert plan.SHARED_BLOBS == leases.BLOB_KINDS


def test_the_deps_line_names_the_index_only_when_it_isnt_pypi():
    from gpubox.card.lines import deps_line

    d = {
        "shipped": ["gbx-alpha==1.0"],
        "bytes": 1_410_000,
        "action": "create",
        "provided": ["numpy==2.5.3"],
        "provided_count": 1,
        "index": None,
    }
    assert (
        deps_line(d)
        == "deps:     vendored, nothing installs at start: 1 wheels, 1.4 MB (new); from the image: numpy==2.5.3"
    )
    mirror = deps_line({**d, "action": "none", "index": "https://mirror.example.com:8443"})
    assert "(reused), index https://mirror.example.com:8443 (not PyPI);" in mirror


def _doc(isolated: bool, action: str = "create") -> dict:
    from gpubox.ship import deps, vendor
    from gpubox.targets.prepare import deps_doc

    pin = vendor.Pin("gbx-alpha", "1.0", "gbx-alpha==1.0 \\\n    --hash=sha256:" + "a" * 64)
    lock = vendor.Lock(
        "requirements.txt",
        "11" * 32,
        "k",
        "sha256:" + "0" * 64,
        "22" * 32,
        "3.13",
        "x86_64-manylinux_2_34",
        (pin,),
        ("numpy==2.5.3",),
    )
    v = vendor.Vendored(
        vendor.Input("requirements.txt", b"gbx-alpha==1.0\n", "requirements.txt"),
        lock,
        deps.Packed("cd" * 32, 1_410_000, 3, Path("x")),
    )
    return deps_doc(v, action, isolated=isolated, artifact=f"bundles/models/{'ab' * 32}/gpubox-deps/")


def test_deps_doc_reports_the_network_the_engine_really_has():
    assert _doc(True)["network_at_wake"] is False
    assert _doc(False)["network_at_wake"] is True
    d = _doc(True)
    assert d["shipped"] == ["gbx-alpha==1.0"] and d["artifact"] == f"bundles/models/{'ab' * 32}/gpubox-deps/"
    assert d["index"] is None and d["provided_count"] == 1


def test_the_card_says_nothing_installs_and_never_claims_a_network_it_doesnt_know():

    sel = {"task": "custom", "task_reason": "own code", "engine_reason": "own code"}
    for isolated, word in ((True, "isolated (no egress)"), (False, "open")):
        eng = {"family": "ray", "version": "2.59", "accelerator": "cpu", "network": "isolated" if isolated else "open"}
        lines = EngineCard.of({"selection": sel, "engine": eng, "deps": _doc(isolated)}).lines()
        text = "\n".join(lines)
        assert "deps:     vendored, nothing installs at start: 1 wheels, 1.4 MB (new)" in text
        assert word in text
        if not isolated:
            assert "no network" not in text


def test_the_plan_doc_carries_the_deps_block_and_its_hash_ignores_it():
    from gpubox import plan
    from gpubox.config import AppConfig
    from tests.harness.stand_in import target_plan

    app = AppConfig(deployment="d-0a1b2c", app="d", model="", revision="", template="", target=TargetName.SAGEMAKER)

    def doc(**kw):
        return plan.build_plan(command="deploy", app=app, revision_sha="", tp=target_plan(**kw))

    bare, with_deps = doc(), doc(deps=_doc(True, "create"))
    assert "deps" not in bare and with_deps["deps"]["action"] == "create"
    assert doc(deps=_doc(True, "none"))["plan_hash"] == with_deps["plan_hash"] == bare["plan_hash"]


def test_a_plan_with_no_engine_section_still_shows_its_deps_line():
    """First-user trial 6: a train plan has no selection or engine, and its deps line says what the image has."""
    from gpubox.card.lines import deps_line

    d = {
        "shipped": [],
        "bytes": 0,
        "action": "create",
        "provided": ["numpy==2.5.3"],
        "provided_count": 1,
        "index": None,
    }
    assert EngineCard.of({"deps": d}).lines() == [deps_line(d)] and EngineCard.of({}).lines() == []
