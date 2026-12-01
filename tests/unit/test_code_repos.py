"""[code_repos] (2026-11-04 spec, part E2): auto_map code in another Hub repo (org/repo--module.Class) with
trust_remote_code = true. gpubox.toml's table, plan's checks and staging (a code-<n> extra of the repo's .py alone),
the env both renders set, and the runtime's local folder (local_weights) on a tiny local repo. Pure."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from gpubox import state
from gpubox.config import AppConfig, EksConfig, TargetName, UserConfig, dump_app, load_app_bytes
from gpubox.detect import Detection
from gpubox.detect.configs import parse
from gpubox.detect.hub import HubMeta
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.serve_runtime import remote_code
from gpubox.ship import bundle as bundles
from gpubox.targets.base import PlanContext
from gpubox.targets.eks import render as eks_render
from gpubox.targets.prepare import prepare
from gpubox.targets.sagemaker import render
from gpubox.templates.render import render_app
from tests.unit.test_weights_extra import one_prefix_inputs

P = Path("/apps/x/gpubox.toml")
SHA, CODE_SHA = "1" * 40, "2" * 40
HEAD = (
    'v = 3\ndeployment = "my-app-0a1b2c"\napp = "my-app"\nmodel = "org/main"\nrevision = "' + SHA + '"\n'
    'task = "custom"\ntarget = "sagemaker"\n'
)
TRUST = "trust_remote_code = true\n"


def refused(text: str) -> str:
    with pytest.raises(GpuboxError) as e:
        load_app_bytes(text.encode(), P)
    assert e.value.code == "bad-config"
    return e.value.cause


# ---- gpubox.toml ---------------------------------------------------------------------------------------------------


def test_code_repos_load_round_trip_and_need_the_opt_in():
    cfg = load_app_bytes((HEAD + TRUST + f'[code_repos]\n"org/code" = "{CODE_SHA}"\n"org/new" = ""\n').encode(), P)
    assert cfg.code_repos == {"org/code": CODE_SHA, "org/new": ""}
    assert load_app_bytes(dump_app(cfg).encode(), P) == cfg
    assert "code_repos" not in dump_app(load_app_bytes((HEAD + TRUST).encode(), P))  # none: the file as it was
    assert "trust_remote_code = true" in refused(HEAD + f'[code_repos]\n"org/code" = "{CODE_SHA}"\n')
    assert "Hugging Face model ID" in refused(HEAD + TRUST + '[code_repos]\n"../x" = ""\n')
    assert "40-character" in refused(HEAD + TRUST + '[code_repos]\n"org/code" = "main"\n')
    assert "1 to 8" in refused(HEAD + TRUST + "[code_repos]\n")
    weights = f'[weights.code-1]\nmodel = "org/w"\nrevision = "{SHA}"\n'
    assert "code-<number>" in refused(HEAD + TRUST + weights + f'[code_repos]\n"org/code" = "{CODE_SHA}"\n')


# ---- plan: the checks, the staging and the card -----------------------------------------------------------------

LISTING = (("config.json", 1), ("model.safetensors", 1000), ("configuration_x.py", 1))
CODE_FILES = (("modeling_x.py", 7), ("layers/attn.py", 3), ("README.md", 2), ("config.json", 1))


def main(auto_map: dict, listing: tuple = LISTING) -> Detection:
    config = {"architectures": ["XModel"], "model_type": "x", "auto_map": auto_map}
    files = parse({n for n, _ in listing}, {"config.json": json.dumps(config).encode()})
    return Detection(HubMeta("org/main", SHA, None, None, (), (), False, files=listing), None, "cpu", files)


def code_meta(files: tuple = CODE_FILES) -> HubMeta:
    return HubMeta(
        "org/code",
        CODE_SHA,
        None,
        None,
        (),
        (),
        False,
        files=files,
        oids=tuple((f, "git-blob:" + "3" * 40) for f, _ in files),
    )


CFG = AppConfig(
    "my-app-0a1b2c",
    "my-app",
    "org/main",
    SHA,
    "",
    TargetName.SAGEMAKER,
    task="custom",
    v=3,
    region="us-east-1",
    trust_remote_code=True,
    code_repos={"org/code": CODE_SHA},
)
REFS = {"AutoConfig": "configuration_x.XConfig", "AutoModel": "org/code--modeling_x.XModel"}


def ctx(detection: Detection, cfg: AppConfig = CFG, code: dict | None = None) -> PlanContext:
    return PlanContext(
        "deploy",
        cfg,
        UserConfig(),
        "us-east-1",
        detection,
        code_repos={"org/code": code_meta()} if code is None else code,
    )


@pytest.fixture
def app(gpubox_home, tmp_path):
    where = tmp_path / "app-dir"
    where.mkdir()
    state.put_deployment(CFG.deployment, {"target": "sagemaker", "state": "initialized", "app_dir": str(where)})
    render_app(where)  # no skeleton_sha256 recorded: the app counts as written
    return where


def test_a_code_repo_is_staged_as_its_py_alone_and_named_on_the_card(app):
    p = prepare(ctx(main(REFS)))
    (e,) = p.extras
    assert (e.name, e.repo, e.sha, e.code) == ("code-1", "org/code", CODE_SHA, True)
    assert [f for f, _ in e.files] == ["layers/attn.py", "modeling_x.py"] and e.prefix.startswith(
        f"weights/org--code/{CODE_SHA}-files-"
    )
    msg = p.warnings[0]["message"]
    assert (
        p.warnings[0]["code"] == "runs-repo-code"
        and f"org/code's code at {CODE_SHA}: layers/attn.py, modeling_x.py" in msg
    )
    assert p.size == 1002 + 10  # its bytes count too
    # EKS plans through the same prepare
    eks = replace(CFG, target=TargetName.EKS, eks=EksConfig("ctx", "team-a"), region=None)
    assert prepare(ctx(main(REFS), eks)).extras == p.extras
    # without the key the code repos aren't staged (and the model is refused earlier, as remote code)
    assert (
        prepare(ctx(main({"AutoConfig": "configuration_x.XConfig"}), replace(CFG, trust_remote_code=False))).extras
        == ()
    )


def test_code_a_ref_names_must_be_read_staged_and_clash_free(app):
    cases = (
        (main(REFS), {}, "remote-code-other-repo"),  # make_plan didn't read it (a library caller)
        (main({"AutoModel": "org/code--modeling_y.Y"}), None, "remote-code-missing"),  # not in that repo
        (main(REFS, (*LISTING, ("layers/config.json", 1))), None, "remote-code-clash"),  # layers/ is the model's too
    )
    for found, code, want in cases:
        with pytest.raises(GpuboxError) as e:
            prepare(ctx(found, code=code))
        assert e.value.code == want, (want, e.value.cause)
    other = HubMeta("org/two", CODE_SHA, None, None, (), (), False, files=(("modeling_x.py", 1),))
    with pytest.raises(GpuboxError) as e:  # two code repos with one module path
        prepare(
            ctx(
                main({**REFS, "AutoTokenizer": ["org/two--modeling_x.T", None]}),
                code={"org/code": code_meta(), "org/two": other},
            )
        )
    assert e.value.code == "remote-code-clash" and "org/two" in e.value.cause


# ---- the env both renders set --------------------------------------------------------------------------------------

CODE = render.Extra(
    "code-1",
    "org/code",
    CODE_SHA,
    (("modeling_x.py", 7),),
    (("modeling_x.py", "git-blob:" + "3" * 40),),
    ("*.py",),
    code=True,
)


def test_sagemaker_names_a_code_repo_by_repo_and_its_weights_names_only_weights():
    reqs = render.deploy_requests(one_prefix_inputs(extras=(CODE,)))
    env = next(r for r in reqs if r["kind"] == "model")["request"]["PrimaryContainer"]["Environment"]
    assert json.loads(env["GPUBOX_CODE_OF"]) == {"org/code": "/opt/ml/model/gpubox-extra/code-1"}
    assert "GPUBOX_WEIGHTS_OF" not in env
    staged = [r["request"] for r in reqs if r["kind"] == "weights" and r["request"].get("Name") == "code-1"]
    assert staged and staged[0]["Files"] == ["modeling_x.py"]
    render.lint(reqs)
    render.validate(reqs)


def test_eks_fetches_a_code_repo_and_sets_the_same_env_in_both_modes(tmp_path):
    cfg = AppConfig(
        "app-a1b2c3",
        "app",
        "",
        "",
        "custom",
        TargetName.EKS,
        eks=EksConfig("ctx", "team-a"),
        v=3,
        trust_remote_code=True,
    )
    render_app(tmp_path)
    bundle = bundles.build(tmp_path / "app")
    s3 = {
        "bucket": "gpubox-000000000000-us-east-1",
        "prefix": f"bundles/eks/app-a1b2c3/{'d' * 64}/",
        "weights": None,
        "region": "us-east-1",
        "deps": False,
    }
    for mode in (None, s3):
        m = eks_render.manifests(
            cfg, image=images.engine("ray-cpu").uri, bundle=bundle, env={}, fetch=None, s3=mode, extras=(CODE,)
        )
        spec = m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]
        assert [c["name"] for c in spec["initContainers"]] == ["gpubox-extra-code-1"]
        env = yaml.safe_load(m[-1]["spec"]["serveConfigV2"])["applications"][0]["runtime_env"]["env_vars"]
        assert json.loads(env["GPUBOX_CODE_OF"]) == {"org/code": "/gpubox/extra/code-1"}
        assert env["GPUBOX_TRUST_REMOTE_CODE"] == "1" and env["HF_HUB_OFFLINE"] == "1"
        eks_render.lint(
            m, "app-a1b2c3", "team-a", None, ("gpubox-000000000000-us-east-1", "us-east-1") if mode else None
        )


# ---- the runtime's local folder ------------------------------------------------------------------------------------


def tiny(tmp_path: Path, auto_map: dict) -> tuple[Path, Path]:
    weights, code = tmp_path / "weights", tmp_path / "code"
    (weights / "1_Pooling").mkdir(parents=True)
    (weights / "config.json").write_text(json.dumps({"model_type": "x", "auto_map": auto_map}))
    (weights / "tokenizer.json").write_text("{}")
    (weights / "broken.json").write_text("{not json")
    (weights / "1_Pooling" / "config.json").write_text("{}")
    (code / "sub").mkdir(parents=True)
    (code / ".cache").mkdir()
    (code / "modeling_x.py").write_text("from .sub.layer import L\n")
    (code / "sub" / "layer.py").write_text("L = 1\n")
    (code / ".cache" / "skip.py").write_text("")
    return weights, code


def test_local_weights_links_the_weights_copies_the_code_and_rewrites_auto_map(tmp_path, monkeypatch):
    weights, code = tiny(tmp_path, {"AutoModel": "org/code--modeling_x.XModel", "AutoTokenizer": ["t.T", None]})
    assert remote_code.local_weights(str(weights)) == str(weights)  # no env: unchanged
    monkeypatch.setenv("GPUBOX_TRUST_REMOTE_CODE", "1")
    monkeypatch.setenv("HF_MODULES_CACHE", str(tmp_path / "cache" / "modules"))
    (tmp_path / "cache").mkdir()
    assert remote_code.local_weights(str(weights)) == str(weights)  # no code repo staged: unchanged
    monkeypatch.setenv(remote_code.ENV, json.dumps({"org/code": str(code)}))
    out = Path(remote_code.local_weights(str(weights)))
    assert out.parent == tmp_path / "cache" and out.name.startswith("gpubox-code-")
    assert json.loads((out / "config.json").read_text())["auto_map"] == {
        "AutoModel": "modeling_x.XModel",
        "AutoTokenizer": ["t.T", None],
    }
    assert not (out / "config.json").is_symlink() and (out / "tokenizer.json").resolve() == weights / "tokenizer.json"
    assert (out / "1_Pooling").is_symlink() and (out / "sub" / "layer.py").read_text() == "L = 1\n"
    assert not (out / ".cache").exists() and not (weights / "modeling_x.py").exists()
    (weights / "config.json").write_text(json.dumps({"auto_map": {"AutoModel": "modeling_x.X"}}))
    assert remote_code.local_weights(str(weights)) == str(weights)  # its own code only: unchanged


def test_local_weights_refuses_a_name_both_give(tmp_path, monkeypatch):
    weights, code = tiny(tmp_path, {"AutoModel": "org/code--modeling_x.XModel"})
    (weights / "sub").mkdir()
    monkeypatch.setenv("GPUBOX_TRUST_REMOTE_CODE", "1")
    monkeypatch.setenv(remote_code.ENV, json.dumps({"org/code": str(code)}))
    monkeypatch.setenv("HF_MODULES_CACHE", str(tmp_path / "modules"))
    with pytest.raises(RuntimeError, match="both have sub"):
        remote_code.local_weights(str(weights))
    two = tmp_path / "two"
    two.mkdir()
    (two / "modeling_x.py").write_text("")
    (weights / "config.json").write_text(
        json.dumps({"auto_map": {"A": "org/code--modeling_x.A", "B": "org/two--modeling_x.B"}})
    )
    monkeypatch.setenv(remote_code.ENV, json.dumps({"org/code": str(code), "org/two": str(two)}))
    with pytest.raises(RuntimeError, match="another code repo"):
        remote_code.local_weights(str(weights))


def test_weights_of_makes_a_weights_repos_code_local_too(tmp_path, monkeypatch):
    from gpubox.serve_runtime import weights_of

    weights, code = tiny(tmp_path, {"AutoModel": "org/code--modeling_x.XModel"})
    monkeypatch.setenv("GPUBOX_WEIGHTS_OF", json.dumps({"enc": str(weights)}))
    monkeypatch.setenv("GPUBOX_TRUST_REMOTE_CODE", "1")
    monkeypatch.setenv(remote_code.ENV, json.dumps({"org/code": str(code)}))
    monkeypatch.setenv("HF_MODULES_CACHE", str(tmp_path / "modules"))
    assert (Path(weights_of("enc")) / "modeling_x.py").is_file()
