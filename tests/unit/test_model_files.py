"""model_files (deployment spec 2.2, 2.3, 7.1): globs that replace gpubox's default file selection."""

import dataclasses
import json

import pytest

from gpubox import ids, state
from gpubox.card.view import weights_lines, weights_view
from gpubox.config import APP_FILE, AppConfig, TargetName, UserConfig, write_app
from gpubox.detect import Detection
from gpubox.detect.hub import HubMeta
from gpubox.detect.rules import check, check_model_files, staged_bytes
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.ship.weights import dropped_formats, left_out, select, unmatched
from gpubox.targets.base import PlanContext
from gpubox.targets.prepare import prepare
from gpubox.targets.sagemaker import names_lint, render
from gpubox.templates.render import render_app

GGUF_REPO = [("README.md", 10), ("config.json", 2), ("m-Q4_K_M.gguf", 900), ("m-Q8_0.gguf", 1700)]
SHA = "a" * 40
DEP = "m-0a1b2c"
Q4 = ("*Q4_K_M.gguf",)
KEEP_Q4 = ("*.json", *Q4)  # the repo's config.json too: a selection keeps the default's configs (surface.0)
DROPPED_FIX = (
    'set model_files in gpubox.toml (like model_files = ["*.json", "m-Q4_K_M.gguf"]) to choose the files for a Ray app '
    "or your own image; vLLM and TEI load only .safetensors or .bin weights: for them, pick a variant of the model "
    "that has them"
)


def gguf_meta(files=tuple(GGUF_REPO)) -> HubMeta:
    return HubMeta(
        repo="org/m",
        sha=SHA,
        library_name=None,
        pipeline_tag=None,
        architectures=(),
        tags=(),
        gated=False,
        files=tuple(files),
    )


def test_patterns_replace_the_default_selection():
    assert [n for n, _ in select(GGUF_REPO)] == ["config.json"]  # the default drops .gguf
    assert select(GGUF_REPO, patterns=Q4) == [("m-Q4_K_M.gguf", 900)]
    assert (staged_bytes(gguf_meta(), Q4), staged_bytes(gguf_meta())) == (900, 2)  # detect sizes the same selection
    assert left_out(GGUF_REPO, select(GGUF_REPO, patterns=Q4)) == [".gguf"]  # the Q8_0 file


def test_patterns_still_leave_out_what_an_engine_image_runs_as_code():
    """R53: a vLLM or TEI deployment (code=False) stages no file its image runs as code, whatever the globs say."""
    files = [("model.py", 1), ("requirements.txt", 1), ("w.safetensors", 2)]
    assert select(files, code=False, patterns=("*",)) == [("w.safetensors", 2)]
    assert select(files, code=True, patterns=("*",)) == sorted(files)  # a Ray app's own model dir may hold them


def test_a_glob_that_matches_nothing_is_refused_listing_the_repo():
    assert unmatched(GGUF_REPO, ("*Q5.gguf", "*.gguf")) == ["*Q5.gguf"]
    with pytest.raises(GpuboxError) as e:
        check_model_files("org/m", GGUF_REPO, ("*Q5.gguf",))
    assert e.value.code == "model-files-unmatched" and "m-Q8_0.gguf" in e.value.cause
    with pytest.raises(GpuboxError) as e:
        check(gguf_meta(), patterns=("*Q5.gguf",))  # what detect runs for make_plan: refused there, before prepare
    assert e.value.code == "model-files-unmatched"


def test_a_repo_of_only_dropped_formats_is_refused_at_plan_and_only_warned_at_init():
    assert dropped_formats(GGUF_REPO) == [".gguf"]
    assert dropped_formats([("model.safetensors", 1), ("model.gguf", 1)]) == []  # it has weights gpubox stages
    for refuse in (lambda: check(gguf_meta()), lambda: check_model_files("org/m", GGUF_REPO, ())):
        with pytest.raises(GpuboxError) as e:
            refuse()
        assert (e.value.code, e.value.fix) == ("weights-format-dropped", DROPPED_FIX) and ".gguf" in e.value.cause
    check(
        gguf_meta(), init=True
    )  # init writes the app and warns (scaffold ModelInit): gpubox.toml is where model_files goes
    check(gguf_meta(), patterns=KEEP_Q4)  # the globs choose the weights: the no-weights gate is check_model_files'
    with pytest.raises(GpuboxError) as e:
        check(gguf_meta((("README.md", 10), ("config.json", 2))), init=True)
    assert e.value.code == "no-weights"  # nothing model_files could choose: refused as today


def test_patterns_never_reach_outside_the_repo():
    assert select([("a/../../x", 1), ("ok.bin", 2)], patterns=("*",)) == [("ok.bin", 2)]


def test_each_selection_has_its_own_weights_prefix():
    """Two deployments of one revision with different globs never share (and grow) one prefix: a shared one would
    restage B's files beside A's (reuse_verdict RESTAGE), and A's S3Prefix channel would copy both at every start."""
    key = render.weights_prefix("org/m", SHA, files=Q4)
    assert key == f"weights/org--m/{SHA}-files-{ids.content_hash(['*Q4_K_M.gguf'])[:16]}/"
    assert key != render.weights_prefix("org/m", SHA, files=("*Q8_0.gguf",))
    assert render.weights_prefix("org/m", SHA, files=("*",)) != render.weights_prefix("org/m", SHA)
    same = render.weights_prefix("org/m", SHA, files=("b*", "a*", "a*"))
    assert same == render.weights_prefix("org/m", SHA, files=("a*", "b*"))  # order and repeats don't matter
    assert render.weights_prefix("org/m", SHA) == f"weights/org--m/{SHA}/"  # the default selection keeps today's key
    for k in (key, render.weights_prefix("org/m", SHA, code=False, files=Q4)):
        assert names_lint.BLOB_KEYS["weights"].fullmatch(k), k


def _inputs(**kw) -> render.Inputs:
    return render.Inputs(
        deployment=DEP,
        app="m",
        model="org/m",
        revision=SHA,
        instance_type="ml.c6i.xlarge",
        engine=images.for_instance("ml.c6i.xlarge"),
        bucket="b",
        runtime_role_arn="r",
        weights_files=("m-Q4_K_M.gguf",),
        weights_sizes=(("m-Q4_K_M.gguf", 900_000_000),),
        bundle_sha256="ab" * 32,
        **kw,
    )


def test_the_render_mounts_the_selections_prefix_and_the_card_says_what_the_globs_chose():
    """Spec 7.1's model_files row: plan shows every staged file with its size, the total and the formats left out."""
    reqs = render.deploy_requests(_inputs(model_files=Q4, weights_left_out=(".gguf",)))
    weights = next(r["request"] for r in reqs if r["kind"] == "weights")
    model = next(r["request"] for r in reqs if r["kind"] == "model")
    assert weights["Prefix"] == render.weights_prefix("org/m", SHA, files=Q4) and weights["Prefix"] in json.dumps(model)
    view = weights_view(weights)
    assert view is not None
    head, items = weights_lines(view)
    assert head == "1 files, 900.0 MB, chosen by model_files *Q4_K_M.gguf; left out: .gguf"
    assert items == ["m-Q4_K_M.gguf (900.0 MB)"]
    plain = next(r["request"] for r in render.deploy_requests(_inputs()) if r["kind"] == "weights")
    assert weights_view(plain) is None and "Globs" not in plain  # without model_files the request is today's


def test_the_default_selections_card_line_gives_the_file_count_and_staged_megabytes():
    """The default selection has no per-glob view, but its `weights:` line still says how much plan stages: the count
    and the MB of the request's Sizes (already in the hashed plan), the files as rows under it."""
    from gpubox.card.view import ConsentView
    from tests.harness.helpers import sample_doc

    reqs = render.deploy_requests(_inputs())
    doc = sample_doc(requests=reqs)
    lines = ConsentView({"plan": doc, "plan_hash": doc["plan_hash"]}, None).summary_lines()
    assert "  weights:   1 files, 900.0 MB" in lines and "chosen by" not in "\n".join(lines)
    assert any(x.strip() == "m-Q4_K_M.gguf" for x in lines)


def test_plan_takes_a_gguf_repo_through_model_files_before_any_aws_call(gpubox_home, tmp_path):
    """make_plan's path up to its first AWS call: detect's refusals (rules.check with the model_files make_plan
    passes) and prepare's selection read one selection, so a GGUF-only repo plans with its globs and stages only the
    chosen file; without them it is refused weights-format-dropped."""
    cfg = AppConfig(
        deployment=DEP,
        app="m",
        model="org/m",
        revision=SHA,
        target=TargetName.SAGEMAKER,
        region="us-east-1",
        task="custom",
        template="custom",
        model_files=KEEP_Q4,
    )
    app = tmp_path / "m"
    app.mkdir()
    write_app(app / APP_FILE, cfg)
    render_app(app)
    code = app / "app" / "deployment.py"
    code.write_text(
        code.read_text()
        .replace("def load(weights: str):", "def load(weights: str):\n    return weights")
        .replace("def predict(model, call):", "def predict(model, call):\n    return model")
    )
    state.put_deployment(DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app)})
    check(gguf_meta(), config={}, patterns=cfg.model_files)  # detect's check, as make_plan now calls it
    ctx = PlanContext(
        command="deploy",
        app=cfg,
        user=UserConfig(),
        region="us-east-1",
        detection=Detection(meta=gguf_meta(), task=None, accelerator="cpu"),
        app_dir=app,
    )
    p = prepare(ctx)
    assert (p.sel.engine, p.selected, p.size) == ("ray", [("config.json", 2), ("m-Q4_K_M.gguf", 900)], 902)
    with pytest.raises(GpuboxError) as e:
        prepare(dataclasses.replace(ctx, app=dataclasses.replace(cfg, model_files=())))
    assert e.value.code == "weights-format-dropped"


def test_globs_that_pick_no_weight_file_are_refused_naming_what_they_matched():
    with pytest.raises(GpuboxError) as e:
        check(gguf_meta(), patterns=("config.json", "README.md"))
    assert e.value.code == "no-weights" and "config.json" in e.value.cause and "model_files" in e.value.cause
    with pytest.raises(
        GpuboxError
    ) as e:  # an engine image (code=False) drops what it runs as code, so *.py picks nothing
        check_model_files("org/m", [("model.py", 1), ("w.safetensors", 2)], ("*.py",), code=False)
    assert e.value.code == "no-weights"
    check_model_files("org/m", [("model.py", 1), ("w.safetensors", 2)], ("*.py", "*.safetensors"), code=False)
    check_model_files("org/m", GGUF_REPO, KEEP_Q4)


def test_the_dropped_format_cause_names_files_and_the_fix_fits_the_format():
    with pytest.raises(GpuboxError) as e:
        check_model_files("org/m", [("config.json", 1), ("m.onnx", 5)], ())
    assert "m.onnx" in e.value.cause and '["*.json", "m.onnx"]' in e.value.fix


# ---- M1b final review --------------------------------------------------------------------------------------------

SHARDED = [
    ("config.json", 1),
    ("tokenizer.json", 1),
    ("vocab.txt", 1),
    ("1_Pooling/config.json", 1),
    ("LICENSE", 1),
    ("model-00001-of-00002.safetensors", 5),
    ("model-00002-of-00002.safetensors", 5),
]


def test_a_selection_that_leaves_out_the_default_s_configs_and_tokenizer_is_refused_naming_them():
    """Final review surface.0: model_files replaces the whole selection, so ["model-*.safetensors"] (the
    model-too-large fix's natural reading) staged no config.json or tokenizer, and the engine failed after a billed
    cold start. A selection that leaves out a config or tokenizer file the default stages is refused, naming each,
    with an example that keeps them; LICENSE and other files the default keeps aren't required."""
    with pytest.raises(GpuboxError) as e:
        check_model_files("org/m", SHARDED, ("model-*.safetensors",), code=False)
    assert e.value.code == "model-files-left-out", e.value
    for name in ("config.json", "tokenizer.json", "vocab.txt", "1_Pooling/config.json"):
        assert name in e.value.cause, e.value.cause
    assert "LICENSE" not in e.value.cause
    assert 'model_files = ["*.json", "*.txt", "model-*.safetensors"]' in e.value.fix, e.value.fix
    check_model_files("org/m", SHARDED, ("*.json", "*.txt", "model-*.safetensors"), code=False)  # the fix passes


def test_the_dropped_format_fix_keeps_the_configs_and_names_one_file():
    """Final review surface.0: weights-format-dropped's example keeps the default's configs and tokenizer (globs that
    each match a file) and names one weight file, not every quant (["*.gguf"] staged Q2 through f16)."""
    onnx = [
        ("config.json", 1),
        ("tokenizer.json", 1),
        ("vocab.txt", 1),
        ("onnx/model.onnx", 9),
        ("onnx/model_quantized.onnx", 3),
    ]
    with pytest.raises(GpuboxError) as e:
        check_model_files("org/m", onnx, ())
    assert 'model_files = ["*.json", "*.txt", "onnx/model.onnx"]' in e.value.fix, e.value.fix
    check_model_files("org/m", onnx, ("*.json", "*.txt", "onnx/model.onnx"))  # what it suggests passes


def test_an_engine_deploy_refuses_a_selection_with_no_weights_it_loads():
    """Final re-review surface.0: vLLM and TEI load .safetensors or .bin weights only (the default selection already
    drops ONNX and GGUF for them), so an engine deploy whose model_files stages only ONNX is refused, naming the format,
    with a fix that keeps the default weights. A Ray app (code=True) or an own image (code=False alone) may load it."""
    both = [("config.json", 1), ("tokenizer.json", 1), ("model.safetensors", 9), ("onnx/model.onnx", 9)]
    globs = ("*.json", "onnx/model.onnx")
    with pytest.raises(GpuboxError) as e:
        check_model_files("org/m", both, globs, code=False, engine=True)
    assert e.value.code == "weights-not-for-engine" and ".onnx" in e.value.cause, e.value
    assert "remove model_files" in e.value.fix and "onnx" not in e.value.fix, e.value.fix
    check_model_files("org/m", both, globs, code=False)  # an own image loads what it likes
    check_model_files("org/m", both, globs)  # a Ray app too
    only = [("config.json", 1), ("onnx/model.onnx", 9)]
    with pytest.raises(GpuboxError) as e:
        check_model_files("org/m", only, globs, code=False, engine=True)
    assert "pick a variant" in e.value.fix and "onnx" not in e.value.fix, e.value.fix
    with pytest.raises(GpuboxError) as e:  # no model_files: the engine isn't chosen yet, so the example is scoped
        check_model_files("org/m", only, ())
    assert "for a Ray app or your own image" in e.value.fix and "vLLM and TEI load only" in e.value.fix


def test_prepare_refuses_an_engine_deploy_whose_model_files_pick_only_onnx(gpubox_home, tmp_path):
    """The same refusal through prepare (plan's path before any AWS call): a TEI selection whose model_files stage only
    the ONNX export is refused weights-not-for-engine; the default selection (no model_files) plans."""
    from gpubox.detect.configs import parse
    from tests.unit.test_sagemaker_target_paths import DEP as HERO_DEP, _detection, ctx, hero_cfg, replace_meta

    app = tmp_path / "app-dir"
    app.mkdir()
    state.put_deployment(HERO_DEP, {"target": "sagemaker", "state": "initialized", "app_dir": str(app)})
    config = {"architectures": ["BertModel"], "model_type": "bert", "torch_dtype": "float32"}
    pooling = {"pooling_mode_cls_token": True}
    names = {"config.json", "1_Pooling/config.json", "tokenizer.json", "model.safetensors", "onnx/model.onnx"}
    files = parse(
        names, {"config.json": json.dumps(config).encode(), "1_Pooling/config.json": json.dumps(pooling).encode()}
    )
    listing = tuple((n, 133_000_000 if "model." in n else 1) for n in sorted(names))
    found = Detection(
        meta=replace_meta(_detection("feature-extraction", 133_000_000).meta, files=listing),
        task="feature-extraction",
        accelerator="cpu",
        files=files,
    )
    cfg = hero_cfg()
    cfg.invoke = None
    assert prepare(ctx("deploy", cfg, found)).sel.engine == "tei"
    cfg.model_files = ("*.json", "1_Pooling/config.json", "onnx/model.onnx")
    with pytest.raises(GpuboxError) as e:
        prepare(ctx("deploy", cfg, found))
    assert e.value.code == "weights-not-for-engine", e.value
