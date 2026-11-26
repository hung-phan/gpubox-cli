"""No model gets special treatment in gpubox's product code (human, 2026-10-13: "seems like we favor gliner2. It is
just a model, so we shouldn't have any thing special. the idea is gpubox should be generic enough and allow us to
deploy any model in production grade").

Nothing under src/gpubox/, skills/ or frontend/src/, and nothing in frontend/index.html (the dashboard app's sources)
or README.md, may name a model family or a model library, in code or in strings. Models are fine as test fixtures
(tests/fixtures/apps/) and in the historical spikes (tests/spike/, docs/spikes/). Engine selection may later key on
generic task metadata (pipeline_tag) and a few library families; those names come in only through ALLOWED, one
commented entry per file with the number of times it may appear, so a second use (a new branch on the same name)
fails. Extend MODEL_NAMES as new families or libraries come up.
"""

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
ROOTS = (
    "src/gpubox",
    "skills",
    "frontend/src",
    "frontend/index.html",
    "README.md",
)  # directories, scanned whole, and single files
TEXT = {".py", ".md", ".json", ".yaml", ".yml", ".html", ".txt", ".toml", ".js", ".css", ".tmpl", ".multipart"}  # T-6
TEXT |= {".ts", ".tsx"}  # the dashboard app's sources (frontend/src)
MODEL_NAMES = (
    # Model families.
    "gliner",
    "minimax",
    "dino",  # final review RT-9
    "qwen",
    "llama",
    "mistral",
    "mixtral",
    "gemma",
    "deepseek",
    "falcon",
    "bert",
    "roberta",
    "bge",
    "stable-diffusion",
    "sdxl",
    "riffusion",
    "whisper",
    "flan-t5",
    "t5",
    "phi",
    "gpt",
    "vit",
    "clip",
    "e5",
    "minilm",
    "mpnet",
    "yolo",
    "flux",
    "sam",
    "wav2vec",
    "wan",  # also matches "WAN": prose names a network otherwise (M13)
    "z-image",
    "zimage",  # ZImagePipeline
    # Model libraries (Hugging Face Hub `library_name` values).
    "diffusers",
    "sentence-transformers",
    "transformers",
    "timm",
    "open_clip",
    "spacy",
    "setfit",
    "peft",
    "span-marker",
    "fastai",
    "speechbrain",
    "pyannote",
    "espnet",
    "keras",
    "tensorflow",
    "ultralytics",
    "flair",
    "nemo",
    "mlx",
    "stanza",
)
# A name counts as a word of its own, in any case, followed by anything but a lower-case letter: "gliner2", "GLiNER2",
# "Qwen3" and "LlamaForCausalLM" match; "Robert", "albert" and "berths" don't match "bert".
PATTERN = re.compile(
    r"(?<![a-z0-9])(" + "|".join(re.escape(n) for n in MODEL_NAMES) + r")(?-i:(?![a-z]))", re.IGNORECASE
)
# (file, the exact text allowed there, how many times, why). Nothing else may name a model or a model library.
ALLOWED = (
    (
        "src/gpubox/engines/freeze/ray-cpu.txt",
        "transformers==5.19.0",
        1,
        "the pinned Ray CPU image's measured pip freeze (spike A): the constraints vendoring resolves against",
    ),
    (
        "src/gpubox/engines/freeze/ray-cuda.txt",
        "transformers==5.19.0",
        1,
        "the pinned Ray CUDA image's measured pip freeze (spike A): the constraints vendoring resolves against",
    ),
    (
        "src/gpubox/engines/freeze/ray-llm.txt",
        "mistral_common==1.12.0",
        1,
        "the pinned Ray LLM image's measured pip freeze (a multi-node run's image, 2026-11-06): vendoring's constraints",
    ),
    (
        "src/gpubox/engines/freeze/ray-llm.txt",
        "transformers==5.14.1",
        1,
        "the pinned Ray LLM image's measured pip freeze (a multi-node run's image, 2026-11-06): vendoring's constraints",
    ),
    (
        "src/gpubox/detect/configs.py",
        "config_sentence_transformers.json",
        2,
        "the file name embedding repos use for prompts and model type, which TEI and vLLM read too (study 6.3)",
    ),
    (
        "src/gpubox/serve_runtime/stub_embed.py",
        "config_sentence_transformers.json",
        1,
        "the Ray embeddings app reads the prompts from the file embedding repos keep them in (spec E1)",
    ),
    (
        "src/gpubox/serve_runtime/stub_embed.py",
        "sentence_bert_config.json",
        1,
        "the Ray embeddings app reads max_seq_length from the file embedding repos keep it in (spec E1)",
    ),
    (
        "src/gpubox/detect/configs.py",
        "sentence_bert_config.json",
        1,
        "the file name embedding repos use for max_seq_length, which TEI reads too (study 6.3)",
    ),
    (
        "src/gpubox/serve_runtime/stubs.py",
        'LIBRARY = "transformers"',
        1,
        "the Hub's standard model library, the generic way the Ray task stubs load any model of a task (study 2.1, 6.3)",
    ),
    (
        "src/gpubox/serve_runtime/stub_speech.py",
        'LONG_FORM, DECODER = "seq2seq_whisper", "seq2seq"',
        1,
        (
            "the library ASR pipeline's own kind for the decoders with sequential long-form windows (its `type`): the "
            "speech stub keys long audio on the library's classification, never on a model ID (Task 15 fix 1, I2)"
        ),
    ),
    (
        "src/gpubox/targets/prepare.py",
        '"_diffusers_version"',
        1,
        (
            "a key of the model index file format, which SGLang refuses to start without (its own start check): plan "
            "refuses the repo first, whatever the model"
        ),
    ),
    (
        "src/gpubox/detect/rules.py",
        "sentence-transformers",
        1,
        (
            "the one library family that names a task when the Hub gives no pipeline_tag (its models embed text); "
            "the generic task hint the endpoint layer will key on (controller scope note, 2026-10-13)"
        ),
    ),
    (
        "src/gpubox/contracts/select/vllm.py",
        "Transformers backend, which gpubox doesn't count yet",
        1,
        (
            "vLLM's own name for the backend that runs vllm.json's library_backend architectures, which plan refuses "
            "(decision D2): the engine's name for where they run, not code for a model"
        ),
    ),
    (
        "src/gpubox/instances.json",
        "L-E555FB1E",
        1,
        "ml.g7e.8xlarge's spot training Service Quotas code, which scripts/sagemaker_rates.py reads from AWS: an ID",
    ),
    (
        "src/gpubox/engines.lock.json",
        "transformers5.15.0",
        1,
        "part of an AWS Deep Learning Container's image tag that gpubox pins: the image's name, not code for a model",
    ),
    (
        "src/gpubox/sglang_adapter/adapter.py",
        '"diffusers_kwargs"',
        1,
        "SGLang's own request field (entrypoints/openai/protocol.py), which the adapter refuses: a name, not model code",
    ),
    (
        "skills/gpubox-deploy/references/diffusion.md",
        "diffusers",
        2,
        (
            "trial 14: the page tells an agent to serve a diffusers repo SGLang refuses as its own code, and to pin "
            "the library the image lacks: the package's name, not code for a model"
        ),
    ),
    (
        "skills/gpubox-deploy/references/write-the-app.md",
        "transformers 5.19.0",
        1,
        (
            "trial 14: the image's own version of a package agents often pin, beside Ray's and torch's (the freeze "
            "records it; test_skill holds the two equal): a version in prose, not code for a model"
        ),
    ),
    (
        "skills/gpubox-deploy/references/fine-tuning.md",
        "transformers",
        1,
        (
            "trial 19: the image's own package an agent pinned by guess; the page names it as write-the-app.md does: "
            "the package's name, not code for a model"
        ),
    ),
    (
        "src/gpubox/templates/render.py",
        "transformers",
        6,
        (
            "trial 19: the requirements.txt comment names the image's version of this package beside Ray's and "
            "torch's, read from engines/freeze/: the package's name, not code for a model"
        ),
    ),
)
# Whole data files extracted from a pinned engine or a published spec by a script, never written by hand: engine
# capability lists name architectures and model types because the engine does. Each must record its source and sha256.
VENDORED = (
    ("src/gpubox/engines/vllm.json", "vLLM's model registry, flags, routes and parsers in the pinned AL2023 image"),
    ("src/gpubox/engines/vllm-cpu.json", "the same, from AWS's pinned arm64 vLLM image for Graviton (vLLM 0.30.0)"),
    (
        "src/gpubox/engines/ray-llm.json",
        "the same, from AWS's pinned Ray LLM image for EKS (vLLM 0.26.0), its routes Ray's",
    ),
    ("src/gpubox/engines/tei.json", "TEI's model types at its pinned tag (backends/candle/src/lib.rs)"),
    (
        "src/gpubox/engines/sglang.json",
        (
            "SGLang's native pipelines, its non-diffusers and overlay model tables, registered Hub IDs, family "
            "detectors (configs/pipeline_configs) and the IDs its name steps skip (configs/sensenova_u1.py), in the "
            "pinned DLC"
        ),
    ),
    (
        "src/gpubox/contracts/schemas/SOURCES.json",
        "the commits, URLs and hashes of the vendored request schemas (scripts/bump_schemas.py)",
    ),
)
# Directories of vendored bytes the guard skips whole: the request schemas and their licences quote upstream text
# (descriptions and examples that name models). SOURCES.json above records where each file came from and its sha256,
# and tests/unit/test_schemas.py holds every schema to that hash, so nothing in them is written by hand. The dashboard's
# built bundle is React's code (its SVG attribute table says clipPath) and the app's, built from frontend/src, which is
# scanned with frontend/index.html: make test-frontend builds them again and fails unless the bundle is that build.
VENDORED_DIRS = ("src/gpubox/contracts/schemas/", "src/gpubox/ui/static/app/")


def product_files(repo: Path = REPO) -> list[Path]:
    vendored = {where for where, _why in VENDORED}
    return sorted(
        p
        for root in ROOTS
        for p in ((repo / root).rglob("*") if (repo / root).is_dir() else [repo / root])
        if p.is_file()
        and p.suffix in TEXT
        and "__pycache__" not in p.parts
        and p.relative_to(repo).as_posix() not in vendored
        and not p.relative_to(repo).as_posix().startswith(VENDORED_DIRS)
    )


def hits(files: list[Path], repo: Path = REPO, allowed=ALLOWED) -> list[str]:
    """`path:line: name` for every model or model-library name outside the allowlist."""
    out = []
    for path in files:
        rel = path.relative_to(repo).as_posix()
        # a multipart example's form fields are text; its audio part isn't, and is read past (T-6)
        text = path.read_bytes().decode("utf-8", errors="replace" if path.suffix == ".multipart" else "strict")
        for where, literal, count, _why in allowed:
            if where == rel:
                if text.count(literal) != count:  # a second use of an allowed name is a new code path
                    out.append(f"{rel}: {literal!r} appears {text.count(literal)} times, allowed {count}")
                text = text.replace(literal, " " * len(literal))  # keep the line numbers
        for n, line in enumerate(text.splitlines(), 1):
            out += [f"{rel}:{n}: {m.group(1)}" for m in PATTERN.finditer(line)]
    return out


def test_product_code_and_skills_name_no_model_or_model_library():
    assert hits(product_files()) == [], "gpubox's product code must stay model-agnostic; see the module docstring"


def test_every_allowlist_entry_is_still_needed_and_says_why():
    for where, literal, count, why in ALLOWED:
        assert literal in (REPO / where).read_text(encoding="utf-8"), f"{where} no longer has {literal!r}: drop it"
        assert count >= 1 and len(why) > 40, where


def test_every_vendored_file_says_where_it_came_from():
    for where, why in VENDORED:
        doc = json.loads((REPO / where).read_text(encoding="utf-8"))
        assert doc.get("source") and len(doc.get("sha256", "")) == 64, where
        assert len(why) > 30, where


@pytest.mark.parametrize(
    "line,found",
    [
        ('if lib == "gliner2":', ["gliner"]),
        ("GLiNER2 on the Ray CPU DLC", ["GLiNER"]),
        ("the M1a hero is Qwen3", ["Qwen"]),
        ("class LlamaForCausalLM", ["Llama"]),
        ('SUPPORTED = ("diffusers", "transformers")', ["diffusers", "transformers"]),
        ("Robert's albert berths", []),
        ("a generic app for any model", []),
        ("YOLO11 and SAM2 and Phi-3", ["YOLO", "SAM", "Phi"]),
        ("import tensorflow as tf; from ultralytics import x", ["tensorflow", "ultralytics"]),
        ("the same sample, clipboard, e5f3a9", []),
    ],
)
def test_the_guard_finds_a_planted_name(tmp_path, line, found):
    planted = tmp_path / "src" / "gpubox" / "x.py"
    planted.parent.mkdir(parents=True)
    planted.write_text(f"# ok\n{line}\n")
    assert hits([planted], repo=tmp_path) == [f"src/gpubox/x.py:2: {f}" for f in found]
    assert hits([planted], repo=tmp_path, allowed=(("src/gpubox/x.py", line, 1, "a reason"),)) == []


def test_an_allowed_name_used_a_second_time_fails():
    """M2: the allowlist is per use, not per file: a new `if lib == "<allowed name>":` branch beside the allowed one
    is caught."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        planted = root / "src" / "gpubox" / "x.py"
        planted.parent.mkdir(parents=True)
        planted.write_text('KIND = {"timm": "image-classification"}\nif lib == "timm":\n    pass\n')
        allowed = (("src/gpubox/x.py", '"timm"', 1, "a reason"),)
        assert hits([planted], repo=root, allowed=allowed) == ["src/gpubox/x.py: '\"timm\"' appears 2 times, allowed 1"]


def test_the_guard_names_minimax(tmp_path):
    planted = tmp_path / "src" / "gpubox" / "x.py"
    planted.parent.mkdir(parents=True)
    planted.write_text("# ok\nserves MiniMax\n")
    assert hits([planted], repo=tmp_path) == ["src/gpubox/x.py:2: MiniMax"]


def test_the_guard_names_wan_and_z_image(tmp_path):
    planted = tmp_path / "src" / "gpubox" / "x.py"
    planted.parent.mkdir(parents=True)
    planted.write_text("# ok\nserves Wan2.2\nand Z-Image\nclass ZImagePipeline\nwanted by a swan\n")
    assert hits([planted], repo=tmp_path) == [
        "src/gpubox/x.py:2: Wan",
        "src/gpubox/x.py:3: Z-Image",
        "src/gpubox/x.py:4: ZImage",
    ]
