"""Every name the catalog and the Ray stubs give the Hub library exists in the pinned version (Task 7): each Ray
task's pipeline_task, and each Auto class the stubs load. Task 15 would otherwise find a renamed or removed one last.
The models group (transformers 5.19, the pinned Ray image's); no model download.

Found in 5.19: the question-answering, summarization, text2text-generation and translation pipelines are gone (the
catalog's qa and seq2seq stubs load Auto classes instead), and image-to-text and text-to-speech are only aliases of
image-text-to-text and text-to-audio, so the catalog and the stubs use those names. Task 15 found image-text-to-text
unfit for captioning (it needs a text prompt, and a processor an encoder-decoder captioner lacks), so image-to-text's
stub is caption, on Auto classes too."""

import importlib

import pytest

from gpubox.contracts import catalog
from gpubox.serve_runtime.stubs import AUTO_CLASSES

CAT = catalog.load()
STUB_PIPELINES = {"automatic-speech-recognition", "text-to-audio"}  # inside Task 15's stubs (stub_speech)
PIPELINE_TASKS = sorted(
    {s.ray["pipeline_task"] for s in CAT.tasks.values() if s.ray.get("pipeline_task")} | STUB_PIPELINES
)
# Task 15 review N-h: whether each pipeline names the model classes it serves under the pinned library
# (stubs.declared_heads: a non-empty set, which checked_pipeline's architectures fallback admits) or names none (None:
# the fallback admits no class). Library drift either way fails here, and a new pipeline task must be added.
DECLARES_HEADS = {
    "audio-classification": True,
    "automatic-speech-recognition": False,
    "fill-mask": False,
    "image-classification": True,
    "image-segmentation": True,
    "object-detection": True,
    "text-classification": True,
    "text-to-audio": False,  # text-to-speech's pipeline
    "token-classification": True,
    "zero-shot-classification": False,
    "zero-shot-image-classification": True,
    "zero-shot-object-detection": True,
}


@pytest.mark.network
@pytest.mark.parametrize("task", PIPELINE_TASKS)
def test_the_pipeline_task_exists_in_the_pinned_library_under_its_own_name(task):
    from gpubox.serve_runtime.stubs import declared_heads

    lib = importlib.import_module("transformers")
    assert lib.__version__.startswith("5.19"), lib.__version__
    normalized, targeted, _options = lib.pipelines.check_task(task)  # KeyError for a task the version doesn't have
    assert normalized == task  # not an alias the library renames (and may drop)
    heads = targeted["pt"]  # the Auto classes checked_pipeline picks the model's head from, each with its mapping
    assert heads and all(hasattr(lib, a.__name__) and hasattr(a, "_model_mapping") for a in heads), heads
    served = declared_heads(targeted["impl"])
    assert bool(served) if DECLARES_HEADS[task] else served is None, (task, served)


@pytest.mark.network
def test_the_removed_pipelines_have_auto_class_stubs():
    lib = importlib.import_module("transformers")
    for task in ("question-answering", "summarization", "text2text-generation"):
        with pytest.raises(KeyError):
            lib.pipelines.check_task(task)
        assert "pipeline_task" not in CAT.tasks[task].ray and CAT.tasks[task].ray["stub"] in {"qa", "seq2seq"}
    assert "pipeline_task" not in CAT.tasks["image-to-text"].ray and CAT.tasks["image-to-text"].ray["stub"] == "caption"


@pytest.mark.network
def test_every_auto_class_the_stubs_load_exists():
    lib = importlib.import_module("transformers")
    assert [a for a in AUTO_CLASSES if not hasattr(lib, a)] == []


@pytest.mark.network
def test_the_binary_examples_decode_with_the_stubs_libraries():
    """image.png and audio.wav are written by hand-rolled code (Task 7 Step 8): the libraries the stubs decode with
    read them as the 32x32 picture and the 1 s tone they are."""
    import io

    image = importlib.import_module("PIL.Image").open(io.BytesIO(CAT.example("image.png")))
    assert image.size == (32, 32) and image.mode == "RGB" and image.getpixel((16, 16)) == (200, 30, 30)
    samples, rate = importlib.import_module("soundfile").read(io.BytesIO(CAT.example("audio.wav")))
    assert rate == 16000 and len(samples) == 16000 and 0.2 < max(samples) < 0.3
