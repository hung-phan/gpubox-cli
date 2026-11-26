import itertools

from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id

from gpubox import ids


def test_slugify_follows_the_interfaces_rule():
    assert ids.slugify("GLiNER2 base v1!!") == "gliner2-base-v1"
    assert ids.slugify("a" * 30) == "a" * 24
    assert ids.slugify("x" * 23 + "-yz") == "x" * 23  # the cut leaves a trailing dash, which is stripped
    assert ids.slugify("!!!") == "app"


def test_new_id_format_and_length():
    dep = ids.new_id("gliner2-base-v1")
    assert ids.is_id(dep) and dep.startswith("gliner2-base-v1-") and len(dep) <= 31
    assert len(ids.new_id("z" * 40)) == 31
    assert not ids.is_id("Not-An-Id") and not ids.is_id("gliner2-3fa9c")
    assert not ids.is_id(dep + "\n")  # `$` alone lets a trailing newline through


def test_names_stay_under_sagemaker_limits():
    dep = ids.new_id("z" * 40)
    req = {"ModelName": "m", "PrimaryContainer": {"Image": "i"}}
    assert ids.endpoint_name(dep) == f"gpubox-{dep}"
    assert ids.model_name(dep, req) == f"gpubox-{dep}-{ids.hash8(req)}"
    assert len(ids.model_name(dep, req)) == 47


def test_hash8_ignores_key_order():
    assert ids.hash8({"a": 1, "b": [1, 2]}) == ids.hash8({"b": [1, 2], "a": 1})
    assert ids.hash8({"a": 1}) != ids.hash8({"a": 2})
    assert len(ids.content_hash({"a": 1})) == 64


def test_tags():
    assert ids.aws_tags("gliner2-base-v1", "gliner2-base-v1-3fa9c2") == [
        {"Key": "gpubox:app", "Value": "gliner2-base-v1"},
        {"Key": "gpubox:deployment", "Value": "gliner2-base-v1-3fa9c2"},
        {"Key": "gpubox:version", "Value": "0.1.0"},
    ]


def test_model_id_helpers():
    assert ids.MODEL_ID_RE.match("fastino/gliner2-base-v1") and not ids.MODEL_ID_RE.match("gliner2")
    assert ids.app_dir_name("fastino/gliner2-base-v1") == "fastino--gliner2-base-v1"
    assert ids.app_name("fastino/gliner2-base-v1") == "gliner2-base-v1"


def test_model_id_regex_follows_hub_rules():
    assert not ids.MODEL_ID_RE.match("org/bad..name") and not ids.MODEL_ID_RE.match("org/a--b")


def test_model_id_regex_refuses_a_trailing_newline():
    assert ids.MODEL_ID_RE.match("org/name") and not ids.MODEL_ID_RE.match("org/name\n")


# Parts that sit on each edge of the Hub client's repo-id rules (huggingface_hub.utils.validate_repo_id): the first and
# last character, the 96-character cap, `--`, `..` and `.git`, and characters outside its ASCII set.
EDGE_PARTS = (
    *("a", "A", "0", "_", "-", ".", "a-", "-a", "a.", ".a", "_a", "a_", "a-b", "a.b", "a_b", "a--b", "a..b"),
    *("a.-b", "a-.b", "a.git", "a.gitx", "git", "a" * 96, "a" * 97, "a" * 95 + "-", "a" * 95 + "_"),
    *("café", "a b", "a\n", "a/b", ""),
)


def _hub_accepts(repo_id: str) -> bool:
    try:
        validate_repo_id(repo_id)
    except HFValidationError:
        return False
    return True


def test_model_id_regex_accepts_exactly_the_org_name_ids_the_hub_client_accepts():
    """Every org/name pair of edge parts: MODEL_ID_RE matches it if and only if the Hub client's own validator takes
    it, so an ID init or gpubox.toml accepts can't fail later inside the Hub client (an ID ending in `.` once did)."""
    differ = [
        (repo_id, hub)
        for org, name in itertools.product(EDGE_PARTS, repeat=2)
        if (hub := _hub_accepts(repo_id := f"{org}/{name}")) != bool(ids.MODEL_ID_RE.match(repo_id))
    ]
    assert differ == []


def test_model_id_regex_still_needs_the_org():
    """The Hub client also takes a bare name (`gpt2`); gpubox needs org/name, as before."""
    assert _hub_accepts("gliner2") and not ids.MODEL_ID_RE.match("gliner2")


def test_two_bedrock_versions_get_different_app_folders():
    """Audit 5: slugify cuts at 24 characters, so these two shared one folder; the folder keeps the whole ID."""
    a, b = "anthropic.claude-sonnet-4-20250514-v1:0", "anthropic.claude-sonnet-4-5-20250929-v1:0"
    assert ids.slugify(a) == ids.slugify(b)
    assert ids.bedrock_dir_name(a) == "anthropic.claude-sonnet-4-20250514-v1-0" != ids.bedrock_dir_name(b)
