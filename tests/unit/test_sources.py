"""ship.sources: a model folder or an S3 prefix read as a Hub repo is (detection from the files, the content digest,
the refusals), and what the plan says of it. Real files on disk; the S3 paths' AWS calls run in the aws tier
(tests/integration/aws/test_t2_local_weights.py)."""

import dataclasses
import json

import pytest
from botocore.exceptions import ClientError

from gpubox.card.lines import EngineCard
from gpubox.config import load_app_bytes
from gpubox.contracts.select import select
from gpubox.detect import detect
from gpubox.detect.rules import choose_task
from gpubox.errors import GpuboxError
from gpubox.ship import sources
from gpubox.ship.sources import LocalSource, S3Source, digest, is_source, model_name, source_of
from gpubox.targets.sagemaker import session_policy
from tests.harness.helpers import model_folder

CHAT = {"architectures": ["TinyForCausalLM"], "model_type": "tiny", "torch_dtype": "bfloat16"}


def test_a_folder_is_detected_from_its_files_as_a_hub_repo_is(tmp_path):
    root = model_folder(tmp_path / "My Model!")
    (root / ".cache").mkdir()
    (root / ".cache" / "x.json").write_text("{}")  # a Hub download's own metadata: never the model's
    found = detect("", source=LocalSource(root))
    m = found.meta
    assert (m.repo, m.source, m.library_name, m.pipeline_tag) == (
        "local/My-Model",
        str(root),
        "sentence-transformers",
        None,
    )
    assert ".cache/x.json" not in dict(m.files) and "model.safetensors" in dict(m.files)
    assert all(o.startswith("sha256:") for _, o in m.oids) and len(m.sha) == 40
    assert choose_task(m, found.files).task == "embeddings"
    assert found.accelerator == "cpu"


def test_the_digest_moves_with_a_file_and_only_then(tmp_path):
    root = model_folder(tmp_path / "m")
    first = LocalSource(root).meta().sha
    assert LocalSource(root).meta().sha == first
    (root / "notes.md").write_text("a doc gpubox never stages")
    assert LocalSource(root).meta().sha == first
    (root / "tokenizer.json").write_text('{"changed": 1}')
    assert LocalSource(root).meta().sha != first
    assert digest({"a": "sha256:1"}) == digest({"a": "sha256:1"}) != digest({"a": "sha256:2"})


def test_the_architecture_head_or_the_card_names_the_task(tmp_path):
    root = model_folder(tmp_path / "chat", config=CHAT, encoder=False)
    assert LocalSource(root).meta().pipeline_tag == "text-generation"
    card = "---\npipeline_tag: text-classification\nlicense: mit\ntags: [mine, 3]\n---\n# My model\n"
    m = LocalSource(model_folder(tmp_path / "carded", encoder=False, card=card)).meta()
    assert (m.pipeline_tag, m.licence, m.tags, m.library_name) == ("text-classification", "mit", ("mine",), None)
    bad = LocalSource(model_folder(tmp_path / "bad", encoder=False, card="---\n: : no\n---\n")).meta()
    assert bad.pipeline_tag is None and bad.licence == ""
    plain = LocalSource(model_folder(tmp_path / "plain", encoder=False, card="# no front matter")).meta()
    assert plain.pipeline_tag is None


def test_a_folder_that_is_no_model_is_refused_with_a_fix(tmp_path):
    with pytest.raises(GpuboxError) as e:
        LocalSource(tmp_path / "missing").meta()
    assert e.value.code == "not-a-model" and "save_pretrained" in e.value.fix
    (tmp_path / "empty").mkdir()
    with pytest.raises(GpuboxError, match="holds no files"):
        LocalSource(tmp_path / "empty").meta()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "notes.txt").write_text("hi")
    with pytest.raises(GpuboxError, match=r"no config\.json and no weight file"):
        LocalSource(tmp_path / "docs").meta()
    weights_only = tmp_path / "w"
    weights_only.mkdir()
    (weights_only / "model.safetensors").write_bytes(b"x")
    assert LocalSource(weights_only).meta().files == (("model.safetensors", 1),)


def test_a_folders_own_code_is_refused_without_the_trust_flag(tmp_path):
    cfg = {**CHAT, "auto_map": {"AutoModelForCausalLM": "modeling_tiny.TinyForCausalLM"}}
    root = model_folder(tmp_path / "code", config=cfg, encoder=False)
    (root / "modeling_tiny.py").write_text("x = 1\n")
    found = detect("", source=LocalSource(root))
    choice = choose_task(found.meta, found.files)
    assert choice.task == "completion"
    with pytest.raises(GpuboxError) as e:
        select(found.meta, found.files, choice=choice, instance_type="ml.g6.xlarge")
    assert e.value.code == "remote-code", e.value.cause


def test_a_link_to_a_file_counts_and_a_read_past_the_cap_is_refused(tmp_path):
    root = model_folder(tmp_path / "m")
    (root / "tok.json").symlink_to(root / "tokenizer.json")  # a Hub cache snapshot is links
    src = LocalSource(root)
    assert "tok.json" in dict(src.meta().files)
    (root / "config.json").write_bytes(b" " * (8 * 2**20 + 1))
    with pytest.raises(GpuboxError, match="byte cap"):
        src.read_file("config.json")
    with pytest.raises(GpuboxError, match="not a regular file"):
        src.read_file("1_Pooling")


def test_names_uris_and_which_init_argument_is_a_source(tmp_path, monkeypatch):
    assert model_name("local", "My  Model..v2--x") == "local/My-Model.v2-x"
    assert model_name("s3", "...") == "s3/model"
    s = S3Source.parse("s3://my-bucket/models/m1")
    assert (s.bucket, s.prefix, s.uri) == ("my-bucket", "models/m1/", "s3://my-bucket/models/m1/")
    assert S3Source.parse("s3://my-bucket").prefix == ""
    with pytest.raises(GpuboxError, match="not an S3 URI"):
        S3Source.parse("s3://my-bucket/a*")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plain").mkdir()
    assert [is_source(x) for x in ("s3://b/p", "./m", "/abs", "org/name", "plain", "", None)] == [
        True,
        True,
        True,
        False,
        True,
        False,
        False,
    ]
    assert isinstance(source_of("s3://my-bucket/p"), S3Source)
    assert source_of("m", base=tmp_path) == LocalSource(tmp_path / "m")
    assert source_of(str(tmp_path / "m")) == LocalSource(tmp_path / "m")


def _client_error(code: str) -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": "arn:aws:iam::123456789012:role/x said no"}}, "ListObjectsV2"
    )


def test_an_s3_failure_names_its_fix(tmp_path):
    s = S3Source.parse("s3://my-bucket/m", region="us-west-2")
    denied = s.error(_client_error("AccessDenied"), "list")
    assert denied.code == "source-unreadable" and "bucket policy of my-bucket" in denied.fix
    assert "role/gpubox-us-west-2" in denied.fix and "arn:aws:s3:::my-bucket/m/*" in denied.fix
    assert 'role/gpubox"' in S3Source.parse("s3://my-bucket", region="us-east-1").error(_client_error("403"), "x").fix
    assert "<operator role>" in S3Source.parse("s3://my-bucket").error(_client_error("403"), "x").fix
    assert s.error(_client_error("NoSuchBucket"), "list").code == "source-not-found"
    changed = s.error(_client_error("PreconditionFailed"), "copy from", cls="ship")
    assert (changed.cls, changed.code) == ("ship", "source-changed")
    other = s.error(_client_error("SlowDown"), "list")
    assert other.code == "source-unreadable" and "123456789012" not in other.cause


def test_an_s3_copy_refuses_a_plan_without_its_etag_pin():
    with pytest.raises(GpuboxError, match="no ETag pin"):
        S3Source.parse("s3://my-bucket/m").put(None, "dest", "weights/x/", ["a"], {"a": "sha256:1"}, {})
    assert S3Source.parse("s3://my-bucket/m").put(None, "dest", "weights/x/", [], {}, {}) == 0


def test_the_plan_says_where_the_weights_come_from_and_what_staging_bills():
    doc: dict = {"revision": "ab" * 20, "weights_source": {"where": "/home/me/my-model", "bytes": 1_300_000_000}}
    (line,) = EngineCard.of(doc).source_lines()
    assert line.startswith("weights:  local /home/me/my-model, 1.3 GB, digest abababababab: staging uploads it")
    doc["weights_source"]["left_out"] = 3  # first-user trial 12: onnx/ and pytorch_model.bin left out, unsaid
    (line,) = EngineCard.of(doc).source_lines()
    assert line.startswith("weights:  local /home/me/my-model, 1.3 GB, 3 files in it not staged, digest ababab")
    doc["weights_source"]["left_out"] = 1
    assert ", 1 file in it not staged, " in EngineCard.of(doc).source_lines()[0]
    doc["weights_source"] = {"where": "s3://b/m/", "bytes": 5_000_000}
    (line,) = EngineCard.of(doc).source_lines()
    assert "s3://b/m/, 5.0 MB" in line and "nothing through this machine" in line and "gpubox down" in line
    assert EngineCard.of({}).source_lines() == []
    key = "arn:aws:kms:us-west-2:123456789012:key/k1"
    doc |= {"region": "us-east-1", "weights_source": {"where": "s3://b/m/", "bytes": 5_000_000, "region": "us-west-2"}}
    (line,) = EngineCard.of(doc).source_lines()
    assert "the inter-region transfer of its 5.0 MB from us-west-2 to us-east-1 (a cross-region copy)" in line
    assert "any transfer from another region" not in line and "KMS" not in line
    doc["weights_source"]["keys"] = [key]
    (line,) = EngineCard.of(doc).source_lines()
    assert line.endswith(
        f"; the apply's session may decrypt with its KMS key {key} only (KMS bills each decrypt request)"
    )


def test_the_request_carries_an_s3_sources_region_and_keys_only_when_it_has_them():
    from gpubox.detect.hub import HubMeta

    meta = HubMeta("s3/m", "a" * 40, None, None, (), (), False, source="s3://b/m/")
    assert sources.request_fields(meta) == {"Source": "s3://b/m/", "SourceFiles": 0}
    assert sources.request_fields(HubMeta("x/y", "a" * 40, None, None, (), (), False)) == {}
    both = sources.request_fields(
        dataclasses.replace(meta, source_region="us-west-2", source_keys=("k",), files=(("a", 1), ("b", 2)))
    )
    assert both == {"Source": "s3://b/m/", "SourceFiles": 2, "SourceRegion": "us-west-2", "SourceKeys": ["k"]}


def test_a_key_the_operator_role_cant_use_names_the_key_policy_statement():
    key = "arn:aws:kms:us-west-2:123456789012:key/k1"
    fix = sources.key_fix(key, "us-west-2")
    assert f"key policy of {key}" in fix and '"Action": "kms:Decrypt"' in fix and "role/gpubox-us-west-2" in fix
    assert "<operator role>" in sources.key_fix(key, "")
    assert sources.KMS_KEY_ARN.match(key) and not sources.KMS_KEY_ARN.match("arn:aws:kms:us-west-2:1:key/*")


def test_the_operator_session_may_read_an_s3_source_and_nothing_wider():
    doc = json.loads(session_policy.build("app-1a2b3c", bucket="gb", account="1", region="us-east-1", source="b/m/"))
    assert {"Effect": "Allow", "Action": "s3:GetObject", "Resource": "arn:aws:s3:::b/m/*"} in doc["Statement"]
    assert not any("kms:" in str(s) for s in doc["Statement"])
    keyed = json.loads(
        session_policy.build(
            "app-1a2b3c", bucket="gb", account="1", region="us-east-1", source="b/m/", source_keys=("k",)
        )
    )
    assert keyed["Statement"][-1] == {"Effect": "Allow", "Action": "kms:Decrypt", "Resource": ["k"]}
    plain = json.loads(session_policy.build("app-1a2b3c", bucket="gb", account="1", region="us-east-1"))
    assert not any("arn:aws:s3:::b/" in str(s) for s in plain["Statement"])


@pytest.mark.parametrize(
    ("extra", "why"),
    [
        ('target = "bedrock"\nmodel = "anthropic.x"', "source"),
        ('source = "s3://b/a*"', "not an S3 URI"),
        ('model = ""', "holds the files of `model`"),
    ],
)
def test_gpubox_toml_refuses_a_source_where_it_cant_go(tmp_path, extra, why):
    lines = {"v": "3", "deployment": '"app-1a2b3c"', "app": '"app"', "model": '"local/m"', "revision": '""'}
    lines |= {"target": '"sagemaker"', "source": '"../m"'}
    for line in extra.splitlines():
        k, _, v = line.partition(" = ")
        lines[k] = v
    text = "".join(f"{k} = {v}\n" for k, v in lines.items())
    with pytest.raises(GpuboxError, match=why) as e:
        load_app_bytes(text.encode(), tmp_path / "gpubox.toml")
    assert e.value.code == "bad-config"


def test_hidden_names_and_check_model():
    assert sources.hidden(".git/config") and sources.hidden("a/.cache/b") and not sources.hidden("a/b.json")
    sources.check_model("x", [("config.json", 2)])


def test_an_s3_read_or_copy_with_no_credentials_is_a_gpubox_error(tmp_path, monkeypatch):
    """A real S3 client with no credentials (the unit tier is offline): botocore refuses before any request."""
    import boto3

    for name, var in (("c", "AWS_CONFIG_FILE"), ("k", "AWS_SHARED_CREDENTIALS_FILE")):
        (tmp_path / name).write_text("")
        monkeypatch.setenv(var, str(tmp_path / name))
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    client = boto3.Session(region_name="us-east-1").client("s3")
    s = S3Source.parse("s3://my-bucket/m", s3=client)
    with pytest.raises(GpuboxError) as e:
        s.read_file("config.json")
    assert e.value.code == "source-unreadable"
    for read in (s.meta, s.bucket_region, lambda: s.keys(["a"], {"a": 1})):
        with pytest.raises(GpuboxError) as e:
            read()
        assert e.value.code == "source-unreadable"
    with pytest.raises(GpuboxError) as e:
        s.put(client, "dest", "weights/x/", ["a"], {"a": "s3-etag:abc"}, {"a": 1})
    assert (e.value.cls, e.value.code) == ("ship", "source-unreadable")


def test_the_plan_counts_the_sources_files_the_deploy_leaves_out():
    """First-user trial 12: a folder's onnx/ and pytorch_model.bin weren't staged and the plan didn't say so."""
    from gpubox import plan
    from gpubox.config import AppConfig, TargetName
    from gpubox.targets.base import TargetPlan

    app = AppConfig(
        deployment="my-model-a1b2c3", app="my-model", model="/m", revision="", template="", target=TargetName.SAGEMAKER
    )

    def source(files: list[str], listed: int) -> dict | None:
        req = {"Source": "/m", "SourceFiles": listed, "Files": files, "Sizes": dict.fromkeys(files, 10)}
        tp = TargetPlan(
            target_fields={},
            requests=[{"kind": "weights", "name": "s3://b/w/", "action": "create", "request": req}],
            instance_type=None,
            price_per_hour="unknown",
            idle_tail="unknown",
        )
        return plan.build_plan(command="deploy", app=app, revision_sha="", tp=tp).get("weights_source")

    assert source(["config.json", "model.safetensors"], 5) == {"where": "/m", "bytes": 20, "left_out": 3}
    assert source(["config.json", "model.safetensors"], 2) == {"where": "/m", "bytes": 20}
