"""[weights.<name>] (2026-11-04 spec, part C): several repos' weights in one custom Ray app. gpubox.toml's tables, the
staging and the one prefix's render (a deployment without them keeps every byte), the card, EKS's fetches in both
ship modes and their lint, the runtime's weights_of and its async handlers, and init's --weights rules. Pure."""

import asyncio
import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from gpubox.card import view as card_view
from gpubox.config import AppConfig, EksConfig, TargetName, WeightsConfig, dump_app, load_app_bytes, upgrade
from gpubox.contracts import catalog, select as selecting
from gpubox.detect import Detection
from gpubox.detect.configs import RepoFiles
from gpubox.detect.hub import HubMeta
from gpubox.engines import images
from gpubox.errors import GpuboxError, UsageError
from gpubox.ship import bundle as bundles, leases, model_dir
from gpubox.targets.base import PlanContext
from gpubox.targets.eks import (
    logs as eks_logs,
    preflight,
    rayservice as eks_rayservice,
    render as eks_render,
    ship as eks_ship,
)
from gpubox.targets.eks.plan import deploy as deploy_plan
from gpubox.targets.prepare import DeployPrepared, extras_of, prepare
from gpubox.targets.sagemaker import bootstrap, render
from gpubox.targets.sagemaker.plan_warnings import staged_bytes
from gpubox.templates.render import render_app
from tests.harness.stand_in import shared_inputs

P = Path("/apps/x/gpubox.toml")
SHA, SHA2 = "1" * 40, "2" * 40
HEAD = 'v = 3\ndeployment = "my-app-0a1b2c"\napp = "my-app"\nmodel = ""\nrevision = ""\ntask = "custom"\n'
TABLES = f'[weights.embed]\nmodel = "org/embed"\nrevision = "{SHA}"\n[weights.rank-2]\nmodel = "org/rank"\n'
EMBED = render.Extra(
    "embed",
    "org/embed",
    SHA,
    (("config.json", 10), ("model.safetensors", 1000)),
    (("config.json", "git-blob:" + "3" * 40), ("model.safetensors", "sha256:" + "4" * 64)),
)
RANK = render.Extra(
    "rank", "org/rank", SHA2, (("model.safetensors", 500),), (("model.safetensors", "sha256:" + "5" * 64),), gated=True
)


def load(text: str):
    return load_app_bytes(text.encode(), P)


def refused(text: str) -> str:
    with pytest.raises(GpuboxError) as e:
        load(text)
    assert e.value.code == "bad-config"
    return e.value.cause


# ---- gpubox.toml ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["sagemaker", "eks"])
def test_weights_tables_load_and_round_trip(target):
    eks = '[eks]\ncontext = "c"\nnamespace = "n"\n' if target == "eks" else ""
    cfg = load(HEAD + f'target = "{target}"\n' + eks + TABLES + 'model_files = ["*.safetensors", "config.json"]\n')
    assert cfg.weights == {
        "embed": WeightsConfig("org/embed", SHA),
        "rank-2": WeightsConfig("org/rank", "", ("*.safetensors", "config.json")),
    }
    assert load(dump_app(cfg)) == cfg
    assert "weights" not in dump_app(load(HEAD + 'target = "sagemaker"\n'))  # none: the file as it was


@pytest.mark.parametrize(
    ("text", "says"),
    [
        (
            HEAD.replace('task = "custom"\n', 'task = "text-classification"\n') + 'target = "sagemaker"\n' + TABLES,
            'task = "custom"',
        ),
        (HEAD + 'target = "sagemaker"\nimage = "x"\n' + TABLES, "`image`"),
        (HEAD + 'target = "sagemaker"\nengine = "tei"\n' + TABLES, "other engine"),
        (HEAD + 'target = "sagemaker"\n[weights]\n', "1 to 8 tables"),
        (
            HEAD + 'target = "sagemaker"\n' + "".join(f'[weights.w{i}]\nmodel = "o/m{i}"\n' for i in range(9)),
            "1 to 8 tables",
        ),
        (HEAD + 'target = "sagemaker"\n[weights.Embed]\nmodel = "o/m"\n', "lowercase letters"),
        (HEAD + 'target = "sagemaker"\n[weights.' + "a" * 32 + ']\nmodel = "o/m"\n', "1 to 31"),
        (HEAD + 'target = "sagemaker"\nweights = { e = 1 }\n', "a table with `model`"),
        (HEAD + 'target = "sagemaker"\n[weights.e]\nmodel = "o/m"\nrepo = "x"\n', "unknown keys"),
        (HEAD + 'target = "sagemaker"\n[weights.e]\nmodel = "nope"\n', "Hugging Face model ID"),
        (HEAD + 'target = "sagemaker"\n[weights.e]\nmodel = "o/m"\nrevision = "main"\n', "40-character commit sha"),
        (
            HEAD.replace('model = ""', 'model = "o/m"') + 'target = "sagemaker"\n[weights.e]\nmodel = "o/m"\n',
            "names already",
        ),
        (HEAD + 'target = "sagemaker"\n[weights.e]\nmodel = "o/m"\n[weights.f]\nmodel = "o/m"\n', "names already"),
        (HEAD + 'target = "sagemaker"\n[weights.e]\nmodel = "o/m"\nmodel_files = []\n', "relative globs"),
    ],
)
def test_weights_tables_are_refused_outside_their_rules(text, says):
    assert says in refused(text)


def test_weights_are_v3_and_not_for_bedrock_or_training():
    v2 = HEAD.replace("v = 3", "v = 2") + 'target = "sagemaker"\n' + TABLES
    assert "need v = 3" in refused(v2)
    assert upgrade(v2.encode(), P)[1].weights["embed"].model == "org/embed"  # --upgrade carries them
    bedrock = 'v = 3\ndeployment = "b-0a1b2c"\napp = "b"\nmodel = "anthropic.x"\nrevision = ""\ntask = "chat"\n'
    assert "`weights` is for endpoints" in refused(bedrock + 'target = "bedrock"\n' + TABLES)
    train = HEAD.replace('task = "custom"\n', "") + 'target = "sagemaker-training"\n[train]\n' + TABLES
    assert "`weights` is for deployments" in refused(train)


# ---- the SageMaker render: staging, the one prefix, the env -----------------------------------------------------


def one_prefix_inputs(**kw) -> render.Inputs:
    return shared_inputs(
        "hero-0a1b2c",
        engine=images.for_instance("ml.c6i.xlarge", "ray"),
        one_prefix=model_dir.ModelDirSpec("a" * 64, None, "weights/x/", {}).digest(),
        **kw,
    )


def test_each_repo_is_staged_on_its_own_and_copied_under_the_one_prefix():
    reqs = render.deploy_requests(one_prefix_inputs(extras=(EMBED, RANK)))
    blobs = [r for r in reqs if r["kind"] in leases.BLOB_KINDS]
    assert [r["kind"] for r in blobs] == ["weights", "weights", "weights", "model-dir"]
    embed = blobs[1]["request"]
    assert embed["Prefix"] == f"weights/org--embed/{SHA}/" and embed["Repo"] == "org/embed"
    assert (embed["Revision"], embed["Name"], embed["Files"]) == (SHA, "embed", ["config.json", "model.safetensors"])
    assert embed["Sizes"] == {"config.json": 10, "model.safetensors": 1000} and len(embed["Oids"]) == 2
    assert embed["Lease"] == leases.lease_key(embed["Prefix"], "hero-0a1b2c")  # its own lease
    assert blobs[2]["request"]["Lease"] != embed["Lease"]
    assert blobs[3]["request"]["Extras"] == [
        {"Name": "embed", "Weights": embed["Prefix"], "Files": ["config.json", "model.safetensors"]},
        {"Name": "rank", "Weights": f"weights/org--rank/{SHA2}/", "Files": ["model.safetensors"]},
    ]
    env = next(r for r in reqs if r["kind"] == "model")["request"]["PrimaryContainer"]["Environment"]
    assert json.loads(env["GPUBOX_WEIGHTS_OF"]) == {
        "embed": "/opt/ml/model/gpubox-extra/embed",
        "rank": "/opt/ml/model/gpubox-extra/rank",
    }
    render.lint(reqs)
    render.validate(reqs)


def test_a_render_without_extras_is_unchanged_and_one_without_the_one_prefix_refuses_them():
    plain = render.deploy_requests(one_prefix_inputs())
    assert plain == render.deploy_requests(one_prefix_inputs(extras=()))
    assert "Extras" not in next(r for r in plain if r["kind"] == "model-dir")["request"]
    assert all("GPUBOX_WEIGHTS_OF" not in json.dumps(r) for r in plain)
    with pytest.raises(ValueError, match="one prefix"):
        render.deploy_requests(
            shared_inputs("hero-0a1b2c", engine=images.for_instance("ml.c6i.xlarge", "ray"), extras=(EMBED,))
        )


def test_the_digest_covers_the_extras_only_when_there_are_any():
    base = model_dir.ModelDirSpec("a" * 64, None, "weights/o--n/" + "0" * 40 + "/", {"m": "1"}).digest()
    assert (
        model_dir.ModelDirSpec("a" * 64, None, "weights/o--n/" + "0" * 40 + "/", {"m": "1"}, extras=None).digest()
        == base
    )
    one = model_dir.ModelDirSpec(
        "a" * 64,
        None,
        "weights/o--n/" + "0" * 40 + "/",
        {"m": "1"},
        extras={"embed": {"weights": EMBED.prefix, "oids": dict(EMBED.oids)}},
    ).digest()
    assert one != base
    other = model_dir.ModelDirSpec(
        "a" * 64,
        None,
        "weights/o--n/" + "0" * 40 + "/",
        {"m": "1"},
        extras={"embed": {"weights": EMBED.prefix, "oids": {"x": "y"}}},
    ).digest()
    assert other not in {base, one}
    with pytest.raises(GpuboxError, match="gpubox-extra"):
        model_dir.check_files(("deployment.py", "gpubox-extra/x"))


def test_the_card_lists_every_repos_files_and_sums_their_bytes():
    reqs = render.deploy_requests(
        one_prefix_inputs(extras=(EMBED,), weights_sizes=(("config.json", 1), ("model.safetensors", 2)))
    )
    view = plan_view(reqs)
    assert view["weights_files"]["all"] == [
        "config.json",
        "model.safetensors",
        "embed/config.json",
        "embed/model.safetensors",
    ]
    assert view["weights_bytes"] == 1 + 2 + 10 + 1000
    assert staged_bytes(reqs) == 1013 and staged_bytes(reqs, "create") == 1013 and staged_bytes(reqs, "none") == 0
    # a blank app's (no model of its own): the extras alone, and no model_files view
    blank = render.deploy_requests(dataclasses.replace(one_prefix_inputs(extras=(EMBED,)), model="", weights_files=()))
    assert plan_view(blank)["weights_files"]["all"] == ["embed/config.json", "embed/model.safetensors"]
    assert plan_view(blank)["weights_chosen"] is None


def plan_view(reqs: list[dict]) -> dict:
    """plan's code view of the requests, as the card and the ui read it."""
    return card_view._code({}, reqs, None)


# ---- plan's reads ----------------------------------------------------------------------------------------------


def meta(repo: str, sha: str, **kw) -> HubMeta:
    return HubMeta(
        repo,
        sha,
        None,
        None,
        (),
        (),
        False,
        files=(("config.json", 10), ("model.safetensors", 1000), ("modeling.py", 5), ("README.md", 3)),
        oids=(
            ("config.json", "git-blob:" + "3" * 40),
            ("model.safetensors", "sha256:" + "4" * 64),
            ("modeling.py", "git-blob:" + "6" * 40),
        ),
        **kw,
    )


CFG = AppConfig(
    "my-app-0a1b2c",
    "my-app",
    "",
    "",
    "",
    TargetName.SAGEMAKER,
    task="custom",
    v=3,
    weights={"embed": WeightsConfig("org/embed", SHA), "rank": WeightsConfig("org/rank", SHA2, ("*.safetensors",))},
)


def ctx(cfg: AppConfig = CFG, **extras: Detection) -> PlanContext:
    from gpubox.config import UserConfig

    return PlanContext("deploy", cfg, UserConfig(), None, None, extras=extras)


def test_each_repo_is_selected_as_a_ray_apps_model_is_and_a_skipped_read_is_refused():
    found = {
        "embed": Detection(meta("org/embed", SHA), None, "cpu"),
        "rank": Detection(meta("org/rank", SHA2, private=True), None, "cpu"),
    }
    embed, rank = extras_of(ctx(**found))
    assert (embed.name, embed.repo, embed.sha, embed.gated) == ("embed", "org/embed", SHA, False)
    assert [f for f, _ in embed.files] == ["config.json", "model.safetensors", "modeling.py"]  # its code too
    assert [f for f, _ in embed.oids] == ["config.json", "model.safetensors", "modeling.py"]
    assert [f for f, _ in rank.files] == ["model.safetensors"] and rank.gated  # its own globs; private
    assert rank.prefix.startswith(f"weights/org--rank/{SHA2}-files-")
    with pytest.raises(GpuboxError) as e:
        prepare(ctx(embed=found["embed"]))
    assert e.value.code == "no-detection" and "[weights]" in e.value.cause


# ---- EKS: a fetch per repo in both modes, the same env, and the lint ---------------------------------------------

DEP, NS, IMAGE = "app-a1b2c3", "team-a", images.engine("ray-cpu").uri
ECFG = AppConfig(DEP, "app", "", "", "custom", TargetName.EKS, eks=EksConfig("ctx", NS), v=3)
BUCKET, REGION = "gpubox-000000000000-us-east-1", "us-east-1"
S3 = {"bucket": BUCKET, "prefix": f"bundles/eks/{DEP}/{'d' * 64}/", "weights": None, "region": REGION, "deps": False}


def worker(m: list[dict]) -> dict:
    return m[-1]["spec"]["rayClusterConfig"]["workerGroupSpecs"][0]["template"]["spec"]


def manifests(tmp_path, *, s3=None, fetch=None, extras=(EMBED, RANK), cfg=ECFG) -> list[dict]:
    render_app(tmp_path)
    return eks_render.manifests(
        cfg, image=IMAGE, bundle=bundles.build(tmp_path / "app"), env={}, fetch=fetch, s3=s3, extras=extras
    )


def lint(m: list[dict], s3: bool = False) -> None:
    eks_render.lint(m, DEP, NS, None, (BUCKET, REGION) if s3 else None)


def test_configmap_mode_fetches_each_repo_at_its_sha_into_its_own_folder(tmp_path):
    m = manifests(tmp_path, fetch={"revision": SHA2, "files": ["config.json"]})
    spec = worker(m)
    inits = spec["initContainers"]
    assert [c["name"] for c in inits] == ["gpubox-weights", "gpubox-extra-embed", "gpubox-extra-rank"]
    cmd = inits[1]["command"]
    assert cmd == [
        "hf",
        "download",
        "--revision",
        SHA,
        "--local-dir",
        "/gpubox/extra/embed",
        "--",
        "org/embed",
        "config.json",
        "model.safetensors",
    ]
    assert {"name": "extra", "mountPath": "/gpubox/extra"} in inits[1]["volumeMounts"]
    assert {"name": "extra", "mountPath": "/gpubox/extra", "readOnly": True} in spec["containers"][0]["volumeMounts"]
    assert {"name": "extra", "emptyDir": {}} in spec["volumes"]
    env = yaml.safe_load(m[-1]["spec"]["serveConfigV2"])["applications"][0]["runtime_env"]["env_vars"]
    assert json.loads(env["GPUBOX_WEIGHTS_OF"]) == {"embed": "/gpubox/extra/embed", "rank": "/gpubox/extra/rank"}
    lint(m)
    # a blank app's extras alone, the env offline as a model's
    blank = manifests(tmp_path / "b")
    assert [c["name"] for c in worker(blank)["initContainers"]] == ["gpubox-extra-embed", "gpubox-extra-rank"]
    assert (
        yaml.safe_load(blank[-1]["spec"]["serveConfigV2"])["applications"][0]["runtime_env"]["env_vars"][
            "HF_HUB_OFFLINE"
        ]
        == "1"
    )
    lint(blank)


def test_s3_mode_copies_each_staged_repo_and_the_lint_holds_the_names_and_folders(tmp_path):
    m = manifests(tmp_path, s3=S3)
    inits = worker(m)["initContainers"]
    assert [c["name"] for c in inits] == ["gpubox-extra-embed", "gpubox-extra-rank"]
    assert inits[0]["command"][-2:] == [f"s3://{BUCKET}/{EMBED.prefix}", "/gpubox/extra/embed"]
    assert inits[0]["volumeMounts"] == [{"name": "extra", "mountPath": "/gpubox/extra"}]
    assert worker(m)["serviceAccountName"] == f"gpubox-{DEP}"
    lint(m, s3=True)
    tampered = json.loads(json.dumps(m))
    worker(tampered)["initContainers"][0]["command"][-1] = "/gpubox/extra/rank"
    with pytest.raises(GpuboxError, match="S3 mode's copies"):
        lint(tampered, s3=True)
    tampered = json.loads(json.dumps(m))
    worker(tampered)["initContainers"][0]["name"] = "gpubox-extra-../x"
    with pytest.raises(GpuboxError, match="S3 mode's copies"):
        lint(tampered, s3=True)
    cm = manifests(tmp_path / "c")
    worker(cm)["initContainers"][0]["command"][5] = "/gpubox/extra/other"
    with pytest.raises(GpuboxError, match="gpubox-extra-<name>"):
        lint(cm)


def test_a_render_without_extras_keeps_its_bytes(tmp_path):
    assert manifests(tmp_path, extras=(), fetch={"revision": SHA, "files": ["a"]}) == eks_render.manifests(
        ECFG, image=IMAGE, bundle=bundles.build(tmp_path / "app"), env={}, fetch={"revision": SHA, "files": ["a"]}
    )


def test_eks_s3_plans_stage_each_repo_and_the_card_and_role_name_them():
    p = DeployPrepared(
        selecting.Selection("custom", "ray", "cpu", "own code", "no model"),
        RepoFiles.EMPTY,
        Path(),
        {},
        None,
        [],
        1510,
        extras=(EMBED, RANK),
    )
    s3, reqs = eks_ship.s3_of(ECFG, p, None, BUCKET, REGION)
    assert [r["request"].get("Name") for r in reqs if r["kind"] == "weights"] == ["embed", "rank"]
    plain, _ = eks_ship.s3_of(ECFG, dataclasses.replace(p, extras=()), None, BUCKET, REGION)
    assert s3["prefix"] != plain["prefix"]  # the extras move the digest; none keep today's
    view = [
        r
        for r in deploy_plan.requests_for(manifests_for_view(), None, None, bundle=None, extras=(EMBED,))
        if r["kind"] == "weights"
    ]
    assert view[0]["request"] == {
        "Files": ["config.json", "model.safetensors"],
        "Sizes": dict(EMBED.files),
        "Name": "embed",
    }
    doc = bootstrap.eks_print("0" * 12, REGION, BUCKET, "c", NS, DEP, None, [f"weights/org--embed/{SHA}"])
    assert (
        doc["permissions_policy"]["Statement"][0]["Resource"][-1] == f"arn:aws:s3:::{BUCKET}/weights/org--embed/{SHA}*"
    )


def manifests_for_view() -> list[dict]:
    return [
        {
            "kind": "RayService",
            "metadata": {"name": f"gpubox-{DEP}", "annotations": {"gpubox/spec-sha256": "x", eks_render.CLUSTER: "y"}},
        }
    ]


def test_configmap_mode_refuses_a_gated_extra_and_a_failed_extra_fetch_is_named():
    p = DeployPrepared(
        selecting.Selection("custom", "ray", "cpu", "own code", "no model"),
        RepoFiles.EMPTY,
        Path(),
        {},
        None,
        [],
        0,
        extras=(EMBED, RANK),
    )
    with pytest.raises(GpuboxError) as e:
        preflight.refusals(ECFG, p, False)
    assert e.value.code == "gated-on-eks" and "org/rank" in e.value.cause
    preflight.refusals(ECFG, p, False, s3=True)
    failed = {"name": "gpubox-extra-embed", "state": {"terminated": {"exitCode": 1, "message": "404 not found"}}}
    pod = {
        "spec": {"initContainers": [{"name": "gpubox-extra-embed", "command": ["hf"]}]},
        "status": {"initContainerStatuses": [failed]},
    }
    err = eks_rayservice.pod_failure([pod])
    assert err is not None and err.code == "weights-fetch-failed"
    assert eks_logs.reads(pod) == [("gpubox-extra-embed", False)]


# ---- the runtime: weights_of, and an ingress that awaits off the model thread --------------------------------------


def test_weights_of_reads_the_env_and_names_what_it_has(monkeypatch):
    from gpubox.serve_runtime import weights_of

    monkeypatch.setenv("GPUBOX_WEIGHTS_OF", json.dumps({"embed": "/opt/ml/model/gpubox-extra/embed"}))
    assert weights_of("embed") == "/opt/ml/model/gpubox-extra/embed"
    with pytest.raises(KeyError, match="it has: embed"):
        weights_of("rank")
    monkeypatch.delenv("GPUBOX_WEIGHTS_OF")
    with pytest.raises(KeyError, match="it has: none"):
        weights_of("embed")


def test_an_async_handler_runs_on_the_event_loop_not_the_model_thread(tmp_path):
    import threading

    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from gpubox.serve_runtime.ingress import Runtime

    contract = catalog.load().contract("custom", "ray", deployment="dep-1a2b3c", extra_routes=("/embed",))
    (tmp_path / "contract.json").write_text(json.dumps(contract.to_dict()))
    seen = {}

    async def composed(model, call):
        await asyncio.sleep(0)
        seen["thread"] = threading.current_thread().name
        return {"model": model, "doc": call.doc}

    rt = Runtime.from_app(tmp_path, load=lambda _w: "m", handlers={"/embed": composed})
    try:
        c = TestClient(Starlette(routes=[Route("/{path:path}", rt.handle, methods=["POST"])]))
        assert c.post("/embed", json={"x": 1}).json() == {"model": "m", "doc": {"x": 1}}
        assert not seen["thread"].startswith("gpubox-model")
    finally:
        rt.close()


# ---- init --weights ------------------------------------------------------------------------------------------------


def test_init_weights_needs_a_custom_ray_app_and_names_each_repo_once():
    from gpubox.scaffold.initializers import init_weights

    assert init_weights([], target="sagemaker", task="text-classification", engine="tei", model="o/m") == {}
    for kw, says in (
        ({"task": "text-classification", "engine": "ray"}, "task custom"),
        ({"task": "custom", "engine": "ray", "target": "bedrock"}, "sagemaker or eks"),
    ):
        with pytest.raises(UsageError, match=says):
            init_weights(["e=o/e"], **{"target": "sagemaker", "model": "", **kw})
    for pairs, says in (
        (["E=o/e"], "NAME=org/repo"),
        (["e"], "NAME=org/repo"),
        (["e=o/m"], "once"),
        ([f"w{i}=o/m{i}" for i in range(9)], "at most 8"),
    ):
        with pytest.raises(UsageError, match=says):
            init_weights(pairs, target="sagemaker", task="custom", engine="ray", model="o/m")
