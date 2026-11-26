"""What a deploy plan reads and builds before it renders (target-neutral: SageMaker and EKS both use it): the
engine selection, the Ray bundle or own image, the staged weights and [weights] extras, the vendored deps and the
contract (DeployPrepared, prepare)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from gpubox import config, engines, instances, state
from gpubox.config import AppConfig, TargetName
from gpubox.contracts import catalog, select as selecting, sizing
from gpubox.detect import rules
from gpubox.detect.configs import RepoFiles, module_prefix
from gpubox.engines import images
from gpubox.errors import GpuboxError
from gpubox.escape import shown
from gpubox.invoke import MAX_BODY
from gpubox.invoke.defaults import for_app, smoke_request
from gpubox.serve_runtime import remote_code, routes
from gpubox.serve_runtime.contract import Contract, dumps as contract_dumps
from gpubox.ship import bundle as bundles, model_dir, vendor, weights
from gpubox.targets.sagemaker import (
    render,
)
from gpubox.templates.render import (
    RUNTIME_DIR,
    has_runtime_copy,
    runtime_too_old,
    runtime_warning,
    unwritten,
    uses_runtime,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gpubox.targets.base import PlanContext


EMBED_BYTES_PER_VALUE = 20  # an embedding's float as JSON, worst case (perf study 4.6: 12-20 B per value)


SPEECH_CPU_SECONDS = 60  # a seq2seq speech decoder on 2 vCPU: the most audio one request may carry (opinion)


REQUIREMENTS = PurePosixPath("app/code/requirements.txt")


def installs(where: Path) -> bool:
    """Whether the app dir's app/code/requirements.txt lists a package (final review S4): a line that isn't blank or
    a comment. One that lists nothing (the skeleton's header) installs nothing; one gpubox can't read whole, no-follow
    from the app dir (safe_read, under its small cap: merge review init-2), counts as listing one."""
    from gpubox import safe_read

    root, rel = safe_read.split(where)
    try:
        data = safe_read.read_file(root, rel / REQUIREMENTS, shown=str(REQUIREMENTS))
    except GpuboxError:
        return True
    if data is None:
        return False
    lines = data.decode("utf-8", errors="replace").splitlines()
    return any(line.strip() and not line.strip().startswith("#") for line in lines)


def isolated_for(sel: selecting.Selection, where: Path, cfg: AppConfig) -> bool:
    """No egress (EnableNetworkIsolation): every engine deployment; every v 3 deployment unless gpubox.toml says
    network = "open" (its deps are vendored, so nothing needs the network at start: ruling R4); for v1 and v2 files
    today's rule, every Ray catalog app with no app/code/requirements.txt (deployment spec 9.1)."""
    if sel.engine not in {"ray", "image"}:
        return True
    if cfg.v >= config.VERSION:
        return cfg.network != "open"
    return sel.task != "custom" and not installs(where)


def offered_like(instance_type: str, region: str, n: int = 3) -> list[str]:
    """The cheapest `n` types `region` offers with the same accelerator as `instance_type` (pure, no AWS call), for a
    fix text to name. Empty when gpubox has no rates for the region, since then it knows neither."""
    want = instances.gpu_count(instance_type) > 0
    offered = [
        t for t in instances.picks("gpu" if want else "cpu") if instances.offered(t, region) and t != instance_type
    ]
    return instances.shortlist(sorted(offered, key=lambda t: instances.rates(region).get(t, float("inf"))), n)


def not_offered(instance_type: str, region: str) -> GpuboxError:
    # The fix used to say "pick a type offered in <region>" and name none, while the command that lists them
    # (`gpubox recommend`) is itself down in a region gpubox has no rates for -- two refusals each pointing at the
    # other (cold-start trial, 2026-11-19). So it names what it knows is offered there, cheapest first.
    instead = offered_like(instance_type, region)
    pick = f"pick one of: {', '.join(instead)}" if instead else f"pick a type offered in {region}"
    return GpuboxError(
        "preflight",
        "instance-not-offered",
        f"{instance_type} is not offered in {region}",
        f"{pick} (gpubox recommend --json prices them), or deploy in a region that offers {instance_type}",
    )


def embedding_limits(contract: Contract, files: RepoFiles) -> dict[str, dict]:
    """vLLM's /v1/embeddings batch limit from the model's dimension, so the float worst case stays under the 6 MiB
    reply cap (perf study 4.6): 256 inputs is about 21 MB of JSON at 4096 dimensions."""
    route = contract.route("/v1/embeddings")
    dim = sizing.text_config(files.config).get("hidden_size")
    for (
        m
    ) in files.modules:  # F12: the last Dense layer vLLM applies sets the vector's size (select.pooling._dense_loads)
        # the same normalized folder the file was fetched under (configs.module_prefix): a "./2_Dense" module's
        # config.json is in docs under "2_Dense/config.json", so the raw path found nothing and the vector's size
        # fell back to hidden_size (audit 2026-11-17)
        cfg = files.docs.get(module_prefix(str(m["path"])) + "config.json") if m.get("path") else None
        # the class is the type's last dotted part, so a repo's own `MyDense` doesn't set the vector's size here
        dense = str(m.get("type", "")).rsplit(".", 1)[-1] == "Dense"
        out = cfg.get("out_features") if isinstance(cfg, dict) and dense else None
        dim = out if isinstance(out, int) and not isinstance(out, bool) and out > 0 else dim
    if route is None or route.proxy_only or not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
        return {}
    fits = MAX_BODY // (dim * EMBED_BYTES_PER_VALUE + 64)
    return {route.path: {"max_client_batch_size": max(1, min(route.limits.get("max_client_batch_size", 256), fits))}}


def tei_limits(contract: Contract, env: dict) -> dict[str, dict]:
    """TEI's batch limit as plan sized it (or the user's max_client_batch_size), on its one route, so the contract,
    the snippets and the UI show the number TEI enforces (its own 422 past it); a proxy-only route takes it from the
    primary (Catalog.contract)."""
    if contract.engine != "tei" or "MAX_CLIENT_BATCH_SIZE" not in env:
        return {}
    return {contract.primary.path: {"max_client_batch_size": int(env["MAX_CLIENT_BATCH_SIZE"])}}


def plan_contract(sel: selecting.Selection, cfg: AppConfig, files: RepoFiles, env: dict, smoke: dict) -> Contract:
    """The deployment's contract (Task 8's, hashed): the catalog's row for the task and engine, with the limits plan
    sized (vLLM's embedding batch from the dimension, TEI's from its env, a CPU speech decoder's audio length) and, for
    custom, the [invoke] routes and the smoke's own. vLLM answers to the deployment ID and the model ID."""
    models = (cfg.deployment, cfg.model) if sel.engine == "vllm" else ()
    cat = catalog.load()
    base = cat.contract(sel.task, sel.engine, deployment=cfg.deployment, models=models)
    limits = embedding_limits(base, files) | tei_limits(base, env)
    if sel.task == "automatic-speech-recognition" and sel.accelerator == "cpu":
        limits |= {
            r.path: {"max_audio_seconds": SPEECH_CPU_SECONDS} for r in base.routes if "max_audio_seconds" in r.limits
        }
    extra: tuple[str, ...] = ()
    if sel.task == "custom":
        raw = routes.route_of(smoke.get("custom_attributes"))
        try:
            own = (routes.normalize(raw),) if raw else ()
        except routes.RouteError:
            own = ()
        extra = (*(cfg.invoke.routes if cfg.invoke else ()), *own)
    return cat.contract(
        sel.task, sel.engine, deployment=cfg.deployment, models=models, limits=limits, extra_routes=extra
    )


def select_engine(
    cfg: AppConfig,
    meta,
    files: RepoFiles,
    weights_bytes: int,
    accept: bool,
    region: str = instances.HINT_REGION,
    *,
    graviton: bool = True,
) -> selecting.Selection:
    """The task (rules.choose_task: gpubox.toml's, an older init's Hub tag read as a tag) and the engine for it
    (contracts/select/), before any AWS call. `graviton`: select's (graviton_off)."""
    choice = rules.choose_task(meta, files, cfg.task, hint=cfg.task_hint)
    return selecting.select(
        meta,
        files,
        choice=choice,
        engine=cfg.engine,
        goal=cfg.goal,
        instance_type=cfg.instance_type or "",
        engine_args=cfg.engine_args,
        weights_bytes=weights_bytes,
        accept_quality_risk=accept,
        region=region,
        graviton=graviton,
        trust_remote_code=cfg.trust_remote_code,
    )


def check_written(cfg: AppConfig, where: Path, route: str | None = None) -> None:
    """I1, N7: the skeleton init wrote, with its load() (or the predict() the smoke's `route` reaches) unwritten, can
    only fail its smoke after the endpoint, the staging and the copy bill: refused before any AWS call."""
    if config.code_of(cfg).dir != "app":  # the skeleton init wrote lives in app/; another dir is the user's own
        return
    module = code_file(cfg)  # the module the runtime imports (final review surface.5)
    names = unwritten(
        where, (state.get_deployment(cfg.deployment) or {}).get("skeleton_sha256"), route, code_file=module
    )
    if names:
        which = " and ".join(f"{n}()" for n in names)
        raise GpuboxError(
            "preflight",
            "app-not-written",
            f"{shown(str(where / 'app' / module))} still has the skeleton's {which}, which "
            f"{'raises' if len(names) == 1 else 'raise'} NotImplementedError: "
            f"{'it loads and calls no model' if cfg.model else 'it answers nothing yet'}",
            f"edit app/{shown(module)} to load and call {cfg.model or 'what your app serves'}: write load(weights) "
            "and predict(model, call), the functions marked EDIT (or delete one, and what refers to it, if your app loads or answers its own "
            "way), and list in requirements.txt (beside gpubox.toml) only what they import that the image lacks; "
            "gpubox vendors it; then plan again",
        )


@dataclass(frozen=True)
class DeployPrepared:
    """What a deploy plan settles before any AWS call (prepare)."""

    sel: selecting.Selection
    files: RepoFiles
    where: Path  # the indexed app dir
    smoke: dict
    bundle: bundles.Bundle | None  # a Ray app's code bundle, or SGLang's adapter; None for vLLM and TEI
    selected: list[tuple[str, int]]  # the files staged (ship.weights.select)
    size: int  # their bytes
    contract: Contract | None = None  # a Ray app's contract, built before its bundle holds it (R26); None otherwise
    warnings: tuple[dict, ...] = ()  # a Ray app's runtime-changed
    deps: vendor.Vendored | None = None  # a v 3 Ray app's vendored deps (vendored_for); None: nothing to vendor
    extras: tuple[render.Extra, ...] = ()  # [weights.<name>] (part C); `size` counts their bytes too


RUNTIME_MISSING_FIX = "re-run gpubox init into a new directory and copy your load and predict over"


# The one runtime_env key a config.yaml keeps: every other one installs, fetches or swaps code at each start (pip,
# uv, conda, working_dir, py_modules, image_uri, container, and any key a later Ray adds), spec 2.3.
RUNTIME_ENV_KEPT = frozenset({"env_vars"})


YAML_NODES_MAX = 10_000  # config.yaml is read under safe_read.SMALL_CAP; the walk stops here too


def runtime_env_installs(text: str) -> list[str]:
    """The runtime_env keys config.yaml sets besides env_vars, anywhere in it, in block or flow style, quoted or not,
    through anchors and aliases (yaml.safe_load: plain data, no tags run). Walked iteratively, each mapping or list
    once (an alias is never walked twice), at most YAML_NODES_MAX of them. Raises ValueError past that, and yaml's
    own errors on text that isn't YAML."""
    import yaml  # lazy: only a v 3 plan with a config.yaml reads it

    found: set[str] = set()
    seen: set[int] = set()
    todo = [yaml.safe_load(text)]
    while todo:
        node = todo.pop()
        if not isinstance(node, (dict, list)) or id(node) in seen:
            continue
        seen.add(id(node))
        if len(seen) > YAML_NODES_MAX:
            raise ValueError(f"config.yaml holds more than {YAML_NODES_MAX} mappings and lists")
        if isinstance(node, list):
            todo.extend(node)
            continue
        if "runtime_env" in node:
            env = node["runtime_env"] or {}  # an empty runtime_env installs nothing
            found |= {str(k) for k in env} - RUNTIME_ENV_KEPT if isinstance(env, dict) else {"runtime_env"}
        todo.extend(node.values())
    return sorted(found)


def code_root(cfg: AppConfig, where: Path) -> Path:
    """The bundled directory, `[code] dir` under the app dir (default app/). A missing one is no-app."""
    root = where / config.code_of(cfg).dir
    if not root.is_dir() and not root.is_symlink():  # a link is bundles.build's bundle-symlink refusal, not no-app
        raise GpuboxError(
            "preflight",
            "no-app",
            f"{shown(str(root))} is missing",
            f"create {config.code_of(cfg).dir}/ with your Ray Serve app (gpubox init <model> --custom --dir "
            "<new dir> writes one to copy over), or set [code] dir",
        )
    return root


def entrypoint_for(cfg: AppConfig, root: Path) -> str | None:
    """SM_RAYSERVE_APP for a v 3 file: None when <dir>/config.yaml exists (the Ray image reads it, and prefers it),
    else `[code] entrypoint` or deployment:app (spec 2.2). config.yaml with an entrypoint, or with a runtime_env key
    other than env_vars (it installs or fetches at every start: runtime_env_installs), is refused (spec 2.3). A v1
    or v2 file gets None and no check: it renders as today (the image runs config.yaml, else deployment:app, and a
    runtime_env may still pip-install with the network open: Review Focus 3)."""
    from gpubox import safe_read

    if cfg.v < config.VERSION:
        return None
    base, rel = safe_read.split(root)
    return entrypoint_of(
        cfg, safe_read.read_file(base, rel / "config.yaml", shown=f"{root.name}/config.yaml"), root.name
    )


def entrypoint_of(cfg: AppConfig, data: bytes | None, dirname: str) -> str | None:
    """entrypoint_for's rule on config.yaml's bytes (None: there is none), pure: the EKS render reads them from the
    bundle."""
    entry = config.code_of(cfg).entrypoint
    if data is None:
        return entry or "deployment:app"
    if entry:
        raise GpuboxError(
            "preflight",
            "entrypoint-and-config",
            f"{dirname}/config.yaml and [code] entrypoint are both set; the Ray image runs config.yaml",
            "remove one of them",
        )
    import yaml

    try:
        installs = runtime_env_installs(data.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError, ValueError, RecursionError):
        raise GpuboxError(
            "preflight",
            "config-yaml-invalid",
            f"{dirname}/config.yaml isn't YAML gpubox can read (UTF-8, at most 10,000 mappings and lists)",
            "fix it: the Ray image reads it at every start",
        ) from None
    if installs:
        raise GpuboxError(
            "preflight",
            "config-installs-at-start",
            f"{dirname}/config.yaml's runtime_env sets "
            f"{', '.join(installs[:5])}, which install packages or fetch code at every start",
            "list packages in requirements.txt (gpubox vendors it); keep only env_vars in runtime_env",
        )
    return None


SERVE_AUTO_MAX = 100  # Serve's max_replicas for num_replicas "auto"; a hand-written autoscaling_config's is 1


def pipeline_fit(cfg: AppConfig, root: Path, ic: dict) -> list[dict]:
    """F1 (pure but for the read): a pipeline-replicas line per Serve deployment config.yaml lists, once one scales on
    its own (autoscaling_config, or num_replicas "auto"), with the bounds Serve reads (its defaults where unset);
    pipeline-dont-fit when their max replicas times the literal num_gpus (or num_cpus) in ray_actor_options pass the
    copy's (`ic`'s) GPUs or CPU cores. Values set in Python aren't counted. A v1 or v2 file: entrypoint_for's []."""
    from gpubox import safe_read

    if cfg.v < config.VERSION:
        return []
    import yaml

    base, rel = safe_read.split(root)
    data = safe_read.read_file(base, rel / "config.yaml", shown=f"{root.name}/config.yaml")
    doc = yaml.safe_load(data) if data else None  # entrypoint_of read it
    apps = doc.get("applications") if isinstance(doc, dict) else None
    deps = (
        [
            d
            for a in apps
            if isinstance(a, dict) and isinstance(a.get("deployments"), list)
            for d in a["deployments"]
            if isinstance(d, dict)
        ]
        if isinstance(apps, list)
        else []
    )
    if not any("autoscaling_config" in d or d.get("num_replicas") == "auto" for d in deps):
        return []
    lines, use = [], {"num_gpus": 0.0, "num_cpus": 0.0}
    for d in deps:
        auto, n = d.get("autoscaling_config"), d.get("num_replicas")
        own = auto if isinstance(auto, dict) else {}
        fixed = n if type(n) is int else None
        low = own.get("min_replicas", fixed or 1)
        top = own.get("max_replicas", fixed or (SERVE_AUTO_MAX if n == "auto" else 1))
        lines.append(
            {
                "code": "pipeline-replicas",
                "message": f"Serve deployment {shown(str(d.get('name')))}: {low} to "
                f"{top} replicas inside each copy (Serve scales them by calls in flight; they bill nothing past "
                "the copy, which [scale] adds by load)",
            }
        )
        opts = d.get("ray_actor_options")
        for k in use:
            v = opts.get(k) if isinstance(opts, dict) else None
            if isinstance(v, (int, float)) and isinstance(top, int) and bool not in {type(v), type(top)}:
                use[k] += top * v
    room = {"num_gpus": ic.get("NumberOfAcceleratorDevicesRequired", 0), "num_cpus": ic["NumberOfCpuCoresRequired"]}
    if over := [k for k in use if use[k] > room[k] + 1e-9]:  # fractional num_gpus (1/3 x 3) sum to a hair past 1
        what = " and ".join(f"{use[k]:g} {k} (the copy has {room[k]})" for k in over)
        raise GpuboxError(
            "preflight",
            "pipeline-dont-fit",
            f"app/config.yaml's deployments at their max replicas ask "
            f"{what}, so Serve can't place them all in one copy",
            "lower their max_replicas or ray_actor_options, or give each copy more GPUs (gpus in gpubox.toml)",
        )
    return lines


def code_file(cfg: AppConfig) -> str:
    """The module file the runtime checks read, under the code dir: `[code] entrypoint`'s module (serve:app is
    serve.py, pkg.serve:app is pkg/serve.py), else deployment.py (the skeleton's, and the image's default)."""
    entry = config.code_of(cfg).entrypoint
    return entry.split(":")[0].replace(".", "/") + ".py" if entry else "deployment.py"


def ray_bundle(sel: selecting.Selection, cfg: AppConfig, files: RepoFiles, where: Path, smoke: dict):
    """A Ray app's contract and the bundle that holds it as contract.json (Task 15), so the runtime enforces exactly
    the contract plan shows and consent approves; refused runtime-missing when app/deployment.py runs on the runtime
    and app/gpubox_serve/ isn't there, and warned runtime-changed when that copy differs from this gpubox's. A Ray
    contract needs no engine env: plan_contract's TEI limits stay where Task 10 put them (R26). The bundle is built
    first (merge review init-2), so its safe-read walk and caps refuse a hostile app/ before the runtime checks read
    the copy (themselves no-follow and capped: templates.render._copy_files)."""
    contract = plan_contract(sel, cfg, files, {}, smoke)
    code_dir, module = config.code_of(cfg).dir, code_file(cfg)
    bundle = bundles.build(code_root(cfg, where), extra={"contract.json": contract_dumps(contract.to_dict())})
    uses = uses_runtime(where, code_dir=code_dir, code_file=module)
    if uses and not has_runtime_copy(where, code_dir=code_dir):
        raise GpuboxError(
            "preflight",
            "runtime-missing",
            f"{code_dir}/{module} uses {RUNTIME_DIR}, and {code_dir}/{RUNTIME_DIR}/ is missing",
            RUNTIME_MISSING_FIX
            if code_dir == "app"
            else f"copy app/{RUNTIME_DIR}/ from a new gpubox init's directory into {code_dir}/, or stop importing it",
        )
    if uses:
        outgrown = runtime_too_old(where, contract, code_dir=code_dir)  # RT-7: a kept copy the contract outgrew
        if outgrown is not None:
            raise outgrown
    changed = runtime_warning(where, code_dir=code_dir)
    if cfg.v == config.VERSION and "code/requirements.txt" in bundle.files:
        raise GpuboxError(
            "preflight",
            "bundle-pip-at-start",
            f"{code_dir}/code/requirements.txt makes the Ray image pip-install from PyPI at every start",
            "move it beside gpubox.toml as requirements.txt, which gpubox vendors (gpubox init --upgrade does it)",
        )
    return contract, bundle, (changed,) if changed else ()


def vendored_for(cfg: AppConfig, sel: selecting.Selection, where: Path) -> vendor.Vendored | None:
    """The vendored deps of a v 3 Ray app (spec 4.2). A v1 or v2 file vendors nothing and uv never runs: its
    app/code/requirements.txt ships in the bundle and the Ray image pip-installs it at start, as today (Review
    Focus 3, tests/unit/test_v2_pip_at_start.py)."""
    if sel.engine != "ray" or cfg.v < config.VERSION:
        return None
    return vendor.vendor(where, config.code_of(cfg), images.variant("ray", sel.accelerator))


def deps_doc(v: vendor.Vendored, action: str, *, isolated: bool, artifact: str) -> dict:
    """Spec 4.6's block (not hashed: the model-dir request is). `artifact`: where the deps sit, under the model's one
    S3 prefix (Task 15)."""
    return {
        "input": v.input.rel,
        "input_sha256": v.input.sha256,
        "lock": vendor.LOCK_FILE,
        "image": v.lock.freeze_key,
        "python": v.lock.python,
        "platform": v.lock.platform,
        "provided": list(v.lock.provided[:12]),
        "provided_count": len(v.lock.provided),
        "shipped": [f"{p.name}=={p.version}" for p in v.lock.vendored],
        "bytes": v.packed.size,
        "artifact": artifact,
        "action": action,
        "network_at_wake": not isolated,
        "index": None if v.lock.source == vendor.PYPI else v.lock.source,
    }


def deps_block(p: DeployPrepared, reqs: list[dict], isolated: bool) -> dict | None:
    """The plan's `deps` block: the model-dir request's action (the deps ride the model's one prefix)."""
    if not p.deps:
        return None
    r = next(r for r in reqs if r["kind"] == "model-dir")
    return deps_doc(p.deps, r["action"], isolated=isolated, artifact=f"{r['request']['Prefix']}{model_dir.DEPS}/")


BLANK_REASON = "own code: init --blank, no model"


def blank_selection(cfg: AppConfig) -> selecting.Selection:
    """An app with no model runs its own code on the Ray image (task custom), on the instance type's accelerator: CPU
    unless gpubox.toml names a GPU type (spec 3.2). Nothing is detected: there is no repo."""
    gpu = bool(cfg.instance_type) and instances.load()[cfg.instance_type].gpu is not None
    return selecting.Selection(
        task="custom",
        engine="ray",
        accelerator="gpu" if gpu else "cpu",
        reason=BLANK_REASON,
        task_reason="no model: the app's own code",
    )


def image_selection(cfg: AppConfig) -> selecting.Selection:
    """An app with `image =` runs the user's own image (task custom, engine image), on the instance type's accelerator:
    CPU unless gpubox.toml names a GPU type (spec 3.2)."""
    gpu = bool(cfg.instance_type) and instances.load()[cfg.instance_type].gpu is not None
    return selecting.Selection(
        task="custom",
        engine="image",
        accelerator="gpu" if gpu else "cpu",
        reason="your own image",
        task_reason="image = in gpubox.toml",
    )


def image_prepare(ctx: PlanContext) -> DeployPrepared:
    """prepare for `image =`: no check_written, no vendoring ([code] requirements is refused with image at load). A
    bundle only when [code] names a dir; the weights, if any, with code=False (the image may run anything it finds
    at /opt/ml/model, so gpubox stages no repo code: R53's rule for engines)."""
    cfg = ctx.app
    where = state.indexed_app_dir(cfg.deployment, ctx.app_dir)
    smoke = smoke_request(for_app(where))  # the app's own default call (safe reads): consent covers it
    sel = image_selection(cfg)
    meta, files = (ctx.detection.meta, ctx.detection.files) if cfg.model and ctx.detection else (None, RepoFiles.EMPTY)
    selected: list[tuple[str, int]] = []
    if meta is not None:
        rules.check(meta, config=files.config, patterns=cfg.model_files)
        if cfg.model_files:
            rules.check_model_files(meta.repo, meta.files, cfg.model_files, code=False)
        selected = weights.select(meta.files, code=False, patterns=cfg.model_files)
    contract = plan_contract(sel, cfg, files, {}, smoke)
    bundle = None
    if cfg.code is not None:
        bundle = bundles.build(code_root(cfg, where), extra={"contract.json": contract_dumps(contract.to_dict())})
    return DeployPrepared(sel, files, where, smoke, bundle, selected, sum(n for _, n in selected), contract, (), None)


def sized_selection(
    cfg: AppConfig, meta, files: RepoFiles, accept: bool, region: str = instances.HINT_REGION
) -> tuple[selecting.Selection, int]:
    """The model's refusals and the engine plan selects for it (prepare, and gpubox recommend, which sizes the same
    way): the repo's rules, the weights' bytes before the engine is known, then select."""
    rules.check(meta, config=files.config, patterns=cfg.model_files)
    size = sum(n for _, n in weights.select(meta.files, patterns=cfg.model_files))
    return select_engine(cfg, meta, files, size, accept, region), size


def staged_files(cfg: AppConfig, meta, sel: selecting.Selection, docs: dict | None = None) -> list[tuple[str, int]]:
    """The files the deployment stages: a Ray app's code files too, an engine image's weights only, and of a folder
    with two sets of the same weights only the set its read index names (weights.indexed; `docs`: RepoFiles.docs)."""
    picked = weights.select(meta.files, code=sel.engine == "ray", patterns=cfg.model_files)
    return picked if sel.engine == "ray" else weights.indexed(picked, docs or {})


def repo_code(
    cfg: AppConfig,
    meta,
    files: RepoFiles,
    selected: list[tuple[str, int]],
    *,
    extra: bool = False,
    code: Sequence[render.Extra] = (),
) -> list[dict]:
    """trust_remote_code's checks before any AWS call, and the warnings that name the repo code the copy runs: the
    modules auto_map names, then how many other .py are staged, naming up to 5, then each other repo's code auto_map
    names (`code`: plan's [code_repos] extras, spec E2), which the runtime copies beside the weights, so no two may
    give one name. An `extra` ([weights.<name>]) repo with no code gets no warning; the main model's always says what
    the opt-in does."""
    refs = sorted({r for d in files.docs.values() for r in remote_code.refs(d)})
    by_repo = {e.repo: e for e in code}
    unread = [r for r in refs if "--" in r and r.split("--", 1)[0] not in by_repo]
    if unread:  # make_plan reads and pins each one (code-repo-unpinned): a library caller that skipped it
        raise GpuboxError(
            "preflight",
            "remote-code-other-repo",
            f"auto_map names code in another repo "
            f"({', '.join(shown(r) for r in unread)}), which the copy would fetch at load, and it is "
            "offline",
            "pin each repo under [code_repos] in gpubox.toml and plan through gpubox plan, which reads them",
        )
    staged = {n for n, _ in selected}
    own = [r for r in refs if "--" not in r]
    modules = sorted({r.rsplit(".", 1)[0].replace(".", "/") + ".py" for r in own})
    missing = [m for m in modules if m not in staged]
    if missing:
        raise GpuboxError(
            "preflight",
            "remote-code-missing",
            f"auto_map names {', '.join(shown(m) for m in missing)}, "
            "which gpubox doesn't stage, so the copy couldn't load the model",
            "add it to model_files in gpubox.toml" if cfg.model_files else "pick a revision that holds it",
        )
    used = [by_repo[repo] for repo in sorted({r.split("--", 1)[0] for r in refs if "--" in r})]
    for r in refs:
        if "--" in r and (m := r.split("--", 1)[1].rsplit(".", 1)[0].replace(".", "/") + ".py") not in {
            f for f, _ in by_repo[r.split("--", 1)[0]].files
        }:
            raise GpuboxError(
                "preflight",
                "remote-code-missing",
                f"auto_map names {shown(m)} in {shown(r.split('--', 1)[0])}, which has no such file at its pinned sha",
                "pin a revision of that repo that holds it under [code_repos] in gpubox.toml",
            )
    tops, owner = {n.split("/", 1)[0] for n in staged}, {}
    for e in used:  # the runtime copies each repo's .py in first, then links the weights' top-level names
        for f, _ in e.files:
            other = shown(cfg.model) if f.split("/", 1)[0] in tops else owner.get(f)
            if other:
                raise GpuboxError(
                    "preflight",
                    "remote-code-clash",
                    f"{shown(e.repo)}'s {shown(f)} clashes with {other}'s files: the copy loads them from one folder",
                    "leave one out with "
                    f"model_files in gpubox.toml, or run gpubox init {cfg.model} --custom --dir <new "
                    "dir> and copy that code into app/",
                )
            owner[f] = shown(e.repo)
    rest = sorted(n for n in staged if n.endswith(".py") and n not in modules)
    if extra and not (modules or rest or used):
        return []
    named = [shown(m) for m in modules]
    if rest:
        some = ", ".join(shown(r) for r in rest[:5]) + (", ..." if len(rest) > 5 else "")
        named.append(
            f"{'and ' if modules else ''}{len(rest)} {'other ' if modules else ''}.py "
            f"file{'' if len(rest) == 1 else 's'} staged ({some})"
        )
    others = "".join(
        f"; and {shown(e.repo)}'s code at {e.sha}: "
        + ", ".join(shown(f) for f, _ in e.files[:5])
        + (", ..." if len(e.files) > 5 else "")
        for e in used
    )
    out = [
        {
            "code": "runs-repo-code",
            "message": f"trust_remote_code = true: the copy runs {shown(cfg.model)}'s own "
            f"code at {meta.sha} with the deployment's role: {', '.join(named) or 'no .py file'}{others}",
        }
    ]
    reqs = sorted(n for n, _ in meta.files if PurePosixPath(n).name.startswith("requirements") and n.endswith(".txt"))
    if reqs:
        out.append(
            {
                "code": "repo-requirements",
                "message": f"the repo lists its own requirements "
                f"({', '.join(shown(r) for r in reqs)}); gpubox installs only what requirements.txt beside "
                "gpubox.toml lists (vendored, no network at runtime): list there what the repo's code imports "
                "that the image lacks",
            }
        )
    return out


def extras_of(ctx: PlanContext) -> tuple[render.Extra, ...]:
    """[weights.<name>]'s staged files, chosen as a Ray app's model's are (code too), and their oids (part C); then,
    with trust_remote_code, each repo auto_map names code in (spec E2) as code-1, code-2, ... by repo, its .py alone."""
    reads = [(name, ctx.extras[name].meta, w.model_files, False) for name, w in ctx.app.weights.items()]
    if ctx.app.trust_remote_code:
        reads += [
            (f"code-{i}", m, config.CODE_FILES, True) for i, (_, m) in enumerate(sorted(ctx.code_repos.items()), 1)
        ]
    out = []
    for name, m, globs, code in reads:
        files = tuple(weights.select(m.files, code=True, patterns=globs))
        picked = {f for f, _ in files}
        out.append(
            render.Extra(
                name,
                m.repo,
                m.sha,
                files,
                tuple((f, o) for f, o in m.oids if f in picked),
                globs,
                m.gated or m.private,
                code,
            )
        )
    return tuple(out)


def prepare(ctx: PlanContext) -> DeployPrepared:
    """The refusals and choices of a deploy plan that need no AWS call: the model, the task and engine (select), the
    smoke request, and for a Ray app the written-code gate (N7, in today's order: smoke, then check_written), its
    contract and its bundle (ray_bundle). A vLLM or TEI deployment stages no file the image runs as code (R53)."""
    cfg = ctx.app
    if cfg.instance_type and cfg.instance_type not in instances.load():
        raise GpuboxError(
            "preflight",
            "instance-not-allowed",
            f"{cfg.instance_type} is not an allowlisted {cfg.target} instance type",
            f"use one of: {', '.join(instances.shortlist(instances.picks()))}"
            f"{instances.did_you_mean(cfg.instance_type, instances.load())}",
        )
    if cfg.instance_type and ctx.region and not instances.offered(cfg.instance_type, ctx.region):
        raise not_offered(cfg.instance_type, ctx.region)
    if set(cfg.weights) - set(ctx.extras):  # a library caller that skipped make_plan's Hub read of [weights]
        raise GpuboxError(
            "preflight",
            "no-detection",
            f"{cfg.deployment}'s [weights] weren't read",
            "plan through gpubox plan or targets.make_plan, which reads the Hub for each repo",
        )
    if cfg.model and ctx.detection is None:  # a library caller that skipped make_plan's Hub read
        raise GpuboxError(
            "preflight",
            "no-detection",
            f"{cfg.deployment}'s model {shown(cfg.model)} wasn't read",
            "plan through gpubox plan or targets.make_plan, which reads the Hub for a model",
        )
    if cfg.image:
        return image_prepare(ctx)
    extras = extras_of(ctx)
    extra_size = sum(n for e in extras for _, n in e.files)
    code = tuple(e for e in extras if e.code)
    # the app may load each [weights.<name>] repo with trust_remote_code too: the same checks, and consent names it
    extra_code = [
        w
        for e in extras
        if cfg.trust_remote_code and not e.code
        for w in repo_code(
            replace(cfg, model=e.repo, model_files=e.model_files),
            ctx.extras[e.name].meta,
            ctx.extras[e.name].files,
            list(e.files),
            extra=True,
            code=code,
        )
    ]
    if not cfg.model or ctx.detection is None:  # the second half only narrows the type: the raise above covers it
        where = state.indexed_app_dir(cfg.deployment, ctx.app_dir)
        smoke = smoke_request(for_app(where))  # the app's own default call (safe reads): consent covers it
        # own code, no model (init --blank): no Hub read, nothing to stage, the Ray image (blank_selection)
        sel = blank_selection(cfg)
        check_written(cfg, where, routes.route_of(smoke.get("custom_attributes")))  # the route the smoke reaches (N7)
        contract, bundle, warned = ray_bundle(sel, cfg, RepoFiles.EMPTY, where, smoke)
        return DeployPrepared(
            sel,
            RepoFiles.EMPTY,
            where,
            smoke,
            bundle,
            [],
            extra_size,
            contract,
            (*extra_code, *warned),
            vendored_for(cfg, sel, where),
            extras,
        )
    meta, files = ctx.detection.meta, ctx.detection.files
    # no weights to stage, or too large for every allowlisted type: what init refuses too
    sel, _ = sized_selection(
        cfg,
        meta,
        files,
        ctx.accept_quality_risk,
        config.resolve_region(ctx.region, cfg, ctx.user, ctx.profile) or instances.HINT_REGION,
    )
    if cfg.rerank_template and (sel.task, sel.engine) != ("text-ranking", "ray"):
        raise GpuboxError(
            "preflight",
            "bad-config",
            f"rerank_template is set, and plan serves this {sel.task} model on {sel.engine}",
            "remove rerank_template: only the Ray rerank app reads it",
        )
    if sel.engine != "ray":
        if cfg.trust_remote_code:
            raise GpuboxError(
                "preflight",
                "bad-config",
                f"trust_remote_code = true is set, and plan serves this "
                f"{sel.task} model on {sel.engine}, which runs its own implementation",
                f"remove trust_remote_code (and [code_repos]): {sel.engine} runs its own implementation; or set "
                "engine = \"ray\" in gpubox.toml to run the repo's code in the task's Ray app"
                + (' (with task = "embeddings")' if sel.task == "sentence-similarity" else ""),
            )
        if cfg.network == "open":
            raise GpuboxError(
                "preflight",
                "network-open-engine",
                f'network = "open" is set, and {sel.engine} deployments are isolated: the engine fetches nothing',
                'remove `network` (or set it to "isolated")',
            )
        if cfg.env:
            raise GpuboxError(
                "preflight",
                "env-not-for-engine",
                f"[env] is set, and {sel.engine} deployments take [engine_args], not [env]",
                "remove [env]: gpubox writes their whole env",
            )
        if cfg.code is not None:
            raise GpuboxError(
                "preflight",
                "code-not-for-engine",
                f"[code] is set, and {sel.engine} deployments run no code of yours",
                "remove [code]",
            )
    # EKS routes jobs to copies
    if sel.engine == "sglang" and config.bounds(cfg)[1] > 1 and cfg.target != TargetName.EKS:
        raise GpuboxError(
            "preflight",
            "jobs-one-instance",
            f"[scale] max = {config.bounds(cfg)[1]}, and a job's "
            "state lives in its copy, so an sglang deployment runs on one instance",
            "remove [scale] max",
        )
    where = state.indexed_app_dir(cfg.deployment, ctx.app_dir)
    smoke = smoke_request(for_app(where))  # the app's own default call (safe reads): consent covers it
    bundle, contract, warned = None, None, ()
    if sel.engine == "ray":
        check_written(cfg, where, routes.route_of(smoke.get("custom_attributes")))  # the route the smoke reaches (N7)
        contract, bundle, warned = ray_bundle(sel, cfg, files, where, smoke)
    if (
        cfg.model_files and sel.engine != "ray"
    ):  # an engine image drops its code files: the globs must still pick weights
        rules.check_model_files(meta.repo, meta.files, cfg.model_files, code=False, engine=True)
    selected = staged_files(cfg, meta, sel, files.docs)
    if cfg.trust_remote_code:  # first: consent names the code that runs
        warned = (*repo_code(cfg, meta, files, selected, code=code), *extra_code, *warned)
    if sel.engine == "sglang":  # gpubox's adapter is the copy's code (bundles.adapter_bundle)
        index = next((n for n in ("model_index.json", "modular_model_index.json") if n in files.docs), "")
        version = "_diffusers_version"  # the model index's own key: verify_model_config_and_directory's first check
        if index and version not in files.model_index:
            raise GpuboxError(
                "preflight",
                "bad-repo-file",
                f"the repo's {index} has no {version}, and SGLang "
                f"{engines.SglangCaps.load().version} refuses to start without one",
                "pick another revision",
            )
        missing = selecting.unstaged_components(files, selected)
        if missing:
            raise GpuboxError(
                "preflight",
                "sglang-component-not-staged",
                f"SGLang {engines.SglangCaps.load().version} loads "
                "each component the model index names from its own folder, and gpubox stages no file "
                f"of {', '.join(shown(m) for m in missing)}, so SGLang wouldn't start",
                'add their files to model_files in gpubox.toml, or serve it as your own code (task = "custom")',
            )
        bundle = bundles.adapter_bundle()
    return DeployPrepared(
        sel,
        files,
        where,
        smoke,
        bundle,
        selected,
        sum(n for _, n in selected) + extra_size,
        contract,
        warned,
        vendored_for(cfg, sel, where),
        extras,
    )
