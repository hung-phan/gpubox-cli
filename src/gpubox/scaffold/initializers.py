"""The initializers that write an app dir: ModelInit (a Hub model or --blank), BedrockInit, ImageInit (--image) and
TrainInit (train init); initialize runs init's flag checks, then the one its mode names."""

from __future__ import annotations

import contextlib
from pathlib import Path

from gpubox import config, fsops, ids, instances, state
from gpubox.config import (
    APP_FILE,
    PYARROW,
    TRAIN_PYARROW,
    VERSION,
    AppConfig,
    CodeConfig,
    EksConfig,
    InvokeConfig,
    TargetName,
    TrainConfig,
    UserConfig,
    WeightsConfig,
    dump_app,
    read_app_bytes,
    resolve_region,
)
from gpubox.detect import detect
from gpubox.detect.rules import dropped_fix
from gpubox.errors import GpuboxError, UsageError
from gpubox.escape import shown
from gpubox.events import now_ts
from gpubox.scaffold.choice import (
    ENGINE_PRESETS,
    add_model_choice,
    add_model_pairs,
    blank_cpu_warning,
    init_choice,
    model_spec,
    no_region_warning,
    unfit_reason,
)
from gpubox.scaffold.invoke import (
    EXAMPLE,
    INVOKE_DEFAULTS,
    init_invoke,
    init_routes,
    init_ui_routes,
    mask_token,
    write_example,
)
from gpubox.scaffold.request import InitDoc, Initializer, InitRequest
from gpubox.ship.sources import is_source
from gpubox.templates.render import (
    CODE,
    EDIT,
    REQUIREMENTS_TEXT,
    TRAIN_EDIT,
    is_task_app,
    render_app,
    render_task_app,
    render_train,
    skeleton_sha256,
)

TRAIN_REQUIREMENTS = REQUIREMENTS_TEXT.replace("app/deployment.py", "train/train.py")


# A first-time reader has no context yet and the flags alone don't say where one comes from (first-day pass,
# 2026-11-22): name both ways, the cluster gpubox can make and the contexts they already have.
EKS_NEEDS_CONTEXT = (
    "--on eks needs --context <ctx> and -n <namespace>: `kubectl config get-contexts` lists the clusters you can "
    "reach, and `gpubox cluster create` makes a private one and prints its context"
)


def write_here(
    app_dir: Path, cfg: AppConfig, entry: dict, invoke: InvokeConfig | None = INVOKE_DEFAULTS, body: bytes = EXAMPLE
) -> list[str]:
    """init writes into a project that can be someone else's (a cloned repo, R2), so every file is a new one made
    through no-follow dir_fds (fsops). The path the person typed was resolved first (state.resolved, R6), so a link
    they named as the app dir is their choice and init writes into its target; a link inside the app dir, at app/ (or
    one file in it), at examples/ (or its example) or at gpubox.toml is refused, never written through. The app/ files
    (render_app, render_task_app: fsops too) and then the example request go first, through create_tree, which keeps
    a regular file already there. gpubox.toml goes last (Task 5 review I1): a refused init leaves none behind, so once
    its cause is removed the same init runs again, and its O_EXCL is the claim of the one init (of two into one
    directory) that goes on. Then the index `entry`: if that write fails, gpubox.toml goes again (audit core.4), so
    no gpubox.toml is left whose ID the index doesn't know. Returns what the example's create_tree made."""
    made = write_example(app_dir, invoke, body) if invoke else []  # a training run has no example request
    fsops.create_new_file(app_dir, APP_FILE, dump_app(cfg).encode())
    try:
        state.put_deployment(cfg.deployment, entry)
    except BaseException:
        with contextlib.suppress(GpuboxError, OSError):  # the index's failure is the one to report
            fsops.remove_file(app_dir, APP_FILE)
        raise
    return made


def _refuse_existing(app_dir: Path) -> None:
    if read_app_bytes(app_dir / APP_FILE) is not None:  # a safe read refuses a symlinked app dir or gpubox.toml
        raise GpuboxError(
            "preflight",
            "app-dir-exists",
            f"'{shown(str(app_dir))}' already holds a gpubox.toml",
            "pass --dir with a new directory, or use -d <id> for the existing deployment; if init said gpubox plan refuses "
            "it, the folder holds only that refused scaffold, and you may delete it first",
        )


def _entry(target: str, app_name: str, model: str, app_dir: Path) -> dict:
    """The index entry init writes for a new app dir."""
    return {
        "target": target,
        "app": app_name,
        "model": model,
        "state": "initialized",
        "app_dir": str(app_dir),
        "created_at": now_ts(),
    }


def init_weight_names(files, *, code: bool = True) -> list[str]:
    """The model files plan stages (ship.weights.select): what a Ray app's load() reads under GPUBOX_WEIGHTS, or an
    engine's model dir (code=False: no file the image would run as code). Names only, as init lists them; plan's own
    targets.prepare.staged_files applies gpubox.toml's model_files too."""
    from gpubox.ship.weights import select  # boto3 on first use only

    return [name for name, _ in select(files, code=code)]


def eks_node_selector(instance_type: str | None, *, gpu: bool = False) -> dict[str, str]:
    """--instance-type on eks: [eks] node_selector's instance-type label for an EC2 node type gpubox knows (a GPU one
    for `gpu`); {} when none is named. gpubox never picks the node type."""
    from gpubox.targets.eks.hardware import INSTANCE_LABEL, row_for

    if not instance_type:
        return {}
    row = None if instance_type.startswith("ml.") else row_for({INSTANCE_LABEL: instance_type})
    if row is None or (gpu and not row.gpu):
        raise UsageError(
            f"--instance-type on eks must be an EC2 {'GPU ' if gpu else ''}node type gpubox knows, like p4d.24xlarge"
        )
    return {INSTANCE_LABEL: instance_type}


def init_type(instance_type: str | None, target: str) -> str:
    """--instance-type's accelerator ("" when none is named): any instances.load() type, as gpubox.toml's
    instance_type takes (config), on SageMaker; on EKS an EC2 node type, which init writes as [eks] node_selector."""
    if instance_type is None:
        return ""
    if target == TargetName.EKS:
        from gpubox.targets.eks.hardware import row_for

        row = row_for(eks_node_selector(instance_type))
        return "gpu" if row and row.gpu else "cpu"
    if instance_type not in instances.load():
        raise UsageError(
            f"--instance-type must be one of {', '.join(instances.shortlist(instances.picks()))}"
            f"{instances.did_you_mean(instance_type, instances.load())}"
        )
    if target != TargetName.SAGEMAKER:
        raise UsageError("--instance-type applies only to --on sagemaker or eks")
    return "gpu" if instances.load()[instance_type].gpu else "cpu"


def init_weights(pairs, *, target: str, task: str, engine: str, model: str) -> dict[str, dict]:
    """--weights NAME=REPO (part C): each repo read at main and pinned, with the files plan stages for it, in order;
    only for a custom Ray app (gpubox.toml's [weights] rule), on sagemaker or eks."""
    if pairs and (engine != "ray" or task != "custom" or target not in {TargetName.SAGEMAKER, TargetName.EKS}):
        raise UsageError(
            f"--weights is for your own Ray app (task custom) on sagemaker or eks, and init chose "
            f"{task or 'no task'} on {engine} for {target}: use init <model> --custom --weights NAME=REPO "
            "(or init --blank --weights for no main model)"
        )
    if len(pairs) > config.WEIGHTS_MAX:
        raise UsageError(f"--weights names at most {config.WEIGHTS_MAX} repos")
    out: dict[str, dict] = {}
    for pair in pairs:
        name, _, repo = pair.partition("=")
        if not config.TABLE_NAME.fullmatch(name) or not ids.MODEL_ID_RE.match(repo):
            raise UsageError(
                f"--weights {shown(pair)}: give NAME=org/repo, NAME 1 to 31 lowercase letters, digits and -"
            )
        if name in out or repo == model or repo in {w["model"] for w in out.values()}:
            raise UsageError(f"--weights {shown(pair)}: each name and repo once (the model too)")
        meta = detect(repo, "main", target=target, init=True).meta
        out[name] = {"model": repo, "revision": meta.sha, "files": init_weight_names(meta.files)}
    return out


def init_source(text: str, user: UserConfig, region: str | None):
    """init's folder or S3 prefix (ship.sources). An S3 prefix is read as gpubox's operator role, as plan reads it."""
    from gpubox.ship.sources import source_of

    if not text.startswith("s3://"):
        return source_of(text, base=Path.cwd())
    from gpubox.targets.sagemaker import aws as sm_aws

    aws = sm_aws.connect(user, region=region, deployment=ids.new_id("init"), write=True)
    return source_of(text, s3=aws.client("s3"), region=aws.region)


def source_text(source, app_dir: Path) -> str:
    """gpubox.toml's `source`: the S3 URI, or the folder relative to the app dir (an app dir that moves with its
    model keeps working)."""
    import os

    from gpubox.ship.sources import LocalSource

    return os.path.relpath(source.root, app_dir) if isinstance(source, LocalSource) else source.uri


class ModelInit:
    """init <model> or --blank (on sagemaker, eks, or bedrock through BedrockInit)."""

    def write(self, req: InitRequest) -> InitDoc:
        """No model gets code of its own (human, 2026-10-13: "It is just a model, so we shouldn't have any thing
        special"). init chooses the task and engine as plan does, from the Hub files (no AWS call). A vLLM or TEI task
        gets gpubox.toml (with any [engine_args] the selection proposes from vendored data) and the catalog's example
        for its contract's primary route, and no app/. A Ray catalog task on SageMaker gets a complete app on the
        contract runtime (render_task_app: the task's default load and predict, an example per route; EDIT-marked load
        and predict when the default can't load the model, default-load-unfit) and the [invoke] of its primary route.
        Custom code, --blank, and EKS get the generic Ray Serve skeleton on the runtime, the generic [invoke] defaults
        and an example request. gpubox.toml records the task as plan reads it back (v 2: a choice, not the Hub's hint).
        `instance_type` (--instance-type) is written as gpubox.toml's instance_type, and the accelerator, the task and
        the engine follow it (init_type, init_choice)."""
        model_id, blank, target, instance_type, trust = (
            req.model_id,
            req.blank,
            req.target,
            req.instance_type,
            req.trust,
        )
        user = UserConfig.load()  # a bad config.toml stops here
        named_acc = init_type(instance_type, target)  # a type off the allowlist stops before any Hub call
        pairs = add_model_pairs(req.add_models)
        if any(r == model_id for _, r in pairs):
            raise UsageError(f"--add-model names {shown(model_id or '')}, the main model: name it once")
        if pairs and (blank or target != TargetName.SAGEMAKER or named_acc != "gpu"):
            raise UsageError(
                "--add-model needs a model ID, --on sagemaker and a GPU --instance-type (the type the models share)"
            )
        source = None
        if is_source(model_id):
            if target == TargetName.BEDROCK:
                raise GpuboxError(
                    "preflight",
                    "bad-config",
                    f"{shown(model_id or '')} is a folder or an S3 prefix: Bedrock serves only its own models",
                    "deploy it --on sagemaker (the default) or --on eks",
                )
            source = init_source(model_id or "", user, req.region)
        if target == TargetName.BEDROCK:
            return BedrockInit().write(req)
        warnings: list[dict] = []
        engine, proposed, mask = "ray", {}, None
        if blank:
            if model_id:
                raise UsageError("init takes a model ID or --blank, not both")
            if req.dir is None:
                raise UsageError("init --blank needs --dir <path> for the new app")
            app_dir, app_name, model, revision, task, acc, gated, files = (
                state.resolved(req.dir),
                ids.slugify(req.dir.name),
                "",
                "",
                None,
                named_acc or "cpu",
                False,
                [],
            )
        else:
            if source is None and (not model_id or not ids.MODEL_ID_RE.match(model_id)):
                if model_id and ids.BEDROCK_MODEL_RE.match(model_id):
                    raise UsageError(f"{shown(model_id)} is a Bedrock model ID: add --on bedrock")
                raise UsageError(
                    "init needs a Hugging Face model ID like org/name, a model folder (./my-model), an "
                    "s3://<bucket>/<prefix>, or --blank --dir <path>"
                )
            found = detect(
                model_id or "", "main", target=target, init=True, source=source
            )  # SageMaker's sizes refuse only a SageMaker init (M1)
            model_id = found.meta.repo  # a folder's or prefix's local/<name> or s3/<name> (ship.sources)
            app_dir = state.resolved(req.dir or Path.cwd() / ids.app_dir_name(model_id))
            gated = found.meta.gated
            from gpubox.ship.weights import dropped_formats  # boto3 on first use only

            dropped = dropped_formats(found.meta.files)
            if dropped:
                warnings.append(
                    {
                        "code": "weights-format-dropped",
                        "message": f"{model_id}'s weights are only "
                        f"{', '.join(dropped)}, which gpubox's default selection doesn't stage: "
                        f"{dropped_fix(found.meta.files, dropped)} before gpubox plan",
                    }
                )
            chosen = init_choice(
                found.meta,
                found.files,
                target,
                named_acc or found.accelerator,
                # an EKS node type isn't ml.*
                instance_type=(instance_type or "") if target == TargetName.SAGEMAKER else "",
                region=resolve_region(req.region, None, user) or instances.HINT_REGION,
                custom=req.custom,
                trust=trust,
            )
            engine, proposed, mask = chosen.engine, chosen.proposed, found.files.tokenizer_config.get("mask_token")
            warnings += chosen.warnings
            # The revision is pinned to the commit init read (I7): the agent writes load() for these files, and plan
            # stages exactly them, not a later main.
            app_name, model, revision, task, acc, files = (
                ids.app_name(model_id),
                model_id,
                "" if source else found.meta.sha,  # a folder's digest is the plan's, read at each plan
                chosen.task,
                named_acc or chosen.accelerator,  # the named type decides the hardware
                init_weight_names(found.meta.files, code=engine not in ENGINE_PRESETS),
            )
        # --blank --weights: gpubox.toml's [weights] needs task custom
        task = task or ("custom" if req.weights else None)
        if trust and engine != "ray":  # the engine runs its own implementation: nothing of the repo's would run
            warnings.append(
                {
                    "code": "trust-remote-code-unused",
                    "message": f"{engine} runs its own implementation "
                    f'of {model}\'s model type, so gpubox.toml leaves trust_remote_code out; set engine = "ray" '
                    "(and trust_remote_code = true) to run the repo's own code instead",
                }
            )
            trust = False
        code_repos = {}
        if trust and model:  # spec E2: each repo auto_map names code in, pinned at the commit read, as [weights] are
            from gpubox.detect.hub import fetch
            from gpubox.serve_runtime.remote_code import refs

            for repo in sorted({r.split("--", 1)[0] for d in found.files.docs.values() for r in refs(d) if "--" in r}):
                if ids.MODEL_ID_RE.match(repo):  # anything else is plan's remote-code-other-repo
                    code_repos[repo] = fetch(repo, "main").sha
        extras = init_weights(req.weights, target=target, task=task or "", engine=engine, model=model)
        models = []
        for name, repo in pairs:  # part D: each repo read as the main one is, pinned to the commit read
            extra = detect(repo, "main", target=target, init=True)
            picked = add_model_choice(
                extra.meta,
                extra.files,
                target,
                named_acc,
                instance_type=instance_type or "",
                region=resolve_region(req.region, None, user) or instances.HINT_REGION,
            )
            models.append(model_spec(name, repo, extra.meta.sha, picked))
        _refuse_existing(app_dir)
        eks = None
        if target == TargetName.EKS:
            if not (req.context and req.namespace):
                raise UsageError(EKS_NEEDS_CONTEXT)
            from gpubox.targets.eks.kube import check_context  # lazy: the CLI imports without botocore

            check_context(req.context)
            eks = EksConfig(
                context=req.context, namespace=req.namespace, node_selector=eks_node_selector(instance_type)
            )
        dep = ids.new_id(app_name)
        preset = engine in ENGINE_PRESETS and bool(task)
        # EKS too (2026-11-03, first-user trial 4: it wrote the blank skeleton for a catalog task): its render sets the
        # GPUBOX_WEIGHTS, GPUBOX_CPUS and GPUBOX_GPUS the task app reads
        task_app = engine == "ray" and target in {TargetName.SAGEMAKER, TargetName.EKS} and is_task_app(task or "")
        unfit = ""
        # The engine serves the model: no app/, the contract's route and its catalog example. write_invoke's two
        # halves, in init's order: the example is written before gpubox.toml, which goes last (write_here, below; I1).
        if preset:
            invoke, example_bytes = init_invoke(task or "", engine, dep, mask)
            wrote: list[str] = []
        elif task_app:  # a Ray catalog task: a complete app on the contract runtime (study 6.1), its primary route
            invoke, example_bytes = init_invoke(task or "", engine, dep, mask)
            # Task 9's default-load-unfit: its reason, for the EDIT-marked load and predict init writes then
            unfit = unfit_reason(warnings)
            wrote = render_task_app(app_dir, task=task or "", deployment=dep, mask=mask_token(mask), unfit=unfit)
        else:
            invoke, example_bytes = INVOKE_DEFAULTS, EXAMPLE
            wrote = render_app(app_dir)  # the generic skeleton in app/
            fsops.create_tree(
                app_dir, {"requirements.txt": REQUIREMENTS_TEXT.encode()}
            )  # beside gpubox.toml, kept if there
        region = (
            resolve_region(req.region, None, user) if target in {TargetName.SAGEMAKER, TargetName.BEDROCK} else None
        )
        if target in {TargetName.SAGEMAKER, TargetName.BEDROCK} and not region:
            warnings.append(no_region_warning())
        if not model and not instance_type and acc == "cpu":  # own code, no type named: plan will place it on a CPU
            warnings.append(blank_cpu_warning())
        cfg = AppConfig(
            deployment=dep,
            app=app_name,
            model=model,
            revision=revision,
            template="",
            target=TargetName(target),
            region=region,
            eks=eks,
            task=task or "",
            invoke=invoke,
            engine_args=dict(proposed),
            # EKS: the task's own Ray app, whatever engine its catalog row lists first (EKS runs no TEI)
            engine="ray" if target == TargetName.EKS and task_app else "",
            instance_type=None if eks else instance_type,
            v=VERSION,
            weights={n: WeightsConfig(w["model"], w["revision"]) for n, w in extras.items()},
            models=tuple(models),
            trust_remote_code=trust,
            code_repos=code_repos,
            source=source_text(source, app_dir) if source else "",
        )
        entry = {
            **_entry(target, app_name, model, app_dir),
            # plan refuses app-not-written while app/deployment.py's load() or predict() is still unwritten (I1): the
            # skeleton's, or a task app's for a model its default can't load. None when init kept a deployment.py
            # that was already there, or wrote a complete task app (nothing to write).
            **({"skeleton_sha256": skeleton_sha256()} if CODE in wrote and (unfit or not task_app) else {}),
        }
        write_here(app_dir, cfg, entry, invoke, example_bytes)  # the example, gpubox.toml, then the index (I1)
        # --blank: plan uses task custom (blank_selection); gpubox.toml leaves it out, so init reports it here
        reported = task or ("custom" if blank else None)
        return InitDoc(
            deployment=dep,
            app_dir=str(app_dir),
            model=model,
            revision=revision,
            task=reported,
            accelerator=acc,
            instance_type=instance_type,  # --instance-type, as gpubox.toml records it; None when plan picks
            target=target,
            gated=gated,
            engine=engine,
            routes=init_routes(reported or "", engine, dep),
            ui_routes=init_ui_routes(reported or "", engine, dep),
            # docs M4: an unfit task app edits its deployment.py only; requirements.txt is for what the image lacks
            edit=[] if preset or (task_app and not unfit) else list(EDIT[:1] if task_app else EDIT),
            files=files,
            engine_args=dict(proposed),
            warnings=warnings,
            weights=extras or None,
        )


class BedrockInit:
    """init --on bedrock (B3)."""

    def write(self, req: InitRequest) -> InitDoc:
        """The model ID is data. gpubox.toml (v 3: target bedrock, task chat) and the catalog's chat example
        (max_tokens 16), no app/, no Hub or AWS call: plan checks the model live (Task 5)."""
        from gpubox.contracts import catalog

        model_id = req.model_id
        if req.blank or not model_id or not ids.BEDROCK_MODEL_RE.match(model_id):
            raise UsageError(
                "init --on bedrock needs a Bedrock model ID like <provider>.<name> or a geographic profile's "
                "<geo>.<provider>.<name> (us., eu., apac., jp., au.)"
            )
        app_dir = state.resolved(req.dir or Path.cwd() / ids.bedrock_dir_name(model_id))
        _refuse_existing(app_dir)
        app_name = ids.slugify(model_id)
        dep = ids.new_id(app_name)
        invoke = InvokeConfig(
            content_type="application/json",
            accept="application/json",
            custom_attributes=None,
            example="examples/chat.json",
        )
        cfg = AppConfig(
            deployment=dep,
            app=app_name,
            model=model_id,
            revision="",
            template="",
            target=TargetName.BEDROCK,
            region=resolve_region(req.region, None, UserConfig.load()),
            task="chat",
            invoke=invoke,
            v=VERSION,
        )
        entry = _entry(TargetName.BEDROCK, app_name, model_id, app_dir)
        write_here(app_dir, cfg, entry, invoke, catalog.load().example("chat.json"))
        return InitDoc(
            deployment=dep,
            app_dir=str(app_dir),
            model=model_id,
            revision="",
            task="chat",
            accelerator=None,
            instance_type=None,
            target=TargetName.BEDROCK,
            gated=False,
            engine="bedrock",
            routes=["/v1/chat/completions"],
            ui_routes=[],
            edit=[],
            files=[],
            engine_args={},
            warnings=[],
        )


class ImageInit:
    """init --image <uri> [--model <id>] (spec 2.4)."""

    def write(self, req: InitRequest) -> InitDoc:
        """Your own container serves, so there is no app/ and no engine. gpubox.toml (v 3) records the image, the
        generic [invoke] (JSON in and out, the example request), and, with --model, the Hub model pinned to the commit
        init read (gpubox stages it at /opt/ml/model; no repo code, as image_prepare). No AWS call; the digest is
        pinned at plan."""
        image, model_id, instance_type = req.image or "", req.model, req.instance_type
        user = UserConfig.load()  # a bad config.toml stops here
        named_acc = init_type(instance_type, TargetName.SAGEMAKER)
        m = config.ECR_URI.match(image)
        if not m:
            raise UsageError("--image must be an ECR image URI, <account>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag>")
        if model_id and not ids.MODEL_ID_RE.match(model_id):
            raise UsageError("--model must be a Hugging Face model ID like org/name")
        app_name = ids.slugify(m["repo"].rsplit("/", 1)[-1])
        app_dir = state.resolved(req.dir or Path.cwd() / app_name)
        _refuse_existing(app_dir)
        model = revision = ""
        files: list[str] = []
        gated = False
        if model_id:  # after the app-dir check: a refusal makes no Hub call
            found = detect(model_id, "main", target=TargetName.SAGEMAKER, init=True)
            gated, model, revision = found.meta.gated, model_id, found.meta.sha
            files = init_weight_names(found.meta.files, code=False)
        dep = ids.new_id(app_name)
        invoke = InvokeConfig(
            content_type="application/json", accept="application/json", example="examples/request.json"
        )
        cfg = AppConfig(
            deployment=dep,
            app=app_name,
            model=model,
            revision=revision,
            template="",
            target=TargetName.SAGEMAKER,
            region=resolve_region(req.region, None, user),
            task="",
            invoke=invoke,
            image=image,
            instance_type=instance_type,
            v=VERSION,
        )
        entry = _entry(TargetName.SAGEMAKER, app_name, model, app_dir)
        write_here(app_dir, cfg, entry, invoke, EXAMPLE)  # the example, gpubox.toml, then the index (I1)
        return InitDoc(
            deployment=dep,
            app_dir=str(app_dir),
            model=model,
            revision=revision,
            task=None,
            accelerator=named_acc or "cpu",
            instance_type=instance_type,
            target=TargetName.SAGEMAKER,
            gated=gated,
            image=image,
            engine="image",
            routes=[],
            ui_routes=[],
            edit=[],
            files=files,
            engine_args={},
            warnings=[],
        )


class TrainInit:
    """train init (target sagemaker-training, or eks-training with --on eks)."""

    def write(self, req: InitRequest) -> InitDoc:
        """Like init's generic skeleton (ModelInit), for a SageMaker training job: gpubox.toml (target
        sagemaker-training, [code] dir = "train", [train] defaults), train/train.py, requirements.txt, no example
        request and no data/ (anything there is uploaded as training data). A model ID is pinned to the commit read.
        `target` eks (spec 2026-11-06 B): target eks-training, [eks] in S3 mode with --instance-type as its node type,
        on demand, and requirements.txt pins the pyarrow Ray Train needs."""
        model_id, instance_type = req.model_id, req.instance_type
        user = UserConfig.load()
        types = instances.training()
        eks = None
        if req.target == TargetName.EKS:
            if not (req.context and req.namespace):
                raise UsageError("train init " + EKS_NEEDS_CONTEXT)
            from gpubox.targets.eks.kube import check_context  # lazy: the CLI imports without botocore

            check_context(req.context)
            eks = EksConfig(
                context=req.context, namespace=req.namespace, node_selector=eks_node_selector(instance_type, gpu=True)
            )
        itype = instance_type or instances.DEFAULT_TRAINING
        if eks is None and itype not in types:
            raise UsageError(
                f"--instance-type must be a training type: {', '.join(instances.shortlist(types))}"
                f"{instances.did_you_mean(itype, types, training=True)}"
            )
        model = revision = ""
        gated = False
        files: list[str] = []
        if model_id:
            if not ids.MODEL_ID_RE.match(model_id):
                raise UsageError("train init needs a Hugging Face model ID like org/name, or --dir <path> for no model")
            app_dir = state.resolved(req.dir or Path.cwd() / f"{ids.app_dir_name(model_id)}-train")
        elif req.dir is None:
            raise UsageError("train init needs a model ID or --dir <path> for the new run")
        else:
            app_dir = state.resolved(req.dir)
        app_name = ids.app_name(model_id) if model_id else ids.slugify(app_dir.name)
        _refuse_existing(app_dir)
        if model_id:  # after the app-dir check: a refusal makes no Hub call
            found = detect(model_id, "main", target=TargetName.SAGEMAKER, init=True)
            model, revision, gated = model_id, found.meta.sha, found.meta.gated
            files = init_weight_names(found.meta.files)
        dep = ids.new_id(app_name)
        render_train(app_dir)
        # Ray Train imports pyarrow: a GPU run's ray-llm image has it, the CPU Ray image doesn't
        pinned = f"{PYARROW}=={TRAIN_PYARROW}\n" if eks and not instance_type else ""
        fsops.create_tree(app_dir, {"requirements.txt": (TRAIN_REQUIREMENTS + pinned).encode()})
        target = TargetName.EKS_TRAINING if eks else TargetName.SAGEMAKER_TRAINING
        cfg = AppConfig(
            deployment=dep,
            app=app_name,
            model=model,
            revision=revision,
            template="",
            target=target,
            region=None if eks else resolve_region(req.region, None, user),
            instance_type=None if eks else itype,
            code=CodeConfig(dir="train"),
            train=TrainConfig(spot=eks is None),
            eks=eks,
            v=VERSION,
        )
        write_here(app_dir, cfg, _entry(target, app_name, model, app_dir), None)  # gpubox.toml, then the index (I1)
        return InitDoc(
            deployment=dep,
            app_dir=str(app_dir),
            model=model,
            revision=revision,
            task=None,
            accelerator="gpu" if eks or types[itype]["gpu"] else "cpu",
            instance_type=instance_type if eks else itype,
            target=target,
            gated=gated,
            engine="train",
            routes=[],
            ui_routes=[],
            edit=list(TRAIN_EDIT),
            files=files,
            engine_args={},
            warnings=[],
        )


def initialize(req: InitRequest) -> InitDoc:
    """init's two modes, after its flag checks (InitRequest.validate): a model ID or --blank (ModelInit), or --image
    (ImageInit). deploy's auto-init runs this too."""
    req.validate()
    writer: Initializer = ModelInit() if req.image is None else ImageInit()
    return writer.write(req)
