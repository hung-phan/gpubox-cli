"""gpubox.toml v 3 (deployment spec 2, read as file v 3: ruling R1)."""

from pathlib import Path

import pytest

from gpubox import config
from gpubox.config import CodeConfig, dump_app, load_app_bytes, upgrade
from gpubox.errors import GpuboxError

P = Path("/apps/x/gpubox.toml")
HEAD = 'v = 3\ndeployment = "my-app-0a1b2c"\napp = "my-app"\nmodel = ""\nrevision = ""\ntarget = "sagemaker"\n'


def load(text: str):
    return load_app_bytes(text.encode(), P)


def refused(text: str) -> str:
    with pytest.raises(GpuboxError) as e:
        load(text)
    assert (e.value.cls, e.value.code) == ("preflight", "bad-config")
    return e.value.cause


def test_a_minimal_v3_file_loads_with_defaults():
    cfg = load(HEAD)
    assert cfg.v == 3 and cfg.network == "" and cfg.env == {} and cfg.code is None
    assert config.code_of(cfg) == CodeConfig(dir="app", entrypoint=None, requirements=None)


def test_engine_sglang_loads_from_gpubox_toml():
    assert load(HEAD + 'task = "text-to-video"\nengine = "sglang"\n').engine == "sglang"
    assert "`engine` must be one of ray, tei, vllm, sglang" in refused(HEAD + 'engine = "sglng"\n')


def test_every_v3_key_round_trips():
    text = HEAD + (
        'startup_timeout = "20m"\nnetwork = "open"\nwarm_window = "2h"\n'
        '[code]\ndir = "src"\nentrypoint = "serve:app"\nrequirements = "requirements.txt"\n'
        '[env]\nLOG_LEVEL = "info"\nMAX_BATCH = "16"\n'
    )
    cfg = load(text)
    assert (cfg.startup_timeout_s, cfg.network, cfg.warm_s) == (1200, "open", 7200)
    assert cfg.code == CodeConfig("src", "serve:app", "requirements.txt")
    assert cfg.env == {"LOG_LEVEL": "info", "MAX_BATCH": "16"}
    again = load(dump_app(cfg))
    assert again == cfg


@pytest.mark.parametrize(
    ("extra", "says"),
    [
        ('[code]\nsystem_packages = ["ffmpeg"]\n', "reserved for image builds"),
        ('[code]\ndir = "../x"\n', "one directory name"),
        ('[code]\ndir = "a/b"\n', "one directory name"),
        ('[code]\ndir = ".aws"\n', "one directory name"),  # DIR_NAME: never a dot name (.aws, .git, .venv)
        ('[code]\ndir = "node_modules"\n', "the bundle leaves out"),  # bundle.EXCLUDE_DIRS, bundled whole otherwise
        ('[code]\ndir = "__pycache__"\n', "the bundle leaves out"),
        ('[code]\nentrypoint = "no colon"\n', "module:attribute"),
        ('[code]\nrequirements = "uv.lock"\n', "uv export"),
        ('startup_timeout = "30s"\n', "1m to 60m"),
        ('startup_timeout = "2h"\n', "1m to 60m"),
        ('network = "none"\n', "isolated or open"),
        ('model_files = ["*.gguf"]\n', "needs `model`"),
        ('gpu_ami = "al2-ami-sagemaker-inference-gpu-3-1"\n', "needs `image`"),
        ('image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/x:v1"\nengine = "ray"\n', "engine or image"),
        # final review surface.4: an image never reads [engine_args], so the key would load and do nothing
        (
            'image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/x:v1"\n[engine_args]\nmax_model_len = 4096\n',
            "your image takes [env]",
        ),
        ('image = "docker.io/library/python:3.13"\n', "ECR image URI"),
        ('warm = "4h"\n', "warm_window"),
        ('warm_window = "5m"\n', '`warm_window` must be from "15m"'),  # the v 3 key's own name, never `warm`
        ('wake = "start"\nwarm_window = "none"\n', '`warm_window = "none"` needs `wake = "traffic"`'),
        ('[env]\nGPUBOX_X = "1"\n', "reserved"),
        ('[env]\nAWS_REGION = "us-east-1"\n', "reserved"),
        ('[env]\nPYTHONPATH = "/x"\n', "reserved"),  # engine (Ray) apps: gpubox owns it
        # every name render._container sets is refused here, so its clash check never meets a user's file
        ('[env]\nRAYSERVE_BACKEND_TIMEOUT = "120"\n', "reserved"),  # render.RAY_ENV
        ('[env]\nRAY_prestart_worker_first_driver = "1"\n', "reserved"),
        ('[env]\nHF_HUB_OFFLINE = "0"\n', "reserved"),  # render sets it on an isolated copy
        # a user's mistake is refused here with a user's fix, never by render.lint's "gpubox render bug" (spec 5)
        ('[env]\nMY_API_KEY = "x"\n', "looks like a secret"),
        ('[env]\nHFTOKEN = "x"\n', "looks like a secret"),
        ('[env]\nSECRETKEY = "x"\n', "looks like a secret"),
        ('[env]\nLOG_LEVEL = "hf_' + "a" * 34 + '"\n', "looks like a secret"),  # a token-shaped value
        ('[env]\nLOG_LEVEL = "sk-' + "a" * 40 + '"\n', "looks like a secret"),
        ('[env]\nPROCESS_COUNT = "4"\n', "security setting"),  # engine_env.FORBIDDEN_ENV, fullmatched
        ('[env]\nCUSTOM_FLAG = "1"\n', "security setting"),
        ('[env]\nTRUST_REMOTE_CODE = "1"\n', "security setting"),
        ('[env]\n"bad-key" = "1"\n', "[a-zA-Z_]"),
        ("[env]\nK = 1\n", "string"),
        ('[env]\nK = "' + "x" * 1025 + '"\n', "1024"),
    ],
)
def test_v3_refusals_name_the_fix(extra, says):
    assert says in refused(HEAD + extra)


def test_env_entry_and_size_caps():
    many = "".join(f'K{i} = "v"\n' for i in range(91))
    assert "90" in refused(HEAD + "[env]\n" + many)
    big = "".join(f'K{i} = "{"x" * 1000}"\n' for i in range(40))
    assert "32 KB" in refused(HEAD + "[env]\n" + big)


def test_image_allows_sagemaker_env_and_pythonpath():
    text = HEAD + 'image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/srv:v3"\n'
    text += '[env]\nSAGEMAKER_MODEL_SERVER_WORKERS = "2"\nPYTHONPATH = "/srv"\n'
    assert load(text).env["PYTHONPATH"] == "/srv"
    assert "looks like a secret" in refused(text + 'DB_PASSWORD = "x"\n')  # never a secret
    # spec 2.3 frees SAGEMAKER_* and PYTHONPATH for an image, nothing else: FORBIDDEN_ENV's other names are refused on
    # every container gpubox renders (spec 2.3's last [env] rule), so an image can't switch on what `engine =` refuses
    for name in ("PROCESS_COUNT", "TRUST_REMOTE_CODE", "VLLM_SERVER_DEV_MODE", "SM_VLLM_TRUST_REMOTE_CODE"):
        assert "security setting" in refused(text + f'{name} = "1"\n'), name
    assert "reserved" in refused(text + 'HF_HUB_OFFLINE = "0"\n')  # render's image branch sets it on an isolated copy


def test_image_refuses_entrypoint_and_requirements():
    base = HEAD + 'image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/srv:v3"\n'
    assert "your image decides what runs" in refused(base + '[code]\nentrypoint = "a:b"\n')
    assert "your image decides what runs" in refused(base + '[code]\nrequirements = "requirements.txt"\n')


@pytest.mark.parametrize("key", sorted(config.V3_KEYS - {"warm_window"}))
def test_v3_keys_in_a_v2_file_point_at_init_upgrade(key):
    text = HEAD.replace("v = 3", "v = 2") + f'{key} = "x"\n'
    assert "gpubox init --upgrade" in refused(text)


@pytest.mark.parametrize("target", ["bedrock", "cluster"])
@pytest.mark.parametrize("extra", ['startup_timeout = "20m"\n', '[code]\ndir = "app"\n', '[env]\nLOG_LEVEL = "info"\n'])
def test_code_env_and_startup_timeout_apply_only_to_sagemaker(target, extra):
    """Spec 2.3's Bedrock row: a target that runs no gpubox container refuses them, never loads and ignores them."""
    text = HEAD.replace('target = "sagemaker"', f'target = "{target}"') + extra
    # M2a: bedrock refuses them first among its endpoint keys (config.NOT_FOR_BEDROCK)
    assert ("is for endpoints" if target == "bedrock" else "apply only to target sagemaker") in refused(text)


def test_v1_and_v2_files_load_unchanged():
    hint = HEAD.replace("v = 3", "v = 1") + 'task = "text-generation"\nwarm = "4h"\n'  # a v1 file: the Hub's tag
    for v, text in ((1, hint), (2, HEAD.replace("v = 3", "v = 2") + 'warm = "4h"\n')):
        cfg = load(text)
        assert cfg.v == v and cfg.warm_s == 4 * 3600
        assert dump_app(cfg).startswith(f"v = {v}\n")
    # A task-less v1 file is written as v 2, as today: only a hint keeps v = 1 (config.py:434 on main)
    bare = load(HEAD.replace("v = 3", "v = 1") + 'warm = "4h"\n')
    assert (bare.v, bare.task_hint) == (1, False) and dump_app(bare).startswith("v = 2\n")


def test_upgrade_is_pure_and_idempotent():
    from_v, new = upgrade((HEAD.replace("v = 3", "v = 2") + 'warm = "2h"\n').encode(), P)
    assert (from_v, new.v, new.deployment, new.warm_s) == (2, 3, "my-app-0a1b2c", 7200)
    assert 'warm_window = "2h"' in dump_app(new) and "\nwarm =" not in dump_app(new)
    assert upgrade(dump_app(new).encode(), P) == (3, new)


def test_upgrade_takes_a_v2_file_that_already_has_v3_keys():
    """The refusal of v 3 keys in a v2 file says to run gpubox init --upgrade; that upgrade must then work."""
    text = HEAD.replace("v = 3", "v = 2") + 'warm = "2h"\nstartup_timeout = "20m"\n[env]\nLOG_LEVEL = "info"\n'
    assert "gpubox init --upgrade" in refused(text)
    from_v, new = upgrade(text.encode(), P)
    assert (from_v, new.v, new.warm_s, new.startup_timeout_s, new.env) == (2, 3, 7200, 1200, {"LOG_LEVEL": "info"})
    with pytest.raises(GpuboxError) as e:  # the v 3 checks still run on what upgrade implies
        upgrade((HEAD.replace("v = 3", "v = 2") + '[env]\nGPUBOX_X = "1"\n').encode(), P)
    assert e.value.code == "bad-config" and "reserved" in e.value.cause


def test_upgrade_of_a_v1_hint_file_drops_the_hint():
    """One rule: a v1 file's `task` was the Hub's pipeline_tag, a hint; upgrade drops it, and plan chooses the task
    from the Hub as it does for a file with none."""
    from_v, new = upgrade((HEAD.replace("v = 3", "v = 1") + 'task = "text-generation"\n').encode(), P)
    assert (from_v, new.v, new.task, new.task_hint) == (1, 3, "", False)
    assert "\ntask =" not in dump_app(new)
    assert upgrade(dump_app(new).encode(), P) == (3, new)


def test_model_files_image_and_gpu_ami_round_trip():
    img = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/srv:v3"
    text = HEAD.replace('model = ""', 'model = "org/name"') + f'model_files = ["*Q4_K_M.gguf"]\nimage = "{img}"\n'
    text += 'gpu_ami = "al2-ami-sagemaker-inference-gpu-3-1"\n'
    cfg = load(text)
    assert (cfg.model_files, cfg.image, cfg.gpu_ami) == (("*Q4_K_M.gguf",), img, "al2-ami-sagemaker-inference-gpu-3-1")
    assert load(dump_app(cfg)) == cfg


def test_trust_remote_code_is_a_ray_apps_v3_key_and_bad_config_elsewhere():
    """Part B: the human's opt-in, written only when set; an engine, an image, Bedrock and training refuse it."""
    head = HEAD.replace('model = ""', 'model = "org/name"')
    cfg = load(head + "trust_remote_code = true\n")
    assert cfg.trust_remote_code and "trust_remote_code = true" in dump_app(cfg) and load(dump_app(cfg)) == cfg
    assert not load(head + "trust_remote_code = false\n").trust_remote_code
    assert "trust_remote_code" not in dump_app(load(head))  # without the key: the file as before
    assert "must be true or false" in refused(head + 'trust_remote_code = "yes"\n')
    for engine in ("vllm", "tei", "sglang"):
        assert "only with a Ray app" in refused(head + f'trust_remote_code = true\nengine = "{engine}"\n')
    assert load(head + 'trust_remote_code = true\nengine = "ray"\n').trust_remote_code
    img = 'image = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/srv:v3"\n'
    assert "only with a Ray app" in refused(head + "trust_remote_code = true\n" + img)
    bedrock = 'v = 3\ndeployment = "my-app-0a1b2c"\napp = "my-app"\nmodel = "anthropic.x"\nrevision = ""\n'
    assert "is for endpoints" in refused(bedrock + 'target = "bedrock"\ntask = "chat"\ntrust_remote_code = true\n')
    training = head.replace('"sagemaker"', '"sagemaker-training"') + "trust_remote_code = true\n"
    assert "`trust_remote_code` is for deployments" in refused(training)
    v2 = head.replace("v = 3", "v = 2") + "trust_remote_code = true\n"
    assert "need v = 3" in refused(v2)
    assert upgrade(v2.encode(), P)[1].trust_remote_code  # init --upgrade carries it


@pytest.mark.parametrize(
    ("extra", "says"),
    [
        ("model_files = []\n", "relative globs"),
        ('model_files = ["/abs"]\n', "relative globs"),
        ('gpu_ami = "nope"\nimage = "123456789012.dkr.ecr.us-east-1.amazonaws.com/gpubox/srv:v3"\n', "one of"),
        ("code = 1\n", "must be a table"),
        ("env = 1\n", "must be a table"),
    ],
)
def test_more_v3_refusals(extra, says):
    text = HEAD.replace('model = ""', 'model = "org/name"') + extra
    assert says in refused(text)


def test_scale_preset_values_and_round_trip():
    assert "must be one of demo, warm, auto, fixed" in refused(HEAD + '[scale]\npreset = "burst"\n')
    assert "must be one of demo, warm, auto, fixed" in refused(HEAD + "[scale]\npreset = 1\n")
    warm = load(HEAD + '[scale]\npreset = "warm"\ngoal = "cost"\n')
    assert (warm.preset, warm.idle, warm.goal, config.bounds(warm)[0]) == ("warm", "off", "cost", 1)
    assert 'preset = "warm"' in dump_app(warm) and load(dump_app(warm)).preset == "warm"
    demo = load(HEAD + '[scale]\ngoal = "cost"\n')
    assert (demo.preset, config.bounds(demo)[0]) == ("demo", 0) and "preset" not in dump_app(demo)
    assert "is the warm preset" in refused(HEAD + 'idle = "off"\n[scale]\npreset = "demo"\n')


def test_scale_hold_and_idle_after_load_round_trip_and_are_bounded():
    cfg = load(HEAD + '[scale]\nhold = "3h"\nidle_after = "45m"\n')
    assert (cfg.hold_s, cfg.idle_after_s, cfg.preset) == (3 * 3600, 45 * 60, "demo")
    assert load(dump_app(cfg)).hold_s == 3 * 3600 and load(dump_app(cfg)).idle_after_s == 45 * 60
    assert load(HEAD + '[scale]\nidle_after = "24h"\n').idle_after_s == 86400  # CloudWatch: 1440 x 60 s, the cap
    for key in ("hold", "idle_after"):
        for bad in ('"14m"', '"25h"', '"3d"', "3", '"none"'):
            assert f'`scale.{key}` must be from "15m" to "24h"' in refused(HEAD + f"[scale]\n{key} = {bad}\n")
    assert load(HEAD).hold_s is None and load(HEAD).idle_after_s is None  # unset: today's render and hash


def test_a_hold_needs_scale_to_zero_and_fits_the_warm_window():
    for floor in ('preset = "warm"', 'preset = "auto"\nmin = 1\nmax = 2', 'preset = "fixed"\nmax = 2'):
        assert "a hold needs scale to zero" in refused(HEAD + f'[scale]\n{floor}\nhold = "1h"\n')
    assert "is longer than warm_window" in refused(HEAD + 'warm_window = "2h"\n[scale]\nhold = "3h"\n')
    ok = load(HEAD + 'wake = "traffic"\nwarm_window = "none"\n[scale]\nhold = "24h"\n')  # no window: up to 24 h
    assert ok.hold_s == 86400


def test_idle_after_needs_scale_to_zero():  # review L4: refused, never a silent switch to all-at-once to the floor
    for floor in ('preset = "warm"', 'preset = "auto"\nmin = 1\nmax = 3', 'preset = "fixed"\nmax = 2'):
        assert "idle_after needs scale to zero" in refused(HEAD + f'[scale]\n{floor}\nidle_after = "1h"\n')


def test_min_alone_means_auto_with_max_at_least_min():
    cfg = load(HEAD + "[scale]\nmin = 2\n")
    assert (cfg.preset, cfg.scale_min, cfg.scale_max, cfg.idle) == ("auto", 2, 2, "off")
    cfg = load(HEAD + "[scale]\nmin = 1\nmax = 3\n")
    assert (cfg.preset, cfg.scale_min, cfg.scale_max) == ("auto", 1, 3)
    assert "go with preset" in refused(HEAD + '[scale]\npreset = "demo"\nmin = 1\n')  # an explicit preset still rules


EKS = HEAD.replace('"sagemaker"', '"eks"') + '[eks]\ncontext = "c"\nnamespace = "n"\n'


def test_hold_and_routing_are_refused_on_eks():  # SageMaker options: never a key that loads and does nothing
    load(EKS)  # the eks table itself is fine
    assert "`scale.hold` applies only to target sagemaker" in refused(EKS + '[scale]\nhold = "1h"\n')
    assert "`scale.routing` applies only to target sagemaker" in refused(EKS + '[scale]\nrouting = "random"\n')
    assert load(EKS + '[scale]\nidle_after = "1h"\n').idle_after_s == 3600  # Serve's downscale_to_zero_delay_s
    other = HEAD.replace('"sagemaker"', '"cluster"') + '[scale]\nidle_after = "1h"\n'
    assert "`scale.idle_after` applies only to targets sagemaker and eks" in refused(other)


def test_eks_scale_takes_up_to_64_replicas_and_the_two_delays_and_round_trips():
    """2026-10-29: [scale] drives Ray Serve on EKS: max up to EKS_MAX_REPLICAS (SageMaker's stays SCALE_MAX), and
    scale_out_after / scale_in_after from 1 s to 1 h, EKS only."""
    cfg = load(EKS + '[scale]\nmin = 2\nmax = 64\ntarget = 4\nscale_out_after = "10s"\nscale_in_after = "5m"\n')
    assert (cfg.preset, cfg.scale_min, cfg.scale_max, cfg.idle) == ("auto", 2, 64, "off")
    assert (cfg.scale_target, cfg.scale_out_s, cfg.scale_in_s) == (4.0, 10, 300)
    assert load(dump_app(cfg)) == cfg
    assert "`scale.max` must be a whole number from 1 to 64" in refused(EKS + '[scale]\npreset = "fixed"\nmax = 65\n')
    assert "`scale.max` must be a whole number from 1 to 4" in refused(HEAD + '[scale]\npreset = "fixed"\nmax = 5\n')
    assert "(1 to 64 replicas)" in refused(EKS + '[scale]\npreset = "auto"\n')
    assert load(EKS + '[scale]\nscale_in_after = "1h"\n').scale_in_s == 3600
    for key in ("scale_out_after", "scale_in_after"):
        for bad in ('"0s"', '"61m"', '"2h"', "30", '"none"'):
            assert f'`scale.{key}` must be from "1s" to "1h"' in refused(EKS + f"[scale]\n{key} = {bad}\n")
        assert f"`scale.{key}` applies only to target eks" in refused(HEAD + f'[scale]\n{key} = "30s"\n')
    assert (load(EKS).scale_out_s, load(EKS).scale_in_s) == (None, None)


def test_rerank_template_needs_both_placeholders_and_round_trips():
    """E1 (the real run): the Ray rerank app's one string per pair, as a model card joins them."""
    head = HEAD.replace('model = ""', 'model = "org/name"')
    cfg = load(head + 'rerank_template = "question:{query} passage:{text}"\n')
    assert cfg.rerank_template == "question:{query} passage:{text}" and load(dump_app(cfg)) == cfg
    assert "rerank_template" not in dump_app(load(head))
    assert "{query} and {text}" in refused(head + 'rerank_template = "question:{query}"\n')


def test_logs_and_metrics_load_round_trip_and_default_to_30_days_and_detailed():
    """Spec 2026-11-09: [logs] retention_days (CloudWatch's values, default 30) and [metrics] detailed (default true),
    target sagemaker only; dump_app writes them only when not the default."""
    cfg = load(HEAD)
    assert (cfg.log_retention_days, cfg.detailed_metrics) == (30, True)
    assert "[logs]" not in dump_app(cfg) and "[metrics]" not in dump_app(cfg)
    cfg = load(HEAD + "[logs]\nretention_days = 7\n[metrics]\ndetailed = false\n")
    assert (cfg.log_retention_days, cfg.detailed_metrics) == (7, False)
    assert load(dump_app(cfg)) == cfg
    assert load(HEAD + "[logs]\n[metrics]\n") == load(HEAD)  # empty tables: the defaults
    assert (
        config.LOG_RETENTION_DAYS[0] == 1 and config.LOG_RETENTION_DAYS[-1] == 3653 and 30 in config.LOG_RETENTION_DAYS
    )


@pytest.mark.parametrize(
    ("extra", "says"),
    [
        ("[logs]\nretention_days = 8\n", "`logs.retention_days` must be one of CloudWatch's values: 1, 3, 5, 7"),
        ("[logs]\nretention_days = true\n", "`logs.retention_days` must be one of"),
        ('[logs]\nretention_days = "30"\n', "`logs.retention_days` must be one of"),
        ("[logs]\ndays = 30\n", "unknown keys ['days'] in [logs]"),
        ('logs = "30"\n', "[logs] must be a table"),
        ('[metrics]\ndetailed = "no"\n', "`metrics.detailed` must be true or false"),
        ("[metrics]\nfrequency = 10\n", "unknown keys ['frequency'] in [metrics]"),
        ("metrics = false\n", "[metrics] must be a table"),
    ],
)
def test_logs_and_metrics_refusals(extra, says):
    assert says in refused(HEAD + extra)


TRAIN = '[train]\ndata = "data"\n'
BEDROCK = HEAD.replace('model = ""', 'model = "vendor.model-a-v1:0"').replace(
    'target = "sagemaker"', 'target = "bedrock"\ntask = "chat"'
)


@pytest.mark.parametrize(
    ("text", "says", "fix"),
    [
        (HEAD.replace('"sagemaker"', '"sagemaker-training"') + TRAIN, "the account's, not gpubox's", "remove [logs]"),
        (EKS, "an EKS app logs to its cluster's log groups", "gpubox cluster create --log-retention-days N"),
        (
            EKS.replace('"eks"', '"eks-training"', 1) + TRAIN,
            "its cluster's log groups",
            "gpubox cluster create --log-retention-days N",
        ),
        (BEDROCK, "Bedrock has no log groups of gpubox's", "remove [logs]"),
    ],
    ids=["sagemaker-training", "eks", "eks-training", "bedrock"],
)
def test_logs_is_bad_config_off_sagemaker_with_the_fix_that_applies(text, says, fix):
    with pytest.raises(GpuboxError) as e:
        load(text + "[logs]\nretention_days = 7\n")
    assert (e.value.code, says in e.value.cause, fix in e.value.fix) == ("bad-config", True, True)
    assert "[metrics] applies only to target sagemaker" in refused(text + "[metrics]\ndetailed = false\n")
