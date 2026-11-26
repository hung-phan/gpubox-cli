from dataclasses import replace

import pytest

from gpubox import config, instances
from gpubox.config import AwsConfig, EksConfig, UserConfig, load_app, resolve_region, write_app
from gpubox.errors import GpuboxError
from tests.harness.helpers import PRICE

pytestmark = pytest.mark.usefixtures("gpubox_home")  # a private HOME: nothing here reads the real ~/.gpubox

DEP = "gliner2-base-v1-3fa9c2"
GOOD = f"""v = 1
deployment = "{DEP}"
app = "gliner2-base-v1"
model = "fastino/gliner2-base-v1"
revision = "main"
template = "gliner2"
target = "sagemaker"
region = "us-east-1"
instance_type = "ml.c6i.xlarge"
idle = "on"
"""


def _write(tmp_path, text):
    p = tmp_path / "gpubox.toml"
    p.write_text(text)
    return p


def test_round_trip(tmp_path):
    cfg = load_app(_write(tmp_path, GOOD))
    assert cfg.instance_type == "ml.c6i.xlarge" and cfg.eks is None
    write_app(tmp_path / "again.toml", cfg)
    # a task-less v1 file is written as v 2 (dump_app), so only its `v` differs
    assert replace(load_app(tmp_path / "again.toml"), v=cfg.v) == cfg


@pytest.mark.parametrize("extra", ['token = "hf_x"', 'aws_secret_access_key = "x"', "approved = true"])
def test_unknown_key_rejected(tmp_path, extra):
    with pytest.raises(GpuboxError) as e:
        load_app(_write(tmp_path, GOOD + extra + "\n"))
    assert e.value.code == "bad-config" and e.value.exit_code == 10


def test_instance_outside_allowlist_rejected(tmp_path):
    with pytest.raises(GpuboxError, match="allowlist") as e:  # a type the catalog leaves out says why
        load_app(_write(tmp_path, GOOD.replace("ml.c6i.xlarge", "ml.inf2.xlarge")))
    assert "ml.inf2.xlarge is left out of gpubox's catalog: gpubox has no Neuron or Habana engine" in e.value.cause


def test_shortlist_names_three_and_a_typo_gets_a_suggestion(tmp_path):
    assert len(instances.shortlist([f"ml.x{i}.large" for i in range(200)])) == 3
    assert instances.did_you_mean("ml.g6.xlarg", instances.load()).startswith("; did you mean ml.g6.xlarge or ")
    assert instances.did_you_mean("ml.zz9.huge", instances.load()) == ""
    small = instances.did_you_mean("ml.c5.large", instances.load())  # a type below the size floor, by its name
    assert small == "; ml.c5.large is left out of gpubox's catalog: below the measured CPU copy shape"
    # training's own reasons (review M3): the K80 and V100 hosts by GPU, and no hosting-only reason
    old = instances.did_you_mean("ml.p3.2xlarge", instances.training(), training=True)
    assert old.endswith("an older GPU (K80 or V100) that gpubox's GPU table has no row for")
    assert "copy shape" not in instances.did_you_mean("ml.c5.large", instances.training(), training=True)
    with pytest.raises(GpuboxError, match=r"did you mean ml.g6.xlarge or "):
        load_app(_write(tmp_path, GOOD.replace("ml.c6i.xlarge", "ml.g6.xlarg")))


def test_eks_needs_its_table(tmp_path):
    text = GOOD.replace('target = "sagemaker"', 'target = "eks"').replace('instance_type = "ml.c6i.xlarge"\n', "")
    with pytest.raises(GpuboxError, match=r"\[eks\]"):
        load_app(_write(tmp_path, text))
    cfg = load_app(_write(tmp_path, text + '\n[eks]\ncontext = "c"\nnamespace = "ml-apps"\nship = "configmap"\n'))
    assert cfg.eks == EksConfig(context="c", namespace="ml-apps", ship="configmap")


def test_eks_table_only_with_target_eks(tmp_path):
    with pytest.raises(GpuboxError, match="only for targets eks and eks-training"):
        load_app(_write(tmp_path, GOOD + '\n[eks]\ncontext = "c"\nnamespace = "n"\n'))


def test_bad_deployment_id(tmp_path):
    with pytest.raises(GpuboxError, match="not a gpubox ID"):
        load_app(_write(tmp_path, GOOD.replace(DEP, "Not An Id")))


def test_missing_file_points_to_init(tmp_path):
    with pytest.raises(GpuboxError, match="not found") as e:
        load_app(tmp_path / "gpubox.toml")
    assert "gpubox init" in e.value.fix


def test_user_config_defaults_and_keys(tmp_path):
    assert UserConfig.load(tmp_path / "missing.toml").aws.stack == "gpubox"
    p = tmp_path / "config.toml"
    p.write_text('[aws]\nprofile = "dev"\nregion = "us-west-2"\n')
    u = UserConfig.load(p)
    assert (u.aws.profile, u.aws.region, u.aws.stack) == ("dev", "us-west-2", "gpubox")
    p.write_text('[aws]\niam_stack = "gpubox-iam"\n')  # the old two-stack keys are gone (human change 2026-10-11)
    with pytest.raises(GpuboxError, match="iam_stack"):
        UserConfig.load(p)
    # P6 salvage (R9): one operator role and no second factor, so main's MFA device key is an unknown key now
    p.write_text('[aws]\nregion = "us-east-1"\nmfa_serial = "arn:aws:iam::123456789012:mfa/me"\n')
    with pytest.raises(GpuboxError) as e:
        UserConfig.load(p)
    assert e.value.code == "bad-config" and "unknown keys ['mfa_serial'] in [aws]" in e.value.cause


def test_region_precedence(tmp_path):
    cfg = load_app(_write(tmp_path, GOOD))
    p = tmp_path / "c.toml"
    p.write_text('[aws]\nregion = "eu-west-1"\n')
    u = UserConfig.load(p)
    assert resolve_region("ap-south-1", cfg, u) == "ap-south-1"
    assert resolve_region(None, cfg, u) == "us-east-1"
    assert resolve_region(None, None, u) == "eu-west-1"


def test_region_falls_back_to_awss_own_sources(tmp_path, monkeypatch):
    """First-user trial 12: no gpubox region, so AWS_REGION, then AWS_DEFAULT_REGION, then the profile's own region
    (the chosen one: the flag's, else aws.profile, else AWS_PROFILE's); a profile botocore can't find gives none."""
    aws = tmp_path / "aws-config"
    aws.write_text(
        "[default]\nregion = ap-south-1\n[profile p]\nregion = eu-north-1\n[profile q]\nregion = sa-east-1\n"
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(aws))
    none, with_p = UserConfig(), UserConfig(aws=AwsConfig(profile="p"))
    assert resolve_region(None, None, none) == "ap-south-1"
    assert resolve_region(None, None, with_p) == "eu-north-1"
    assert resolve_region(None, None, with_p, "q") == "sa-east-1"
    monkeypatch.setenv("AWS_PROFILE", "q")
    assert resolve_region(None, None, none) == "sa-east-1"
    assert resolve_region(None, None, with_p) == "eu-north-1"  # aws.profile wins over AWS_PROFILE, as for credentials
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-west-2")
    assert resolve_region(None, None, with_p) == "us-west-2"
    monkeypatch.setenv("AWS_REGION", "eu-west-3")
    assert resolve_region(None, None, with_p) == "eu-west-3"
    assert resolve_region(None, None, UserConfig(aws=AwsConfig(region="eu-west-1"))) == "eu-west-1"  # gpubox's first
    assert resolve_region("ca-central-1", None, with_p) == "ca-central-1"
    for k in ("AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(k)
    assert resolve_region(None, None, UserConfig(aws=AwsConfig(profile="missing"))) is None


def test_allowlist_matches_the_interfaces_doc():
    a = instances.load()
    # interfaces 5.8: the generated catalog, with today's test types as sample rows (2026-10-21: ml.c7i.xlarge left
    # out, SageMaker refuses it for IC endpoints; tests/unit/test_multi_gpu.py pins the 8-GPU row)
    assert {"ml.c6i.xlarge", "ml.g6.xlarge", "ml.p4d.24xlarge"} <= set(a) and "ml.c7i.xlarge" not in a
    c6i = instances.price("ml.c6i.xlarge", "us-east-1")
    assert (c6i["usd"], c6i["source"]) == (PRICE["usd"], PRICE["source"]) and a["ml.c6i.xlarge"].arch == "amd64"
    assert (a["ml.c6i.xlarge"].gpu, a["ml.c6i.xlarge"].vcpu, a["ml.c6i.xlarge"].cores) == (None, 4, 2)
    # bandwidth and compute capability: NVIDIA's L4 datasheet; spike V read 8.9 from nvidia-smi on the IC; memory:
    # EC2's 22,888 MiB in GB, the vendor's 24 GB
    assert a["ml.g6.xlarge"].gpu == {
        "count": 1,
        "model": "L4",
        "memory_gb": 22888 * 2**20 / 1e9,
        "bandwidth_gbs": 300,
        "compute_capability": "8.9",
    }
    assert instances.price("ml.g6.xlarge", "us-east-1")["usd"] == 1.1267


@pytest.mark.parametrize(
    "old,new",
    [
        ("v = 1", "v = true"),
        ('model = "fastino/gliner2-base-v1"', 'model = "gliner2"'),
        ('model = "fastino/gliner2-base-v1"', 'model = "org/bad..name"'),
        ('model = "fastino/gliner2-base-v1"', 'model = "org/name\\n"'),  # TOML escape: a trailing newline
    ],
)
def test_bad_version_or_model_id_is_bad_config(tmp_path, old, new):
    with pytest.raises(GpuboxError) as e:
        load_app(_write(tmp_path, GOOD.replace(old, new)))
    assert e.value.code == "bad-config"


def test_the_version_says_whether_task_is_gpuboxs_choice_or_an_older_inits_hub_tag(tmp_path):
    """Task 7 M5: an init before Task 10 wrote the Hub's pipeline_tag as `task` (v 1): a hint, read as the tag it is.
    The new init writes the catalog task it chose (v 2): a choice. Each is written back as it was read."""
    old = load_app(_write(tmp_path, GOOD + 'task = "text-classification"\n'))
    new = load_app(_write(tmp_path, GOOD.replace("v = 1", "v = 2") + 'task = "text-classification"\n'))
    assert (old.task_hint, new.task_hint, load_app(_write(tmp_path, GOOD)).task_hint) == (True, False, False)
    for cfg, v in ((old, "v = 1"), (new, "v = 2")):
        again = tmp_path / v[-1] / "again.toml"  # write_app makes only a new file (R2)
        again.parent.mkdir()
        write_app(again, cfg)
        assert again.read_text().startswith(v) and load_app(again) == cfg
    with pytest.raises(GpuboxError, match="`v` must be 1, 2 or 3"):
        load_app(_write(tmp_path, GOOD.replace("v = 1", "v = 4")))


@pytest.mark.parametrize("idle", ['["on"]', "{ x = 1 }"])
def test_unhashable_idle_is_bad_config_not_an_internal_error(tmp_path, idle):
    with pytest.raises(GpuboxError) as e:
        load_app(_write(tmp_path, GOOD.replace('idle = "on"', f"idle = {idle}")))
    assert e.value.code == "bad-config" and e.value.exit_code == 10


@pytest.mark.parametrize("ship", ['["s3"]', "{ x = 1 }"])
def test_unhashable_eks_ship_is_bad_config_not_an_internal_error(tmp_path, ship):
    text = GOOD.replace('target = "sagemaker"', 'target = "eks"').replace('instance_type = "ml.c6i.xlarge"\n', "")
    with pytest.raises(GpuboxError) as e:
        load_app(_write(tmp_path, text + f'\n[eks]\ncontext = "c"\nnamespace = "n"\nship = {ship}\n'))
    assert e.value.code == "bad-config" and e.value.exit_code == 10


@pytest.mark.parametrize(
    ("old", "new", "says"),
    [
        ('app = "gliner2-base-v1"\n', "", "missing `app`"),
        ('app = "gliner2-base-v1"', "app = 1", "`app` must be a non-empty string"),
        ('target = "sagemaker"', 'target = "moon"', "`target` must be one of"),
        (
            'target = "sagemaker"',
            'target = "eks"',
            "applies only to target sagemaker",
        ),
    ],
)
def test_each_bad_field_is_named(tmp_path, old, new, says):
    with pytest.raises(GpuboxError) as e:
        load_app(_write(tmp_path, GOOD.replace(old, new)))
    assert e.value.code == "bad-config" and says in e.value.cause


@pytest.mark.parametrize(
    ("eks", "says"),
    [
        ("node_selector = { a = 1 }", "`eks.node_selector` must map strings to strings"),
        ("tolerations = [1]", "`eks.tolerations` must be a list of tables"),
        ('priority_class_name = "Has Space"', "`eks.priority_class_name` must be a PriorityClass name"),
        ("priority_class_name = 1", "`eks.priority_class_name` must be a PriorityClass name"),
        (f'priority_class_name = "{"a" * 254}"', "`eks.priority_class_name` must be a PriorityClass name"),
        ('spot = "yes"', "`eks.spot` must be true or false"),
        ("spot = 1", "`eks.spot` must be true or false"),
        ('efa = "yes"', "`eks.efa` must be true or false"),
        ("max_replicas = 3", "unknown keys ['max_replicas'] in [eks]"),  # 2026-10-29: [scale] max does it
        ('tracing = "off"', "`eks.tracing` must be true or false"),
        ("head_cpu = 4", "`eks.head_cpu` must be a CPU quantity from 0.5 to 64"),
        ('head_cpu = "0.4"', "`eks.head_cpu` must be a CPU quantity"),
        ('head_cpu = "65"', "`eks.head_cpu` must be a CPU quantity"),
        ('head_cpu = "2 CPU"', "`eks.head_cpu` must be a CPU quantity"),
        ('head_memory = "16G"', "`eks.head_memory` must be a memory quantity from 1Gi to 512Gi"),
        ('head_memory = "512Mi"', "`eks.head_memory` must be a memory quantity"),
        ('head_memory = "513Gi"', "`eks.head_memory` must be a memory quantity"),
    ],
)
def test_bad_eks_tables_are_named(tmp_path, eks, says):
    text = GOOD.replace('target = "sagemaker"', 'target = "eks"').replace('instance_type = "ml.c6i.xlarge"\n', "")
    with pytest.raises(GpuboxError) as e:
        load_app(_write(tmp_path, text + f'[eks]\ncontext = "c"\nnamespace = "n"\n{eks}\n'))
    assert e.value.code == "bad-config" and says in e.value.cause


def test_eks_takes_gpus_and_a_priority_class_and_writes_them_back(tmp_path):
    text = GOOD.replace('target = "sagemaker"', 'target = "eks"').replace('instance_type = "ml.c6i.xlarge"\n', "")
    path = _write(
        tmp_path,
        text.replace("v = 1", "v = 3").replace('target = "eks"', 'target = "eks"\ngpus = 2') + '[eks]\ncontext = "c"\n'
        'namespace = "n"\npriority_class_name = "team.services-1"\nspot = true\nefa = true\n',
    )
    cfg = load_app(path)
    assert cfg.eks is not None
    assert (cfg.gpus, cfg.eks.priority_class_name, cfg.eks.spot, cfg.eks.efa) == (2, "team.services-1", True, True)
    write_app(tmp_path / "again.toml", cfg)
    assert load_app(tmp_path / "again.toml") == cfg
    assert "spot" not in (tmp_path / "again.toml").read_text().replace("spot = true", "", 1)  # written once, as set
    plain = load_app(_write(tmp_path, text + '[eks]\ncontext = "c"\nnamespace = "n"\n')).eks
    assert plain is not None and not plain.spot and not plain.efa


def test_eks_tracing_is_on_by_default_and_only_off_is_written_back(tmp_path):
    """[eks] tracing (human 2026-10-29: "tracing should be on by default, not off"): absent is on; false is kept."""
    text = GOOD.replace('target = "sagemaker"', 'target = "eks"').replace('instance_type = "ml.c6i.xlarge"\n', "")
    on = load_app(_write(tmp_path, text + '[eks]\ncontext = "c"\nnamespace = "n"\n'))
    assert on.eks is not None and on.eks.tracing is True
    write_app(tmp_path / "on.toml", on)
    assert "tracing" not in (tmp_path / "on.toml").read_text()
    off = load_app(_write(tmp_path, text + '[eks]\ncontext = "c"\nnamespace = "n"\ntracing = false\n'))
    assert off.eks is not None and off.eks.tracing is False
    write_app(tmp_path / "off.toml", off)
    again = load_app(tmp_path / "off.toml").eks
    assert again is not None and again.tracing is False and "tracing = false" in (tmp_path / "off.toml").read_text()


def test_eks_head_size_overrides_parse_and_are_written_back(tmp_path):
    """[eks] head_cpu and head_memory (human 2026-10-30): Kubernetes quantities, each optional, kept as written."""
    text = GOOD.replace('target = "sagemaker"', 'target = "eks"').replace('instance_type = "ml.c6i.xlarge"\n', "")
    text = text.replace("v = 1", "v = 3")
    cfg = load_app(
        _write(tmp_path, text + '[eks]\ncontext = "c"\nnamespace = "n"\nhead_cpu = "1500m"\nhead_memory = "1536Mi"\n')
    )
    assert cfg.eks is not None and (cfg.eks.head_cpu, cfg.eks.head_memory) == ("1500m", "1536Mi")
    write_app(tmp_path / "again.toml", cfg)
    assert load_app(tmp_path / "again.toml") == cfg
    plain = load_app(_write(tmp_path, text + '[eks]\ncontext = "c"\nnamespace = "n"\nhead_memory = "16Gi"\n')).eks
    assert plain is not None and (plain.head_cpu, plain.head_memory) == (None, "16Gi")
    write_app(tmp_path / "plain.toml", load_app(tmp_path / "gpubox.toml"))
    assert "head_cpu" not in (tmp_path / "plain.toml").read_text()
    assert [config.cpu_cores(q) for q in ("2", "1.5", "500m")] == [2.0, 1.5, 0.5]
    assert [config.memory_gib(q) for q in ("16Gi", "1536Mi")] == [16.0, 1.5]


NAMESPACE_SAYS = "`eks.namespace` must be a Kubernetes namespace name (DNS-1123: a-z, 0-9 and -, at most 63)"
CONTEXT_SAYS = "`eks.context` must be printable ASCII with no spaces, at most 253 characters"


@pytest.mark.parametrize(
    ("context", "namespace", "says"),
    [
        ("c", "ml apps  cost:      x", NAMESPACE_SAYS),
        ("c", "ML-apps", NAMESPACE_SAYS),
        ("c", "-ml", NAMESPACE_SAYS),
        ("c", "n" * 64, NAMESPACE_SAYS),
        ("c", "", NAMESPACE_SAYS),
        ("ctx  deletes:   0", "ml-apps", CONTEXT_SAYS),
        ("ctx\\u202e", "ml-apps", CONTEXT_SAYS),
        ("c" * 254, "ml-apps", CONTEXT_SAYS),
    ],
)
def test_eks_context_and_namespace_are_names_the_card_can_show(tmp_path, context, namespace, says):
    """Task 17 review M-8: the consent card's where line shows gpubox.toml's (agent-writable) EKS context and namespace,
    so they are names, never free text: the namespace a DNS-1123 label (as Kubernetes takes it), the context
    printable ASCII with no space. The longest of each loads."""
    text = GOOD.replace('target = "sagemaker"', 'target = "eks"').replace('instance_type = "ml.c6i.xlarge"\n', "")
    with pytest.raises(GpuboxError) as e:
        load_app(_write(tmp_path, text + f'[eks]\ncontext = "{context}"\nnamespace = "{namespace}"\n'))
    assert e.value.code == "bad-config" and says in e.value.cause, e.value.cause
    ok = load_app(_write(tmp_path, text + f'[eks]\ncontext = "{"c" * 253}"\nnamespace = "{"n" * 63}"\n'))
    assert ok.eks is not None and (len(ok.eks.context), len(ok.eks.namespace)) == (253, 63)
    arn = "arn:aws:eks:us-east-1:123456789012:cluster/ml"
    named = load_app(_write(tmp_path, text + f'[eks]\ncontext = "{arn}"\nnamespace = "a-1"\n')).eks
    assert named is not None and named.context == arn


# ---- model-agnostic init (human, 2026-10-13): `template` is provenance only; `task` and `[invoke]` --------------


def test_a_file_from_the_old_gliner2_template_still_loads_and_keeps_it_as_provenance(tmp_path):
    """Back-compat: gpubox.toml files written by the removed GLiNER2 preset name `template = "gliner2"`. It loads, it
    round-trips, and nothing reads it for behaviour (v2: `template` is provenance only)."""
    cfg = load_app(_write(tmp_path, GOOD))
    assert cfg.template == "gliner2" and cfg.task == "" and cfg.invoke is None
    write_app(tmp_path / "again.toml", cfg)
    assert replace(load_app(tmp_path / "again.toml"), v=cfg.v) == cfg  # a task-less v1 file is written as v 2


def test_template_is_optional_and_any_string(tmp_path):
    cfg = load_app(_write(tmp_path, GOOD.replace('template = "gliner2"\n', "")))
    assert cfg.template == ""
    write_app(tmp_path / "again.toml", cfg)
    assert "template" not in (tmp_path / "again.toml").read_text()
    assert load_app(_write(tmp_path, GOOD.replace('"gliner2"', '"some-old-preset"'))).template == "some-old-preset"


INVOKE = """
[invoke]
content_type = "application/json"
accept = "application/json"
custom_attributes = "route=/predict"
example = "examples/request.json"
"""


def test_task_and_invoke_round_trip(tmp_path):
    from gpubox.config import InvokeConfig

    text = GOOD.replace('template = "gliner2"\n', 'task = "token-classification"\n') + INVOKE
    cfg = load_app(_write(tmp_path, text))
    assert cfg.task == "token-classification"
    assert cfg.invoke == InvokeConfig(
        content_type="application/json",
        accept="application/json",
        custom_attributes="route=/predict",
        example="examples/request.json",
    )
    write_app(tmp_path / "again.toml", cfg)
    assert replace(load_app(tmp_path / "again.toml"), v=cfg.v) == cfg  # a task-less v1 file is written as v 2
    assert load_app(_write(tmp_path, GOOD + "\n[invoke]\n")).invoke == InvokeConfig()  # every key is optional


@pytest.mark.parametrize(
    "invoke,match",
    [
        ('[invoke]\nbody = "{}"\n', "unknown keys"),
        ("[invoke]\ncontent_type = 1\n", "content_type"),
        ('[invoke]\ncontent_type = ""\n', "content_type"),
        ('[invoke]\naccept = "x\\u00e9"\n', "accept"),
        (f'[invoke]\ncustom_attributes = "{"a" * 1025}"\n', "custom_attributes"),
        ('[invoke]\nexample = "/etc/passwd"\n', "example"),
        ('[invoke]\nexample = "../outside.json"\n', "example"),
        ('[invoke]\nexample = ""\n', "example"),
        ('invoke = "route=/predict"\n', r"\[invoke\]"),
        ('[invoke]\ncustom_attributes = "route=/a/../b"\n', "custom_attributes"),
    ],
)
def test_bad_invoke_is_bad_config(tmp_path, invoke, match):
    text = GOOD + invoke if invoke.startswith("[") else invoke + GOOD
    with pytest.raises(GpuboxError, match=match) as e:
        load_app(_write(tmp_path, text))
    assert e.value.code == "bad-config"


@pytest.mark.parametrize("task", ['""', '"Text Generation"', "1", '"x/y"', '"ab\\n"'])
def test_bad_task_is_bad_config(tmp_path, task):
    with pytest.raises(GpuboxError, match="task") as e:
        load_app(_write(tmp_path, f"task = {task}\n" + GOOD))
    assert e.value.code == "bad-config"


def _base(tmp_path, body: str):
    head = 'v = 1\ndeployment = "m-3fa9c2"\napp = "m"\nmodel = "org/m"\nrevision = "main"\ntarget = "sagemaker"\n'
    return _write(tmp_path, head + body)


def _routes_of(cfg):
    assert cfg.invoke is not None
    return cfg.invoke.routes


def test_engine_goal_engine_args_and_routes_round_trip(tmp_path):
    from gpubox.config import dump_app

    p = _base(
        tmp_path,
        'engine = "vllm"\n[engine_args]\nmax_model_len = 4096\nhf_overrides = {architectures = ["X"]}\n'
        '[scale]\ngoal = "latency"\n[invoke]\ncustom_attributes = "route=/predict"\nroutes = ["/predict", "/score"]\n',
    )
    cfg = load_app(p)
    assert (cfg.engine, cfg.goal) == ("vllm", "latency")
    assert cfg.engine_args == {"max_model_len": 4096, "hf_overrides": {"architectures": ["X"]}}
    assert _routes_of(cfg) == ("/predict", "/score")
    p.write_text(dump_app(cfg))
    again = load_app(p)
    assert (again.engine, again.goal, again.engine_args, _routes_of(again)) == (
        cfg.engine,
        cfg.goal,
        cfg.engine_args,
        _routes_of(cfg),
    )


def test_defaults_when_absent(tmp_path):
    from gpubox.config import dump_app

    cfg = load_app(_base(tmp_path, ""))
    assert (cfg.engine, cfg.goal, cfg.engine_args) == ("", "balanced", {})
    text = dump_app(cfg)
    assert "engine" not in text and "[scale]" not in text  # defaults aren't written


def test_routes_are_normalized_and_deduplicated(tmp_path):
    cfg = load_app(_base(tmp_path, '[invoke]\nroutes = ["/a%2Fb", "/a/b", "/c"]\n'))
    assert _routes_of(cfg) == ("/a/b", "/c")
    assert _routes_of(load_app(_base(tmp_path, "[invoke]\nroutes = []\n"))) == ()


@pytest.mark.parametrize(
    "body,msg",
    [
        ('engine = "tgi"\n', "`engine` must be one of ray, tei, vllm"),
        ("engine = 1\n", "`engine` must be one of ray, tei, vllm"),
        ("engine = [1]\n", "`engine` must be one of ray, tei, vllm"),
        ('[scale]\ngoal = "fast"\n', "`scale.goal` must be one of balanced, latency, throughput, cost"),
        ("[scale]\ngoal = [1]\n", "`scale.goal` must be one of"),
        ('scale = "x"\n', "[scale] must be a table"),
        ('[scale]\npreset = "warm"\n', "`scale.preset` needs v = 3"),  # _base is a v 1 file
        ("[scale]\nbogus = 1\n", "unknown keys ['bogus'] in [scale]"),
        ("[engine_args]\nMaxLen = 1\n", "`engine_args` keys are lower-case"),
        ('[engine_args]\n"ab\\n" = 1\n', "`engine_args` keys are lower-case"),  # a trailing newline is not a word
        ('engine_args = "x"\n', "[engine_args] must be a table"),
        # cap + 1 (T-4): {"x": "<n y>"} serializes to n + 9 characters, so 4088 is 4097
        ('[engine_args]\nx = "' + "y" * (4096 - 9 + 1) + '"\n', "`engine_args` is over 4096 characters"),
        ('[invoke]\nroutes = ["predict"]\n', "`invoke.routes`"),
        ('[invoke]\nroutes = "/predict"\n', "`invoke.routes` must be a list"),
        ("[invoke]\nroutes = [1]\n", "`invoke.routes` must be a list"),
        (
            "[invoke]\nroutes = [" + ", ".join([f'"/r{i}"' for i in range(33)]) + "]\n",
            "`invoke.routes` must be a list",
        ),
    ],
)
def test_bad_values_are_refused(tmp_path, body, msg):
    with pytest.raises(GpuboxError) as e:
        load_app(_base(tmp_path, body))
    assert e.value.code == "bad-config" and msg in e.value.cause


def test_routes_at_the_cap_are_accepted(tmp_path):
    body = "[invoke]\nroutes = [" + ", ".join([f'"/r{i}"' for i in range(32)]) + "]\n"
    assert len(_routes_of(load_app(_base(tmp_path, body)))) == 32


def test_engine_args_at_the_cap_are_accepted(tmp_path):
    # {"x": "<n y>"} serializes to n + 9 characters
    body = '[engine_args]\nx = "' + "y" * (4096 - 9) + '"\n'
    assert len(load_app(_base(tmp_path, body)).engine_args["x"]) == 4096 - 9


_NASTY = "a\\u001b]52;c;eA==\\u0007\\r\\u202e\\u009b\u00e9"  # ESC, OSC 52, BEL, CR, bidi, C1 (TOML escapes)


@pytest.mark.parametrize(
    "body",
    [
        f'"{_NASTY}" = 1\n',
        f'[scale]\n"{_NASTY}" = 1\n',
        f'[invoke]\n"{_NASTY}" = 1\n',
        f'[engine_args]\n"{_NASTY}" = 1\n',
    ],
)
def test_file_text_in_an_error_cause_is_printable_ascii(tmp_path, body):
    with pytest.raises(GpuboxError) as e:
        load_app(_base(tmp_path, body))
    assert e.value.cause.isascii() and e.value.cause.isprintable()
    assert "unknown keys" in e.value.cause or "engine_args" in e.value.cause


@pytest.mark.parametrize(
    "old,new",
    [
        ('deployment = "m-3fa9c2"', 'deployment = "m\\u001b]52;c;eA==\\u0007\\u202e"'),
        ('model = "org/m"', 'model = "org/\\u001b\\u202e"'),
        ('target = "sagemaker"', 'target = "sagemaker"\ninstance_type = "\\u001b\\u202e"'),
    ],
)
def test_bad_ids_in_an_error_cause_are_printable_ascii(tmp_path, old, new):
    p = _base(tmp_path, "")
    p.write_text(p.read_text().replace(old, new))
    with pytest.raises(GpuboxError) as e:
        load_app(p)
    assert e.value.cause.isascii() and e.value.cause.isprintable()


def test_invalid_toml_error_is_printable_ascii(tmp_path):
    p = _write(tmp_path, 'k = "\x1b]52;c;eA==\x07\u202e\u00e9"\n')
    with pytest.raises(GpuboxError) as e:
        load_app(p)
    assert e.value.cause.isascii() and e.value.cause.isprintable()


def test_unknown_key_escapes_show_once_not_doubled(tmp_path):
    with pytest.raises(GpuboxError) as e:
        load_app(_base(tmp_path, '"a\\u001b" = 1\n'))
    assert "['a\\u{001B}']" in e.value.cause


def test_validators_of_untrusted_text_refuse_a_trailing_newline():
    import re

    from gpubox import events, ids
    from gpubox.engines import images

    assert not ids.ID_RE.search("app-3fa9c2\n") and not re.search(events.ID_PATTERN, "app-3fa9c2\n")
    assert not re.search(events.HASH_PATTERN, "a" * 64 + "\n")
    assert not re.search(events.TS_PATTERN, "2026-10-11T09:50:00.000Z\n")
    assert not re.search(events.LINK_PATTERN, "http://127.0.0.1:8000/\n")
    assert not images.DIGEST_URI.search("123456789012.dkr.ecr.us-east-1.amazonaws.com/r@sha256:" + "a" * 64 + "\n")
    with pytest.raises(Exception, match="--since"):
        events.parse_since("10m\n")
