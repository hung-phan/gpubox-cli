"""`gpubox doctor` (P6 salvage T3): each pure check, the real-socket `ui-port`, the document, and the guard that
doctor.py runs no subprocess. No AWS call is made here: the checks that need AWS take what they read as an argument."""

import ast
import inspect
import socket
import textwrap
from pathlib import Path

import pytest

from gpubox import doctor
from gpubox.errors import GpuboxError
from gpubox.events import validate_doc
from gpubox.targets.eks import hyperpod
from gpubox.targets.eks.preflight import KUBERAY_INSTALL
from gpubox.targets.sagemaker.aws import Stack, stack_from
from tests.harness.hyperpod_shapes import KARPENTER, STATIC

SRC = Path(doctor.__file__)
NAMES = (
    "config",
    "region",
    "credentials",
    "stack",
    "role",
    "vendoring",
    "isolation",
    "image-pull",
    "cluster-tools",
    "ui-port",
)


def cfg(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    return path


# ---- config -------------------------------------------------------------------------------------------------------


def test_a_missing_config_file_is_ok_the_default_chain(tmp_path):
    c, user = doctor.config_check(tmp_path / "nope.toml")
    assert (c.name, c.status) == ("config", "ok") and user is not None and user.aws.profile is None


def test_a_config_without_a_profile_is_ok(tmp_path):
    c, user = doctor.config_check(cfg(tmp_path, '[aws]\nregion = "us-east-1"\n'))
    assert c.status == "ok" and user is not None and user.aws.region == "us-east-1"


def test_the_config_line_says_when_aws_profile_differs_from_aws_profile_in_config(tmp_path):
    """First-user trial 12: gpubox silently used config.toml's aws.profile over a different AWS_PROFILE."""
    path = cfg(tmp_path, '[aws]\nprofile = "p"\n')
    c, _ = doctor.config_check(path, env_profile="other")
    assert c.status == "ok"
    assert c.detail == f"[aws] profile: p; AWS_PROFILE=other is set but gpubox uses aws.profile p from {path}"
    assert doctor.config_check(path, "flag", "other")[0].detail == "--profile flag"
    assert doctor.config_check(path, env_profile="p")[0].detail == "[aws] profile: p"


def test_an_old_mfa_serial_is_an_unknown_key_named_in_the_error(tmp_path):
    c, user = doctor.config_check(cfg(tmp_path, '[aws]\nprofile = "p"\nmfa_serial = "arn:aws:iam::1:mfa/x"\n'))
    assert c.status == "fail" and user is None
    assert "mfa_serial" in c.detail and c.fix


def test_any_other_unknown_key_fails(tmp_path):
    c, user = doctor.config_check(cfg(tmp_path, "colour = 3\n"))
    assert c.status == "fail" and user is None and "colour" in c.detail


def test_a_config_that_is_not_toml_fails(tmp_path):
    c, user = doctor.config_check(cfg(tmp_path, "[aws\n"))
    assert c.status == "fail" and user is None


# ---- region -------------------------------------------------------------------------------------------------------


def test_region_ok():
    c, region = doctor.region_check("us-east-1")
    assert c.status == "ok" and region == "us-east-1"


@pytest.mark.parametrize("region", [None, "", "mars-north-1"])
def test_region_fails_when_unset_or_unsupported(region):
    c, got = doctor.region_check(region)
    assert (c.name, c.status, got) == ("region", "fail", None) and c.detail and c.fix


# ---- credentials --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "arn",
    [
        "arn:aws:sts::123456789012:assumed-role/Dev/me",
        "arn:aws:iam::123456789012:user/me",
    ],
)
def test_a_person_or_role_caller_is_ok(arn):
    c = doctor.caller_check(arn)
    assert (c.name, c.status) == ("credentials", "ok")


@pytest.mark.parametrize("arn", ["arn:aws:iam::123456789012:root", "arn:aws-cn:iam::123456789012:root"])
def test_the_account_root_fails(arn):
    c = doctor.caller_check(arn)
    assert c.status == "fail" and "root" in c.detail and c.fix


def test_a_credentials_error_is_a_fail_with_its_own_fix():
    err = GpuboxError("preflight", "no-credentials", "sts get-caller-identity: no usable AWS credentials", "sign in")
    c = doctor.Check.failed("credentials", err)
    assert (c.status, c.detail, c.fix) == ("fail", err.cause, "sign in")


# ---- stack --------------------------------------------------------------------------------------------------------

OUTPUTS = [
    {"OutputKey": k, "OutputValue": v}
    for k, v in (("RoleArn", "r"), ("RuntimeRoleArn", "rr"), ("BucketName", "b"), ("BootstrapVersion", "0.9.1-draft"))
]


def described(status="CREATE_COMPLETE", version="0.9.1-draft", drop=()):
    outputs = [
        {**o, "OutputValue": version} if o["OutputKey"] == "BootstrapVersion" else o
        for o in OUTPUTS
        if o["OutputKey"] not in drop
    ]
    return {"StackStatus": status, "Outputs": outputs}


def stack_of(**kw):
    return lambda: stack_from("gpubox", described(**kw))


def test_a_current_stack_is_ok_and_returned():
    c, stack = doctor.stack_check(stack_of(), "us-east-1")
    assert (c.name, c.status) == ("stack", "ok") and stack is not None and stack.role_arn == "r"
    assert c.detail == "gpubox is bootstrap 0.9.1-draft"


def test_a_missing_stack_fails_with_the_admin_fix():
    def read():
        raise GpuboxError("preflight", "bootstrap-missing", "there is no gpubox stack in us-east-1", "x")

    c, stack = doctor.stack_check(read, "us-west-2")
    assert c.status == "fail" and stack is None
    assert c.fix == doctor.stack_fix("us-west-2") and "gpubox bootstrap print --region us-west-2" in c.fix


@pytest.mark.parametrize(
    "kw", [{"status": "CREATE_IN_PROGRESS"}, {"drop": ("BucketName",)}, {"status": "UPDATE_ROLLBACK_FAILED"}]
)
def test_an_incomplete_stack_fails_with_the_admin_fix(kw):
    c, stack = doctor.stack_check(stack_of(**kw), "us-east-1")
    assert c.status == "fail" and stack is None and c.fix == doctor.stack_fix("us-east-1")


@pytest.mark.parametrize("version", ["0.8", "0.5-draft", "garbage", "0.9-draft"])
def test_an_older_or_unreadable_stack_fails_with_the_admin_fix(version):
    """0.9-draft is a stack made from main before the merge: no InvokeEndpointWithResponseStream (IAM-2)."""
    c, stack = doctor.stack_check(stack_of(version=version), "us-east-1")
    assert c.status == "fail" and stack is None and c.fix == doctor.stack_fix("us-east-1")
    assert "an apply needs bootstrap 0.9.1-draft or later" in c.detail


def test_a_newer_stack_is_ok():
    assert doctor.stack_check(stack_of(version="1.0"), "us-east-1")[0].status == "ok"


def test_another_stack_error_keeps_its_own_fix():
    def read():
        raise GpuboxError("preflight", "AccessDenied", "describe stack gpubox: denied", "ask for cloudformation read")

    c, _ = doctor.stack_check(read, "us-east-1")
    assert c.status == "fail" and c.fix == "ask for cloudformation read"


# ---- role ---------------------------------------------------------------------------------------------------------


def role_fails(code: str, fix: str = "its own fix"):
    def assume_role():
        raise GpuboxError("preflight", code, "assume the gpubox operator role: denied", fix)

    return assume_role


def test_a_role_that_can_be_assumed_is_ok():
    assert doctor.role_check(lambda: None, "us-east-1") == doctor.Check(
        "role", doctor.CheckStatus.OK, "your identity can assume the operator role"
    )


def test_access_denied_on_the_role_gets_the_admin_fix():
    c = doctor.role_check(role_fails("AccessDenied"), "us-east-1")
    assert (c.name, c.status, c.fix) == ("role", "fail", doctor.role_fix("us-east-1"))
    assert "denied" in c.detail


def test_any_other_role_error_keeps_its_own_fix():
    c = doctor.role_check(role_fails("no-credentials", "sign in again"), "us-east-1")
    assert (c.status, c.fix) == ("fail", "sign in again")


def test_on_an_eks_context_a_failed_aws_check_warns_for_s3_mode():
    """Trial 23: the EKS doctor runs plain doctor's credentials, stack and role checks, and ConfigMap mode needs none
    of them, so a fail there is a warning that names S3 mode; any other status is kept."""
    failed = doctor.role_check(role_fails("AccessDenied"), "us-east-1")
    c = doctor.s3_mode(failed)
    assert (c.name, c.status, c.fix) == ("role", "warn", doctor.role_fix("us-east-1"))
    assert c.detail == f"S3 mode (the default) needs this: {failed.detail}"
    ok = doctor.Check("role", doctor.CheckStatus.OK, "fine")
    assert doctor.s3_mode(ok) is ok


def test_account_checks_skip_without_a_config_or_region():
    creds, stack, role, read = doctor.account_checks(None, "us-east-1", None)
    assert [c.status for c in (creds, stack, role)] == ["skip"] * 3 and read is None


# ---- the skip rules in run ----------------------------------------------------------------------------------------


def never(*_):
    raise AssertionError("a skipped check must not call AWS")


def test_stack_and_role_skip_when_credentials_did_not_pass():
    """A root caller fails `credentials`: the stack is not read and the role is not assumed."""
    creds = doctor.caller_check("arn:aws:iam::123456789012:root")
    stack, role, _ = doctor.aws_checks(creds.status == "ok", never, never, "us-east-1")
    assert (stack.status, role.status) == ("skip", "skip")
    assert "needs credentials" in stack.detail and "needs stack" in role.detail


def test_role_skips_when_the_stack_failed_and_the_role_is_not_assumed():
    stack, role, _ = doctor.aws_checks(True, stack_of(version="0.8"), never, "us-east-1")
    assert (stack.status, role.status) == ("fail", "skip") and "needs stack" in role.detail


def test_both_run_when_credentials_and_stack_pass():
    seen = []
    stack, role, _ = doctor.aws_checks(True, stack_of(), lambda s: seen.append(s.role_arn), "us-east-1")
    assert (stack.status, role.status, seen) == ("ok", "ok", ["r"])


def test_a_role_failure_after_a_good_stack_is_a_role_fail_only():
    stack, role, _ = doctor.aws_checks(True, stack_of(), lambda _stack: role_fails("AccessDenied")(), "us-east-1")
    assert (stack.status, role.status, role.fix) == ("ok", "fail", doctor.role_fix("us-east-1"))


def test_a_skip_names_the_check_it_needs_not_the_one_before(tmp_path):
    doc = doctor.run(config_path=cfg(tmp_path, "colour = 3\n"), port=free_port()).to_dict()
    why = {c["name"]: c["detail"] for c in doc["checks"]}
    assert "needs config" in why["region"] and "needs region" in why["credentials"]
    assert "needs credentials" in why["stack"] and "needs stack" in why["role"]


# ---- ui-port ------------------------------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_ui_port_is_ok_when_free_and_the_probe_socket_is_closed_at_once():
    port = free_port()
    c = doctor.ui_port(port)
    assert (c.name, c.status) == ("ui-port", "ok")
    with socket.socket() as again:  # the probe left nothing bound
        again.bind(("127.0.0.1", port))


def test_ui_port_warns_when_taken_and_never_says_who_holds_it():
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = holder.getsockname()[1]
        c = doctor.ui_port(port)
    assert (c.status, c.detail) == ("warn", f"127.0.0.1:{port} is in use")
    assert "pid" not in c.detail.lower() and c.fix


def test_ui_port_defaults_to_8000():
    assert doctor.UI_PORT == 8000 and doctor.ui_port.__defaults__ == (8000, "127.0.0.1")


def test_ui_port_says_in_use_only_for_a_port_in_use():
    """An address this machine doesn't have is EADDRNOTAVAIL, not "in use": still a warning, still no holder named."""
    c = doctor.ui_port(free_port(), "203.0.113.1")
    assert c.status == "warn" and "in use" not in c.detail and "can't bind" in c.detail


def test_a_profile_flag_is_named_in_the_config_detail(tmp_path):
    c, _ = doctor.config_check(tmp_path / "nope.toml", profile="otc")
    assert "--profile otc" in c.detail and "default chain" not in c.detail


# ---- vendoring and the stack's guards -----------------------------------------------------------------------------


def stack(version="0.9.1-draft", **params):
    return Stack(
        "gpubox",
        "arn:aws:iam::123456789012:role/gpubox",
        "arn:aws:iam::123456789012:role/gpubox-runtime",
        "gpubox-123456789012-us-east-1",
        version,
        parameters=dict(params),
    )


def test_vendoring_is_ok_with_the_pinned_uv_and_fails_without(tmp_path):
    assert doctor.vendoring_check().status == "ok"
    gone = doctor.vendoring_check(find=lambda: None)
    assert (gone.status, gone.fix) == ("fail", doctor.UV_FIX)
    assert "uv tool install --reinstall" in gone.fix


def test_an_old_stack_has_no_guards_and_says_who_updates_it():
    iso, pull = doctor.features_check(stack())
    assert (iso.name, iso.status) == ("isolation", "warn")
    assert "RequireNetworkIsolation" in iso.detail and iso.fix == doctor.stack_fix("us-east-1")
    assert (pull.name, pull.status) == ("image-pull", "warn")


def test_a_010_stack_reports_its_guards():
    iso, pull = doctor.features_check(stack("0.10.0-draft", RequireNetworkIsolation="true"))
    assert (iso.status, iso.detail) == ("ok", doctor.ISOLATION_ON)
    # the deny covers CreateModel and CreateEndpointConfig only: doctor says what it holds and no more
    assert "new Models and endpoint configs" in iso.detail and "until redeployed" in iso.detail
    assert pull.status == "ok" and pull.detail == f"own images from {doctor.OWN_REPOS}"  # gpubox/* only (R11)


def test_the_guard_switched_off_is_ok_and_says_so():
    iso, _ = doctor.features_check(stack("0.10.0-draft", RequireNetworkIsolation="false"))
    assert iso.status == "ok" and "RequireNetworkIsolation=false" in iso.detail


def test_image_pulls_follow_the_bootstrap_version():
    from gpubox.targets.sagemaker import aws

    assert aws.version_tuple("0.10.0-draft") == aws.IMAGE_MIN_VERSION == (0, 10, 0)
    assert aws.version_tuple("0.9-draft") == (0, 9, 0) and aws.version_tuple("draft") is None
    assert doctor.features_check(stack("0.11-draft"))[1].status == "ok"
    assert doctor.features_check(stack("not-a-version"))[1].status == "warn"


def test_no_stack_skips_both():
    assert [c.status for c in doctor.features_check(None)] == ["skip", "skip"]


def test_a_described_stack_carries_its_parameters():
    described = {
        "StackStatus": "CREATE_COMPLETE",
        "Outputs": [
            {"OutputKey": k, "OutputValue": "v"}
            for k in ("RoleArn", "RuntimeRoleArn", "BucketName", "BootstrapVersion")
        ],
        "Parameters": [
            {"ParameterKey": "RequireNetworkIsolation", "ParameterValue": "true"},
            {"ParameterKey": "NoEcho"},
        ],
    }
    assert stack_from("gpubox", described).parameters == {"RequireNetworkIsolation": "true", "NoEcho": ""}
    del described["Parameters"]
    assert stack_from("gpubox", described).parameters == {}


# ---- the document -------------------------------------------------------------------------------------------------


def test_a_bad_config_skips_everything_that_needs_it(tmp_path):
    doc = doctor.run(config_path=cfg(tmp_path, "mfa_serial = 'x'\n"), port=free_port()).to_dict()
    validate_doc("doctor", doc)
    by = {c["name"]: c["status"] for c in doc["checks"]}
    assert [c["name"] for c in doc["checks"]] == list(NAMES)
    assert by.pop("cluster-tools") in {"ok", "skip"}  # this machine's tools; no gpubox-made cluster here
    assert by == {
        "config": "fail",
        "region": "skip",
        "credentials": "skip",
        "stack": "skip",
        "role": "skip",
        "vendoring": "ok",
        "isolation": "skip",
        "image-pull": "skip",
        "ui-port": "ok",
    }
    assert doc["ok"] is False and doc["v"] == 1


def test_a_bad_region_skips_credentials_stack_and_role(tmp_path):
    doc = doctor.run(config_path=cfg(tmp_path, '[aws]\nregion = "mars-north-1"\n'), port=free_port()).to_dict()
    by = {c["name"]: c["status"] for c in doc["checks"]}
    assert (by["config"], by["region"]) == ("ok", "fail")
    assert (by["credentials"], by["stack"], by["role"]) == ("skip", "skip", "skip")


def test_a_taken_port_is_a_warning_and_the_document_stays_ok():
    doc = doctor.DoctorReport(
        [doctor.Check("config", doctor.CheckStatus.OK), doctor.Check("ui-port", doctor.CheckStatus.WARN, "in use", "x")]
    ).to_dict()
    validate_doc("doctor", doc)
    assert doc["ok"] is True


def test_any_fail_makes_the_document_not_ok():
    assert (
        doctor.DoctorReport(
            [doctor.Check("config", doctor.CheckStatus.OK), doctor.Check("region", doctor.CheckStatus.FAIL, "d", "f")]
        ).ok
        is False
    )


def test_the_text_has_one_line_per_check_and_the_consent_sentence_last():
    lines = doctor.DoctorReport(
        [
            doctor.Check("config", doctor.CheckStatus.OK, "fine"),
            doctor.Check("region", doctor.CheckStatus.FAIL, "bad", "do this"),
        ]
    ).lines()
    assert lines[-1] == doctor.CONSENT
    assert "Consent is a check your coding agent agrees to respect, not a lock" in lines[-1]
    assert "so it can do whatever they allow, with or without gpubox" in lines[-1]
    assert any("region" in line and "bad" in line for line in lines) and any("do this" in line for line in lines)


def test_the_schema_refuses_an_unknown_status():
    doc = doctor.DoctorReport([doctor.Check("config", doctor.CheckStatus.OK)]).to_dict()
    doc["checks"][0]["status"] = "maybe"
    with pytest.raises(ValueError, match="doctor document"):
        validate_doc("doctor", doc)


# ---- the guard ----------------------------------------------------------------------------------------------------


# What doctor.py may import: only what it uses. A denylist of subprocess, pty and os.system would miss
# `import os as o`, `from os import *`, importlib, __import__, posix, asyncio and the rest. The gpubox modules are the
# exact ones it imports (T3 review R1): any other, such as cli or ui (which start a browser), is flagged, and from the
# gpubox package itself only `__version__`, never a module.
ALLOWED_IMPORTS = {
    "__future__",
    "dataclasses",
    "enum",
    "errno",
    "json",
    "socket",
    "typing",
    "collections.abc",
    "pathlib",
    "gpubox.config",
    "gpubox.errors",
    "gpubox.escape",
    "gpubox.ship.uvbin",
    "gpubox.targets.aws_session",  # the read-only source session and read classification
    "gpubox.targets.eks.hyperpod",  # M4c: the read-only HyperPod lookup (sagemaker reads only)
    "gpubox.targets.eks.kube",  # M4b: the EKS checks' kubectl reads, argv only, run there and never here
    "gpubox.targets.eks.preflight",
    "gpubox.targets.cluster",  # M4d: a gpubox-made cluster's tools, its recorded tunnel port and the tunnel's connect
    "gpubox.targets.cluster.tunnel",
    "gpubox.targets.sagemaker.aws",
    "gpubox.targets.sagemaker.bootstrap",
}
FROM_GPUBOX = {"__version__"}  # `from gpubox import __version__`, and nothing else from the package itself
TYPES_ONLY = {"boto3"}  # allowed only under `if TYPE_CHECKING:` (a type, never a client)
CALLS = {"__import__", "getattr", "eval", "exec", "compile", "open"}  # no dynamic import, no file read of its own
NEVER = {"os", "subprocess", "pty", "importlib", "posix", "system"}  # as an imported or used name
WALKS = {"walk", "scandir", "listdir", "glob", "rglob", "iterdir", "home", "expanduser", "system"}


def violations(source: str) -> list[str]:
    """What breaks "doctor runs no subprocesses, walks nothing under $HOME" in `source`: an import outside
    ALLOWED_IMPORTS (boto3 outside `if TYPE_CHECKING:`, anything from the gpubox package but `__version__`) or
    `import *`, a call to __import__, getattr, eval, exec, compile or open, a directory walk or Path.home, or any use
    of the names os, subprocess, pty, importlib, posix."""
    found: list[str] = []
    tree = ast.parse(source)
    typed = {  # the import nodes under `if TYPE_CHECKING:`, which never run
        id(n)
        for block in ast.walk(tree)
        if isinstance(block, ast.If) and isinstance(block.test, ast.Name) and block.test.id == "TYPE_CHECKING"
        for stmt in block.body
        for n in ast.walk(stmt)
    }

    def allowed(module: str, node: ast.AST) -> bool:
        return module in ALLOWED_IMPORTS or (module in TYPES_ONLY and id(node) in typed)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [f"import {a.name}" for a in node.names if not allowed(a.name, node)]
        elif isinstance(node, ast.ImportFrom):
            module = ("." * node.level) + (node.module or "")
            if module == "gpubox":
                found += [f"from gpubox import {a.name}" for a in node.names if a.name not in FROM_GPUBOX]
            elif not allowed(module, node):
                found.append(f"from {module} import ...")
            found += [f"from {module} import {a.name}" for a in node.names if a.name in NEVER or a.name == "*"]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in CALLS:
            found.append(f"{node.func.id}(...)")
        elif isinstance(node, ast.Attribute) and (node.attr in WALKS or node.attr in NEVER):
            found.append(f".{node.attr}")
        elif isinstance(node, ast.Name) and node.id in NEVER:
            found.append(node.id)
    return found


def test_doctor_py_runs_no_subprocess_and_walks_no_home():
    """`.ruff.toml` still ignores S404/S603 for src/gpubox/doctor.py until the human removes the line, so the rule
    "doctor runs no subprocesses, walks nothing under $HOME" is this test's."""
    assert violations(SRC.read_text(encoding="utf-8")) == []


# Each bypass is appended to a copy of doctor.py's own text: the guard must flag the copy, never the original.
BYPASSES = [
    "import subprocess",
    "import subprocess as sp",
    "import pty",
    "from subprocess import run",
    "from pty import spawn",
    "import os",
    "import os as o\no.system('x')",
    "from os import *",
    "from os import system",
    "from os import execv as e",
    "import importlib\nimportlib.import_module('subprocess')",
    "from importlib import import_module",
    "__import__('subprocess')",
    "import posix\nposix.system('x')",
    "getattr(socket, 'x')",
    "eval('1')",
    "exec('x = 1')",
    "import asyncio\nasyncio.create_subprocess_exec('x')",
    "import multiprocessing",
    "from concurrent.futures import ProcessPoolExecutor",
    "import webbrowser\nwebbrowser.open('x')",
    "import ctypes",
    "import shutil",
    "from pathlib import Path\nPath.home()",
    "from pathlib import Path\nlist(Path('x').rglob('*'))",
    "from pathlib import Path\nPath('x').iterdir()",
    "import glob",
    "import os\nos.walk('x')",
    "import os\nos.scandir('x')",
    # T3 review R1: only the gpubox modules doctor.py imports, and boto3 only for a type
    "from gpubox import cli",
    "from gpubox import consent as c",
    "import gpubox",
    "import gpubox.cli",
    "from gpubox.cli import app",
    "from gpubox.ui import server",
    "from gpubox.targets.sagemaker.target import SageMakerTarget",
    "from . import cli",
    "import boto3",
    "from boto3 import Session",
    "from boto3 import client\nclient('sts')",
]


@pytest.mark.parametrize("bypass", BYPASSES)
def test_the_guard_flags_each_bypass_injected_into_a_copy_of_doctor_py(bypass, tmp_path):
    real = SRC.read_text(encoding="utf-8")
    copy = tmp_path / "doctor_copy.py"
    copy.write_text(f"{real}\n\n{bypass}\n", encoding="utf-8")
    assert violations(real) == []  # the original is clean; doctor.py itself is not edited
    assert violations(copy.read_text(encoding="utf-8")) != [], bypass


def test_the_guard_leaves_what_doctor_py_uses_alone():
    ok = "import socket\nimport errno\nfrom pathlib import Path\nfrom gpubox.errors import GpuboxError\nsocket.socket()"
    assert violations(ok) == []
    typed = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from boto3 import Session\n"
    assert violations(typed) == []  # boto3 for a type only (T3 review R1)
    assert violations("from gpubox import __version__\nfrom gpubox.escape import printable") == []


def test_doctor_reads_the_cluster_with_kubectls_read_verbs_only():
    """Review M2: doctor.py runs no subprocess itself, and every kubectl call its EKS checks make is a read: `version`
    (Kube.run), `explain` (Kube.explains), `auth can-i` (Kube.can_i), and preflight.quotas' `get`; the kubeconfig's
    `config view` (cluster_of) and `version --client` (client_version) read nothing on the cluster."""
    from gpubox.targets.eks import kube, preflight

    def on_kube(source: str) -> list[tuple[str, ast.AST]]:
        """Each `kube.<attr>` use, with its parent call's first argument (or the attribute node when not called)."""
        tree, out = ast.parse(source), []
        called = {id(n.func): n for n in ast.walk(tree) if isinstance(n, ast.Call)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "kube":
                call = called.get(id(n))
                out.append((n.attr, call.args[0] if call and call.args else n))
        return out

    def verbs(found: list[tuple[str, ast.AST]]) -> set:
        return {a.value if isinstance(a, ast.Constant) else None for attr, a in found if attr == "run"}

    found = on_kube(SRC.read_text(encoding="utf-8"))
    assert {attr for attr, _ in found} == {"run", "explains", "can_i"}  # can_i is passed to access_check
    assert verbs(found) == {"version"}
    quota = on_kube(textwrap.dedent(inspect.getsource(preflight.quotas)))
    assert {attr for attr, _ in quota} - {"namespace", "context"} == {"run"} and verbs(quota) == {"get"}
    for f, argv in ((kube.client_version, '"version", "--client"'), (kube.cluster_of, '"config", "view"')):
        assert argv in inspect.getsource(f)
    imported = {
        a.name
        for n in ast.walk(ast.parse(SRC.read_text(encoding="utf-8")))
        if isinstance(n, ast.ImportFrom) and n.module == "gpubox.targets.eks.kube"
        for a in n.names
    }
    assert imported == {"Kube", "client_version", "cluster_of", "region_of", "shown_context"}


def test_hyperpod_check_names_the_cluster_or_the_missing_reads():
    ok = doctor.hyperpod_check(STATIC, [])
    assert ok.status == "ok" and STATIC.name in ok.detail
    assert doctor.hyperpod_check(None, []).status == "ok"  # not a HyperPod cluster: plain EKS
    unread = doctor.hyperpod_check(None, [hyperpod.unread("AccessDeniedException")])
    assert unread.status == "warn" and "sagemaker:ListClusterNodes" in unread.detail


def test_autoscaling_check_says_static_or_karpenter():
    assert "Karpenter" in doctor.autoscaling_check(KARPENTER).detail
    assert "static" in doctor.autoscaling_check(STATIC).detail
    assert doctor.autoscaling_check(None).status == "skip"


def test_extended_support_names_its_cost():
    w = doctor.version_check("1.31", {"versionStatus": "EXTENDED_SUPPORT", "endOfStandardSupportDate": None})
    assert w.status == "warn" and "$0.60/h" in w.detail and "$0.10/h" in w.detail


def test_kuberays_fix_cites_awss_page_and_keeps_the_pinned_line():
    fix = doctor.kuberay_check(False).fix
    assert "sagemaker-hyperpod-ray-install-kuberay" in fix and KUBERAY_INSTALL in fix


def test_autoscaling_says_it_couldnt_tell_when_the_lookup_was_unread():
    """Task 5 review: an unread lookup isn't "not a HyperPod cluster"."""
    c = doctor.autoscaling_check(None, [hyperpod.unread("AccessDeniedException")])
    assert c.status == "skip" and "couldn't" in c.detail and "not a HyperPod cluster" not in c.detail
    assert "not a HyperPod cluster" in doctor.autoscaling_check(None, []).detail


def test_doctor_reads_hyperpod_with_the_profile_plan_uses(tmp_path):
    """The combined HyperPod session (try 1): doctor passed only --profile to the lookup, so with [aws] profile set and
    no flag it read with the default chain and warned hyperpod-unread. doctor resolves it as plan does now."""
    from gpubox.config import UserConfig

    path = tmp_path / "config.toml"
    path.write_text('[aws]\nprofile = "op"\nregion = "us-east-1"\n')
    user = UserConfig.load(path)
    assert doctor.aws_profile(None, user) == "op"  # [aws] profile when no flag
    assert doctor.aws_profile("flag", user) == "flag"  # --profile wins
    assert doctor.aws_profile(None, None) is None  # an unreadable config: the default chain
