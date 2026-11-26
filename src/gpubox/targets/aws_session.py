"""The person's own AWS session and the AWS error helpers every target shares (spec section 7, Credentials): the
botocore config, the source session with its one-time-code prompt stopped, and botocore errors classified as
GpuboxErrors with names, account IDs and ARNs scrubbed."""

from __future__ import annotations

import contextlib
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import boto3
import botocore.session
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConfigParseError,
    CredentialRetrievalError,
    InvalidConfigError,
    LoginError,
    NoCredentialsError,
    PartialCredentialsError,
    ProfileNotFound,
    RefreshWithMFAUnsupportedError,
    SSOError,
    SSOTokenLoadError,
    TokenRetrievalError,
    UnauthorizedSSOTokenError,
)

from gpubox import __version__
from gpubox.config import UserConfig
from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Generator

# max_pool_connections: model_dir.run_copies' COPIES (8) s3.copy calls share one client, each up to 10 part threads
CONFIG = Config(
    retries={"mode": "standard", "max_attempts": 8}, user_agent_extra=f"gpubox/{__version__}", max_pool_connections=80
)
QUICK_READ = CONFIG.merge(
    Config(connect_timeout=5, read_timeout=10, retries={"mode": "standard", "total_max_attempts": 2})
)
# botocore has no usable credentials: none at all, a partial set, or a source that can't give them (a credential_process
# that fails, an SSO or `aws login` session that expired, a session that only a new one-time code could renew). The
# network is fine.
NO_CREDENTIALS = (
    NoCredentialsError,
    PartialCredentialsError,
    CredentialRetrievalError,
    TokenRetrievalError,
    SSOError,
    LoginError,
    RefreshWithMFAUnsupportedError,
)
# R9, R10: gpubox never prompts. A person's own assumed-role profile that names a one-time-code device would have
# botocore ask for the code with getpass: on the terminal, which blocks a command a coding agent runs on a pty, or on
# stdin, an EOFError without one. Its prompter is replaced by this refusal (stop_prompts), and a session that only
# a new code could renew (botocore's RefreshWithMFAUnsupportedError) gets the same fix.
ONE_TIME_CODE = "this AWS profile asks for a one-time code at the terminal; gpubox never prompts"
# With [aws] profile set (or --profile), botocore drops its environment provider, so exported credentials count only
# once the profile is gone.
ONE_TIME_CODE_FIX = (
    "run `gpubox config set aws.profile <profile>` with a profile that asks for no code (IAM Identity Center, a "
    "credential_process, or stored session credentials); or run `gpubox config unset aws.profile`, pass no --profile, and export the "
    "profile's session credentials before you start gpubox or your agent (aws configure export-credentials "
    "--profile <your profile> --format env prints them)"
)
# A botocore whose assume-role provider has no prompter gpubox can replace: every profile that assumes a role is
# refused (stop_prompts), as gpubox can't tell which of them would ask.
UNHOOKED_FIX = (
    "use a profile that doesn't assume a role (IAM Identity Center, a credential_process, or stored session "
    "credentials), or upgrade gpubox"
)
# An IAM Identity Center (SSO) profile whose sign-in expired: botocore can't load or refresh the cached token. It's
# checked before NO_CREDENTIALS, which holds the wider SSOError and TokenRetrievalError.
SSO_EXPIRED = (SSOTokenLoadError, UnauthorizedSSOTokenError, TokenRetrievalError)
# Both halves of the old text assumed a profile already existed ("refresh them", "name one that has them"), which
# is the one case this message is most often read in and least able to help: a first-time user with an empty
# ~/.aws. Two cold-start trials (2026-11-19) died here, each after four commands that all said this. So it names
# the first step for someone with nothing, and what comes after it, because the account setup is three parts and
# meeting them one refusal at a time costs a round trip each.
CREDENTIALS_FIX = (
    "with a profile: sign in to it again (or fix its credential_process), or run "
    "`gpubox config set aws.profile <profile>` to name one that has credentials. With none yet: create one with "
    "`aws configure sso` (IAM Identity Center) or `aws configure` (keys), then name it the same way. Credentials "
    "come first; after them the account needs the one-time gpubox stack (`gpubox bootstrap print`) and endpoint "
    "quota for the instance type"
)

_ARN = re.compile(r"arn:aws[\w+=,.@:/-]*")
_URL = re.compile(r"https?://\S+")
_NAME = re.compile(r"gpubox-[A-Za-z0-9-]+")
_ACCOUNT = re.compile(r"\b\d{12}\b")


def bundled_data_session() -> botocore.session.Session:
    """A botocore session for botocore's own bundled data and nothing else: service models (request validation) and
    the endpoint list. It sends no AWS call, reads neither the AWS config nor the credentials file, and ignores
    AWS_PROFILE, which otherwise raises ProfileNotFound for a profile the config in use doesn't hold.

    Measured 2026-11-22: `gpubox plan` crashed with `internal-error: ProfileNotFound` on a machine whose shell had
    AWS_PROFILE set to a profile the project's own AWS_CONFIG_FILE doesn't define, because the request validator
    built a default session just to read a service's shape."""
    bs = botocore.session.Session(session_vars={"profile": (None, None, None, None)})  # no AWS_PROFILE
    for key in ("config_file", "credentials_file"):
        bs.set_config_variable(key, os.devnull)
    return bs


def scrub(message: str) -> str:
    """AWS puts the caller's and the resource's ARNs in AccessDenied messages; causes reach events and the UI, which
    never carry names, account IDs or ARNs (spec 6). SageMaker's messages also carry CloudWatch URLs with the endpoint
    name and the account ID."""
    for pattern, mark in ((_ARN, "<arn>"), (_URL, "<url>"), (_NAME, "<name>"), (_ACCOUNT, "<account>")):
        message = pattern.sub(mark, message)
    return message


def _home_as_tilde(path: str) -> str:
    """A local path with HOME shown as ~, so a fix that names a file doesn't carry the user's home directory."""
    home = str(Path.home())
    return "~" + path[len(home) :] if path.startswith(home + os.sep) else path


def aws_config_error(e: BotoCoreError, what: str = "") -> GpuboxError:
    """An AWS config or credentials file botocore can't use: one doesn't parse (ConfigParseError, raised when the
    session is made), or a profile names a source_profile that isn't there (InvalidConfigError, raised when the first
    client resolves its credentials). botocore's parse message carries the file's path: the fix names the file
    (HOME as ~), and the cause leaves the path out."""
    if isinstance(e, ConfigParseError):
        return GpuboxError(
            "preflight",
            "bad-aws-config",
            "an AWS config or credentials file doesn't parse",
            f"fix the syntax of {_home_as_tilde(str(e.kwargs.get('path', '')))} (each section starts with a [name] "
            "line, each setting is a key = value line), then retry",
        )
    config = str(Path(os.path.expandvars(os.environ.get("AWS_CONFIG_FILE") or "~/.aws/config")).expanduser())
    return GpuboxError(
        "preflight",
        "bad-aws-config",
        f"{what}: the AWS config is invalid: {scrub(str(e))}",
        f"fix the profile in {_home_as_tilde(config)}, then retry",
    )


def aws_error(e: Exception, what: str) -> GpuboxError:
    if isinstance(e, ClientError):
        err = e.response.get("Error", {})  # pyrefly: ignore[missing-attribute]  botocore is untyped here, so isinstance does not narrow to ClientError
        return GpuboxError(
            "preflight",
            err.get("Code") or "ClientError",
            f"{what}: {scrub(err.get('Message', ''))}",
            "request the quota the message names in Service Quotas, then retry"
            if err.get("Code") == "ResourceLimitExceeded"
            else "check the AWS profile (gpubox config show) and its permissions",
        )
    if isinstance(e, SSO_EXPIRED):
        return GpuboxError(
            "preflight",
            "sso-expired",
            f"{what}: the AWS sign-in (IAM Identity Center) has expired",
            "run aws sso login --profile <your profile> in your own terminal",
        )
    if isinstance(e, NO_CREDENTIALS):
        fix = ONE_TIME_CODE_FIX if isinstance(e, RefreshWithMFAUnsupportedError) else CREDENTIALS_FIX
        return GpuboxError("preflight", "no-credentials", f"{what}: no usable AWS credentials: {scrub(str(e))}", fix)
    if isinstance(e, (ConfigParseError, InvalidConfigError)):
        return aws_config_error(e, what)
    return GpuboxError(
        "preflight", "aws-unreachable", f"{what}: {type(e).__name__}: {e}", "check your network, then retry"
    )


@contextlib.contextmanager
def reads(what: str) -> Generator[None, None, None]:
    """Read-only calls (plan, status, logs, the re-render before an apply): a botocore error becomes preflight with
    the AWS code (spec 8.2), not an internal error. GpuboxErrors pass through unchanged."""
    try:
        yield
    except (ClientError, BotoCoreError) as e:
        raise aws_error(e, what) from e


def no_profile(profile: str | None, *, flag: bool = False) -> GpuboxError:
    """A profile your AWS config doesn't define. `flag`: it came from --profile, which only read-only commands take;
    otherwise from [aws] profile, which is all a consent-gated command reads (it refuses --profile).

    With no profile of gpubox's own, botocore read AWS_PROFILE from the shell, so the name it could not find is that
    one. Naming gpubox's own value instead printed "AWS profile None not found", which names nothing the person can
    act on, and the stale AWS_PROFILE that caused it went unmentioned (first-day read, 2026-11-23)."""
    env = None if profile else os.environ.get("AWS_PROFILE")
    if env:
        return GpuboxError(
            "preflight",
            "no-profile",
            f"AWS profile {env!r} not found (AWS_PROFILE in this shell, which gpubox read because no aws.profile "
            "is set)",
            f"unset AWS_PROFILE, or set it to a profile your AWS config defines, or run `gpubox config set "
            f"aws.profile <profile>` to let gpubox pick the profile itself ({UserConfig.path()})",
        )
    fix = (
        "pass a --profile that your AWS config defines, or drop --profile to use the profile `gpubox config show` lists"
        if flag
        else "run `gpubox config set aws.profile <profile>` (a profile your AWS config defines); read-only commands "
        "(plan, status, logs, invoke, down --plan, bootstrap) can also take --profile, consent-gated ones (deploy, "
        "stop, start, down) can't"
    )
    # not the flag's, so aws.profile's when set: with none, botocore read AWS_PROFILE
    where = "" if flag or not profile else f" (aws.profile in {UserConfig.path()}; AWS_PROFILE doesn't override it)"
    said = (
        f"AWS profile {profile!r} not found" if profile else "no AWS profile is set, and the default chain found none"
    )
    return GpuboxError("preflight", "no-profile", f"{said}{where}", fix)


def never_prompt(prompt: str) -> str:
    """The prompter botocore's assume-role provider calls for a one-time code (getpass by default): a classified
    refusal, before any request, so no command waits on a terminal or reads stdin (R10)."""
    raise GpuboxError("preflight", "no-credentials", ONE_TIME_CODE, ONE_TIME_CODE_FIX)


def stop_prompts(bs: botocore.session.Session) -> None:
    """botocore's assume-role provider asks for a one-time code through its prompter, getpass by default: that becomes
    never_prompt. botocore keeps the prompter private, and assigning a name the provider doesn't have would quietly do
    nothing, so on a botocore without it gpubox fails closed: a profile that assumes a role (the one kind that can
    prompt) is refused before any request. Any other profile never reaches that provider."""
    provider = bs.get_component("credential_provider").get_provider("assume-role")
    if "_prompter" in vars(provider):
        provider._prompter = never_prompt  # noqa: SLF001  botocore has no public setter
        return
    if "role_arn" in bs.full_config.get("profiles", {}).get(bs.profile or "default", {}):
        cause = (
            f"botocore {botocore.__version__} has no one-time-code prompter gpubox can replace, so gpubox can't stop "
            "it asking at the terminal for this AWS profile, which assumes a role"
        )
        raise GpuboxError("preflight", "no-credentials", cause, UNHOOKED_FIX)


def source_session(profile: str | None, region: str, *, flag: bool = False) -> boto3.Session:
    """The person's own profile (or the default chain), which every connect starts from, with botocore's one-time-code
    prompt stopped (stop_prompts). Making it reads the AWS config and credentials files and builds botocore's
    credential resolver, so the botocore errors those raise are classified here: a missing profile, a file that
    doesn't parse, and any other as it was when the first client call raised it (an invalid setting the resolver
    reads, such as ec2_metadata_service_endpoint_mode)."""
    try:
        bs = botocore.session.Session(profile=profile or None)
        session = boto3.Session(botocore_session=bs, region_name=region)
        stop_prompts(bs)
    except ProfileNotFound as e:
        raise no_profile(profile, flag=flag) from e
    except ConfigParseError as e:
        raise aws_config_error(e) from e
    except BotoCoreError as e:
        raise aws_error(e, "read the AWS config") from e
    return session


def unstartable_process(e: OSError, what: str) -> GpuboxError:
    """botocore runs the AWS config's credential_process by Popen, and lets an OSError through when it can't start
    one (not on the PATH, or not executable): no-credentials, not a crash."""
    return GpuboxError(
        "preflight",
        "no-credentials",
        f"{what}: the AWS config's credential_process can't start: {scrub(e.strerror or str(e))}",
        CREDENTIALS_FIX,
    )
