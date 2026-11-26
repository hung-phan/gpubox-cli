"""`gpubox bootstrap print` and `bootstrap status` (interfaces doc section 7). gpubox never applies the stack: an
admin runs the printed command once per account and region, and again to add a Bedrock model. `print --eks` prints an
EKS deployment's S3 mode Pod Identity role and association (M4b ruling 36), for an admin. All are read-only."""

from __future__ import annotations

import json
import re
import shlex
from importlib import resources
from typing import TYPE_CHECKING

from botocore.exceptions import BotoCoreError, ClientError

from gpubox import ids, instances
from gpubox.config import resolve_region
from gpubox.errors import GpuboxError, UsageError
from gpubox.escape import shown
from gpubox.targets.aws_session import CONFIG, reads, source_session
from gpubox.targets.sagemaker import session_policy
from gpubox.targets.sagemaker.aws import (
    TEMPLATE_VERSION,
    caller,
    check_region,
    read_stack,
    region_enabled,
    version_tuple,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

ASSUMED = re.compile(r"^arn:(aws[\w-]*):sts::(\d{12}):assumed-role/([^/]+)/")
ROOT = re.compile(r"^arn:aws[\w-]*:iam::\d{12}:root\Z")
# print's quota requests when no --instance-type names a type: the cheapest CPU and GPU types plan picks today, never
# one per catalog type (the stack allows ml.*)
EXAMPLE_TYPES = ("ml.c6i.xlarge", "ml.g6.xlarge")


def role_name(caller_arn: str) -> str | None:
    """The role an assumed-role session belongs to; None for an IAM user (or any other caller)."""
    m = ASSUMED.match(caller_arn)
    return m[3] if m else None


def principal_arn(caller_arn: str, role: dict | None = None) -> str:
    """The trust principal for DeployPrincipals. An assumed-role session becomes its role's ARN: iam:GetRole's
    (`role`), since the session ARN drops the role's path and IAM refuses a Principal without it (an IAM Identity
    Center role lives under aws-reserved/sso.amazonaws.com/). Without GetRole's answer, the ARN without a path."""
    m = ASSUMED.match(caller_arn)
    if not m:
        return caller_arn
    if role is not None:
        return role["Role"]["Arn"]
    return f"arn:{m[1]}:iam::{m[2]}:role/{m[3]}"


def path_warning(name: str) -> dict:
    return {
        "code": "principal-path-unknown",
        "message": f"iam:GetRole for {name} was denied, so DeployPrincipals has no role path: an assumed-role ARN "
        "drops it, and IAM refuses the Principal if the role has one (IAM Identity Center roles live under "
        f"aws-reserved/sso.amazonaws.com/). Check with: aws iam get-role --role-name {name}, and use its Arn",
    }


def get_role(session, name: str) -> dict | None:
    """iam:GetRole (read-only) on the caller's own role, for the ARN with its path; None when it can't be read."""
    try:
        return session.client("iam", config=CONFIG).get_role(RoleName=name)
    except (ClientError, BotoCoreError):
        return None


OPTIONAL_LINE = (
    "Optional parameter: RequireNetworkIsolation=true (IAM refuses new Models and endpoint configs "
    "without network isolation; deployments made before keep theirs until redeployed). Own images "
    "(image =) come from this account's gpubox/* ECR repositories."
)


def quota_types(types: list[str] | None, catalog: dict | None = None) -> list[str]:
    """--instance-type's types, else EXAMPLE_TYPES, checked before any call: each a catalog hosting type with its
    endpoint quota code, so no printed request has an empty --quota-code. `catalog`: instances.load()'s rows."""
    rows = catalog or instances.load()
    for t in types or []:
        if t not in rows:
            raise UsageError(
                f"--instance-type takes a SageMaker hosting type, not '{shown(t)}'{instances.did_you_mean(t, rows)}"
            )
        if not rows[t].quota_code:
            raise UsageError(
                f'gpubox has no endpoint quota code for {t}: find "{t} for endpoint usage" in the '
                "Service Quotas console"
            )
    return list(types or EXAMPLE_TYPES)


def template_path() -> str:
    return str(resources.files("gpubox").joinpath("cfn/bootstrap.yaml"))


def stack_commands(
    stack: str, region: str, principal: str, current: dict | None, bedrock_arns: list[str] | None
) -> tuple[list[str], list[str]]:
    """The admin's command and the DeployPrincipals it sets (pure). A new stack: `deploy` of this gpubox's template
    with the caller alone. An existing one (trial 23): the stack's principals and regions kept, the caller and this
    region added, never a list that drops one: the stack's own template where it is this gpubox's version or newer
    (update-stack --use-previous-template, so no local path), else `deploy` of this gpubox's template (an upgrade),
    which keeps every parameter it doesn't name."""
    params = {p["ParameterKey"]: p.get("ParameterValue", "") for p in (current or {}).get("Parameters", [])}
    principals = merged(params.get("DeployPrincipals", ""), [principal])
    values = {
        "DeployPrincipals": ",".join(principals),
        "AllowedRegions": ",".join(merged(params.get("AllowedRegions", ""), [region])),
        **({"BedrockModelArns": ",".join(bedrock_arns)} if bedrock_arns else {}),
    }
    where = ["--stack-name", stack, "--capabilities", "CAPABILITY_NAMED_IAM", "--region", region]
    version = {o["OutputKey"]: o["OutputValue"] for o in (current or {}).get("Outputs", [])}.get("BootstrapVersion")
    if current is None or (version_tuple(version or "") or (0, 0, 0)) < (version_tuple(TEMPLATE_VERSION) or (0, 0, 0)):
        cmd = ["aws", "cloudformation", "deploy", "--template-file", template_path(), *where, "--parameter-overrides"]
        return [shlex.join([*cmd, *(f"{k}={v}" for k, v in values.items())])], principals
    kept = [{"ParameterKey": k, "UsePreviousValue": True} for k in params if k not in values]
    given = [{"ParameterKey": k, "ParameterValue": v} for k, v in values.items()]
    parameters = json.dumps([*given, *kept], separators=(",", ":"))
    cmd = ["aws", "cloudformation", "update-stack", "--use-previous-template", *where, "--parameters", parameters]
    return [shlex.join(cmd)], principals


def unread_warning(stack: str, region: str, why: str) -> dict:
    read = shlex.join(
        [
            "aws",
            "cloudformation",
            "describe-stacks",
            "--stack-name",
            stack,
            "--region",
            region,
            "--query",
            "Stacks[0].Parameters",
        ]
    )
    return {
        "code": "stack-unreadable",
        "message": f"gpubox couldn't read the {stack} stack ({why}), so it prints no command: one with only your "
        f"identity would remove the identities in DeployPrincipals now. An admin reads them with: {read}, then runs "
        "gpubox bootstrap print, or adds your identity to that list",
    }


def print_doc(
    *,
    account: str,
    region: str,
    caller_arn: str,
    profile: str | None,
    stack: str,
    role: dict | None = None,
    bedrock_arns: list[str] | None = None,
    instance_types: tuple[str, ...] | list[str] = EXAMPLE_TYPES,
    current: dict | None = None,
    unread: str = "",
) -> dict:
    """`role` is iam:GetRole's answer for an assumed-role caller (None when it was denied: the doc warns). The account
    root is refused as a DeployPrincipal (P6 design 3.3). `instance_types`: quota_types' answer. `current`: the
    stack's DescribeStacks entry (None: no stack yet); `unread`: why it couldn't be read (stack_commands)."""
    principal = principal_arn(caller_arn, role)
    if ROOT.match(principal):
        raise GpuboxError(
            "preflight",
            "root-principal",
            "the AWS account root can't be a DeployPrincipal: every identity in the account would then pass",
            "run gpubox bootstrap print as the IAM user or role (or Identity Center permission set) you'll approve with",
        )
    name = role_name(caller_arn)
    warnings = [path_warning(name)] if name and role is None else []
    if unread:
        warnings.append(unread_warning(stack, region, unread))
    commands, principals = stack_commands(stack, region, principal, current, bedrock_arns) if not unread else ([], [])
    quotas = [
        {
            "instance_type": t,
            "quota_code": instances.load()[t].quota_code,
            "command": shlex.join(
                [
                    "aws",
                    "service-quotas",
                    "request-service-quota-increase",
                    "--service-code",
                    "sagemaker",
                    "--quota-code",
                    instances.load()[t].quota_code,
                    "--desired-value",
                    "1",
                    "--region",
                    region,
                ]
            ),
        }
        for t in instance_types
    ]
    block = [
        f"[profile gpubox{session_policy.role_suffix(region)}]",
        f"role_arn = arn:aws:iam::{account}:role/gpubox{session_policy.role_suffix(region)}",
        f"source_profile = {profile or 'default'}",
        f"region = {region}",
    ]
    return {
        "v": 1,
        "account": account,
        "region": region,
        "stack": stack,
        "principal": principal,
        "template": template_path(),
        "commands": commands,
        "existing": current is not None,
        "deploy_principals": principals,
        "quota_requests": quotas,
        "aws_config_profile": "\n".join(block) + "\n",
        "warnings": warnings,
    }


def head_lines(doc: dict, where: str) -> list[str]:
    """What the command does, above it (pure): none when there is no command (stack-unreadable says why)."""
    if not doc["commands"]:
        return []
    command = doc["commands"][0]
    lines = [
        f"# An admin runs this in {where}. Its BedrockModelArns keeps the stack's current list and adds these models:"
        if "BedrockModelArns" in command
        else f"# An admin runs this in {where}. It keeps the stack's DeployPrincipals and adds yours:"
        if doc.get("existing")
        else f"# An admin runs this once in {where}:"
    ]
    if doc.get("existing"):
        lines.insert(0, f"# DeployPrincipals after it: {', '.join(doc['deploy_principals'])}")
    if "--template-file" in command and doc.get("existing"):
        lines.insert(
            0,
            (
                "# It updates the stack to this gpubox's template: the admin needs that file, bootstrap.yaml in the "
                f"gpubox package (here: {doc['template']}), from the same gpubox version"
            ),
        )
    return lines


def render_text(doc: dict) -> str:
    where = f"account {doc['account']} ({doc['region']})"
    lines = [
        *[f"# warning {w['code']}: {w['message']}" for w in doc["warnings"]],
        *head_lines(doc, where),
        *doc["commands"],
        f"# {OPTIONAL_LINE}",
        "",
        (
            "# Most endpoint quotas default to 0 in a new account. Ask for 1 of the type you'll use (approval can take "
            "days; --instance-type <type> prints another's):"
        ),
        *[q["command"] for q in doc["quota_requests"]],
        (
            '# goal = "cost" puts a small chat model on a Graviton type, whose quota starts at 0 too (ml.c7g.2xlarge '
            "for a 1B model): --instance-type <type> prints its request"
        ),
        "",
        "# Optional: an ~/.aws/config profile that assumes the gpubox operator role:",
        doc["aws_config_profile"],
    ]
    return "\n".join(lines)


def bedrock_arns(source, models: list[str], *, account: str, region: str) -> list[str]:
    """BedrockModelArns for these model IDs (B2, W10): a foundation model's ARN; a geographic profile's own ARN and its
    destination models', read live with the person's source session (spike a1-a2)."""
    from gpubox.targets.bedrock.target import needed_arns

    out: list[str] = []
    for m in models:  # print_doc_for checked each one
        dest: list[str] = []
        if ids.bedrock_fm(m) != m:
            with reads("read the Bedrock inference profile"):
                dest = [
                    x["modelArn"]
                    for x in source.client("bedrock", region_name=region, config=CONFIG).get_inference_profile(
                        inferenceProfileIdentifier=m
                    )["models"]
                ]
        out += [a for a in needed_arns(m, region=region, account=account, destinations=dest) if a not in out]
    return out


def merged(current: str, new: list[str]) -> list[str]:
    """BedrockModelArns' new value (pure): --parameter-overrides replaces a parameter it names, so the stack's current
    entries come first, in order, then the new ARNs it lacks."""
    return [a for a in dict.fromkeys([*(x.strip() for x in current.split(",")), *new]) if a]


def described(source, stack: str, region: str) -> dict | None:
    """The stack's DescribeStacks entry, read-only and whatever its status (its parameters and outputs): None with no
    stack yet; a read that fails is aws_error's."""
    with reads(f"describe stack {stack}"):
        try:
            return source.client("cloudformation", region_name=region, config=CONFIG).describe_stacks(StackName=stack)[
                "Stacks"
            ][0]
        except ClientError as e:
            if "does not exist" in e.response.get("Error", {}).get("Message", ""):
                return None
            raise


def print_doc_for(
    user,
    *,
    profile: str | None,
    region: str | None,
    bedrock_models: list[str] | None = None,
    instance_types: list[str] | None = None,
) -> dict:
    for m in bedrock_models or []:  # before any call
        if not ids.BEDROCK_MODEL_RE.match(m):
            raise UsageError(f"--bedrock-model takes a Bedrock model ID, not '{shown(m)}'")
    types = quota_types(instance_types)
    region = check_region(resolve_region(region, None, user, profile))
    flag, profile = bool(profile), profile or user.aws.profile
    source = source_session(profile, region, flag=flag)
    region_enabled(source, region)
    who = caller(source, region)
    name = role_name(who["Arn"])
    arns = bedrock_arns(source, bedrock_models or [], account=who["Account"], region=region)
    try:
        current, unread = described(source, user.aws.stack, region), ""
    except GpuboxError as e:
        current, unread = None, e.cause
    params = {p["ParameterKey"]: p.get("ParameterValue", "") for p in (current or {}).get("Parameters", [])}
    return print_doc(
        account=who["Account"],
        region=region,
        caller_arn=who["Arn"],
        profile=profile,
        stack=user.aws.stack,
        role=get_role(source, name) if name else None,
        bedrock_arns=merged(params.get("BedrockModelArns", ""), arns) if arns else [],
        instance_types=types,
        current=current,
        unread=unread,
    )


def status_doc_for(user, *, profile: str | None, region: str | None) -> dict:
    region = check_region(resolve_region(region, None, user, profile))
    source = source_session(profile or user.aws.profile, region, flag=bool(profile))
    region_enabled(source, region)
    account = caller(source, region)["Account"]
    s = read_stack(source, user.aws.stack, region)
    return {
        "v": 1,
        "account": account,
        "region": region,
        "stack": s.name,
        "bootstrap_version": s.version,
        "role_arn": s.role_arn,
        "runtime_role_arn": s.runtime_role_arn,
        "bucket": s.bucket,
    }


def eks_reads(cfg) -> tuple[str | None, list[str]]:
    """The weights prefixes an EKS deployment's Pod Identity role reads (pure; eks_print's `weights` and `extras`):
    the model's pinned revision (every staged digest of a folder's or prefix's model), each [weights.<name>]'s and
    each code repo's (spec E2)."""
    weights = f"weights/{ids.app_dir_name(cfg.model)}/{cfg.revision}" if cfg.model and cfg.revision else None
    if cfg.model and cfg.source:  # a folder's or prefix's digest moves with its files: every staged digest of it
        weights = f"weights/{ids.app_dir_name(cfg.model)}/"
    extras = [f"weights/{ids.app_dir_name(w.model)}/{w.revision}" for w in cfg.weights.values() if w.revision]
    extras += [f"weights/{ids.app_dir_name(r)}/{sha}" for r, sha in cfg.code_repos.items() if sha]
    return weights, extras


def eks_print(
    account: str,
    region: str,
    bucket: str,
    cluster: str,
    namespace: str,
    dep: str,
    weights: str | None = None,
    extras: Sequence[str] = (),
    *,
    train: bool = False,
) -> dict:
    """S3 mode's Pod Identity role for one EKS deployment (pure; M4b ruling 36, scoped in Task 9's fix round): trusted
    by EKS Pod Identity for this cluster, namespace and ServiceAccount alone, it reads this deployment's own prefix,
    bundles/eks/<dep>/* (render.s3_prefix), and `weights`, the model's pinned revision as staged
    (weights/<org>--<name>/<sha>, whose prefixes start so: human 2026-10-30, no second copy), listing those alone
    (`aws s3 cp --recursive` lists); then the three lines an admin runs: the role, its policy, and the association for
    gpubox-<dep> in `namespace`. `extras`: each [weights.<name>]'s pinned revision, read the same way (part C). `train`: an
    eks-training run's, which also writes its output under runs/<dep>/ (spec 2026-11-06 B); a serving deployment's
    writes, reads and deletes its jobs under jobs/<dep>/ (render.jobs_prefix: SGLang on Ray Serve, research
    2026-11-13), and lists them too, so a missing job is a 404, not a 403."""
    from gpubox.targets.eks.render import EKS_PREFIX, eks_role, jobs_prefix

    role, sa, own = eks_role(dep), f"gpubox-{dep}", f"{EKS_PREFIX}{dep}/"
    # The session tags EKS Pod Identity sets on every AssumeRole, as trust policy conditions: "use these tags in the
    # condition keys in the trust policy to restrict which service accounts, namespaces, and clusters can use this
    # role" (https://docs.aws.amazon.com/eks/latest/userguide/pod-id-role.html; the tag names:
    # https://docs.aws.amazon.com/eks/latest/userguide/pod-id-abac.html). aws:SourceAccount and aws:SourceArn are left
    # out: those pages don't say Pod Identity sends them.
    tags = {
        "aws:RequestTag/eks-cluster-arn": f"arn:aws:eks:{region}:{account}:cluster/{cluster}",
        "aws:RequestTag/kubernetes-namespace": namespace,
        "aws:RequestTag/kubernetes-service-account": sa,
    }
    trust = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "pods.eks.amazonaws.com"},
                "Action": ["sts:AssumeRole", "sts:TagSession"],
                "Condition": {"StringEquals": tags},
            }
        ],
    }
    jobs = jobs_prefix(dep)
    reads = [own, *([weights] if weights else []), *extras]
    listed = reads if train else [*reads, jobs]
    read = {
        "Version": "2012-10-17",
        "Statement": [
            {"Effect": "Allow", "Action": "s3:GetObject", "Resource": [f"arn:aws:s3:::{bucket}/{p}*" for p in reads]},
            {
                "Effect": "Allow",
                "Action": "s3:ListBucket",
                "Resource": f"arn:aws:s3:::{bucket}",
                "Condition": {"StringLike": {"s3:prefix": [f"{p}*" for p in listed]}},
            },
        ],
    }
    if not train:  # one job's result, its markers, and their delete (sglang_jobs.Store)
        read["Statement"].append(
            {
                "Effect": "Allow",
                "Action": ["s3:PutObject", "s3:GetObject", "s3:DeleteObject"],
                "Resource": f"arn:aws:s3:::{bucket}/{jobs}*",
            }
        )
    if train:  # rank 0 writes gpubox-started, then GPUBOX_OUT, under the run's own prefix (train.output_prefix)
        read["Statement"].append(
            {"Effect": "Allow", "Action": "s3:PutObject", "Resource": f"arn:aws:s3:::{bucket}/runs/{dep}/*"}
        )
    compact = lambda doc: json.dumps(doc, separators=(",", ":"))  # noqa: E731
    commands = [
        ["aws", "iam", "create-role", "--role-name", role, "--assume-role-policy-document", compact(trust)],
        [
            "aws",
            "iam",
            "put-role-policy",
            "--role-name",
            role,
            "--policy-name",
            "gpubox-model-read",
            "--policy-document",
            compact(read),
        ],
        [
            "aws",
            "eks",
            "create-pod-identity-association",
            "--cluster-name",
            cluster,
            "--namespace",
            namespace,
            "--service-account",
            sa,
            "--role-arn",
            f"arn:aws:iam::{account}:role/{role}",
            "--region",
            region,
        ],
    ]
    return {
        "v": 1,
        "account": account,
        "region": region,
        "cluster": cluster,
        "namespace": namespace,
        "service_account": sa,
        "role": role,
        "trust_policy": trust,
        "permissions_policy": read,
        "commands": [shlex.join(c) for c in commands],
    }


def eks_remove(region: str, cluster: str, namespace: str, dep: str) -> list[str]:
    """The admin's lines that remove what eks_print's lines make (pure): the association (found by its ServiceAccount),
    then the policy, then the role."""
    from gpubox.targets.eks.render import eks_role

    role = eks_role(dep)
    find = shlex.join(
        [
            "aws",
            "eks",
            "list-pod-identity-associations",
            "--cluster-name",
            cluster,
            "--namespace",
            namespace,
            "--service-account",
            f"gpubox-{dep}",
            "--region",
            region,
            "--query",
            "associations[0].associationId",
            "--output",
            "text",
        ]
    )
    association = ["aws", "eks", "delete-pod-identity-association", "--cluster-name", cluster, "--region", region]
    return [
        f'{shlex.join(association)} --association-id "$({find})"',
        shlex.join(["aws", "iam", "delete-role-policy", "--role-name", role, "--policy-name", "gpubox-model-read"]),
        shlex.join(["aws", "iam", "delete-role", "--role-name", role]),
    ]


def eks_text(doc: dict) -> str:
    head = (
        f"# An admin runs these once in account {doc['account']} ({doc['region']}): the Pod Identity role of "
        f"ServiceAccount {doc['service_account']} in {doc['namespace']} on {doc['cluster']}, which reads only its "
        f"own prefix in the gpubox bucket, bundles/eks/{doc['service_account'].removeprefix('gpubox-')}/, and its "
        "model's pinned revision as staged, and writes only its jobs/<id>/ prefix (a serving deployment's job "
        "results); run the put-role-policy line again after a revision change, or on a role from before jobs/"
    )
    return "\n".join([head, *doc["commands"]])
