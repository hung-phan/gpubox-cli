# Setup: the first run and updates

## Doctor
`gpubox doctor --json` checks the person's setup: `config`, `region`, `credentials`, `stack`, `role`,
`vendoring`, `isolation`, `image-pull`, `ui-port` and `cluster-tools` (the tools `gpubox cluster create` needs). Its document is `{v, ok, version, checks: [{name, status, detail, fix}]}`.
A `warn` does not stop you: relay it. Examples: the UI port is in use, or a stack too old for isolation or image pulls
(`gpubox bootstrap print` gives an admin the fix). A `skip` waits on the check it names.

## No AWS account set up yet
A brand-new user needs three things, in this order. Each one is the person's, not yours. `gpubox doctor` can
only check one once the one before it passes. Give them all three at once rather than one refusal at a time.

1. **Credentials.** `no-credentials` with no profile at all is not "refresh them": they have none. They create one
   with `aws configure sso` (IAM Identity Center) or `aws configure` (keys), then `gpubox config set aws.profile
   <profile>`. An agent-driven session can instead export the profile's credentials before gpubox starts
   (`aws configure export-credentials --profile <profile> --format env`).
2. **The one-time `gpubox` stack**, one per region. `gpubox bootstrap print --region <region> --json` writes the
   commands for their admin — and needs credentials itself, because it writes them against their account and
   identity. So credentials come first even when the stack is what is missing.
3. **Endpoint quota** for the instance type they will use. `bootstrap print` writes those requests too.

Nothing here is yours to run. What you can do meanwhile: `gpubox init`, write the app, and quote rates from
`gpubox recommend --dir <dir> --json`, which needs no AWS call.

## A one-time code
A `credentials` fail can say the profile asks for a one-time code. gpubox never prompts, and you never ask for
the code. Relay the fix: run `gpubox config set aws.profile <profile>` with a profile that asks for no code (IAM
Identity Center, a credential_process, or stored session credentials); or run `gpubox config unset aws.profile`, pass no
`--profile`, and export the profile's session credentials before you start gpubox or your agent
(`aws configure export-credentials --profile <your profile> --format env` prints them).

## Updating
The person updates gpubox from their clone: `git pull` there, then `uv tool install --reinstall <path-to-clone>`, and
run their `npx skills add` line again, which updates this skill.

## Regions
Any AWS region works: gpubox uses `--region`, else gpubox.toml's `region`, else `[aws] region`. `init` writes
gpubox.toml's `region` from whatever it can resolve at that moment (`--region`, `[aws] region`, `AWS_REGION`,
`AWS_DEFAULT_REGION`, the profile's). Resolving none, it writes none and warns `no-region`, and every later command
refuses until one is set. So pass `--region` to `init` unless you know the person's config or profile has one.
Only AWS refuses a region (`region-unsupported`, `region-not-enabled`, `image-not-in-region`).
gpubox ships rates for us-east-1 and us-west-2. `plan` reads any other region's from the AWS Price List, free but
needing credentials. So before the account exists, `gpubox recommend` prices another region from us-east-1 and says
so in its `note`. Each row's `price_source` names the region it came from: an estimate to decide with.
`plan` then replaces it with the real rates and the types that region actually offers.
`gpubox doctor` and `gpubox bootstrap print` read `--region` or `[aws] region`, never gpubox.toml: pass the app's region.

Each region needs its own stack:
1. Run `gpubox bootstrap print --region <region> --json` (read-only) as the person who will approve.
2. Relay its stack command and quota requests to an admin. Outside us-east-1 its roles end in `-<region>`.
   On an existing stack the command keeps the stack's DeployPrincipals and adds the person. A `role` fail or an
   `AccessDenied` on the operator role has this fix. `stack-unreadable`: no command. Relay its read line.

Most endpoint quotas start at 0 in each region. The quota requests are for ml.c6i.xlarge and ml.g6.xlarge.
Add `--instance-type <type>` (repeatable) for the types the person will use.
Also say: the stack allows every SageMaker type (`ml.*`). An approved apply creates only the type approved.
These run with no session policy: plan, status, logs, invoke, the UI proxy, doctor, the printed `[profile gpubox]`.
They can create billable endpoints and training jobs of any type the stack allows. Those bill until someone deletes them. An admin narrows `AllowedInstanceTypes` and `TrainInstanceTypes` with patterns (`ml.g6.*`).
The README's "What consent is" has the details. A stack update with the printed command keeps its caps.

## Profiles
Never pass `--profile` to a gated command (it exits 2). gpubox uses the `aws.profile` that `gpubox config show` lists.

## Changing the config
The person runs `gpubox config set aws.profile <profile>` (also `aws.region`, `aws.stack`, `eks.context`) or
`gpubox config unset <key>`: it changes the AWS identity of every gated command, so you only relay the line.

## Under a sandbox
Sometimes gpubox fails because your sandbox blocks a write under `~/.gpubox/` or a read under `~/.aws/`. Then
the sandbox is the person's to change: point them at the README's "Running under your agent's sandbox", and stop.
