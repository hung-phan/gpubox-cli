# M4d: `gpubox hyperpod create` / `gpubox hyperpod delete`, Implementation Plan

> **For agentic workers:** implement this plan one task at a time. Steps use checkbox (`- [ ]`) syntax for tracking.

Written 2026-10-27 on branch `m4d-hyperpod-create`, from main `e2ee3cb` (M4c merged). Smallest-change mode: the smallest complete change. Every implementer brief says so. Each brief also says: filter output with `rg`/`head`/`tail`, and never print `.env`. Keep scratch only under `<worktree>/.scratch/<task>/`, which the agent deletes. Make no AWS or kubectl calls outside the tasks that name them.

**Goal:** a person can create a fully private SageMaker HyperPod EKS cluster with `gpubox hyperpod create`. The create runs behind a consent card, on their own admin session. The person deploys to the cluster with the existing `gpubox deploy --on eks`, and deletes it with `gpubox hyperpod delete`. Delete proves ownership by name plus tag, and verifies that nothing is left. Use of an existing cluster stays exactly as M4c built it.

**Architecture:**
- The M4c test frame moves into the product. `tests/integration/hyperpod/frame.yaml` becomes `src/gpubox/targets/hyperpod/cluster.yaml`. The pure parts of `tests/hyperpod_frame.py` become `src/gpubox/targets/hyperpod/spec.py`, and the `Frame` steps become `src/gpubox/targets/hyperpod/steps.py`.
- A gpubox-made cluster is a gpubox **deployment of target `hyperpod`**: an index entry, a ledger, events and pending plans under `~/.gpubox/deployments/<id>/`. `create` files a `deploy` plan for it, and `delete` files a `down` plan. So `gpubox approve`, `gpubox ui`, `gpubox events`, `gpubox ls` and `gpubox status` work with no new consent machinery. `HyperPodTarget` registers in `targets.BUILTIN` the way `EksTarget` does.
- The apply runs on the person's own session (`[aws] profile`, `sm_aws.source_session`), pinned to the plan's account and region. The gpubox operator role is never assumed and never widened.
- The private EKS API is reached only through an SSM port-forward on `127.0.0.1:<port>`, with the port recorded at create. `gpubox hyperpod tunnel` holds that forward open. The cluster's kube context goes into a gpubox-owned `~/.gpubox/kubeconfig`, which gpubox's own kubectl calls put first on `KUBECONFIG`. `~/.kube/config` is never touched.
- The test tier stops building its own frame. It calls `gpubox hyperpod create` and `gpubox hyperpod delete` and keeps the reaper and the watchdog as the backstop.

**Tech stack:** Python 3.10+, typer, boto3 (the person's session), `helm`, `docker`, `git`, `kubectl`, and the AWS CLI with the Session Manager plugin. The CLI runs `ssm start-session`, and `eks get-token` in the kubeconfig. `docker` mirrors two images into ECR. `git` clones the HyperPod chart at a pinned commit.

**Spec:**
- `docs/product-decisions.md`: the binding section "HyperPod: create a cluster or use an existing one (human, 2026-10-26)". Also "HyperPod Inference Add-on" (the detection ruling), "Privacy on EKS is no ingress", and M4c rulings 40-48.
- `docs/research/2026-10-26-hyperpod-cluster-setup-templates.md` option C (the recommended design this plan builds).
- `docs/plans/2026-10-25-m4c-hyperpod.md` rulings 46-48 and "Results (2026-10-26) and follow-ups".
- `docs/spikes/hp/results.md`: the real-run failures and their fixes, which must all survive the move:
  - gpubox creates the `aws-hyperpod` namespace before the chart.
  - the lifecycle bucket name starts with `sagemaker-`.
  - pods with no GPU get `NVIDIA_VISIBLE_DEVICES=void`.
  - create waits for allocatable `nvidia.com/gpu` after a GPU node is Ready.
  - the room on `ml.m5.xlarge`.
- `docs/research/2026-10-26-hyperpod-inference-addon.md` §"Recommendation" item A and line 114 (the detection follow-up).
- `docs/verification.md` "HyperPod tier", `docs/working-rules.md`.

## Global Constraints

- Nothing public. No internet gateway, egress-only gateway, NAT gateway, Elastic IP or public IP. No `MapPublicIpOnLaunch: true`, ELB-tagged subnet, peering, transit or VPN gateway. No route out of the VPC, and no internet-facing load balancer. `spec.private_problems(template) == []` is a unit test on the shipped template. An internal NLB is a later step and needs a human OK first.
- Every listener binds 127.0.0.1. The SSM forward is checked with `ss` or `lsof` after it starts. If it shows any address other than `127.0.0.1` or `::1`, or neither tool is present, gpubox stops the forward and refuses.
- No mocks of AWS, Kubernetes or the Hub. Pure functions take the API's own response dicts. Impure steps are covered by the real HyperPod tier, and by k3d where a step is Kubernetes-only.
- One cluster per test run, in a private VPC with no public subnets, in us-east-1, in the SageMaker test account. IDs live only in `.env`.
- Tear down and verify after every run. The reaper finds resources by exact name plus tag.
- No account IDs, ARNs, profiles or cluster names in git. `tests/unit/test_no_account_info.py` stays green.
- Coverage of at least 95% per file, total line and total function. Smallest-change mode. No model-specific code.
- Every user-facing option goes into the gpubox-deploy skill (`skills/gpubox-deploy/references/eks.md`): what it does, what it bills, and an example.
- Consent-gated commands (`hyperpod create`, `hyperpod delete`) refuse `--profile` (`cli._no_profile`). `hyperpod tunnel` and `status` are read-only and take `--profile`.
- The person's own admin session creates and deletes the infrastructure. `gpubox bootstrap`'s template and the operator role are unchanged.

## Rulings (49-58)

49. **The command shape.**
    - `gpubox hyperpod create [--name N] [--cpu TYPE:COUNT] [--gpu TYPE:COUNT] [--task-governance/--no-task-governance] [--region R] [-d ID]`.
      - `--name`: the cluster's app name. The default is `hyperpod`. The deployment ID is `ids.new_id(name)`, for example `hyperpod-3f9a1c`.
      - `--cpu`: the CPU group. The default is `ml.m5.xlarge:2` (ml-review, below). The type must be a catalog CPU type with a `Cluster:` rate.
      - `--gpu`: an optional GPU group. It has no default type. The type must be a catalog GPU type with a `Cluster:` rate.
      - `--task-governance`: the AWS EKS add-on. The default is off.
      - `--region`: the default is `[aws] region`. M4d accepts `us-east-1` only and refuses any other region with `hyperpod-region`.
      - COUNT is 1-16 per group.
    - `gpubox hyperpod delete -d ID` and `gpubox hyperpod tunnel -d ID [--profile P]`.
    - `create -d ID` re-plans an existing hyperpod deployment, which is how a create resumes. `create` with a `--name` that an unfinished hyperpod deployment already has reuses that deployment.
    - **ml-review on the CPU default.** Choose 2 x `ml.m5.xlarge` (heuristic: keep the Ray head on its own node, measured in `docs/spikes/hp/results.md`).
      - One `ml.m5.xlarge` leaves 2.77 CPU and 10.9 GiB after HyperPod's pods. That holds the head (2.0 CPU, 5 GiB) but not the head plus a CPU worker (4.0 CPU, 13 GiB).
      - Two nodes cost the same as one `ml.m5.2xlarge` ($0.46/h against $0.461/h). They passed the real run, and the test account's quota for them (20) is known. The 2xlarge's cluster quota there is unread.
      - vLLM's CPU-side work (tokenizing, the API server) runs in the worker's pod on the GPU node, so it adds nothing to the CPU group.
    - Only one CPU group and one GPU group: nothing asks for more.
50. **The cluster is a deployment.**
    - The index entry is `{"target": "hyperpod", "app": name}`, with no app dir. The person's inputs go in `~/.gpubox/deployments/<id>/cluster.json` (0600): `{"v":1,"name","region","cpu":[type,count],"gpu":[type,count]|null,"task_governance":bool}`. It is the hyperpod equivalent of gpubox.toml.
    - `HyperPodTarget.config_for` reads that file into `AppConfig(deployment=id, app=name, model="", revision="", template="", target="hyperpod", region=region, hyperpod=<that dict>)`.
    - A new field, `AppConfig.hyperpod: dict | None = None`.
    - The plan hashes the spec as a request, so the card shows it, and a change of the spec between plan and approve is `plan-changed`.
    - `deploy`, `stop`, `start`, `idle`, `invoke`, `logs`, `benchmark` and `train` on a hyperpod deployment are refused `not-for-hyperpod`. The fix names `gpubox hyperpod delete` or `gpubox deploy --on eks`.
51. **Names and tags.**
    - `N = "gpubox-" + id` names the stack, the EKS cluster and the HyperPod cluster. `N-node`, `N-eks` and `N-ssm` name the roles. `sagemaker-` + N names the lifecycle bucket (HyperPod's prefix rule). `N-<image>` names the ECR repositories.
    - Every resource carries `ids.aws_tags(name, id)`: `gpubox:app`, `gpubox:deployment` and `gpubox:version`. The stack's tags propagate. The EKS add-ons, the ECR repositories and the HyperPod cluster get them at create.
    - In tests, `--name test-<run>`, so `gpubox:app=test-<run>` is the reaper's tag. `N` is then `gpubox-test-<run>-<hex6>`.
52. **The template.**
    - `cluster.yaml` is `frame.yaml` with these changes:
      - the `Run` parameter becomes `Id` (AllowedPattern `ids.ID_RE`'s pattern) and every `gpubox-test-hp-${Run}` becomes `gpubox-${Id}`.
      - `Bucket` stays a parameter: the gpubox stack's bucket, read with `sm_aws.read_stack` from `[aws] stack`.
      - `Region` is `AWS::Region` in the S3 gateway's starport bucket ARN.
    - A missing gpubox stack is refused `bootstrap-missing` with the stack fix. S3 mode needs it, and one branch is less code than a conditional policy.
    - The SSM `t3.nano` stays. It is the only way this machine reaches the private API.
53. **Create order** (the M4c order, measured, unchanged). Each step writes a ledger `intent` before its call and `created` after it.
    1. The STS pin.
    2. The stack and the image mirror, run in parallel.
    3. The lifecycle script.
    4. SSM Online.
    5. The forward and the kubeconfig.
    6. The four add-ons, created and not waited on.
    7. The `aws-hyperpod` namespace, by `kubectl apply`.
    8. The HyperPod chart (`helm upgrade --install`, post-renderer to the mirror).
    9. `CreateCluster` with both groups, then InService and every node Ready, then, with `--gpu`, allocatable `nvidia.com/gpu` on each GPU node (up to 10 min).
    10. KubeRay 1.7.0 (`helm upgrade --install --wait`, post-renderer).
    11. With `--task-governance`, the add-on until ACTIVE.
    12. The `~/.gpubox/kubeconfig` entry.
    13. The forward stops.
    - Pod limits and the room check stay test-only. The plan's group pick (M4c ruling 42) already sizes against the catalog.
54. **Resume and idempotency.**
    - The plan reads each resource and sets its request action. The action is `none` when the resource exists, is gpubox's (name plus tag) and is healthy. The action is `create` when the resource is missing.
    - Some states are refused: a stack in `ROLLBACK_COMPLETE`, `CREATE_FAILED` or `DELETE_FAILED`, or a HyperPod cluster `Failed` or `RollingBack`, is `hyperpod-failed`, fix `gpubox hyperpod delete -d <id>`, then create again. A resource of that name without gpubox's tags is `not-owned`.
    - Every step is safe to repeat:
      - `ResourceInUseException` on an add-on, an ECR repository that exists with our tag, and a stack or cluster already `CREATE_IN_PROGRESS`/`Creating` all mean "wait for it".
      - `helm upgrade --install` and `kubectl apply` repeat by design.
      - the lifecycle object is a fixed key.
    - An apply killed mid-way is ended by `consent.end_dead_apply`. The person runs `gpubox hyperpod create -d <id>` again.
55. **Delete and ownership.**
    - Delete reads only the ledger's records. Delete removes a resource only when all three of these hold. Its name is exactly the ledger's. Its `gpubox:deployment` tag equals the ID. Its `gpubox:app` tag equals the index's app. If not, delete keeps the resource and names it `not-owned` in the receipt.
    - It refuses `hyperpod-in-use` while the index has an EKS deployment whose ledger header `cluster_arn` is this EKS cluster and whose last command is not `down`. The fix is `gpubox down -d <dep>` for each.
    - The order:
      1. the cluster's task-governance compute quotas and its scheduler config (`ListComputeQuotas`/`ListClusterSchedulerConfigs` by ClusterArn). On a gpubox cluster they are the person's, and AWS requires them gone first. The card says so.
      2. `DeleteCluster`, until `DescribeCluster` says `ResourceNotFound` (30 min).
      3. the lifecycle bucket emptied, by exact name.
      4. the stack's pre-step: the EKS cluster's Pod Identity associations, then the VPC's `available` network interfaces (best effort, logged).
      5. `DeleteStack` (45 min, with one retry after `DELETE_FAILED`).
      6. the ECR repositories `N-*` (with `force`).
      7. the log group `/aws/sagemaker/Clusters/N/<cluster-id>`.
      8. the `~/.gpubox/kubeconfig` entry.
    - Verify: each Describe says gone, and the Resource Groups Tagging API (`gpubox:deployment=<id>`) lists nothing, retried for up to 5 min for the API's lag. The receipt names anything left and exits 1.
    - Pod Identity roles the person made with `bootstrap print --eks` are theirs and stay. The card says so.
    - Shortcut: delete needs this machine's ledger. Upgrade to a tag-only delete when a person asks for delete from another machine.
56. **State.**
    - `~/.gpubox/deployments/<id>/` holds: `cluster.json`, `ledger.ndjson` (header `{deployment, target: "hyperpod", plan_hash, account, region}`), `events.ndjson`, `pending/`, `plan.json`.
    - The ledger's `setting` records hold `tunnel_port`, `eks_arn`, `ssm_instance` and `hyperpod_arn`.
    - `~/.gpubox/kubeconfig` (0600) has one entry per gpubox-made cluster, named by its EKS ARN, at `https://127.0.0.1:<tunnel_port>` with `tls-server-name` set to the endpoint's host. Its user runs `aws eks get-token` under `[aws] profile`. The file sets no current-context.
    - `HEADER_TARGET_FIELDS["hyperpod"] = ("account", "region")`.
57. **IAM.**
    - Create and delete run as `[aws] profile`. It needs admin-level rights over the actions in `spec.ACTIONS`. The actions are these. CloudFormation on its stack. EC2 (VPC, subnets, route table, security group, endpoints, the SSM instance, AZ and offering reads, network interfaces). IAM create, delete and pass role, and instance profiles. EKS cluster, add-on, access entry and Pod Identity association reads and deletes. SageMaker cluster create, update, delete, describe and list, plus compute quota and scheduler config list and delete. S3 on the lifecycle bucket. ECR repository and image push. SSM `StartSession`, `TerminateSession` and `DescribeInstanceInformation`. Logs delete. `tag:GetResources`. STS. Service Quotas reads.
    - The list lives in `spec.ACTIONS`, the skill and the card (one line: "runs as your own AWS session (`[aws] profile`), which needs admin rights for these services").
    - No IAM simulation: shortcut. `sm_aws._aws_error` classifies a denied call and names the action.
58. **Prerequisites and doctor.**
    - `create` and `tunnel` refuse `tool-missing` before any AWS read. The error names each missing tool among `session-manager-plugin`, `aws`, `helm`, `docker`, `git` and `kubectl`, with install links.
    - `gpubox doctor` adds a `hyperpod-tools` check. It is `ok` when every tool is there. When one is missing, it is `fail` if the index has a hyperpod deployment, else `skip` ("needed only for gpubox hyperpod create: missing ...").
    - For a context whose server is `https://127.0.0.1:<port>` of a hyperpod deployment, doctor adds a `tunnel` check: a TCP connect to 127.0.0.1:<port>. If it can't connect, the fix is `gpubox hyperpod tunnel -d <id>`.

## Review Focus

1. **A resource of the right name but not ours** (a cluster called `gpubox-x-abc123` someone else made, or our name with another deployment's tag). Expected: create refuses `not-owned` and delete keeps it and names it. Pinned by Task 3 `test_foreign_resource_is_not_owned` and Task 7 `test_name_without_tag_is_kept`.
2. **Create interrupted after the stack, before `CreateCluster`, then re-run.** Expected: the new plan shows the stack as `none` and the cluster as `create`, and the apply resumes without a second stack. Pinned by Task 3 `test_resume_marks_existing_none`.
3. **The forward binds beyond loopback, or neither `ss` nor `lsof` is installed.** Expected: gpubox stops the forward and refuses `tunnel-not-loopback` / `tunnel-unchecked`. It never proceeds unverified. Pinned by Task 4 `test_wildcard_listener_refused` (a real socket on 0.0.0.0 in an isolated netns) and `test_no_checker_refused`.
4. **`hyperpod delete` while an EKS deployment still runs on the cluster.** Expected: `hyperpod-in-use`, naming each deployment. Pinned by Task 7 `test_in_use_refused`.
5. **`--gpu` with a CPU type, `--cpu` with a GPU type, a type with no `Cluster:` rate, a count of 0 or 17, or a region other than us-east-1.** Expected: a `bad-flag` error naming the rule, before any AWS read. Pinned by Task 2 `test_bad_groups`.

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `src/gpubox/targets/hyperpod/__init__.py` | create (empty) | package |
| `src/gpubox/targets/hyperpod/cluster.yaml` | moved from `tests/integration/hyperpod/frame.yaml`, renamed | the private stack |
| `src/gpubox/targets/hyperpod/spec.py` | create, from `tests/hyperpod_frame.py`'s pure half | names, flag parsing, requests, rates, `private_problems`, `kubeconfig`, mirror helpers, `pick_zones`, chart pins, `ACTIONS`, `TOOLS` |
| `src/gpubox/targets/hyperpod/tunnel.py` | create, from `Frame._forward` | start, check and stop the SSM forward, plus `listeners` for ss and lsof |
| `src/gpubox/targets/hyperpod/steps.py` | create, from `Frame` | the create steps and the delete steps, each ledgered |
| `src/gpubox/targets/hyperpod/target.py` | create | `HyperPodTarget`: plan, apply, teardown, status, config_for |
| `src/gpubox/targets/hyperpod/mirror.py` | create (about 10 lines) | `python -m gpubox.targets.hyperpod.mirror <map>`: Helm's post-renderer |
| `src/gpubox/targets/__init__.py` | modify `BUILTIN`, `MILESTONE` | register `hyperpod` |
| `src/gpubox/config.py` | modify `TARGETS`, `AppConfig` | `hyperpod` target and field |
| `src/gpubox/ledger.py` | modify `HEADER_TARGET_FIELDS` | `hyperpod` |
| `src/gpubox/plan.py` | modify `_cost`, `card` | the hyperpod card lines |
| `src/gpubox/targets/eks/kube.py` | modify `_spawn` | `~/.gpubox/kubeconfig` first on `KUBECONFIG` |
| `src/gpubox/state.py` | add `kubeconfig_path()`, `cluster_spec_path(dep)` | paths |
| `src/gpubox/cli.py` | add `hyperpod_app` (create, delete, tunnel) and the `not-for-hyperpod` refusals | CLI |
| `src/gpubox/doctor.py` | add `hyperpod_tools_check`, `tunnel_check`, `inference_addon_check` | doctor |
| `src/gpubox/events.py` | status schema: the hyperpod variant | schema |
| `tests/hyperpod_frame.py` | shrink | test-only: inventory, the watchdog, timers, room check, compute allocation, the drop of the GPU group. `Frame.up/down` call the product |
| `tests/reaper/reap.py` | modify `frame_owned`, prefixes | product names |
| `tests/unit/test_hyperpod_spec.py`, `test_hyperpod_tunnel.py`, `test_hyperpod_target.py`, `test_hyperpod_cli.py` | create (`test_hyperpod_frame.py`'s pure tests move into the first) | unit |
| `tests/integration/k3d/test_k3d_hyperpod_steps.py` | create | KubeRay step, the kubeconfig merge, the inference add-on CRD read, on k3d ($0) |
| `skills/gpubox-deploy/references/eks.md`, `SKILL.md` | modify | every option |
| `docs/verification.md`, `docs/specs/2026-10-11-gpubox-interfaces.md` | modify | tier and codes |

---

## Tasks

Run the gate after every task: `make lint && make test 2>&1 | tail -20`. Commits are the main session's. Each task's last step hands the diff to the main session.

### Task 1: Move the frame's pure code and template into the product

**Files:**
- Create: `src/gpubox/targets/hyperpod/__init__.py`, `src/gpubox/targets/hyperpod/spec.py`
- Move: `tests/integration/hyperpod/frame.yaml` to `src/gpubox/targets/hyperpod/cluster.yaml` (`git mv`, then edit)
- Modify: `tests/hyperpod_frame.py` (import the moved names from `gpubox.targets.hyperpod.spec`)
- Test: `git mv tests/unit/test_hyperpod_frame.py tests/unit/test_hyperpod_spec.py`

**Interfaces:**
- Produces, in `spec.py`:
  - `TEMPLATE: Path`, `ENDPOINTS`, `ADDONS`, `TASK_GOVERNANCE`, `HP_CHART`, `HP_CHART_DIR`, `HP_VALUES`, `EKS_UNSUPPORTED_ZONES`, `INSTANCE_LABEL`, `GPU_RESOURCE`, `GPU_PLUGIN_S`, `PRIVATE_BUCKET`.
  - `private_problems(template: dict) -> list[str]`, `kubeconfig(*, arn, host, port, ca, profile, region, env=None) -> dict`, `mirror_list(rendered) -> list[str]`, `mirrored(rendered, mapping) -> str`.
  - `repo_name(stack_name: str, image: str) -> str`, `repo_names(stack_name, images) -> dict`, `pick_zones(zones, offered, types: tuple[str, ...]) -> tuple[str, str]`, `device_plugin_facts(...)`.
  - `names(dep: str) -> dict[str, str]`: `{"stack","eks","hyperpod","bucket","node_role","eks_role","ssm_role"}`.
  - `ECR(region) -> re.Pattern`.

- [ ] **Step 1: Write the failing tests** (added to the moved test file)

```python
from gpubox.targets.hyperpod import spec
import yaml

def test_names_follow_the_deployment():
    n = spec.names("hyperpod-3f9a1c")
    assert n == {"stack": "gpubox-hyperpod-3f9a1c", "eks": "gpubox-hyperpod-3f9a1c",
                 "hyperpod": "gpubox-hyperpod-3f9a1c", "bucket": "sagemaker-gpubox-hyperpod-3f9a1c",
                 "node_role": "gpubox-hyperpod-3f9a1c-node", "eks_role": "gpubox-hyperpod-3f9a1c-eks",
                 "ssm_role": "gpubox-hyperpod-3f9a1c-ssm"}

def test_shipped_template_is_private():
    assert spec.private_problems(yaml.safe_load(spec.TEMPLATE.read_text())) == []

def test_template_names_are_the_ids():
    text = spec.TEMPLATE.read_text()
    assert "gpubox-test-hp-" not in text and "${Id}" in text and "Run:" not in text

def test_repo_name_uses_the_stack_name():
    assert spec.repo_name("gpubox-a-123456", "quay.io/kuberay/operator:v1.7.0") == "gpubox-a-123456-operator"

def test_pick_zones_takes_the_types():
    zones = [{"ZoneName": "us-east-1a", "ZoneId": "use1-az3"}, {"ZoneName": "us-east-1b", "ZoneId": "use1-az1"},
             {"ZoneName": "us-east-1c", "ZoneId": "use1-az2"}]
    offered = {"us-east-1b": {"m5.xlarge", "t3.nano"}, "us-east-1c": {"m5.xlarge"}}
    assert spec.pick_zones(zones, offered, ("m5.xlarge", "t3.nano")) == ("us-east-1b", "us-east-1c")
```

- [ ] **Step 2: Run them to see them fail.** `uv run pytest tests/unit/test_hyperpod_spec.py -q 2>&1 | tail -5`. Expected: ImportError, `gpubox.targets.hyperpod`.
- [ ] **Step 3: Implement.**
  - Move the functions and constants listed under Produces, unchanged except as follows:
    - `repo_name` takes the stack name in place of the run (`f"{stack_name}-" + image.rsplit("/",1)[-1].split("@",1)[0].split(":",1)[0]`).
    - `pick_zones` takes `types`.
    - `ECR` becomes a function of the region.
  - In `cluster.yaml`, rename the parameter `Run` to `Id` (`AllowedPattern: "[a-z0-9](?:[a-z0-9-]{0,22}[a-z0-9])?-[0-9a-f]{6}"`) and replace `gpubox-test-hp-${Run}` with `gpubox-${Id}`. Make the lifecycle bucket `sagemaker-gpubox-${Id}`, and the starport ARN `arn:aws:s3:::prod-${AWS::Region}-starport-layer-bucket/*`. Set the Description to `gpubox private HyperPod EKS cluster; delete with gpubox hyperpod delete`.
  - `names(dep)`:

```python
def names(dep: str) -> dict[str, str]:
    """Every name a gpubox-made cluster's resources take (ruling 51, pure)."""
    n = f"gpubox-{dep}"
    return {"stack": n, "eks": n, "hyperpod": n, "bucket": f"sagemaker-{n}",
            "node_role": f"{n}-node", "eks_role": f"{n}-eks", "ssm_role": f"{n}-ssm"}
```
  - In `tests/hyperpod_frame.py`, delete the moved bodies and import them. `FRAME_YAML` becomes `spec.TEMPLATE`. Leave the rest of `Frame` as it is until Task 10.
- [ ] **Step 4: Run them to see them pass.** Then run the whole gate. `test_no_account_info` must stay green.
- [ ] **Step 5: Hand the diff to the main session** (it commits: `M4d T1: the frame's pure code and template move into the product`).

### Task 2: The cluster spec: flags, `cluster.json`, `config_for`

**Files:**
- Modify: `src/gpubox/targets/hyperpod/spec.py`, `src/gpubox/config.py` (`TARGETS` += `"hyperpod"`, `AppConfig.hyperpod`), `src/gpubox/state.py` (`cluster_spec_path`)
- Test: `tests/unit/test_hyperpod_spec.py`

**Interfaces:**
- Produces:
  - `spec.REGIONS = ("us-east-1",)`, `spec.CPU_DEFAULT = ("ml.m5.xlarge", 2)`, `spec.COUNT_MAX = 16`.
  - `spec.group(flag: str, text: str, *, gpu: bool) -> tuple[str, int]`, which raises `UsageError`.
  - `spec.load(dep) -> dict`, `spec.save(dep, doc) -> None`, `spec.doc_of(name, region, cpu, gpu, task_governance) -> dict`.
  - `state.cluster_spec_path(dep) -> Path`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from gpubox.errors import UsageError
from gpubox.targets.hyperpod import spec

def test_group_parses():
    assert spec.group("--cpu", "ml.m5.xlarge:2", gpu=False) == ("ml.m5.xlarge", 2)
    assert spec.group("--gpu", "ml.g5.xlarge", gpu=True) == ("ml.g5.xlarge", 1)

@pytest.mark.parametrize("flag,text,gpu", [
    ("--gpu", "ml.m5.xlarge:1", True),     # a CPU type as the GPU group
    ("--cpu", "ml.g5.xlarge:1", False),    # a GPU type as the CPU group
    ("--cpu", "ml.nope.xlarge:1", False),  # no Cluster: rate
    ("--cpu", "ml.m5.xlarge:0", False), ("--cpu", "ml.m5.xlarge:17", False), ("--cpu", "ml.m5.xlarge:x", False)])
def test_bad_groups(flag, text, gpu):
    with pytest.raises(UsageError, match=flag):
        spec.group(flag, text, gpu=gpu)

def test_region_refused():
    with pytest.raises(UsageError, match="us-east-1"):
        spec.doc_of("hyperpod", "us-west-2", ("ml.m5.xlarge", 2), None, False)

def test_spec_round_trips(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    doc = spec.doc_of("hyperpod", "us-east-1", ("ml.m5.xlarge", 2), ("ml.g5.xlarge", 1), True)
    spec.save("hyperpod-3f9a1c", doc)
    assert spec.load("hyperpod-3f9a1c") == doc
    assert (tmp_path / ".gpubox/deployments/hyperpod-3f9a1c/cluster.json").stat().st_mode & 0o777 == 0o600
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `group` splits on the last `:`, with a count of 1 when there is none. It checks `allowlist.cluster_rate(t, "us-east-1")`, and `allowlist.load()[t].gpu is not None` against `gpu`, and `1 <= count <= COUNT_MAX`.
  - Each refusal is `UsageError(f"{flag} {text}: ...")`.
  - `doc_of` checks the region in `REGIONS`, else `UsageError("--region: gpubox hyperpod create runs in us-east-1 only in this build")`.
  - `save` writes through `fsops`' private-write helper (the one `state` uses for 0600 files) with `ids.canonical_json`.
  - `load` reads it with `safe_read` and checks the keys, else `GpuboxError("preflight","bad-config",...)`.
- [ ] **Step 4: Run them to see them pass, then run the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 3: `HyperPodTarget.plan` and the card

**Files:**
- Create: `src/gpubox/targets/hyperpod/target.py`
- Modify: `src/gpubox/targets/__init__.py` (`BUILTIN["hyperpod"] = ("gpubox.targets.hyperpod.target", "HyperPodTarget")`, `MILESTONE["hyperpod"] = "M4d"`), `src/gpubox/ledger.py` (`HEADER_TARGET_FIELDS["hyperpod"] = ("account", "region")`), `src/gpubox/plan.py` (`_cost` and `card`: the hyperpod branch), `src/gpubox/targets/hyperpod/spec.py` (`requests_for`, `rate_lines`, `FIXED_RATES`, `ACTIONS`)
- Test: `tests/unit/test_hyperpod_target.py`

**Interfaces:**
- Consumes: Task 1 `names`, Task 2 `load`.
- Produces:
  - `spec.FIXED_RATES: dict[str, tuple[float, str]]`: `{"eks": (0.10, as_of), "endpoint": (0.01, as_of), "t3.nano": (0.0052, as_of)}`, us-east-1. The implementer re-reads them from the AWS pricing pages through the AWS documentation tool and writes the date read.
  - `spec.rate_lines(doc) -> tuple[list[dict], float]`: `([{"what", "count", "usd_per_hour"}], total)`.
  - `spec.requests_for(dep, doc, found: dict) -> list[dict]`. Each request is `{"kind","name","action","request"}`, with action `create` or `none`. `found` is `{kind: described-or-None}`.
  - `spec.owned(described_tags: dict, dep: str, app: str) -> bool`.
  - `HyperPodTarget.plan(ctx) -> TargetPlan`.

The `requests_for` kinds, in create order:
- `stack` (its request is the parameters and the template's sha256).
- `ecr-mirror` (the image list is known only at apply, so its request is the chart pins).
- `lifecycle-script`.
- `eks-addon` x4.
- `helm-release` `hyperpod-dependencies` (`HP_CHART`, `HP_VALUES`).
- `hyperpod-cluster` (the groups).
- `helm-release` `kuberay-operator` (1.7.0).
- `eks-addon` task governance, only with `--task-governance`.
- `kubeconfig-entry`.
- the spec itself as `cluster-spec`, action `none`, so it is hashed.

- [ ] **Step 1: Write the failing tests**

```python
from gpubox.targets.hyperpod import spec

DOC = spec.doc_of("hyperpod", "us-east-1", ("ml.m5.xlarge", 2), ("ml.g5.xlarge", 1), False)

def test_rates_sum_every_billed_part():
    lines, total = spec.rate_lines(DOC)
    whats = [l["what"] for l in lines]
    assert whats == ["HyperPod cpu group: 2 x ml.m5.xlarge", "HyperPod gpu group: 1 x ml.g5.xlarge",
                     "EKS control plane", "11 interface endpoints (1 AZ)", "SSM instance t3.nano"]
    assert round(total, 4) == round(2 * 0.23 + 1.408 + 0.10 + 11 * 0.01 + 0.0052, 4)

def test_fresh_create_requests_everything():
    reqs = spec.requests_for("hyperpod-3f9a1c", DOC, found={})
    assert [r["kind"] for r in reqs if r["action"] == "create"][:2] == ["stack", "ecr-mirror"]
    assert not any(r["kind"] == "eks-addon" and r["name"].endswith("taskgovernance") for r in reqs)

def test_resume_marks_existing_none():
    tags = {"gpubox:deployment": "hyperpod-3f9a1c", "gpubox:app": "hyperpod"}
    found = {"stack": {"StackStatus": "CREATE_COMPLETE", "Tags": tags}}
    reqs = {r["kind"]: r["action"] for r in spec.requests_for("hyperpod-3f9a1c", DOC, found)}
    assert reqs["stack"] == "none" and reqs["hyperpod-cluster"] == "create"

def test_foreign_resource_is_not_owned():
    assert not spec.owned({"gpubox:deployment": "other-111111", "gpubox:app": "hyperpod"}, "hyperpod-3f9a1c", "hyperpod")
    assert not spec.owned({}, "hyperpod-3f9a1c", "hyperpod")

def test_failed_stack_refused():
    import pytest
    from gpubox.errors import GpuboxError
    tags = {"gpubox:deployment": "hyperpod-3f9a1c", "gpubox:app": "hyperpod"}
    with pytest.raises(GpuboxError, match="hyperpod delete"):
        spec.requests_for("hyperpod-3f9a1c", DOC, {"stack": {"StackStatus": "ROLLBACK_COMPLETE", "Tags": tags}})
```

- And one card test in `tests/unit/test_hyperpod_target.py`. It builds the plan doc with `plan.build_plan(command="deploy", app=AppConfig(... target="hyperpod", hyperpod=DOC), revision_sha="", tp=TargetPlan(...))`, from the requests and rates above, and asserts that `consent.card_lines(doc, None)` contains each of these lines:
  - `bills until gpubox hyperpod delete -d hyperpod-3f9a1c, whether or not anything runs on it: about $2.08/h`.
  - each `rate_lines` line with its `$/h`.
  - `nothing public: no internet gateway, NAT, Elastic IP or public IP; a private EKS API this machine reaches only through an SSM tunnel on 127.0.0.1`.
  - `runs as your own AWS session ([aws] profile); gpubox's deploy role is not changed`.
  - `this machine pulls 2 images (nvcr.io, quay.io) with docker and pushes them to your ECR; it clones github.com/aws/sagemaker-hyperpod-cli at c550d82`.
  - `takes about 25 minutes`.
- A `down` plan's card lists the delete order (ruling 55), including `deletes the cluster's task-governance policies and allocations` and `keeps the Pod Identity roles you made`.

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `rate_lines` uses `allowlist.cluster_rate` for the groups and `FIXED_RATES` for the rest. `price_per_hour = {"usd": round(total, 4), "source": "static us-east-1 rates, every part of the cluster", "as_of": <oldest as_of>}`.
  - `HyperPodTarget.plan`:
    - `command` is `deploy` or `down`.
    - `region = check_region(doc["region"])`.
    - `s = sm_aws.source_session(ctx.user.aws.profile, region)`, then `account = caller(s, region)["Account"]`.
    - read the gpubox stack's bucket (`read_stack`). A missing stack raises `bootstrap-missing`, as today.
    - read each resource by exact name: `cloudformation.describe_stacks`, `sagemaker.describe_cluster` and `list_tags`, `eks.describe_cluster`. Not found means None.
    - read the quotas through Service Quotas (`<type> for cluster usage` and `Total number of instances allowed across SageMaker HyperPod clusters`) into `quota_checks`, as `stops()` does today.
    - return `TargetPlan(target_fields={"account": account, "region": region}, requests=..., instance_type=None, price_per_hour=..., idle_tail="unknown", quota_checks=..., warnings=[])`.
  - A `down` plan's requests are the ledger's `created` resources with action `delete`.
  - In `plan.py`:
    - `_cost` returns `"hyperpod": spec.rate_lines(...)` when `p["target"] == "hyperpod"`.
    - `card` prints the lines above in place of the copies and window lines.
  - The fixed lines are constants in `spec.py`: `CARD_PRIVATE`, `CARD_SESSION`, `CARD_FETCH`, `CARD_TIME`.
- [ ] **Step 4: Run them to see them pass, then run the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 4: The tunnel

**Files:**
- Create: `src/gpubox/targets/hyperpod/tunnel.py`
- Test: `tests/unit/test_hyperpod_tunnel.py`

**Interfaces:**
- Produces:
  - `listeners(out: str, port: int, tool: str) -> list[str]` for `ss -ltn` or `lsof -nP -iTCP:<port> -sTCP:LISTEN` output.
  - `loopback(addresses) -> bool`.
  - `checker() -> tuple[str, list[str]] | None`.
  - `start(*, instance: str, host: str, port: int, region: str, env: dict) -> subprocess.Popen`, which raises `GpuboxError` `tunnel-not-loopback`, `tunnel-unchecked`, `port-in-use` or `tunnel-down`.
  - `stop(p) -> None`.
  - `up(port) -> bool` (a TCP connect to 127.0.0.1).

- [ ] **Step 1: Write the failing tests**

```python
import socket, subprocess, sys, pytest
from gpubox.targets.hyperpod import tunnel

SS = "State Recv-Q Send-Q Local Address:Port Peer Address:Port\nLISTEN 0 4096 127.0.0.1:41000 0.0.0.0:*\n"
LSOF = ("COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\n"
        "session-m 1 u 3u IPv4 0 0t0 TCP 127.0.0.1:41000 (LISTEN)\n"
        "session-m 1 u 4u IPv6 0 0t0 TCP [::1]:41000 (LISTEN)\n")

def test_parses_ss_and_lsof():
    assert tunnel.listeners(SS, 41000, "ss") == ["127.0.0.1"]
    assert tunnel.listeners(LSOF, 41000, "lsof") == ["127.0.0.1", "::1"]

def test_real_loopback_listener_passes():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); s.listen(); port = s.getsockname()[1]
        tool, argv = tunnel.checker()
        out = subprocess.run([*argv[:-1], argv[-1].format(port=port)] if tool == "lsof" else argv,
                             capture_output=True, text=True).stdout
        assert tunnel.loopback(tunnel.listeners(out, port, tool))
        assert tunnel.up(port)

@pytest.mark.skipif(sys.platform != "linux", reason="unshare is Linux only")
def test_wildcard_listener_refused():
    # a real 0.0.0.0 listener only inside an isolated network namespace (working-rules: unshare -rnmu)
    code = ("import socket,subprocess,sys;from gpubox.targets.hyperpod import tunnel as t;"
            "s=socket.socket();s.bind(('0.0.0.0',0));s.listen();p=s.getsockname()[1];tool,a=t.checker();"
            "o=subprocess.run([x.format(port=p) for x in a],capture_output=True,text=True).stdout;"
            "sys.exit(0 if not t.loopback(t.listeners(o,p,tool)) else 1)")
    assert subprocess.run(["unshare", "-rnmu", sys.executable, "-c", code]).returncode == 0

def test_no_checker_refused(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(Exception, match="tunnel-unchecked"):
        tunnel.require_checker()
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `listeners` is the moved `ss` parser plus an `lsof` branch: column 9, `[::1]:41000` gives `::1`.
  - `checker()` returns `("ss", [ss, "-ltn"])` or `("lsof", [lsof, "-nP", "-iTCP:{port}", "-sTCP:LISTEN"])`, from `shutil.which`, or `None`. `require_checker()` raises `GpuboxError("preflight","tunnel-unchecked","neither ss nor lsof is installed, so gpubox can't check the tunnel listens on 127.0.0.1 only","install iproute2 (ss) or lsof")`.
  - `start`:
    - refuses `port-in-use` when `up(port)` already answers.
    - runs `Popen` of `aws ssm start-session --target <instance> --document-name AWS-StartPortForwardingSessionToRemoteHost --parameters <json> --region <r>`, with `start_new_session=True` and stdin DEVNULL, logging to `~/.gpubox/deployments/<id>/tunnel.log`.
    - polls the checker for up to 90 s.
    - if the listener isn't loopback, calls `stop` and raises `tunnel-not-loopback`.
    - if the process exited, raises `tunnel-down` with the log's last line, scrubbed.
  - `stop` sends `killpg` SIGTERM to its own process group only, then waits.
- [ ] **Step 4: Run them to see them pass, then run the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 5: `~/.gpubox/kubeconfig`

**Files:**
- Modify: `src/gpubox/state.py` (`kubeconfig_path()`), `src/gpubox/targets/hyperpod/spec.py` (`add_entry`, `drop_entry`), `src/gpubox/targets/eks/kube.py` (`_spawn`'s env)
- Test: `tests/unit/test_hyperpod_spec.py`, `tests/integration/k3d/test_k3d_hyperpod_steps.py::test_gpubox_kubeconfig_context_is_used`

**Interfaces:**
- Produces:
  - `spec.add_entry(path: Path, doc: dict) -> None`, where `doc` is `spec.kubeconfig(...)`'s single-entry config.
  - `spec.drop_entry(path, arn) -> None`.
  - `kube.kube_env() -> dict`.

- [ ] **Step 1: Write the failing tests**

```python
def test_entries_merge_and_drop(tmp_path):
    p = tmp_path / "kubeconfig"
    a = spec.kubeconfig(arn="arn:aws:eks:us-east-1:123456789012:cluster/gpubox-a-111111", host="h", port=1, ca="Y2E=", profile="p", region="us-east-1")
    b = spec.kubeconfig(arn="arn:aws:eks:us-east-1:123456789012:cluster/gpubox-b-222222", host="h", port=2, ca="Y2E=", profile="p", region="us-east-1")
    spec.add_entry(p, a); spec.add_entry(p, b); spec.add_entry(p, a)
    doc = yaml.safe_load(p.read_text())
    assert len(doc["contexts"]) == 2 and "current-context" not in doc and p.stat().st_mode & 0o777 == 0o600
    spec.drop_entry(p, a["current-context"])
    assert [c["name"] for c in yaml.safe_load(p.read_text())["contexts"]] == [b["current-context"]]

def test_kube_env_puts_gpubox_first(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path)); monkeypatch.delenv("KUBECONFIG", raising=False)
    from gpubox.targets.eks import kube
    assert "KUBECONFIG" not in kube.kube_env()  # no file: kubectl's own default, unchanged
    (tmp_path / ".gpubox").mkdir(); (tmp_path / ".gpubox/kubeconfig").write_text("{}")
    assert kube.kube_env()["KUBECONFIG"] == f"{tmp_path}/.gpubox/kubeconfig:{tmp_path}/.kube/config"
```

  (`123456789012` is AWS's documented placeholder, listed in `tests/data/allowed_account_ids.txt`.)
- The k3d test copies the k3d cluster's kubeconfig entry into a temp `HOME`'s `.gpubox/kubeconfig` only, with an empty `~/.kube/config`. It then runs `Kube(context, "gpubox-test").run("get", "ns", "gpubox-test", ...)` and expects it to succeed.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `add_entry` loads the file (or an empty Config), replaces entries of the same name, drops `current-context`, and writes it 0600.
  - `kube_env()` returns `os.environ`, plus `KUBECONFIG = gpubox_file + ":" + (os.environ.get("KUBECONFIG") or ~/.kube/config)` when the gpubox file exists. kubectl's first-file-wins rule makes gpubox's entry win for its own ARN names.
  - `_spawn` passes `env=kube_env()`. Every kubectl that gpubox runs goes through `_spawn` (grep `KUBECTL` to confirm), so `cluster_of` gets it too.
- [ ] **Step 4: Run them to see them pass, then run the gate and the k3d test (`make test-k3d 2>&1 | tail`).**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 6: The create apply

**Files:**
- Create: `src/gpubox/targets/hyperpod/steps.py`, `src/gpubox/targets/hyperpod/mirror.py`
- Modify: `src/gpubox/targets/hyperpod/target.py` (`apply`)
- Test: `tests/unit/test_hyperpod_target.py` (pure parts), `tests/integration/k3d/test_k3d_hyperpod_steps.py` (`kuberay` and `namespace` against k3d)

**Interfaces:**
- Consumes: Tasks 1-5.
- Produces:
  - `steps.Create(session, dep, doc, ledger, emit)`, with `.run() -> dict` (the result: `eks_arn`, `hyperpod_arn`, `context`, `tunnel_port`).
  - the module-level step functions `kuberay(kubeconfig: Path, context: str, post_renderer: Path)` and `namespace(kubeconfig, context, name)`, which the k3d test calls directly.
  - `spec.create_cluster_request(dep, doc, out) -> dict`.

- [ ] **Step 1: Write the failing tests**

```python
def test_create_cluster_request_has_both_groups():
    out = {"NodeRoleArn": "r", "FrameSg": "sg", "SubnetA": "s", "EksArn": "e"}
    req = spec.create_cluster_request("hyperpod-3f9a1c", DOC, out)
    assert [(g["InstanceGroupName"], g["InstanceType"], g["InstanceCount"]) for g in req["InstanceGroups"]] == [
        ("cpu", "ml.m5.xlarge", 2), ("gpu", "ml.g5.xlarge", 1)]
    assert req["InstanceGroups"][0]["LifeCycleConfig"]["SourceS3Uri"] == "s3://sagemaker-gpubox-hyperpod-3f9a1c/hp/"
    assert {"Key": "gpubox:deployment", "Value": "hyperpod-3f9a1c"} in req["Tags"]
    assert req["NodeProvisioningMode"] == "Continuous" and req["NodeRecovery"] == "Automatic"

def test_mirror_main_rewrites(tmp_path):
    import json, subprocess, sys
    m = tmp_path / "m.json"; m.write_text(json.dumps({"quay.io/kuberay/operator:v1.7.0": "x.dkr.ecr.us-east-1.amazonaws.com/r@sha256:1"}))
    out = subprocess.run([sys.executable, "-m", "gpubox.targets.hyperpod.mirror", str(m)],
                         input="image: quay.io/kuberay/operator:v1.7.0\n", capture_output=True, text=True, check=True).stdout
    assert out == "image: x.dkr.ecr.us-east-1.amazonaws.com/r@sha256:1\n"
```

- k3d: `steps.kuberay(...)` with an identity post-renderer map (every image mapped to itself) installs the operator, and a second call is a no-op (`helm upgrade --install`). `steps.namespace(..., "aws-hyperpod")` twice succeeds. Both run in the `gpubox-test` k3d cluster only, under `kube_harness`'s namespace confinement. The test adds `aws-hyperpod` to its allowed operator namespaces for this test only. The test deletes what it made.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.** Move `Frame`'s steps into `Create`, in ruling 53's order:
  - `self.session` is the pinned source session.
  - every create appends a ledger `intent` first and `created` after (`ledger.Ledger(state.ledger_path(dep))`), with `ref` = the ARN or ID.
  - `emit("apply", "progress", {"step": name})` after each step, as EKS apply emits.
  - the step bodies are the M4c ones. `self.name` comes from `spec.names(dep)`, the tags from `ids.aws_tags(app, dep)`, and `GROUPS` from `doc`. The `pick_zones` types come from `doc`'s groups (`ml.` stripped) plus `t3.nano`. The work dir is `~/.gpubox/deployments/<id>/work/` (0700, removed at the end, the docker config dir included).
  - the post-renderer script runs `sys.executable -m gpubox.targets.hyperpod.mirror <map>`.
  - with a GPU group, the allocatable wait (`_gpu_allocatable`) runs for every GPU node.
  - the add-ons: `ResourceInUseException` counts as created.
  - ECR: `RepositoryAlreadyExistsException` is accepted only if `list_tags_for_resource` shows our deployment tag, else `not-owned`.
  - `try/finally` always stops the forward and removes the work dir.

  `mirror.py`:

```python
"""Helm's post-renderer for a gpubox-made HyperPod cluster: stdin's images swapped for their ECR copies."""
import json, sys
from pathlib import Path
from gpubox.targets.hyperpod.spec import mirrored

def main() -> int:
    sys.stdout.write(mirrored(sys.stdin.read(), json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))))
    return 0

if __name__ == "__main__":
    sys.exit(main())
```

  `HyperPodTarget.apply(plan, approval, emit)`:
  - checks the approval binding and the hash, as `connect_operator` does (`compute_hash(plan) == plan["plan_hash"]`, and the approval names this plan).
  - gets `source_session(user.aws.profile, region)` and `pin(...)` to `plan["account"]`/`plan["region"]`.
  - writes the ledger header `{deployment, target:"hyperpod", plan_hash, account, region}`.
  - returns `Create(...).run()`.
  - The impure step bodies are covered by the real tier (Task 11).
- [ ] **Step 4: Run them to see them pass, then run the gate and `make test-k3d 2>&1 | tail`.**
- [ ] **Step 5: Hand the diff to the main session.** Before Task 11, a fresh reviewer reads `steps.py` against ruling 53 and the Global Constraints.

### Task 7: The delete (teardown) and verify

**Files:**
- Modify: `src/gpubox/targets/hyperpod/steps.py` (`Delete`), `src/gpubox/targets/hyperpod/target.py` (`teardown`), `src/gpubox/targets/hyperpod/spec.py` (`in_use`, `left_over`)
- Test: `tests/unit/test_hyperpod_target.py`

**Interfaces:**
- Produces:
  - `spec.in_use(index: dict, eks_arn: str, headers: dict[str, dict]) -> list[str]`.
  - `spec.keep_or_delete(name: str, tags: dict, dep: str, app: str, recorded: str) -> bool`.
  - `spec.left_over(tagged: list[dict]) -> list[str]`.
  - `steps.Delete(session, dep, app, ledger, emit).run() -> dict` (the receipt).

- [ ] **Step 1: Write the failing tests**

```python
def test_in_use_refused():
    index = {"deployments": {"web-aaaaaa": {"target": "eks"}, "hyperpod-3f9a1c": {"target": "hyperpod"}}}
    headers = {"web-aaaaaa": {"cluster_arn": "E", "last_command": "deploy"}}
    assert spec.in_use(index, "E", headers) == ["web-aaaaaa"]
    headers["web-aaaaaa"]["last_command"] = "down"
    assert spec.in_use(index, "E", headers) == []

def test_name_without_tag_is_kept():
    n = "gpubox-hyperpod-3f9a1c"
    good = {"gpubox:deployment": "hyperpod-3f9a1c", "gpubox:app": "hyperpod"}
    assert spec.keep_or_delete(n, good, "hyperpod-3f9a1c", "hyperpod", recorded=n)
    assert not spec.keep_or_delete(n, {}, "hyperpod-3f9a1c", "hyperpod", recorded=n)
    assert not spec.keep_or_delete(n + "x", good, "hyperpod-3f9a1c", "hyperpod", recorded=n)

def test_left_over_names_each():
    tagged = [{"ResourceARN": "arn:aws:ec2:us-east-1:123456789012:vpc/vpc-1"}]
    assert spec.left_over(tagged) == ["ec2 vpc"]  # no ID or account in what is shown
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `Delete.run` follows ruling 55's order. Each step reads the resource by its recorded name and checks `keep_or_delete` before its call. NotFound counts as gone.
  - The deadlines are 30 min for the cluster, 45 min for the stack, and 15 min for the rest.
  - The pre-step code is the reaper's, moved: Pod Identity associations, then `available` ENIs in the stack's VPC (`describe_stack_resource` for `Vpc`), best effort.
  - The ledger gets a `deleted` record per resource.
  - Verify: `resourcegroupstaggingapi.get_resources(TagFilters=[{"Key":"gpubox:deployment","Values":[dep]}])`, retried every 30 s for up to 5 min.
  - The receipt is `{"deleted": [...], "kept": [...not owned...], "left": left_over(...)}`, and it fails `left-over` (exit 1) when `left` is non-empty.
  - `HyperPodTarget.teardown(plan, approval, emit)`: the same binding, hash and pin checks as `apply`. Then the `in_use` refusal, read from the index and each EKS deployment's ledger header, which keeps `cluster_arn`. Then `Delete(...).run()`, then `spec.drop_entry(kubeconfig_path(), eks_arn)`.
- [ ] **Step 4: Run them to see them pass, then run the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 8: The CLI: `gpubox hyperpod create | delete | tunnel`

**Files:**
- Modify: `src/gpubox/cli.py` (a `hyperpod_app` Typer added like `bootstrap_app`, plus `not-for-hyperpod` in the shared resolve path for deploy/stop/start/idle/invoke/logs/benchmark/train)
- Test: `tests/unit/test_hyperpod_cli.py` (no AWS: each refusal comes before any read)

**Interfaces:**
- Consumes: `cli._no_profile`, `cli._gated(run, "deploy"|"down")`, `spec.group`, `spec.doc_of`, `spec.save`, `tunnel.start`/`stop`, `spec.TOOLS`.
- Produces: `spec.missing_tools(which=shutil.which) -> list[str]`.

- [ ] **Step 1: Write the failing tests** (typer's `CliRunner`, a temp `HOME`)

```python
def test_create_refuses_profile(cli):
    r = cli(["hyperpod", "create", "--profile", "x"])
    assert r.exit_code == 2 and "drop --profile" in r.stderr

def test_create_names_missing_tools(cli, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    r = cli(["hyperpod", "create"])
    assert "session-manager-plugin" in r.stderr and "tool-missing" in r.stderr

def test_bad_gpu_flag(cli):
    r = cli(["hyperpod", "create", "--gpu", "ml.m5.xlarge:1"])
    assert r.exit_code == 2 and "--gpu" in r.stderr

def test_deploy_on_a_cluster_refused(cli, hyperpod_index):
    r = cli(["deploy", "-d", hyperpod_index])
    assert "not-for-hyperpod" in r.stderr
```

  The `hyperpod_index` fixture writes an index entry and a `cluster.json` through `state` and `spec.save`.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `create`:
    - `_no_profile(g)`.
    - `missing_tools()`, which raises `GpuboxError("preflight","tool-missing", ...)` naming the tools and the Session Manager plugin's install page (`https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html`).
    - parse the flags.
    - find or make the deployment (`-d`, else an unfinished hyperpod deployment of that name, else `ids.new_id(name)` added to the index with `target="hyperpod"`).
    - `spec.save`, then `_gated(run, "deploy")` (exit 3, needs-approval, `approve_at`).
  - `delete`: `_no_profile(g)`, then requires `-d` (or the only hyperpod deployment), then `_gated(run, "down")`.
  - `tunnel`:
    - read-only and takes `--profile`.
    - reads the ledger's `tunnel_port`, `ssm_instance` and the EKS endpoint host, then calls `tunnel.start`.
    - prints `tunnel up on 127.0.0.1:<port> for <id>; Ctrl-C ends it`, then waits.
    - stops on SIGINT, SIGTERM or SIGHUP (`terminal.interrupt_on_hangup`).
  - Help texts are one sentence each and name what bills.
- [ ] **Step 4: Run them to see them pass, then run the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 9: status and doctor for a gpubox-made cluster

**Files:**
- Modify: `src/gpubox/targets/hyperpod/target.py` (`status`), `src/gpubox/events.py` (the status schema's hyperpod variant), `src/gpubox/doctor.py` (`hyperpod_tools_check`, `tunnel_check`)
- Test: `tests/unit/test_hyperpod_target.py`, `tests/unit/test_doctor.py`

**Interfaces:**
- Produces:
  - `status_doc(described_stack, described_eks, described_hp, nodes, port_up: bool, doc) -> dict`, pure: `{"v":1,"deployment","target":"hyperpod","state","stack","eks","hyperpod":{"status","groups":[{name,type,count,running}]},"usd_per_hour","tunnel":"up"|"down","context"}`.
  - `doctor.hyperpod_tools_check(missing: list[str], has_cluster: bool) -> dict`.
  - `doctor.tunnel_check(port: int | None, up: bool, dep: str | None) -> dict`.

- [ ] **Step 1: Write the failing tests**

```python
def test_tools_check():
    assert doctor.hyperpod_tools_check([], has_cluster=False)["status"] == "ok"
    assert doctor.hyperpod_tools_check(["helm"], has_cluster=False)["status"] == "skip"
    c = doctor.hyperpod_tools_check(["session-manager-plugin"], has_cluster=True)
    assert c["status"] == "fail" and "session-manager-plugin" in c["detail"]

def test_tunnel_check():
    assert doctor.tunnel_check(41000, True, "hyperpod-3f9a1c")["status"] == "ok"
    c = doctor.tunnel_check(41000, False, "hyperpod-3f9a1c")
    assert c["status"] == "fail" and "gpubox hyperpod tunnel -d hyperpod-3f9a1c" in c["fix"]
    assert doctor.tunnel_check(None, False, None) is None  # not a gpubox-made cluster: no line

def test_status_doc_counts_running_nodes():
    hp = {"ClusterStatus": "InService", "InstanceGroups": [{"InstanceGroupName": "cpu", "InstanceType": "ml.m5.xlarge", "CurrentCount": 2, "TargetCount": 2}]}
    nodes = [{"InstanceGroupName": "cpu", "InstanceStatus": {"Status": "Running"}}] * 2
    d = target.status_doc({"StackStatus": "CREATE_COMPLETE"}, {"status": "ACTIVE"}, hp, nodes, True, DOC)
    assert d["hyperpod"]["groups"][0]["running"] == 2 and d["tunnel"] == "up" and d["state"] == "ready"
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `status` reads with `QUICK_READ` clients: `describe_stacks`, EKS `describe_cluster`, `sagemaker.describe_cluster` and `list_cluster_nodes` (every page), then `tunnel.up(port)`.
  - `state` is `ready` when everything is live, `creating`, `failed`, or `gone` (a hyperpod deployment that is down).
  - `cli status` already dispatches by target. Its text renderer adds one line per group, the `$/h`, the tunnel, and the kube context to use (`--context <arn>`), with ARNs shown as `kube.shown_context` shows them.
  - doctor:
    - `run()` adds `hyperpod_tools_check(spec.missing_tools(), has_cluster=any hyperpod deployment in the index)`.
    - `eks_checks` adds `tunnel_check` right after `kubectl` when `cluster_of(context)["server"]` is `https://127.0.0.1:<port>` and that port is a hyperpod deployment's `tunnel_port`. If the tunnel is down, doctor skips the later checks with `tunnel`.
  - Add the import to `tests/unit/test_doctor.py`'s `ALLOWED_IMPORTS`.
- [ ] **Step 4: Run them to see them pass, then run the gate.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 10 (follow-up, $0): detect the HyperPod Inference Add-on

The ruling: "a read-only doctor/status line that reports whether the add-on's CRD is present and which operator version runs". It applies to any EKS context, not only gpubox-made clusters.

**Files:**
- Modify: `src/gpubox/targets/eks/hyperpod.py` (`inference_addon`), `src/gpubox/doctor.py` (`inference_addon_check`, in `eks_checks` after `hyperpod`), `src/gpubox/targets/eks/status.py` (one field)
- Test: `tests/unit/test_eks_hyperpod.py`, `tests/integration/k3d/test_k3d_hyperpod_steps.py::test_inference_addon_detected`

**Interfaces:**
- Produces:
  - `hyperpod.ADDON_CRD = "inferenceendpointconfigs.inference.sagemaker.aws.amazon.com"`, `hyperpod.ADDON_NS = "hyperpod-inference-system"`.
  - `hyperpod.addon_of(crd: dict | None, deployments: list[dict]) -> dict` (pure): `{"present": bool, "version": str | None}`.
  - `hyperpod.inference_addon(context: str) -> dict`, which reads `Kube(context, ADDON_NS).get("crd", ADDON_CRD)` (cluster-scoped, and `get` ignores the namespace) and `items("deployment", "")` in `ADDON_NS`. A Forbidden or NotFound namespace means version None.

- [ ] **Step 1: Write the failing tests**

```python
def test_addon_absent():
    assert hyperpod.addon_of(None, []) == {"present": False, "version": None}

def test_addon_version_from_operator_image():
    dep = {"metadata": {"name": "hyperpod-inference-operator-controller-manager"},
           "spec": {"template": {"spec": {"containers": [{"image": "x.dkr.ecr.us-east-1.amazonaws.com/hyperpod-inference-operator:v2.1.0"}]}}}}
    assert hyperpod.addon_of({"kind": "CustomResourceDefinition"}, [dep]) == {"present": True, "version": "v2.1.0"}

def test_doctor_line():
    assert "not installed" in doctor.inference_addon_check({"present": False, "version": None})["detail"]
    c = doctor.inference_addon_check({"present": True, "version": "v2.1.0"})
    assert c["status"] == "ok" and "v2.1.0" in c["detail"] and "gpubox deploys beside it" in c["detail"]
```

- k3d: apply the CRD file only, from a read-only clone of sagemaker-hyperpod-cli, at `helm_chart/HyperPodHelmChart/charts/inference-operator/config/crd/inference.sagemaker.aws.amazon.com_inferenceendpointconfigs.yaml` (copy it into `tests/fixtures/hyperpod/` first, since the clone isn't in git). Assert `inference_addon(ctx)["present"]`, then delete the CRD.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.** The version is the operator container image's tag (the text after the last `:`). A digest ref gives None. The doctor detail:
  - when present: `HyperPod Inference Add-on <version> is installed; gpubox deploys beside it with its own RayService and never touches its endpoints (its ALB is outside gpubox's private path)`.
  - when absent: `HyperPod Inference Add-on: not installed`.
  - status gets `"inference_addon": {...}` on HyperPod contexts.
- [ ] **Step 4: Run them to see them pass, then run the gate and `make test-k3d 2>&1 | tail`.**
- [ ] **Step 5: Hand the diff to the main session.**

### Task 11: The test tier calls the product

**Files:**
- Modify: `tests/hyperpod_frame.py`, `tests/integration/hyperpod/conftest.py`, `test_hp_cpu.py`, `test_hp_gpu.py`, `tests/reaper/reap.py`, `Makefile` (cap lines), `docs/verification.md` (HyperPod tier)
- Test: `tests/unit/test_reaper.py` (`frame_owned`), `tests/unit/test_hyperpod_spec.py` (inventory `stops` with the new names)

**Interfaces:**
- Consumes: the CLI (Task 8) through the existing pty approve helper the gated tests use.
- Produces: `reap.frame_owned(name: str, tags: dict) -> bool`, which is now tag-dict based.

- [ ] **Step 1: Write the failing tests**

```python
def test_frame_owned_product_names():
    tags = {"gpubox:app": "test-ab12", "gpubox:deployment": "test-ab12-3f9a1c"}
    assert reap.frame_owned("gpubox-test-ab12-3f9a1c", tags)
    assert not reap.frame_owned("gpubox-test-ab12-3f9a1c", {"gpubox:app": "test-ab12"})
    assert not reap.frame_owned("gpubox-prod-3f9a1c", {"gpubox:app": "prod", "gpubox:deployment": "prod-3f9a1c"})
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
  - `frame_owned` returns True only when `app.startswith("test-")`, `dep.startswith(app + "-")` and `name in {f"gpubox-{dep}", f"sagemaker-gpubox-{dep}"}`.
  - The reaper's frame prefixes become `gpubox-test-` and `sagemaker-gpubox-test-`, each still requiring that pair of tags. A `--run <run>` finds `gpubox-test-<run>-*` by tag through the tagging API.
  - `Frame.up()`:
    - the watchdog and the session timer, as today.
    - `gpubox hyperpod create --name test-<run> --cpu ml.m5.xlarge:2 [--gpu ml.g5.xlarge:1] --task-governance`, filed and then approved on a pty, with the test `HOME`'s `[aws] profile` set to the admin test profile in the test aws-config (`.integration/`).
    - `gpubox hyperpod tunnel` started in the background for the session.
    - the frame's kubeconfig taken from the test `HOME`'s `~/.gpubox/kubeconfig`.
    - then test-only steps: the compute allocation for `gpubox-test` (boto3, tagged), the room check, and `HP_GPU_S`'s `drop_gpu` timer when GPU.
  - `Frame.down()`: the namespace, the S3 roles by exact name, the tunnel stopped. Then `gpubox hyperpod delete -d <id>` approved on a pty, with its receipt kept in the session dir. Then the reaper for the run, and `--verify`, always.
  - `add_gpu()` is gone: the GPU session creates the cluster with `--gpu`.
  - The inventory's `stops` uses `--cpu`'s count of 2 and the new prefixes.
  - The CPU module adds three checks:
    - the card text (Task 3's lines, no `$` amount over the cap).
    - `gpubox status -d <id>` is `ready` with the tunnel `up`.
    - doctor's `tunnel`, `hyperpod-tools` and `inference-addon` lines (`not installed`).
- [ ] **Step 4: Run them to see them pass, then run the gate.** Run `python -m tests.hyperpod_frame --inventory --gpu` only in Task 12, under the main session.
- [ ] **Step 5: Hand the diff to the main session.**

### Task 12: Skill and docs, then the real run (main session, after the human's approval)

**Files:**
- Modify: `skills/gpubox-deploy/references/eks.md`, section "Create a private HyperPod cluster". `skills/gpubox-deploy/SKILL.md`: one line in the commands list and one in Never ("never run `gpubox hyperpod create` without the person asking for a new cluster: it bills until delete"). `docs/specs/2026-10-11-gpubox-interfaces.md`: the codes `hyperpod-region`, `not-for-hyperpod`, `tool-missing`, `tunnel-not-loopback`, `tunnel-unchecked`, `tunnel-down`, `hyperpod-failed`, `hyperpod-in-use`, `not-owned` and `left-over`, plus the status variant. `docs/verification.md`
- Test: `tests/unit/test_skill_*` (the existing skill lints must pass)

The skill section has one entry per option. Each entry says what the option does, what it bills, and gives an example:
- `--name`.
- `--cpu` (2 x `ml.m5.xlarge`, $0.46/h).
- `--gpu` (e.g. `--gpu ml.g5.xlarge:1`, $1.408/h).
- `--task-governance` (the add-on itself, no fee, and allocations are your admin's).
- `--region` (us-east-1 only).
- `delete`.
- `tunnel` (no bill). Keep it open while gpubox talks to the cluster.
- the fixed part (EKS $0.10/h, 11 endpoints $0.11/h plus $0.01/GB, t3.nano $0.0052/h).
- the steps after create: `gpubox hyperpod tunnel -d <id>` in its own terminal, then `gpubox init --on eks --context <the ARN status prints> -n <namespace the person names>`.

- [ ] **Step 1: Write the docs.**
- [ ] **Step 2:** `make lint && make test 2>&1 | tail -20`.
- [ ] **Step 3 (main session, $0):** `python -m tests.hyperpod_frame --inventory --gpu` (read-only).
- [ ] **Step 4 (main session, only after the human approves the caps below):** `make test-hyperpod-gpu 2>&1 | tail -40`, then `python -m tests.reaper.reap --all-test --verify`. On any abnormal exit, the first action is `python -m tests.reaper.reap --run <run> --apply`, then `--verify`.
- [ ] **Step 5:** `make coverage-finish` (the 95% gate), results into `docs/spikes/hp/results.md` (an M4d section), and the main session commits.

---

## Cost estimate and caps for the real run

Rates (us-east-1, `instances.json` `Cluster:` rates as of 2026-10-26). Task 3 re-reads the fixed rates:

| Part | $/h |
|---|---|
| HyperPod 2 x `ml.m5.xlarge` | 0.46 |
| HyperPod 1 x `ml.g5.xlarge` | 1.408 |
| EKS control plane | 0.10 |
| 11 interface endpoints, 1 AZ | 0.11 (+ $0.01/GB) |
| SSM `t3.nano` | 0.0052 |
| **all up** | **2.083** |

**Expected:** about 80 min a try, taken from M4c's measured combined try 3 (78 min). gpubox now creates the GPU group with the cluster, and does not add it later. That is the stack 13 min, the cluster to Ready about 7 min, both modules about 40 min, and teardown about 14 min. Nodes bill about 1 h ($1.87), the fixed part about 1.4 h ($0.30), and endpoint data about $0.10. **About $2.30 a try.**

**Worst case, the cap:** the 4 h session limit plus 1.25 h of teardown deadlines.
- The g5 is deleted at `HP_GPU_S` (2 h) plus 30 min: $3.52.
- The CPU group for 4.5 h: $2.07.
- The fixed part for 5.25 h: $1.13.
- Data: $0.20.

That totals $6.92. **Cap: $7.00 a try, at most 3 tries ($21.00).** The same cap counts the GPU node against the shared account's 2-4 GPU instance limit (`gpu.lock`).

## Human approvals needed

1. **The real run:** `make test-hyperpod-gpu` once (both modules on one cluster created by `gpubox hyperpod create --gpu ml.g5.xlarge:1 --task-governance`), capped at $7.00 a try, at most 3 tries. The CPU-only `make test-hyperpod` is skipped, because the GPU session covers it.
2. **Product fetches from the internet on the person's machine at create time:**
   - `git clone` of `aws/sagemaker-hyperpod-cli` at the pinned commit (checked).
   - `helm dependency build`.
   - `docker pull` of `nvcr.io/nvidia/k8s-device-plugin:v0.16.1` and `quay.io/kuberay/operator:v1.7.0`.

   Nothing in the VPC reaches the internet. The card says so. This is the M4c harness's behaviour moved into the product.

## Open questions for the human (with recommendations)

1. **The tunnel.** gpubox reaches the private API only while `gpubox hyperpod tunnel -d <id>` runs in a terminal (or in the agent's background shell). *Recommend:* keep it a separate command in M4d (the smallest change, and the agent can start it). Make each EKS command open its own tunnel later, if people have trouble with it.
2. **Default instance groups.** *Recommend:* `--cpu ml.m5.xlarge:2` ($0.46/h, holds the head and a CPU worker, measured) and no GPU group unless `--gpu TYPE:COUNT` names one. Alternative: 1 x `ml.m5.xlarge` ($0.23/h), which holds only the head, so CPU apps would not fit.
3. **Task governance default.** *Recommend:* off. gpubox doesn't submit through Kueue (ruling 43), and allocations are an admin's job. `--task-governance` installs only the add-on.
4. **Region.** *Recommend:* us-east-1 only in M4d (the only region proven). us-west-2 is a small pure change later (its unsupported-AZ list and the starport bucket name) plus a real run.
5. **The kubeconfig.** *Recommend:* a gpubox-owned `~/.gpubox/kubeconfig` that gpubox's own kubectl calls read first. gpubox never writes `~/.kube/config`. The person's own kubectl uses `KUBECONFIG=~/.gpubox/kubeconfig`. Alternative: write `~/.kube/config` like `aws eks update-kubeconfig`. Not recommended: you removed such an entry on 2026-10-22.
6. **Delete needs this machine's ledger.** *Recommend:* yes for M4d (ownership proven by ledger plus name plus tag). A tag-only delete from another machine can come later, if asked.
7. **The gpubox stack is required** (its bucket is in the S3 gateway's policy, for S3 mode). *Recommend:* yes. `create` refuses `bootstrap-missing` until `gpubox bootstrap` is applied.

## Execution

Recommended: subagent-driven. A fresh implementer and a fresh reviewer for each task, then a whole-branch review, and only then Task 12's real run by the main session.
- Tasks 3, 6 and 7 hand each other exact names (`requests_for`, `names`, `keep_or_delete`, the ledger kinds).
- A shipped mistake here bills by the hour or deletes the wrong thing. That calls for a per-task reviewer, plus a security review of `steps.py`, `tunnel.py` and `cluster.yaml` before the first `create_stack`.

## Self-review against the brief

| Brief item | Where |
|---|---|
| CLI flags (instance groups, region, GPU group, task governance) | ruling 49, Tasks 2, 8 |
| Consent card: every resource, hourly costs, bills-until-delete | Task 3 (card test) |
| Create order, teardown order, resume, idempotency | rulings 53-55, Tasks 3, 6, 7 |
| State in `~/.gpubox` | ruling 56, Tasks 2, 5 |
| Delete proves ownership by name plus tag | ruling 55, Task 7 `keep_or_delete`, reaper Task 11 |
| doctor and status | Task 9 |
| IAM | ruling 57 |
| The session-manager-plugin in doctor | ruling 58, Tasks 8, 9 |
| The test tier calls the product | Task 11 |
| Cost and caps, human approvals | sections above |
| Inference Add-on detection | Task 10 |
| Refuse `--profile`, the person's admin session, no widened role | Global Constraints, Tasks 6, 8 |
| Nothing public, loopback only | Task 1 `test_shipped_template_is_private`, Task 4 |

Not checked (plan-only): the fixed EKS, endpoint and t3.nano rates, which Task 3 re-reads. Also the exact field names of `ListComputeQuotas` and `ListClusterSchedulerConfigs`, which Task 7 reads through the AWS documentation tool. Also the operator Deployment's name in `hyperpod-inference-system` (Task 10 records the real one in the GPU run).

## Worker's rulings on the open questions (2026-10-27)

Taken as recommended (ordinary product defaults, reversible). 1 a separate `gpubox hyperpod tunnel` command. 2 the CPU default `ml.m5.xlarge:2`, and no GPU group unless `--gpu` names one. 3 task governance off by default. 4 us-east-1 only in M4d. 5 a gpubox-owned `~/.gpubox/kubeconfig`. 6 delete needs this machine's ledger. 7 create requires `gpubox bootstrap` first. **For the human, before the real run:** the $7.00-per-try cap, at most 3 tries. Create also clones the pinned HyperPod chart, and pulls two images with docker on the person's machine.

## Results (2026-10-27): three tries of `make test-hyperpod-gpu`, the third 16 of 16

One cluster per try, made by `gpubox hyperpod create --name test-<run> --cpu ml.m5.xlarge:2 --gpu ml.g5.xlarge:1
--task-governance` and deleted by `gpubox hyperpod delete`, in the SageMaker test account, us-east-1, private (no
public subnet). After every try the reaper's `--verify` and count.py were clean.

| Try | Wall time | Result | Cost (estimate: the card's $2.08/h for the time the cluster stood) |
|---|---|---|---|
| 1 | 41 min | create worked end to end (card, consent, every step, ready after about 20 min), with 2 failures | about $1.40 |
| 2 | 77 min | 13 of 16: create, tunnel, the GPU probe, Ray CUDA, the LLM and delete passed | about $2.70 |
| 3 | 75 min (4,472 s) | 16 of 16 | about $2.60 |

Total about $6.70. Each try stayed under the $7.00 cap. The billed figures are the account's to read.

**What failed, and the fix:**
- Try 1, the harness: `_tunnel` asserted `~/.kube` doesn't exist, but kubectl makes its own discovery cache
  (`~/.kube/cache/`). The rule is that `~/.kube/config` is never written: the assert now checks that file and that
  gpubox's kubeconfig sets no current-context.
- Try 1, the product: `gpubox hyperpod delete` failed its own check (`teardown/left-over`). Right after every step
  succeeded, the Resource Groups Tagging API still listed 13 VPC endpoints, the HyperPod cluster, the SSM instance and
  the VPC. A Describe minutes later found them gone. `Delete._verify` now confirms each tagging-API hit with that
  resource's own Describe. It counts the resource only when it still stands and isn't deleting (`spec.still_there`).
- Try 2, the product: `gpubox doctor --context <arn> -n <ns>` had no `hyperpod-tools` line (only plain doctor did). It
  now has one.
- Try 2, the product: doctor's `inference-addon` failed (exit 10) under the test's namespace-confined runner, which
  can't read CRDs cluster-wide. A read it isn't allowed now warns with its cause. The add-on is information only.
- Try 2, the harness: the recorded API shapes kept each run's random cluster suffix, and the test still expected M4c's
  name. So `orchestrates` compared two different fakes. The scrub (`tests/hyperpod_shapes.scrubbed`) now replaces the
  deployment ID with one fixed `test-real-0a1b2c` first, so every ARN of the cluster scrubs alike.

**Measured (try 3, `docs/spikes/hp/frame.json` `run1+2`):** create 1,174 s (about 20 min, card to ready, the stack and
the image mirror in parallel). The tunnel 5 s, the team's compute allocation 0.9 s, the room check 4.7 s. Teardown:
the namespace 1.0 s, the S3 roles 0.4 s, the tunnel 0.4 s. Then `gpubox hyperpod delete` 916 s (about 15 min), and the
reaper after it 17 s (nothing left to take). Kubernetes v1.35.8-eks. Room after HyperPod's own pods: the two `ml.m5.xlarge`
3.37 and 2.97 CPU, 12.0 and 11.5 GiB. The `ml.g5.xlarge` 3.07 CPU, 12.1 GiB, 1 GPU. The slowest tests: the S3-cached
LLM 948 s, the CPU deploy 395 s, the Ray CUDA plan and deploy 333 s.

**What's next (human, 2026-10-27, after this run):** one `gpubox cluster
create`: a private EKS Auto Mode cluster by default, with `--hyperpod` adding instance groups. It is to replace
`gpubox hyperpod create` (product-decisions, "One `gpubox cluster create`, EKS Auto Mode by default"). M4d ships as
is. The rename and Auto Mode are the next milestone.
