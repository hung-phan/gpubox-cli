# Progress log

Newest first. Each entry gives the work, the decisions and what is next.

## 2026-12-02 — An example puts your own character into a video, in your own image

`examples/sagemaker-animate-character/` runs Wan-Animate-2 on one `ml.p4d.24xlarge`. It takes one picture of a
character and one video of a person, and returns the video with the character in the person's place.

It is the first example of an own container image, and the reason it needs one is exact. The model's attention
layer calls `flash_attn` and falls back to nothing, and `flash_attn` publishes no wheel for the Python and the
torch that gpubox's Ray image carries. The own image picks Python 3.12 and torch 2.7.1+cu126, for which a wheel
exists, so nothing builds from source. It carries no CUDA base image either: the torch wheels bring the CUDA
runtime, the instance's AMI brings the driver, and `NVIDIA_REQUIRE_CUDA=cuda>=12.6` is the hint gpubox reads to
pick that AMI, so the example needs no `gpu_ami`.

Three more decisions. The model loads once: its launcher spawns one process per GPU, each loads its shard, and the
processes then wait on queues, so the image loads at container start and every call is a queue round trip. One
generation outlasts a reply, so the image answers the long-job protocol (`submit`, `status`, `fetch`, `delete`)
that gpubox's own video deployments use, and `gpus = "all"` with `max = 1` keeps the job and its state on the one
copy that holds the node. The driving video and the reference images travel inside the image, because the
container runs without egress and a 6 MB request cannot carry a video.

The staged weights are the distilled checkpoint and the encoders, about 50 GB; `model_files` leaves the other
32.8 GB checkpoint unstaged, because the distilled one needs 10 steps instead of 20.

It ran. On one `ml.p4d.24xlarge` all 8 ranks joined at `world_size 8` with tensor parallel 8 and `HYBRID_SHARD`,
read the 50 GB in 277 to 289 s, and turned an 11 second driving video into the mascot performing it: 132 s at
480x640 and 139 s at 640x800, both at 10 steps. So 8 A100 cards of 40 GB hold this model, which the authors tune
for cards of 80 GB. The larger frame costs 5% more time and holds the character together, so it is the default,
and `demo/mascot.mp4` in the example is that result.

The run found three defects in the example, all now fixed:

- The server answered 200 with `{"error": "loading"}`. gpubox reads that body only out of a failed reply, so the
  deploy's smoke passed and the deployment reported ready while the weights were still loading. It answers 503
  now, as gpubox's own contract runtime does.
- Every generation failed with "Failed to find C compiler". The model's second attention path is
  `flex_attention`, which torch compiles at the first call, and the `python:3.12-slim` base carries no compiler.
  The image installs `gcc` and `g++` and points the compiler's cache at `/tmp`.
- A worker that raises puts its own message on the queue in the place of a result path, and the server called
  `is_file()` on it, so the real error arrived as `OSError: File name too long`. It reads the result before
  treating it as a path.

The result also shows the model's own limit, which the README now states: `clip_len` is the window, not the
length, and the carry from window to window drifts, sooner in a smaller frame.

Next: tear the test deployment down, and delete the ECR repository it pulled from.

## 2026-12-01 — The repository is gpubox-cli, and the first upload is still pending

The first release failed at the upload. PyPI answered `invalid-publisher`, because the claims a trusted upload
sends must match the publisher on PyPI, and the repository was named `gpubox` while the distribution is
`gpubox-cli`. The human renamed the repository to `gpubox-cli`, so both names and the publisher agree.

The build and the version check had already passed in that run, and nothing was published: no file reached PyPI,
and the job makes the GitHub release only after the upload.

Every URL that named the old repository now names the new one: the three project URLs in `pyproject.toml`, the
skill install line in `README.md`, and the promo overlay of the video example. The remote of the local clone
points at the new name too.

Next: re-run the release once PyPI's publisher for `gpubox-cli` names this repository, the workflow file
`release.yml` and the environment `pypi`.

## 2026-12-01 — A tag publishes, and PyPI needs no token

The human linked GitHub to PyPI, so the release goes through trusted publishing.
`.github/workflows/release.yml` runs on a tag that starts with `v` and nothing else runs it, so every published
version is a tag in the history.

The job refuses a tag that disagrees with `__version__`, then runs CI's own gates (`make lint`,
`make test-frontend`, `make test-unit`), builds both artifacts, uploads them to PyPI with
`uv publish --trusted-publishing always`, and creates the GitHub release with the wheel and the sdist attached.
PyPI goes first, so a failed upload leaves no release pointing at a version nobody can install. The repository
holds no PyPI token: the job signs the upload with its own OIDC token.

Three values must match the publisher on PyPI, or the upload is refused: this repository, the workflow file
`release.yml`, and the environment `pypi`. `docs/development.md` says how to cut a release.

The first tag, v0.1.0, ran the version check, the lint and the bundle check, and the human cancelled it inside
the unit tests: a release does not need the gates again, because CI ran them on the pull request that put the
commit on main and a tag adds no code. So the workflow now holds the version check, the build, the upload and the
release, and nothing else. The README also installs the skill straight from the repository URL, because
`npx skills add` reads GitHub.

## 2026-12-01 — The distribution is gpubox-cli, and the command stays gpubox

The maintainer asked how to publish to PyPI. The name `gpubox` is taken: `pypi.org/project/gpubox` belongs to
`github.com/tridao/gpubox`, "Rent and verify GPU dev boxes with automatic cleanup where supported", first uploaded on
2026-11-25 and at 0.2.3 by 2026-11-27. It is a different product in a nearby space, and it installs a `gpubox`
command of its own, so two installs would fight over one executable.

The maintainer chose the cheapest answer: publish as `gpubox-cli` and keep the command `gpubox`. So
`uv tool install gpubox-cli` gives the command `gpubox`, and the import package stays `gpubox`. `pip install gpubox`
still gives the other project, which is the cost of this choice.

What that touched: the distribution name and the project URLs in `pyproject.toml`, the lockfile, the install line in
`README.md`, the skill pack's first run and its update line, `uvbin.UV_FIX` (the reinstall hint a user reads, which
now names `gpubox-cli`), the install check's tool directory, and the two wheel globs in the tests.

The sdist also lost `docs` and `tests`: 22 MB of the tree that no install reads, so the source archive falls from
8.5 MB to 1.7 MB. The wheel is unchanged at 1.5 MB.

Evidence: `make lint`, `make test` (5646 unit, 726 local, 254 tooling, 29 frontend, 27 infra, 5640 in the Ray
images' Python, the ratchet at 85.60), `make install-check` (the installed command runs), and `twine check` on both
artifacts.

Next: the maintainer uploads with their own token. A release workflow that publishes on a tag comes after the
repository is public, because trusted publishing needs that.

## 2026-11-27 — The testing document becomes a verification document

`docs/testing.md` was 1572 lines, and much of it prescribed our solution: milestone narratives, the reaper's
resource list and delete order, the selector's internals, every variable's comment, and commands that `make help`
already prints. It is now `docs/verification.md`, 367 lines, and it answers one question: how does an agent prove a
change works?

The order is the order a reader needs: what counts as evidence and the three questions that find it, a ladder of
tiers cheapest first with what each one proves and what it costs, a map from what a change touches to what proves
it, how to read a failure, the rules that make evidence trustworthy, what each cloud tier proves, the mandatory
rules of a real-cloud run, coverage as a floor rather than as evidence, what verification needs configured, and a
table of where the detail lives. A reader follows a name, never a line number.

Seven agents drafted the sections that needed the old text, and they reported 29 claims in it that had stopped
being true. Two were outside the document, so this change fixes them: `make help` called the plain cluster's GPU
rung a `g6.xlarge`, which has been a `p4d.24xlarge` since every GPU test moved there, and it called each tier's
figure a cap, which no code enforces. The session-policy test's refusal pointed at a section this rewrite drops, so
it states the rule itself now.

Every reference follows the rename, including the ones in the record under `docs/plans/` and in this log, so an old
link still resolves. In the live files each section name is corrected, and a check proves that every section a live
file names exists in the new document.

Next: the comment sweep over the 345 test files, and over the helper docstrings under `src/gpubox/cli/`.

## 2026-11-27 — Every comment states a why

The comments in `src/` carried a second history: dates, trial and run numbers, review and audit rounds, spike
letters and pointers into plan documents. That text has to be kept true while the code moves, and it was already
wrong in places, so it went. 159 files changed, and the code itself did not.

Three passes did it. One stripped the bookkeeping. One read the diff of every file and reported 123 points where the
strip had taken something real or left a sentence broken. One applied the 106 that mattered, under a single rule: a
live reference comes back, a dead one stays out.

- **Back:** the ruling and decision labels that `docs/product-decisions.md` defines and the code itself prints to a
  user (R53, D1, D2, D6), the paths of source files, tests and research notes, the facts about a service's own
  behaviour, the measured numbers with the hardware they were measured on, and the `(opinion)` marks that tell a
  free choice from a derived limit.
- **Out:** every date, round, trial and spike letter, and every label that only a plan document defines. A round
  label became the path of the test that pins the behaviour, because a path cannot rot into a wrong meaning.
- **Mended:** a sentence left as a fragment, or in a past tense with no occasion, now stands on its own in the
  present with an actor. Where only a restatement of the code was left, the comment went instead of coming back.

Each repair agent compared its files' ASTs with docstrings removed against the base, so no code line, no
user-facing string and no test moved. The one test effect was expected: gpubox ships its serving runtime inside the
bundle, and the bundle sits in the plan and in the EKS manifest, so a comment in that runtime moves the bundle's
digest. Three plan baselines and one golden hash moved with it, in their own commit, and `llm`, which carries no
bundle, held still as the proof that no render changed.

Next: the same sweep over the 345 test files, and over the helper docstrings under `src/gpubox/cli/`, which the
first pass was told to leave alone because a command's docstring is the `--help` text. `translate.py` and
`snippets.py` still carry plan-doc labels the sweep's file list missed.

## 2026-11-27 — One home for the code rules

`AGENTS.md` restated `docs/code-review.md` in five bullets, so the two could drift apart and a reader could not tell
which one was the rule. `docs/code-review.md` is now the only home for the code rules, and `AGENTS.md` names it in
"Start here" and points at it. `AGENTS.md` keeps the rules that are not about code, and its git rule now states the
flow in use: a branch, a pull request, green CI, then the merge.

The maintainer added a rule while this ran: **a comment and a doc are a liability**, because somebody has to keep
them true while the code moves. So `docs/code-review.md` asks for a justification before a comment is written, and
it says what a good reason looks like: a fact about the outside world, not a description of how the code works. A
comment that restates the code goes out. A module docstring is wanted, and it states the module's design, which is
its pieces, how they fit and who calls it, at a level a line of code can change without making it wrong. The review
checklist now checks comments and docs together, and asks the reviewer to delete what the change made untrue.

Next: the comment sweep over `src/` with these rules, then the same sweep over `tests/`.

## 2026-11-26 — One commit on main, and a CI workflow

The maintainer asked for the whole history as one commit, and it is: `main` holds a single commit whose tree is
byte-identical to what the nine commits produced. The push was a forced update, so every clone of the old history
has to reset. A local tag, `pre-squash-2026-11-26`, still points at the last of those nine commits on this machine.

`.github/workflows/ci.yml` now runs on every pull request and on a push to `main`, in the shape of the
maintainer's agent-manager repository: one job, every action pinned by commit, no credentials in the checkout, and
`contents: read`. It installs the dependencies, then runs `make lint`, `make test-frontend` and
`make test-unit`. The paid tiers and the local tier stay out, and `docs/development.md` says why.

The first run went red, on the unit tests and not on lint, for three reasons that all belong to the runner:

- Rich colourises where it sees `CI`, and it puts escape codes inside a word, so the test that reads a usage
  error's text found no `--agent-principal` in it. The workflow sets `NO_COLOR` and `TERM=dumb`, which is what a
  person's own run gives those tests. `FORCE_COLOR=1 CI=true` reproduces the failure locally, and the two variables
  fix it.
- Three tunnel tests need an unprivileged user and network namespace, and the runner's AppArmor refuses one. They
  skip where `unshare -rnmu true` fails, which is a probe, not a guess.
- Three tests pin what gpubox does with a `RecursionError` from 100 000 levels of nesting, and the runner's Python
  3.14.4 parses that depth without one. They skip where the build raises nothing, and `test_safe_read`'s input now
  closes its brackets: it was passing locally as a syntax error, not as a depth error.

**The runner also found a real product bug.** `tunnel.stop_recorded` reads a recorded forward's command line with
`ps -o command= -p <pid>`, and `ps` cuts that line at the screen width, which is 80 columns where there is no
terminal. `aws ssm start-session --target i-...` sits past column 80, so on such a machine gpubox read its own
forward as a stranger's and never ended it: the port stayed held by a dead session. The call now passes `-ww`,
which is unlimited width. The test that caught it waits for the child's argv as well, because `Popen` returns
before the child execs.

**From now on** gpubox work goes through a pull request, and lint and the unit tests pass before it merges.

**Next.** The release workflow: a tag that publishes to PyPI. The maintainer asked to leave it for later.

## 2026-11-26 — The dashboard wears the logo, and reads better while it works

The maintainer asked for the logo in `gpubox ui` and for the app to be better. The mark now sits in the header and
in the browser tab of both screens and of the approvals page. It is one file, `static/mark.png`, served by
`GET /mark.png`: the maintainer asked for an image asset instead of base64, and the bundle lost 11 KB with it. The
accent colour is the logo's violet instead of Tailwind's indigo.

Six craft changes, each checked on the rendered page with a headless browser:

- Every figure in the app is tabular, so a rate reads down its column, and the `Now` column is right-aligned under a
  right-aligned label.
- The first read draws three skeleton rows instead of the words `Loading deployments...`, so nothing moves when the
  rows land.
- `Refresh` and `Load the last 30 minutes` show a spinner while they read. Their labels do not change, so the
  control a person is about to click stays the same.
- An empty list says what to do: ask the agent to deploy a model, approve the plan, and watch it appear. Its column
  labels are hidden, because there is nothing to label.
- The deployment page's status card takes the whole row when that deployment has no commands to show, instead of
  leaving half the row empty.
- The surfaces nobody draws carry the brand too: the text selection, the caret, the focus ring and the panels'
  scrollbars.

One change went in and came out again. Giving the model column the slack (`w-full`) closed a gap between the state
and instance columns, and squeezed the ID column to one character a line. The render showed it, and the gap is the
lesser fault.

**The approvals page.** The maintainer said it still read badly, so it gained the dashboard's header bar and the
brand. Its bar and its content now share one container, because the bar ran the full width while the content sat in
a centred 72rem box, so the two left edges did not line up. The container is `border-box`, as Tailwind's preflight
makes the dashboard's, or the same 72rem would place this page's edge 24 px inside the dashboard's. The bar also
carries a Deployments button, where the dashboard's bar carries its Approvals one. One real fix came with it: its recap line and its Approve and Refuse buttons now sit in a block that sticks to the
bottom of the card. A real plan is far longer than the window, so the decision and the price it carries were both
below the fold, which is the worst place for the one thing the page exists to do.

**Next.** The playground page (`static/playground.html`) is the last page that has not had this pass.

## 2026-11-26 — The GPU exporter runs: the add-on pinned one version down, and what the probe cost to learn

The CloudWatch add-on's `dcgm-exporter` crash-looped on every GPU node. I held one p4d.24xlarge and set each add-on
version the region offers for 1.37 on the same live cluster, with gpubox's own values and the GPU exporter on.
`v8.0.1-eksbuild.1`, which is 1.37's default and what gpubox pinned, gave `Error` with 3 restarts in 4 minutes and
the log line `build DCGM collector for entity type NvLink`. `v8.0.0-eksbuild.1` and `v7.0.1-eksbuild.1` both gave
`1/1 Running` with no restarts and `ready to serve metrics` on port 9400. gpubox now pins `v8.0.0-eksbuild.1`. The
two v8 configuration schemas are byte-identical, so the pin changes the image alone, and no monitoring is off
anywhere.

**The test gap that let this ship.** `test_1a` asserts every add-on pod runs, and it passed, because the
dcgm-exporter has no pod until a GPU node joins. The GPU rung of `make test-cluster` now re-reads the add-on while
the p4d is up and requires a dcgm-exporter pod on the GPU pool. The health check also asks for Ready with no
restarts, not phase `Running` alone: a crash-looping pod is `Running` between exits, which is how this exporter
first looked healthy to a person watching.

**Three runs, and what each one taught.** The first probe waited 30 minutes for a GPU node and got none, because my
pod tolerated `gpubox/pool=gpu` but not `nvidia.com/gpu`, and Karpenter launches a node only for a pod that
tolerates every taint of the pool. The second waited again and this time EC2 refused every launch with insufficient
capacity in that zone. The account holds 29 p4d there with 9 free, under a targeted reservation, which only a
cluster that names it can use. The third applied the product's own reserved GPU pool against that reservation and
had a GPU node serving a pod **2 minutes** after the pool existed.

A product fix came out of that second failure. `rayservice.unschedulable` read the newest event, which is the
scheduler describing the cluster as it stands, so a user whose node EC2 refused was told about a taint. A capacity
refusal now wins over that message, and the fix names the cause and the way through:
`gpubox cluster create --capacity-reservation <id>`. The Ray and SGLang paths share the code, so both gained it.

**One more fact worth keeping:** a gpubox cluster has no `gpubox-gpu` nodepool until a deployment needs one. A bare
GPU pod on a fresh cluster can never be scheduled, whatever it tolerates.

**The HyperPod rung cannot use that reservation.** `CreateCluster`'s instance group takes `CapacityRequirements`
(on-demand or spot counts), `InstanceRequirements.InstanceTypes` for a group that accepts several types, and
`TrainingPlanArn`, which is SageMaker reserved capacity. It has no field for an EC2 capacity reservation, so a
HyperPod GPU group waits for ordinary on-demand capacity. Its timeout now reports the group's status and the node's
own message, which is the whole fix available here. A group that accepts several GPU types would launch more often,
and that changes which GPU the tests assert, so it stays the human's call.

**`make test-cluster` proved it: 32 of 33, and the one failure was my own new check being too strict.** The GPU node
came from the reservation, and on it the pinned add-on's `dcgm-exporter` was `Running`, Ready, with no restart. The
check failed on two `cloudwatch-agent` pods that had each restarted once while the GPU node joined, both Ready. So
the rule now asks for Running, Ready and at most one restart, and the exporter itself must have none, which is the
regression it guards: the version this replaced never reached Ready there at all. The reaper verified the account.

**Next.** Re-run the HyperPod rung when us-east-1b has on-demand p4d capacity again, to finish proving 1.37 on that
path. Its GPU group cannot use the reservation, so there is nothing to build for it.

## 2026-11-26 — The HyperPod tier on EKS 1.37: the cluster works, the GPU group did not start

`make test-cluster-hyperpod` ran for 2 h 56 m on a cluster this run made at Kubernetes 1.37. The result was 38
passed, 30 skipped, 1 failed and 8 errors. The reaper verified the account after the run and found nothing left.

**What 1.37 proves.** The control plane created, both `ml.m5.2xlarge` HyperPod nodes joined, and the CPU modules
passed: the add-on ladder, the edges, the refusals, task governance and Pod Identity. So a gpubox HyperPod cluster
runs on 1.37, and the earlier add-on pins hold there.

**Three test defects, all fixed in this change.**

| The defect | The fix |
|---|---|
| The doctor test held the string `1.35`, so the 1.37 upgrade failed it | One constant, `hyperpod_frame.EKS_MINOR`, which the unit template test now reads too |
| `test_edges` recorded raw ARNs under `phantom_tagged`, and the recorder refused the whole section | It records the kinds, like the line beside it |
| The GPU module timed out with no reason, and the cluster was gone before I could look | The error names the cluster status, the group's counts and each node's own `InstanceStatus` message |

**The GPU group is still unexplained.** The group is 1 x `ml.p4d.24xlarge`, added with `UpdateCluster`. The node was
not Ready with its GPU after 45 minutes. What I could read afterwards:

- CloudTrail shows the `UpdateCluster` call at 10:54:45 UTC with no error, so the API accepted the group.
- The quota `ml.p4d.24xlarge for cluster usage` is 1 in this account, which is exactly what the group asks for.
- `p4d.24xlarge` is offered in all four us-east-1 zones, and the group receives every private subnet, so no zone
  blocks it.

That leaves capacity or the node bootstrap, and the cluster was already deleted. The next run says which, because the
error now carries the group's status and the node's message. I did not rerun the tier for this alone.

**Next.** Commit this with EKS 1.37, the CloudWatch Neuron fix, the two `AGENTS.md` rules and the architecture page.
Then run the DCGM probe on a held GPU node, and add the test that asserts the add-on's own pods are healthy.

## 2026-11-26 — The CloudWatch GPU exporter crash-loops, and the add-on gives no way to fix it

The human saw a `dcgm-exporter` pod in `CrashLoopBackOff` and brought an analysis of it with them. Two of its three
claims did not survive the pod's own log, which I read off the live p4d node of the cluster tier that was running at
the time.

| The claim | What the log says |
|---|---|
| The A100 does not support NvLink profiling | `Successfully queried DCGM profiling metric groups count=7 gpu_model="NVIDIA A100-SXM4-40GB"` |
| The `dcgm-exporter-config-map` is missing | It exists on the cluster, with 2 keys |
| The metrics file is deprecated | True, and it is a warning, not the crash |

My own first guess was wrong too. I expected contention with `eks-node-monitoring-agent`'s `dcgm-server`, because
gpubox puts that host engine on its GPU nodes on purpose. The cluster has two add-ons, CloudWatch observability and
GuardDuty, and no node monitoring agent at all, so nothing was contending.

**What really happens.** dcgm-exporter 4.9.0 logs `Failed to initialize NvSwitch/NvLink info: no switches to
monitor`, builds the NvLink collector anyway, and exits 1 when DCGM refuses to watch NvLink fields on an empty
group. The second pod the human thought was healthy was `0/1 Error` with 8 restarts in 22 minutes; it was in a
Running window when they looked.

I also owe a correction on my own evidence. I cited a healthy exporter on a g6 node from the 2026-11-23 tier as
proof that this was p4d-specific. That run used add-on v6.7.0 with an older exporter, so by this project's own rule
it proves nothing about v8.0.1: a measurement from a different version of the thing is not a measurement of your
thing.

**What gpubox does about it.** Nothing to the configuration yet. I first set `dcgmExporter.enabled = false` on
every cluster, which stops the crash loop and loses the GPU metrics. The human refused that shape twice, and they
are right: "we should not disable any monitoring", and "cloudwatch addons should work fine and have good default".
So the switch is backed out and the add-on keeps its defaults. The defect is recorded in
`docs/product-decisions.md` as open, with the probe that will fix it: try each add-on version on one held p4d node,
then try cutting the NvLink rows from the counters ConfigMap and see whether the add-on puts them back, and ship
whichever keeps the pod `Running`. If none does, gpubox ships its own exporter and the add-on scrapes it through
`otelPrometheusMonitor`. The probe is `.superpowers/scratch/dcgm/probe.sh`.

## 2026-11-26 — EKS 1.37, and the add-on pin that moved with it

HyperPod's AMI releases now cover Kubernetes 1.36 and 1.37, so a gpubox cluster leaves `1.35`. It first went to
`1.36`, which is what the human asked for; then, told that 1.37 is already the EKS default and that HyperPod has
supported it since 2026-11-13, the human chose 1.37. The cluster construct takes `1.37`. Standard support runs to
2027-12-01, against 1.36's 2027-08-02, so the choice buys eight more months before the next forced upgrade.

**1.37's add-ons are 1.36's.** Every default is the same version, CloudWatch observability included, and only
`kube-proxy` tracks the Kubernetes version (`v1.37.0-eksbuild.39` against 1.36's `v1.36.0-eksbuild.65`), which EKS
resolves on its own. So the move from 1.36 to 1.37 was one line and two test expectations.

**What had to move with it, and what did not.** gpubox pins exactly one add-on version, the CloudWatch observability
one, because its `configurationValues` are a file in the repo and a schema change there is a failed apply. That pin
is now `v8.0.1-eksbuild.1`, which is the default for 1.36 and for 1.37, from `v6.7.0-eksbuild.1`, the 1.35 default. The other add-ons
take the default EKS resolves for the cluster's version, so they needed a check, not a change:

| Add-on | default on 1.37 |
|---|---|
| `vpc-cni` | `v1.22.4-eksbuild.14` |
| `kube-proxy` | `v1.37.0-eksbuild.39` (1.36: `v1.36.0-eksbuild.65`) |
| `coredns` | `v1.14.7-eksbuild.35` |
| `eks-pod-identity-agent` | `v1.4.1-eksbuild.3` |
| `eks-node-monitoring-agent` | `v1.7.7-eksbuild.1` |
| `amazon-sagemaker-hyperpod-taskgovernance` | `v1.6.1-eksbuild.1` |
| `amazon-sagemaker-hyperpod-observability` | `v1.5.0-eksbuild.1` |

All read from `describe-addon-versions`, for 1.36 and again for 1.37. `cloudwatch.yaml` validates against the v8.0.1 configuration
schema, with and without the HyperPod overrides that turn the DCGM and Neuron exporters off, which is the failure a
major add-on bump usually brings. gpubox pins no HyperPod AMI, so the AMI line in that release page asks nothing of
the product: HyperPod picks the AMI for the cluster's version.

**The node AMI needed nothing.** gpubox pins no AMI: the EFA node group names `amiType` and no `releaseVersion`, so
EKS resolves the recommended AL2023 NVIDIA release for the cluster's version (1.37 has `1.37.1-20261119`, the same
build date as 1.35's and 1.36's); the Karpenter pools run Auto Mode's own managed image; the SSM host takes the latest
AL2023. AWS's warning that an AMI must be updated too is about a long-lived managed node group, which EKS never
updates by itself. gpubox's group is made by a deploy and deleted by a down, so it starts on the recommended release
every time. The exception is a multi-node deployment left serving for weeks: it keeps the image it started on, and
only a down and a fresh deploy move it. Written down in `docs/product-decisions.md`.

The schema snapshot `tests/fixtures/hyperpod/` keeps is now v8.0.1's, and three expectations moved with the version:
the two synth assertions and the requests digest in the MIG render test.

## 2026-11-24 — `gpubox forget -d` never worked, and a promo film of the example

**The forget bug.** `gpubox forget -d <id>` ignored `-d` and swept every record that was not deployed. Two faults in
one command:

- `forget` declared an option `--deployment/-d` of its own, and `base.with_globals` adds the global `-d` after it.
  Click keeps the last declaration of an option string, so the command's own parameter never received a value: every
  `forget -d <id>` read `""` and took the bulk path. The command now reads `g.deployment`, like every other command,
  and the duplicate row is gone from `forget --help` (the only baseline change).
- The bulk path treats `initialized` as "already gone", so it also took an app whose deploy was waiting for
  approval, with its folder and the filing in it. `plan` on that folder then failed `preflight/bad-config`. The sweep
  now skips a record whose plan is still filed (`consent.list_pending()`, as `cli/lifecycle` reads it), reports them
  as `kept_awaiting_approval`, and names both ways out. `-d <id>` still forgets one.

Found while reading the `make-movie` skill that came with the new example: it records the symptom as a warning to its
reader, which is how a user would have met it.

**The promo film.** The human asked for a ~30 s promotion video of `examples/ai-video-pipeline/`, from the logo.
`stories/gpubox-promo.json`: 5 shots of 6 s, one reference image (the mascot cropped out of `docs/logo.jpg`, on its
own white ground, because Ref2VA copies the reference's background into every scene), no location plates, one
character, static camera, diegetic sound only. The beats are the product: "Deploy it." → the card spins up → the plan,
"Approved." → paws up → the button, the light fades, "And it is gone."

`scripts/promo_overlay.py` burns the real commands on afterwards and adds a title card from the logo, because the
model renders any text in a frame as gibberish. It was written and proved against a test pattern before any GPU time.

**What the run costs, and why one node.** The session that ran this model measured 226 s of GPU for a 6 s clip against
500-766 s for 10-15 s, and 1.73x for one node against two over EFA. So five short clips on `[eks] nodes = 1` is about
33 min of generation against 19, at half the rate and one p4d instead of two, and it skips the EFA security-group
rule, the managed node group and the add-ons a multi-node deploy needs. A 2-AZ private Auto Mode cluster
($0.3975/h) with the GPU pools pointed at the p4d capacity reservation already in the account.

## 2026-11-23 — Every doc rewritten in Simplified Technical English, with the record intact

The human asked for the whole `docs/` folder in plain language, and named `progress.md` and
`product-decisions.md`: "Keep the record, but make it more simple." 85 files, 7.3 MB. `docs/spikes/` stays as it is,
because those are raw measurement records.

**What changed.** Short active sentences: one idea a sentence, an actor for every verb, no semicolons, no phrasal
verbs. Hard STE violations, counted by the skill's own linter:

| Set | Files | Before | After |
|---|---|---|---|
| Small docs | 64 | 4502 | 189 |
| Large docs, wave 1 | 13 | 3072 | 541 |
| Large docs, wave 2 | 7 | 8744 | 1942 |

What remains sits inside text a doc quotes: the product's own output, the human's own words, or a design document.
Rewriting those would change what they say.

**How.** 89 units, one agent each, all under `/Simplified Technical English`. A doc over 120 KB was cut at heading boundaries into part
files, so no two agents ever edited one file, and the parts were joined back afterwards. The cut and the join are
proven lossless on untouched input.

**The gate.** `.scratch/docs-ste/factcheck.py` compares each file against its committed version and fails
the agent that drops a heading, a fenced code block, a code span, a number, a date, a URL or a link target. Every one
of the 85 files passes. Commit hashes were checked separately, because a bare hash is neither a number nor a span.
The four tests that read a doc (`test_offline_tier`, `test_skill`, `test_explicit_wake`, `test_phase_detail_schema`)
all pass, so the lines they pin in `docs/verification.md` and the two specs came through unchanged.

**Three faults in the gate itself**, each found against real docs, each fixed: a number that ends a sentence read as
dropped; a fence indented inside a list item hid its own code block; and pairing backticks across the whole file let
one stray backtick shift every span after it, so a rewrite that only moved line breaks looked like 60 losses. It now
pairs one line at a time, and joins the next line only while a line's count is odd, which also finds a span wrapped
over a line break. The splitter has a known limit: it cut through a fenced block once (`m1b-own-code`, parts 7 and
8), so both agents saw an unterminated fence. The join repaired it, and that file verifies clean.

**Cost:** 16.4M subagent tokens over three runs. One pilot spent 237k tokens on 108 one-sentence edits, so the brief
then required section-sized edits, which took the mean from 250k to 152k an agent.

**Next:** the star history chart in `README.md` points at `hung-phan/gpubox`, which is a guess from pmtui. The human
confirms the slug before the repo is published.

### The skill pack, in strict STE

`skills/gpubox-deploy/` is what a coding agent reads before it spends the person's money, so it got the strict mode,
not the flavored one: one instruction a sentence, 20 words or fewer. Hard violations fell from 306 to 25 over 22
files and 25694 words. The 25 that stay are text a test pins or text gpubox prints, plus the frontmatter
description, whose 61-word trigger list decides whether the skill matches at all.

Four agents ran one at a time, not in parallel: the 126 tests in `test_skill.py` read every file in the pack, so two
agents at once would fail on each other's half-written files. The gate I gave them was incomplete all the same.
`test_explicit_wake.py` also reads the pack, and two of its pinned phrases broke: one sentence moved from passive to
active ("The read is skipped unless a copy is serving" became "gpubox skips the read unless..."), and one phrase
wrapped over a line break. Both are restored. A test that pins a sentence is the arbiter, because the human reviewed
that sentence.

### The publication scrub

The repo is about to be public, so a scan for anything internal or personal. Clean: `amzn` is the public
`x-amzn-sagemaker-custom-attributes` header and Amazon Linux's `ID=amzn`; `conduit` is this project's own word for
the credential conduit; every `/workplace/` and `/local/home` path was already a `<user>` placeholder. Nothing
matched the internal hosts and systems at all.

Three real findings, all fixed:

| Finding | Where | Fix |
|---|---|---|
| The maintainer's employer project, named with its file layout | 60 sites, 17 in shipped code | "the maintainer's production setup", and the build-system reference becomes "a full release build" |
| The maintainer's own local tooling, written as commands a reader would run | 422 sites | the command alone, and the scratch path becomes `.scratch/` in code and docs |
| This machine's user name | `docs/verification.md`, twice | `pytest-of-<user>`, and the doc now finds the directory with a glob through pytest's own `pytest-current` link |

The user name survived because the guard looked for `/<name>`, and the leak read `pytest-of-<name>`. The guard now
matches the name anywhere.

### An AI video pipeline, as one example

`examples/ai-video-pipeline/` is a whole setup rather than one model, from a project that ran it for weeks of real
films:

- `video/`: MiniMax-H3's Ref2VA pipeline, one clip at a time over two p4d.24xlarge nodes (16 A100s, EFA). The repo
  is 498 GB, so `model_files` stages the Ref2VA pipeline only, about 144 GB, and `[engine_args] model_variant`
  picks it. Without that key the root pipeline loads and fails.
- `images/`: Qwen-Image-Edit-2511 as the person's own Ray app, one copy on 4 of a node's 8 GPUs, scaling to zero.
  Its 40.9 GB transformer does not fit one 40 GB A100, so `load()` shards it with accelerate `device_map="auto"`
  before the text encoder, and pins the VAE to `cuda:0`.
- `.claude/skills/make-movie/`: the skill that drove them, so a copy of the folder is a project it loads in. It stays inside the example, because it is that project's, not gpubox's.

Measured on that setup for one 15 s clip at short edge 768: SageMaker one node 24.9 min, EKS one node 15.05 min,
EKS two nodes over EFA 8.69 min. So a 14-clip film is about two hours of video GPU time.

Everything that named the account, the cluster or the capacity reservation is a placeholder now. The example also
records a defect to fix: `gpubox forget -d <id>` ignored its `-d` and forgot every record that was not deployed,
taking an app that was initialized with a deploy awaiting approval.

### The reference docs hold rules, and nothing else

The human ruled that `working-rules.md` is not a place to track decisions, and that it must not include days. So the
four docs a contributor reads to work on gpubox — `working-rules.md`, `verification.md`, `development.md` and
`code-review.md` — now state rules in the present tense, with no date, no attribution, no quote of anyone, and no
story of how a rule came to be. `docs/README.md` is a navigation page: a table of "you want to, read this", then the
line between the rules and the record. The record keeps every date and reason, as it always did.

| Doc | What changed |
|---|---|
| `working-rules.md` | 13 attributions and every date gone; the anecdotes and the retired-account history gone; the dated quota snapshot became a live check |
| `verification.md` | 99 dates to 3 (all file names), 28 attributions to 0, 67 milestone labels to 2, and 34 `###` groups where there was 1, so 92 bullets over 400 characters became 5 |
| `development.md` | 1745 to 1614 words, and both walls of prose became sections |
| `code-review.md` | clean already; 3 lines changed |

`verification.md` is still 164 KB. The fact-check is why: it forbids dropping a code span, a heading or a number, and in a
doc whose bulk is commands and identifiers that leaves almost nothing to remove. Prose fell by two words. Making it
materially smaller means deleting the "in practice" narratives, which are a record and belong in this log.

**`AGENTS.md`**, which loads in every session, lost the folder table (`ls src/gpubox` shows it) and the make-target
block (`make help` prints it): 1695 to 1278 est. tokens, with every safety rule and layering convention kept. It now
sends a session to `docs/progress.md` second, to see where the work stands.

**Paths outside the repo are gone** (the human noted those docs live outside the repo). Ten references in eight files
named a research or clone directory a reader cannot open. Each kept what it was for — which upstream repo, at which
tag — and dropped the local path. The raw sandbox evidence in `docs/spikes/p6/` keeps its captured paths, because
rewriting a captured path would falsify what the run recorded.

## 2026-11-22 — A Nemotron 3.5 retrieval stack, and two example bugs only a paid run could find

`examples/sagemaker-nemotron-retrieval/` and `examples/eks-nemotron-retrieval/`: NVIDIA's three new retrieval models
(embed, rerank, parse), each one on both targets. I asked gpubox for the engine map instead of reading the model
cards. All three answers were different:

| Model | Architecture | Engine | Your code |
|---|---|---|---|
| Embed-1B-BF16 | `Mistral3Model` + pixtral tower | Ray, `task = "custom"` | an app, written here |
| Rerank-8B-BF16 | `Mistral3ForSequenceClassification`, `auto_map` | Ray, the catalog text-ranking app | none |
| Parse | `RadioMBartPrefixForCausalLM`, `auto_map` | Ray, `task = "custom"` + `trust_remote_code` | an app, written here |

The embedder is a custom app for two reasons. TEI ships no `mistral3` at all, and vLLM's pooling table has no
`Mistral3Model`. You can force vLLM to pool an architecture it does not list. But
[its own docs](https://docs.vllm.ai/en/stable/models/pooling_models/) say that is "not guaranteed to provide any
performance improvements over using Hugging Face Transformers or Sentence Transformers", so there was nothing to
gain. The parser looked like it needed nothing, because `RadioMBartPrefixForCausalLM` is already in gpubox's vLLM
multimodal table. That was the trap. See below.

**The reranker's one setting is what makes it correct rather than plausible.** Its `chat_template.jinja` renders a
query/document pair as exactly `query: {query}\n\npassage: {text}`, which is the shape `rerank_template` takes. With
the setting, the catalog Ray app scores pairs the way the model was trained. Without it, the app encodes the
tokenizer's default pair. That does not fail. It returns plausible scores and ranks slightly wrong. For that reason
both paid tests assert the ranking, not the response shape.

**One endpoint cannot hold them, and the refusal says why:** `models-ami-mismatch`, "[models.parse]'s vllm image
needs another AMI than the main model's, and one endpoint runs one AMI". A `[models]` slot is never a Ray app, and at
that point only the parser looked like vLLM. All three are Ray apps, so none of them can be a slot at
all. The human picked a one-endpoint shape before anyone knew either fact. The examples now ship one deployment per
model. Each README quotes the refusal, so the next reader does not wonder.

**Both bugs the paid run found were mine, in the examples, and a user would have hit both.**

- The rerank request went to `route=/rerank` with the Cohere body `{query, documents, top_n}`. That route takes the
  TEI shape, `{query, texts}`. The Cohere shape is `/v1/rerank`, which for a Ray app is `proxy_only`. It reaches the
  app through `gpubox ui`'s proxy, not a direct endpoint invoke. The app answered 400, and it was right.
- The parser's `model_files` left out two `reference/parse_3_5/*.constraints.txt` files. Preflight refused it with
  `model-files-left-out` before it spent anything. I measured instead of widening the list: the repo is 2.735 GB over
  217 files, and gpubox's own selection stages 2.731 GB of it. The whole list saved 18 MB. I deleted it.

The run taught me a third thing about my own test. It asserted on `stderr`, where gpubox prints nothing. The error
document is on `stdout`, so the first failure cost a round trip to read a message I already had.

**The third bug was gpubox's, and it is the one worth the GPU hour.** The parse leg deployed on vLLM and then
failed its ping health check after 19 minutes. vLLM serves the architecture. What it cannot do is read the model's
`config.json`, because that file's `auto_map` names the repo's own config class
(`hf_nemotron_parse_config.NemotronParseConfig`), and an engine deployment stages no `.py` at all (R53). gpubox
already had a check for exactly this: `vllm.py` refuses `auto_map`. But the check was gated on `not served`, so it
fired only for architectures vLLM does *not* list. The repos where the trap is real are exactly the listed ones. The
gate is now a second refusal on `AutoConfig in auto_map`. It fires whatever the architecture table says, with the same
`remote-code` fix text. The unit test asserts both halves (refused with its own config class, still vLLM with only
`AutoModel`).

So the parse example moves to the path that refusal names: `--custom --trust-remote-code`, and an `app/deployment.py`
that calls `AutoModel`/`AutoProcessor` the way the card does. It vendors `timm`, because the Ray image has
torchvision but not timm, and the model's own modeling code imports `timm.models.vision_transformer.Block`. A
`[models]` slot was never possible for this trio. Now no engine is possible either.

**A fourth bug, mine again, and this one is a rule worth keeping.** With the vLLM gate fixed, the parse leg
deployed as a Ray app and the model loaded. Then the deploy's own smoke failed: the app answered 400, "send
{\"image\": ...}". The smoke sends the body `[invoke] example` names, and `gpubox init` writes a placeholder there
(`{"inputs": "Hello, world"}`) with "edit examples/request.json to match" in its output. My test copied the example's
`app/deployment.py` and left the placeholder, so 15 minutes of p4d proved that the app validates its input. The
example folders were always right, because each one names its own request file. The test was not. There is now one
helper, `tests/harness/helpers.py` `use_example_app`. It puts an example's app *and* its request body into an init'd
directory, and both tiers use it. That is the same shape `use_gliner2_fixture` already had for the fixture app.

The product got the smaller half of that lesson. A smoke that the app refuses with a 4xx now says *which file to
edit*. `gpubox invoke`'s own fix says "fix the body as the message says, then send it again". That is wrong for a
smoke, because the person didn't choose that body. The new text names `[invoke] example` and the placeholder. It lands
in `invoke/wait.py`, the one point every target's smoke goes through.

**All three models are proven on real SageMaker.** The reranker: deploy 21 min 54 s cold, 14 min with the weights
already staged, `/rerank` answered, and the answering document ranked first. The parser as a Ray app and the embedder
took 32 min for the pair. That covers both deploys, their invokes and both downs. The assertions that matter held,
which is why they are the assertions. The parser returned Markdown that holds the page's own heading. The embedder put
the query closer to the passage that answers it than to the unrelated one, with a page image embedding on the same
route. Every run ended with `reap --verify` showing nothing left.

Those numbers are now in `examples/sagemaker-nemotron-retrieval/README.md`, with the two limits a reader needs. A
SageMaker invoke has 60 s, and the parse app asks for at most 4096 new tokens. So a dense full page can run out of
time where the example's small page does not. And a custom Ray app has no jobs path to use instead.

Getting them cost a round trip I should not have needed. The test asserted and then discarded everything, so a
passing paid run left me no per-leg numbers to record. `t2.measured()` existed for exactly this. It prints a MEASURED
line with `-rP`, which the main session copies into the docs. The legs now call it for the deploy seconds, the invoke
wall clock, the ranking, the similarity and the Markdown's length.

`GPUBOX_TEST_NEMOTRON_LEGS` picks which legs deploy, so a second attempt at one model no longer re-pays ~25 min of
p4d for the ones already proven.

**And the same three run on EKS: all three legs passed first time.** They ran on a gpubox-made private Auto Mode
cluster, with one `p4d.24xlarge` serving each in turn: rerank 13 min 32 s to deploy (cold node, cold image), parse
9 min 49 s, embed 3 min 36 s on the now-warm node. So the spread is Karpenter and the image pull, not the models. The
cluster create took 21 minutes. The answers match SageMaker's: the answering document ranked first (0.1081 against
0.0493), 374 characters of Markdown that hold the page's own heading, and the query at 0.458 against the passage that
answers it versus 0.113 against the unrelated one. Each deploy renders exactly a ServiceAccount, a ConfigMap and a
RayService. After each `down` the namespace held nothing. The numbers are in
`docs/spikes/bench/eks-nemotron.json`, and written into `examples/eks-nemotron-retrieval/README.md`.

The run also produced the warning this trio most needed a reader to see, on the parser: `repo-requirements`, "the
repo lists its own requirements (...); gpubox installs only what requirements.txt beside gpubox.toml lists
(vendored, no network at runtime)". That is exactly why the example vendors `timm` itself. The model's own modeling
code imports `timm.models.vision_transformer`, the Ray image has torchvision but not timm, and gpubox never installs
anything from the repo's own requirements files. The README now quotes it.

One note about the loop rather than the product. I held the EKS launch until SageMaker reported, instead of
starting both, because the same app runs on both targets. A blind launch could have paid for a two-hour
cluster to learn the same thing twice. That is the opposite call from the human's rule to start the next tier in
its own worktree without a wait. The difference is whether the two runs share an unproven artefact.

## 2026-11-22 — What publishing would take, measured rather than guessed

The examples are proven on both targets, and both by-hand passes are done. The gap between "it works" and "people use
it" is distribution, and the package is not published. That is the human's call. So the useful work was to establish
the preconditions as facts.

**The tracked tree is clean. The history is not.** `tests/unit/test_no_account_info.py` enforces the rule at HEAD,
and it passes. Across the 1619 commits, three 12-digit numbers entered the history that the allowlist does not hold.
All three appear only under `docs/`: plans, progress, research, specs and testing, in 8, 17 and 26 commits. They are
documentation written before the guard existed, and later rewritten to placeholders. None is the account in `.env`
today. A public repo in this state would publish them.

Measuring that took three wrong instruments first, which is worth recording. A naive `(?<!\d)\d{12}(?!\d)` matches
12-digit runs **inside** sha256 hashes, and this repo is full of them. It reported 273 numbers. The guard's own
`TWELVE` pattern cut that to 58, because it also excludes decimal fractions, which spike evidence holds as measured
floats. Then my allowlist parse kept each line's reason text with its number, so nothing matched. The answer read
"58 unknown" instead of 3. The guard already knew all of this. I should have read it before I wrote a
regex.

Everything else a publish needs is in place: `LICENSE` (Apache-2.0) with `license-files` in `pyproject.toml`, the
package name `gpubox`, and `requires-python >= 3.10`. Git never tracked `.env`, and no credential or profile value
appears anywhere in history.

So the decision goes to the human with four options: scrub the history and publish, publish a fresh repo with one
squashed commit, publish as is, or keep building unpublished. I am not choosing between those. Publishing reaches
outward and nobody can undo it, and a history rewrite breaks every clone.

## 2026-11-22 — Nothing guarded `examples/`, which is 30 configs people copy

I began by checking whether any example README quotes output I changed today. None does. The only hits are in
`progress.md` and `docs/plans/`, which are dated records and right as written. The useful finding was the absence.
No test touches `examples/` at all, though it holds 30 `gpubox.toml` files a person copies verbatim and 23 READMEs
that quote gpubox's own refusals. Both rot without a sound. A config key that changes name leaves an example nobody
can plan. A renamed refusal leaves a README that promises a message which will never appear.

`tests/unit/test_examples.py`:
- every `examples/**/gpubox.toml` loads through `config.load_app`, parametrised one case per folder, so a failure
  names the folder rather than the suite.
- every `preflight/<code>` (and `invoke/`, `model-load/`, `internal/`, `consent/`) quoted in an example README is
  still a literal in `src/`.
- a guard on the guards: if the folder empties or moves, the counts fail instead of the two tests passing because
  they check nothing.

I proved that both tests bite. I put an invented refusal code into a README and an unknown key into a config, then
reverted both. 32 cases. Today's seven codes across the examples are `remote-code` (twice), `task-refused`,
`models-ami-mismatch`, `gpu-too-small`, `bad-config`, `app-not-written` and `invoke/no-jobs`.

## 2026-11-22 — The skill told an agent something the morning's fix had made false

I audited `skills/gpubox-deploy/` against the six surfaces changed today. One claim was wrong: "When TEI or vLLM
implements the model's type itself, init leaves the key out: that engine runs its own code, not the repo's." That is
true in general. It is false for the case this morning cost 19 minutes of p4d to find. A repo whose `config.json`
names its own config class cannot run on vLLM at all, whatever its architecture table says. The bullet now carries
that exception, the refusal code and the measurement.

**Checking it is what kept the morning's fix from being half a fix.** TEI's selector guards `auto_map` with the same
shape vLLM's did (`refuse only when the engine doesn't implement the model type`). A pattern match would say TEI
has the same hole and needs the same check. It does not, for a reason worth keeping. vLLM must import that config
class before it can read `config.json`. TEI reads `config.json` itself and ignores `auto_map` entirely. The
same repo is fine on TEI. The fix is vLLM-only because the mechanism is vLLM-only.

The model-agnostic guard then caught me naming a model library in the skill text. That rule is what keeps gpubox
generic, so the sentence now names the mechanism instead of the library. The rest of the skill was already right. It
tells an agent to read `usd_upper_bound`, `leftovers` and `warnings` out of `status --json` after a down.

**And the gate caught a flake that was not mine.** `test_a_deadline_on_a_refused_connection_is_the_timeout_not_an_old_bundle`
served one stale answer on an ephemeral port, stopped the server, and assumed the port would still be *refused* when
the retry came 5 s later. Under `make test` another worker's server took the freed port and answered 401. In the gate
that reads exactly like a product failure. The test now owns the port with a socket bound but never listening, so
the kernel refuses the connection and nothing else can bind it. Its docstring records what the test used to rely on.

## 2026-11-22 — The second day: `ls` cut the one value you have to copy

The same by-hand reading, now past the first deploy and on to what a user does afterwards: `ls`, `status` and the
receipt. It ran against the ledgers and receipts today's paid runs already left on disk, so it cost nothing.

**`gpubox ls` truncated the deployment ID itself.** In an 80-column terminal every row read `nemotron-3-5-emb…`.
The ID is the value every other command takes as `-d`, so a table that cuts it is unusable. APP and DIR are what can
give way. Rich was shrinking columns proportionally. My first attempt set `ratio` on the flexible ones and made it
worse: TARGET and STATE disappeared entirely and the ID was still cut. So the fix is `min_width` on ID and on
STATE, whose word a reader also acts on, with `overflow="ellipsis"` on the rest. I checked it at 60, 80 and 120
columns.

**`status` on a deployment you took down said only `<id>: deleted`.** `down` prints the cost at the time, and
`status --json` already held the whole receipt. A day later the two things a person wants are what it cost and whether
anything was left. The line now reads
`nemotron-3-5-parse-3145ff: deleted. Cost: $5.1626 (upper bound), 16 removed, 0 left`.

A dashboard test then caught a design point rather than a mechanical break. `gpubox ui` renders cost in its own
field, so the suffix would have shown the money twice on one card. Meanwhile the page shows nothing at all about what
was removed or left. So the counts go to both surfaces, and the money goes only where there is no widget for it:
`status_lines(doc, cost=False)` for the UI. The page gains the "nothing was left" assurance it never had.

**`gpubox logs` on that deployment printed nothing at all, and exited 0.** Plain and `--json` were both empty, so a
reader could not tell "no lines" from "the command did nothing". gpubox held the answer all along, because the down
had deleted the log groups and the receipt lists them. An empty read now says why: `no log lines: its log groups went
with gpubox down; --since <time> reads further back`. I decided three details rather than assumed them. The note goes
to **stderr**, so a pipe of the lines to a file still gets only lines. `--json` stays a bare stream, which is how
`gpubox events` already behaves for an empty window. And a never-deployed deployment keeps its own `not-deployed`
refusal, so there is no double message. The text is `views.no_lines_note` rather than inline, because a CLI-level
test of it would need an AWS read while the note itself is pure.

`gpubox events` needs nothing: a clean phase timeline, `down-delete` to `down-sweep` to `receipt`.

**The receipt itself needs nothing.** I read it in full for the parse run: `$5.1626` upper bound for 0.2045
endpoint-hours at $25.2513/h, the window, `kept: []`, `leftovers: []`, a warning that four SageMaker lineage
entities are free metadata gpubox leaves alone, and a basis sentence. That sentence says the number is an upper bound
rather than a bill, and that it does not subtract the time at zero copies. That is the document a paying user judges
the tool by, and it is honest.

## 2026-11-22 — The long-call question, answered with one number instead of a new deploy mode

I had parked a product question all day. The 60-second invoke limit caps a custom Ray app on SageMaker, and
gpubox's jobs path (`gpubox invoke --job`) is EKS + S3 only. So the answer for SageMaker would be async inference,
which is a new deploy mode and therefore the human's call. Rather than put that to them from theory, I ran one paid
leg to get the number (~$8 of p4d, 18 min 30 s):

```
MEASURED parse deploy {"seconds": 719.4, "instance": "ml.p4d.24xlarge"}
MEASURED parse invoke {"seconds": 4.4, "sent": 7625}
MEASURED parse answer {"markdown_chars": 374, "has_boxes": true}
```

**4.4 seconds for a page, against a 60-second ceiling.** The common case is nowhere near the edge. So there is no
case for a new deploy mode today, and the question closes without reaching the human. What scales is the answer's
length rather than the image. The app caps at 4096 new tokens, and the model's own ceiling is 8744. A dense page
whose Markdown runs to thousands of tokens can still pass 60 seconds. The README now carries the number, the
extrapolation, and the fact that I measured 4.4 s on a p4d. That is the best case, because `plan` left to choose
picks the cheapest GPU that fits. `reap --verify` found nothing at all afterwards.

This run also exercised the `t2.measured()` calls I added this morning, after a *passing* run left me with no numbers
to record. They work. The three lines above are what the next person reads instead of a second deploy.

## 2026-11-22 — The front page never mentioned the opt-in two of our examples need

I read `README.md` as the front door. The model bullet says `init` and `plan` refuse "a missing head, an unknown
pooling, remote code", and the next sentence was "No model gets code of its own." A reader then believes that gpubox
cannot serve a repo which ships its own modelling code. Two examples in this repo are exactly such repos,
and `--trust-remote-code` is a documented, tested flag. The front page simply never said so.

It is also a security statement, not only a capability one. The README has a "Security at a glance" list that
did not include it. Both lists now do:

- the capability bullet says four things. The opt-in is you deciding to run that repo's Python in your account, in
  the deployment's own container (network isolated by default). vLLM and TEI never run it, because they stage no
  `.py` and serve the architecture with their own implementation. The opt-in therefore serves the model on a Ray
  app. And a repo whose `config.json` names its own config class can only run that way (today's measurement).
- "Security at a glance" gains one line: a model repo's own Python runs only when you pass `--trust-remote-code`, and
  then it runs in your account.
- "No model gets code of its own" now says what it always meant: gpubox itself holds no code for any particular model.

`gpubox forget` is in `--help` and not in the README, which is fine. That section shows the typical flow rather than
every command, and `gpubox help` lists them all.

## 2026-11-22 — `plan --dir` could plan a different deployment

The worst find of the first-day pass, and the only one that is not text. `gpubox plan --dir <a path that isn't
there>` planned the index's **only** deployment instead of a refusal. It named the path it was given nowhere
except inside that other app's file paths. The same holds for a directory that exists without a `gpubox.toml`. Every
read-only command resolves `--dir` the same way. So a typo produces a plan, a consent card and a deploy for an app
nobody asked for. An agent that passes `--dir` from a variable that came out empty does the same.

`resolve_deployment` implements the contract in interfaces section 1: "-d, then `gpubox.toml` in `--dir` or the cwd,
then (read-only only) the only deployment." That last step is for a **bare** command run inside a project. It was
never meant to answer a question where the person named a location. Now gpubox refuses a named `--dir` with no app.
It tells the two cases apart ("the folder … isn't there" against "… has no `gpubox.toml`"), and both offer
`gpubox init --dir` or `-d <id>`.

One subtlety the gate caught, and it was right. My first version refused even when the index was empty, which broke
a local test that asserts "no deployments yet" for `recommend` in an empty directory. With nothing in the index there
is no other deployment to confuse it with, and "no deployments yet; run gpubox init <model-id>" is the more useful
answer. So the directory refusal applies only when the index holds something. The test now pins all three: the
empty-index message, the bare-command guess, and the two named-directory refusals.

Also from the same pass: `init --on eks` without a context used to say only that it needs `--context` and `-n`. That
is no help to a reader who has no cluster yet. It now names both ways to get one. `kubectl config get-contexts` lists
the clusters they can already reach. `gpubox cluster create` makes a private one and prints its context.
It is one constant, so `train init --on eks` says it too.

## 2026-11-22 — `recommend` ranked types the account refuses, and the scare that wasn't a bug

I read the first-day path for a chat model. `init` quoted `ml.g6.xlarge` at $1.1267/h, and `plan` then chose
`ml.p4d.24xlarge` at **$25.2513/h** for a 0.6B model. That looks like a product-breaking cost surprise. So before
I filed anything I asked the product why. `plan --instance-type ml.g6.xlarge` answered `instance-not-allowed`, "this
account's gpubox stack leaves ml.g6.xlarge out of its AllowedInstanceTypes". This test account's stack allows only
the two types the tests use. So the picker chose the only allowed GPU type, and it was right. There is no defect
here, only my own environment. It is worth recording, because the alarming number was real and the conclusion from it
would have been wrong.

What survived is a real contradiction between two commands. `gpubox recommend` ranked `ml.g6.xlarge`,
`ml.g6.2xlarge` and `ml.g5.xlarge`, and called the first "the pick". This account refuses every one of them.
`recommend` makes no AWS call by design, so the rows are honest about `quota unknown`. But it never said the same
about the stack's `AllowedInstanceTypes`. Now the line under the header says it reads neither. It also says that
`plan` reads both, and that `plan` names the allowed types when it refuses one.
`skills/gpubox-deploy/references/deploy-details.md` adds the rule that matters for an agent: never set
`instance_type` from a row, because `plan` picks the cheapest allowed type that fits by itself. The test pins the
sentence and its position above the rows.

The skill pack then failed its own budget by 333 bytes. I tightened the new text by 105 bytes, and raised `PACK_MAX`
from 177 to 178 KiB with the reason in the file. Every earlier bump there is recorded the same way. The human has
already ruled that the cap is not a thing to protect by cutting content.

## 2026-11-22 — `plan` crashed on a profile it never needed, and I had dismissed the report

`gpubox plan` ended in `internal/internal-error: ProfileNotFound` with "report a bug with traceback ID". It happened
whenever the shell's `AWS_PROFILE` names a profile that the `AWS_CONFIG_FILE` in use does not define. A project-local
AWS config does that, and so does a stale export, and both are ordinary. Nothing about the plan needs that profile.
The crash came from `render._shape`. It builds a botocore session only to read a service's API shape out of
botocore's own bundled JSON for request validation, and botocore's **default** session resolves `AWS_PROFILE` while
it loads config.

The fix is one `bundled_data_session()` in `targets/aws_session.py`: `session_vars={"profile": (None, None, None,
None)}` and both file paths at `/dev/null`. `sagemaker/aws.py` `offered_in` already had those exact three lines
inline. Its docstring already named this hazard ("nor AWS_PROFILE, a profile that config doesn't hold raising
ProfileNotFound"). So the knowledge was in the repo, and the second call site simply never got it. Now there is one
helper and two callers. The regression test runs in a fresh process, because both call sites are cached. It sits
beside the sibling test that pins the same behaviour for the region list.

**How I found it is worth recording, because I had already dismissed it.** Earlier today I listed this crash as an
open finding. I tried three mismatched-profile plans, got clean `no-profile` preflight errors every time, and judged
it not reproducible. That was wrong. My repro defined the named profile in the config file I pointed at, so it
exercised the guarded path. The crash returned on the first by-hand run of the first-day flow, with the traceback that
names the line. The lesson is narrow and useful. A failed reproduction attempt disproves the trigger I guessed, not
the report.

That by-hand pass is three steps: run `init`, run `plan`, and read every sentence a user reads. It has now produced
four real defects in two sessions. They are this crash, the "SageMaker Ray image" header on every EKS app, the
`gpu-too-small` fix text that points at the wrong table, and the warning that advised `task = "chat"` for a repo vLLM
refuses. None of them is the kind a test asserts. The tests pin bytes and behaviour, and none of them judges whether
a sentence is true.

## 2026-11-22 — Three wrong sentences, found by reading my own generated code

Nothing here changes behaviour. All three are text a user reads, and I hit each one myself today rather than found
it by a search.

- **Every app `gpubox init` writes opened with "A Ray Serve app for the SageMaker Ray image."** It is wrong on every
  EKS app, and four of the examples in this repo are EKS apps that shipped that line. The line now reads "for
  gpubox's Ray image", which is true on both targets, in both templates and the nine example apps. The app's text is
  in the ConfigMap, so it hashes into the EKS manifests. The `ray` baseline digest moved, and `llm`, which carries no
  app bundle, did not. That is how a text-only change proves itself.
- **`gpu-too-small` said "select a bigger GPU or more of them in `[eks]` node_selector and gpus".** `node_selector`
  is an `[eks]` key and `gpus` is top-level, so the sentence sends you to edit the wrong table. It now says so.
- **The examples index explained the Nemotron trio's three endpoints as "a Ray app and a vLLM model need different
  AMIs".** That was true when written and stale by the afternoon. All three are Ray apps now, so the reason is simply
  that a `[models]` slot is never a Ray app.

A note on the method, because it is the only reason I found these. The first two came from a by-hand `gpubox init`
on the parse model, and from reading what it wrote. That is also how I found the warning that advised
`task = "chat"` for a repo vLLM refuses. Reading generated output as a user sees it finds a class of defect no test
asserts, because the tests pin the bytes rather than judge the sentence.

## 2026-11-22 — An image-edit example, from someone else's production run rather than from my own test account

`examples/eks-image-edit/`: a 20B image-edit diffusion model as the user's own Ray code (`task = "custom"`) over 4
GPUs of a p4d node on EKS. All of it comes from another session's real deployment. A film pipeline used it, and the
session took it down with clean receipts. So the example costs gpubox nothing to produce, and every number in it
comes from a deployment that served real work. They wrote the handover outside the repo. The commit and the house
layout are mine.

Two details make it worth shipping rather than a summary, because they are nearly impossible to guess. A
pipeline-level `device_map="balanced"` places whole components, so the 40.9 GB transformer lands on one 42.95 GB card
with ~2 GB for activations. accelerate's model-level `device_map="auto"` shards one model instead. And the
**transformer must load before the text encoder**, because `"auto"` maps against each GPU's *free* memory. Then comes
`pipe.vae.to("cuda:0")`, because a pipeline that holds a device-mapped component refuses to move.

**The example's walkthrough is the four refusals, in the order a user hits them**, because that is the honest story.
They are `task-refused` on image-to-image (deliberate, because `task = "custom"` is the supported path),
`gpu-too-small` at one GPU, `bad-config: unknown keys ['gpus'] in [eks]`, and `[scale] max` without `preset`. The
deploy itself then passed first try, smoke included, 27 minutes after approval. A config that works by magic would
have taught none of that.

**The example produced two product findings, and neither is fixed here.**

- The `gpu-too-small` fix text says "a bigger GPU or more of them in `[eks] node_selector` and `gpus`". But `gpus`
  is a top-level key, so a literal reading of the fix produces `bad-config: unknown keys ['gpus'] in [eks]`. That is
  a fix string nobody can follow, the same class as the `rates-unknown` loop fixed on 2026-11-19.
- A custom Ray app has no jobs path, so every call must finish inside the invoke timeout (~70 s). Their first real
  request died there: 30 steps on 3 images, `POST / CANCELLED 70902.3ms`. The measurements say why resolution is the
  wrong control. The pipeline puts each reference image into the denoising sequence, so 3 images at 16 steps took
  71.2 s while the same 3 at 10 steps took 47.7 s. A smaller input image changed nothing, because the pipeline
  resizes internally. For that reason the shipped default is 10 steps.

I made three changes to what they handed over, and the example names all three. The step default moves from 30 to 10,
which is their own recommendation. The validation errors move from `Reply({"error": ...}, 400)` to `ContractError`,
so a copied app answers in gpubox's own error envelope. And the redundant `transformers` pin is gone, because the
image already carries it. The site-specific `[eks] context` and `namespace` are placeholders. The real loader
(`config.load_app`) checked `gpubox.toml`, not my eye.

I also noticed one thing and did not fix it. `templates/apps/task/deployment.py.tmpl` always opens "A Ray Serve app
for the SageMaker Ray image", so every EKS app gets a docstring that names the wrong target.

## 2026-11-19 — GPU health was switched off on every EFA node, by a taint of ours and a toleration of theirs

The human asked me to debug a video generation problem with EFA, and the premise did not survive contact. The session
that runs the video work reports **no video failure at all**: staged weights, apply, pods scheduled, image pull,
serve-deploy, and an EFA smoke at `http_status 200`, `state serving`. What it had reported was one line on **node
health**, `failed to initialize DCGM: error connecting to nv-hostengine`. That is where the bug was.

**The defect, proven from the EKS API with no cluster of mine running.** The node monitoring agent reads GPU health
from DCGM. It is a client of an `nv-hostengine` that the add-on runs in a *second* DaemonSet, `dcgm-server`. In the
released v1.7.7 chart that DaemonSet's entire toleration list is one entry:

```yaml
tolerations:
  - key: nvidia.com/gpu
    operator: Exists
```

And a gpubox GPU node carries two taints. I read this off the live node group today:

```
gpubox-<deployment>  p4d.24xlarge  ACTIVE
  nvidia.com/gpu            NO_SCHEDULE
  gpubox/pool = gpu         NO_SCHEDULE      <- nothing in the add-on tolerates this
  addon: eks-node-monitoring-agent  v1.7.7-eksbuild.1  ACTIVE  configurationValues: null
```

So `dcgm-server` cannot land on any gpubox EFA node. The agent finds no host engine, and it reports
`AcceleratedHardwareReady=False` with reason `DCGMError`. The consequence is not a dead node, because `DCGMError`
has no repair action on a managed node group. The consequence is **silence**. Every XID error travels
driver → `nv-hostengine` → policy channel → agent → node condition. With no host engine, nothing reports a genuinely
dead GPU and nothing replaces it. The node keeps its pods and serves errors for as long as the job runs. On a
17-second image job that is nothing. On a multi-hour film or training run it is the failure you most want to catch.

The fix sits where CoreDNS's version of the same mistake is fixed, in `spec.ADDON_VALUES`. It is one line of
configuration values that tolerates everything, like the device plugins in `efa.py` and for the same reason: a new
pool taint must not switch GPU health off again. There is no `nodeSelector`. The chart's own affinity already
confines the pod to NVIDIA instance types and excludes `compute-type` `auto`. So this cannot put a second host engine
on an Auto Mode node, which carries the agent and its own engine in its AMI. A selector of ours would also be
narrower than the chart, and it would silence GPU health on a GPU node that is not gpubox's. The test asserts the
invariant rather than the literal: the pod must tolerate every taint `efa_pool.TAINTS` carries. It also shows the
chart default failing that assertion.

**I wrote this fix, threw it away, and recovered it, which is the part worth keeping.** Our own
`docs/spikes/eks-mng-node-repair-override.md` records `AcceleratedHardwareReady: True` on both p4d of an EFA node
group on 2026-11-18. The taints were already in the code then (the taint commit is 06:10, the disk fix 08:50). The
spike concludes that the first run's `DCGMError` came after the full disk. The chart says True is impossible there,
so on that reading I discarded my own fix. A **version split** explains it. A November cluster's agent had no
separate `dcgm-server` DaemonSet, so there was no pod for the taint to block. Today's cluster took v1.7.7 and is the
first of ours with one. The peer put the lesson better than I did: *a measurement from a different version of the
thing is not a measurement of your thing*. The November reading stays in the spike with that caveat added,
rather than a quiet correction.

**Limit, named in the code.** A cluster that installed the add-on before this fix keeps its old (empty)
configuration, because the deploy creates only the add-ons that are missing. The repair is one
`aws eks update-addon` by hand, and the command is in `docs/product-decisions.md`. A read of every present add-on's
configuration, plus an update of the ones that are not gpubox's, needs `eks:UpdateAddon` and a conflict policy that
keeps a user's own values. So that stays an upgrade rather than a change hidden here.

**Still unproven, and not this entry's claim:** no clip has ever run on a cluster made by `gpubox cluster create`.
The 1.73x pair (521.3 s against 903.1 s) comes from the older hand-patched cluster. The create path is proven as
far as deploy, EFA smoke and serving, and no further.

## 2026-11-19 — The retest: one trial succeeds now, and the price path had three holes

The same two trials again, with fresh agents and no hint of what had changed. **The own-code one now succeeds.** In
us-east-1 it ends holding a complete app, `$1.1267/h`, a `$0` idle story with the real ~25 min tail, an 882 s cold
start, the boto3 snippet for the user's internal tool, and three clear homework items. Both agents call the
credentials refusal "clear and correctly actionable" and "correctly chained". That is the wall both died on in the
morning. The new `calling.md` section came back as "the best part of the skill".

The LLM trial still could not name a price, and that was **my** bug. My own skill edit said "take the rate from
`gpubox recommend`". But recommend returned `rows: []` for every chat model and pointed at `gpubox plan`, which
needs the credentials the user does not have. That is a closed loop, on the flagship case. I fixed it at the root,
not in the text:

- **One constant did two jobs.** `RANKLESS` meant both "do not walk the other accelerator's types" and "produce no
  rows at all", and vLLM sat in both. I split it. `RANKLESS` keeps a vLLM deployment on GPU types. `UNRANKED` (an own
  image, SGLang) still gets nothing. The fit rule already handled `family="vllm"`, so the rows cost no new
  machinery: **Qwen3-0.6B -> ml.g6.xlarge $1.1267/h, Qwen3-32B -> ml.g7e.2xlarge $4.20/h**, with no AWS call.
  `plan`'s own document now carries the recommendation block it used to refuse, fit reason included ("fits (2.5 of
  21.6 GB of gpu memory at 0.90 utilization)").
- **A cap hid the GPU rows, not a filter.** `rank` returns four rows and sorts the hinted accelerator
  first, so a CPU-chosen app never showed a GPU row. The trial asked for a GPU and got four CPU types with no
  note. The last shown slot now holds a feasible row of the other class. Where that class cannot serve the engine
  its rows are infeasible, so vLLM is untouched.
- **`rates-unknown` was a loop.** Outside us-east-1 and us-west-2, recommend refused and told the reader to run
  `plan` once. That is the credential-gated command recommend exists to work without. It now prices from the
  reference region and says so, in the note and in every row's `price_source`. An estimate from the wrong region
  beats no number for someone who is deciding whether to set up an AWS account at all, as long as nothing hides
  which region it is.
- **`instance-not-offered` named no alternative**, while the command that lists them was down in that same region.
  It now names the cheapest few types of the same accelerator that the region does offer. It keeps the old wording
  where gpubox has no rates for the region, because then it knows neither.

Open, for the human to weigh rather than for me to continue: `doctor` exits 0 with `ok: false`. `config show`
prints `region: none` beside an app pinned to a region at the approve hand-off. `init`'s warnings have no relay
instruction in the core. And a trial suspected the static catalog is stale about `ml.g6` in eu-west-1, which only a
real AWS read can settle.

## 2026-11-19 — Two agents tried to use gpubox cold, and both gave up in the same place

I stopped before the prefill/decode spike. That spike cannot run until the feature exists, and one p4d
already serves 17,372 output tok/s at 512 concurrent, so nobody meets that wall. What nobody had tested is the
path every user walks on day one: the skill a coding agent reads.

So two agents read **only** `skills/gpubox-deploy/`, with no source, no docs, no tests and **no AWS credentials**.
I asked one to serve an LLM. I gave the other the vague "run my image-scoring script, it needs a GPU". Both reached a
working `gpubox.toml` in about four commands. Both then stopped for good at the same message:

> `no usable AWS credentials` -- fix: refresh the AWS credentials (sign in to the profile again, or fix its
> credential_process), or run `gpubox config set aws.profile <profile>` with a profile that has them

Both halves of that are useless to someone with an empty `~/.aws`. There is nothing to refresh and no profile to
name. Four commands print it. And `gpubox bootstrap print`, the one artefact built for the admin who could clear the
block, refuses without the credentials they are missing. One verdict was blunt: *"a genuine first-timer gives up"*.

**I verified every top finding myself before I changed anything**, and three were worse than the report said:

- `init` silently recorded **no region** at all when it could resolve none. The next command refused `no-region`,
  which reads as that command's bug. (Confirmed: `grep region gpubox.toml` -> nothing.)
- `recommend` returns `rows: []` for a chat model. So with no account there was no route to a price at all,
  while `engines.md` sent the agent there for exactly that.
- The skill told agents to quote **about 15 min** of idle billing. The measured tail in gpubox's own code is
  `to_zero_instances_s` **1644 s on CPU and 1523 s on GPU** -- 25-27 min, because billing ends when the instance
  goes, not the copy. Every price the skill told an agent to quote was **~40% low**.

**What changed (e33e35eb).** In the code: `init` now warns `no-region` and `blank-cpu`, because it had placed own
code on a CPU after the user asked for a GPU. The credentials fix names `aws configure sso` / `aws configure` and the
account's three parts in order. The region fix leads with `--region`, the half an agent may run. And a usage error's
fix no longer points at the help page that listed the option it just refused. In the skill: nine fixes. The largest
is that the skill now reads the idle tail instead of carrying a number. There is also a new section for the thing the
second user literally asked for: how another service calls the endpoint, with the `invoke_endpoint` call and the IAM
statement.

**The caps moved, with the trials as the reason**: `CORE_MAX` 13 -> 14 KiB, `PACK_MAX` 172 -> 177 KiB. The detail
went to references, which a reader opens on demand. What grew is the procedure in the core.

Four tests failed on the way, all mine. Two of them were the pins that keep the idle-tail wording in one
voice. They did their job. What they pin now is that the skill sends the agent to read the number rather than
remember one.

Next: the same two trials again, against the fixed skill, to see how far a first-time user gets now.

## 2026-11-19 — Spike N: the log group did not come back, and the leak was in the sweep instead

**No return in half an hour.** Spike N reproduced the case that failed `test_t2_apply_paths[ray]`. A TEI container
pointed at a model directory that does not exist, so its start failed after it wrote its lines. The inference
component went in 30.7 s and the endpoint in 15.4 s. Then the spike deleted the log group and watched it every 10 s
for 1800 s. Zero returns (`docs/spikes/logs/n-recheck.json`). It cost $0.06 and 45 minutes, and it bought the right
to *not* widen a constant. There is no measured number to widen `LOG_QUIET_S` to, and a return can land after the
sweep, which no finite window fixes.

**The real leak was somewhere else, and the spike is how I found it.** I watched the account while the spike ran. Two
empty inference-component log groups were standing there, one since **31 October**, while every `reap --verify` said
`"left": []`. The session sweep claimed a `gpubox-` group only while its endpoint or component still existed. So a
group CloudWatch re-made after a `down` belonged to nobody. The sweep now asks AWS whether the deployment is there,
and it takes an orphan over an hour old. The verify after the spike found and deleted both. It left every other
person's `/aws/sagemaker/Endpoints/...` group in that shared account alone, which is the part that had to be right.

**So the fix is the contract, and it is one assertion wide.** `down` keeps its window. It already tells the person
that a listed group may be one SageMaker made again. The sweep removes a late one. And the T2 now tolerates exactly
one thing: a standing log group that this `down` reported deleted. It tolerates nothing else.

A process note worth keeping. Before the earlier commit I ran `pytest tests/unit tests/integration/local` instead of
`make test`, which skipped the tooling suite. That suite then caught two Makefile-shape tests my
`TMPDIR` prerequisite had broken. `make test` is the gate. A hand-picked subset is not.

## 2026-11-19 — The stream-batching spike is not worth buying, and the reason is a metric gpubox was missing

I was one command from a new cluster, to A/B the 50 ms chunk-coalescing window against 10 ms. The
numbers gpubox had already recorded ended that plan. At `gpus = 1` on a p4d A100, the **Ray path's TTFT p50 is
106-108 ms against the direct vLLM server's 136-152 ms**. If the window sat in the first token's path, the Ray column
would be worse rather than 30 ms better. So the TTFT win I was going to pay for does not exist. `itl_p50_ms` is
13.2 ms against 13.4, which is the same number, as theory predicts. Coalescing changes *when* text arrives, not how
long it takes.

**That left smoothness, which gpubox could not measure, and that is the real finding.** `itl_p50_ms` is each call's
*average* pause between pieces of text. So four pieces that arrive together after 50 ms of silence leave it
unchanged. The benchmark's own headline latency number is blind to the thing a person actually notices.

So the money goes to the next spike, and the metric gets a fix: **`itl_gap_p95_ms`**. It is the median over a step's
answered calls of each call's 95th-percentile pause between two pieces of text. The bench client keeps one list of
gaps per call. `summary` aggregates that list. The run table prints `gap p95`. The skill tells the agent how to read
it: a gap p95 near the window size is bursty delivery, and one near the ITL p50 is smooth. A run recorded before this
says nothing about gaps rather than prints `n/a`. The field stays out of `dependentRequired`, so older runs still
validate. The product reads `xtarget.json` and `serve-haproxy.json`, not only me.

The 50 ms default stays until that number shows a real problem on a real deployment. The A/B is cheap to settle
whenever someone asks about stutter. To buy it with a metric that could not see the effect would have produced
"ITL unchanged", and an answer worth nothing. The ml-review wiki is what gave me the rule I had
broken, "ITL/TBT is for stutter detection, always report percentiles". A read of my own client confirmed it.

## 2026-11-19 — The three refused tests passed on the relaunch, so the GPU evidence is complete

**3 passed in 1:08:57**, with a clean sweep (`"left": []`): `test_t2_sglang`'s video leg (26 min, Wan2.2 jobs over 8
GPUs), its image leg (22 min, replicas that fill the node) and `test_t2_vllm_tp` (21 min, a 14B model at tensor
parallel 2). Nothing re-pinned, so none of their measured numbers moved.

That closes the chain. Every GPU test gpubox has now passes on Ray 1.5.9 and vLLM v2.8 (0.33.0): **17 of 17**,
which counts the 14 from the chain itself. The one test the two bumps have not run is
`test_t2_vllm_layout`. I deselected it on purpose, because it re-measures pinned layout evidence rather than proves
an image.

The relaunch also closes the loop on the launch mistake. The same three tests that refused in the chain passed
with `TMPDIR` on disk and no other change. That proves the refusal was the environment and not the
engines.

## 2026-11-19 — The GPU chain landed: 14 passed, and the only two failures were my launch

**14 passed, 2 failed, 1 skipped in 6:51:15**, and the verify sweep left nothing (`"left": []`). Only the lease-free
weight caches stay, by design, for the end-of-testing sweep. Both engine bumps, Ray 1.5.9 and vLLM v2.8 (0.33.0),
are now proven on the GPU paths as well as every CPU one.

What the money bought, longest first. `test_t2_fill_node` took 112 min: 8 copies, one per A100, with idle off and
on, the release to 0, the wake, stop, start and an update in place. `test_t2_vllm` took 78 min and covered every LLM
route, including the stream. Then `test_t2_sglang_speed` 57 min, `test_t2_bench_llm` 34 min, and `test_t2_mig`
27 min for two models on MIG partitions. The UI's image and video jobs took 17 min each, `test_t2_tei` on GPU
17 min, `test_t2_ray_cuda` 14 min, and `test_t2_train_nodes` 13 min for two p4d over EFA. `test_t2_sglang_gpu` took
12 min, `test_t2_train_gpu` 11 min, and both GPU `plan_engines` cases half a minute each.

**The two failures are one cause, and it is mine.** `test_t2_sglang`'s video leg (5.2 GB) and `test_t2_vllm_tp`
(4.2 GB) both refused to stage onto this devbox's tmpfs `/tmp`, because I launched the chain by hand without
`TMPDIR`. They cost nothing, because the refusal comes before any AWS call. The skip is the SGLang **image** leg,
which runs only after the video leg passes. The fix is in the previous entry: the make target owns `TMPDIR` now.

I relaunched exactly those three with `TMPDIR` on disk, and appended to the same coverage data. I checked the fix
against the harness's own `scratch_refusal` first (None at a 5.2 GB need, 484 GB free), rather than paid to find
out. `test_t2_bench_llm` and the TEI GPU test re-pinned their measured numbers, which is the usual run-to-run
drift: deploy 805 -> 873 s, 72.1 -> 72.0 tok/s, ITL 13.3 -> 13.4 ms.

One attribution I had wrong mid-run. The `z-image-turbo` endpoint I saw at 10:58 was the **UI image job**, not the
SGLang image leg, which never ran.

## 2026-11-19 — A paid test lost to my own launch, so the make target now owns TMPDIR

The GPU chain's first failure is mine, not the product's. `test_t2_sglang`'s video leg refused before any AWS call:

> the staging directory .../home/.gpubox/staging is on tmpfs (memory): staging writes up to 5.2 GB there at once;
> set TMPDIR (pytest's basetemp, which holds the test's HOME) to a disk path

That refusal is `scratch_refusal` working exactly as built. This devbox's `/tmp` is 62 GB of RAM, and a 5.2 GB
file staged into memory is not a thing to discover halfway through. `docs/verification.md` warned about it **twice**, and I
launched the chain by hand anyway.

**So the target owns it now, and not the person who launches it.** `AWS_TMP := $(CURDIR)/.integration/tmp`, `TMPDIR=`
on the `AWS` command, and the directory as an **order-only** prerequisite of `test-aws` and `coverage`. It is
order-only because `tests/unit/test_offline_tier.py` pins that `test-aws`'s recipe is exactly the one verified
command. So no step can ever run the suite without the sweep after it. That guard caught both halves of this change:
the docs quote the recipe verbatim, and the recipe shape is pinned. That is the test doing its job on its author.

**The hand-launch checklist in `docs/verification.md` now names `TMPDIR` too**, beside the coverage contexts. The two
earlier warnings sat in the places you read *while* you write a test, not in the place you read *before you pay for*
a run.

**One real finding from a read of my own tool.** The tool wrote the failure to `outcomes.ndjson` twice. Under xdist
the controller re-fires every worker's report (`dsession.worker_testreport` sets `report.node` on it), so the worker
and the controller each wrote a line. `writes_line` now keeps the worker's copy and drops the re-fire. The one
exception is the report a controller synthesizes for a worker that **died** (`when == "???"`). No worker could have
written that one, and it is the failure most worth seeing while a long run goes.

The rest of the chain is healthy. `test_t2_fill_node` passed, `test_t2_vllm` passed, and the SGLang **image** leg is
running for real right now (Z-Image-Turbo, endpoint since 10:58). The refusal is per staged file size, not per test,
so it affects only the big-staging tests. Those get a short relaunch with `TMPDIR` set once this chain ends.

## 2026-11-19 — The GPU chain runs on, and the stream-batching spike is not part of it

The human answered the cost stop: **let the run finish, and test cost stays pre-approved at the real figure too**. So
the ~$167 a p4d chain really costs is not a reason to stop one. It is a reason to quote the cost table's own rows
rather than a remembered number when I scope the next run.

The run is healthy at 1h13m. `test_t2_fill_node`'s endpoint has been `InService` since 07:44.
`.integration/outcomes.ndjson` does not exist, which is the hook saying no phase has failed. The log is still
0 bytes, because Python block-buffers into a redirect. Next time: `PYTHONUNBUFFERED=1`.

**One correction to my own plan.** I had the stream-batching spike down for "the same GPU window". It cannot be.
`stream_batching_interval_ms` belongs to Ray Serve LLM, and the `build_openai_app` path on EKS reads it. gpubox's
SageMaker LLM runs vLLM's own OpenAI server, which never sees it. The spike is a held-EKS-cluster job: one `LLM_ENV`
entry at 10 ms, and `gpubox benchmark` against the 50 ms default. It waits for a cluster, not for this chain. I can
prepare nothing ahead either, because the change is one dict entry. There is no code to write before the measurement
chooses the value.

Next: read `outcomes.ndjson` as the chain goes, `reap --verify` when it ends, then the stream-batching spike, the
log-group spike on a held endpoint, and the PD spike on the EFA pool.

## 2026-11-19 — The CPU T2 run landed: both engine bumps hold, and the shell leaked into three tests

**99 passed, 3 failed, 2 errors, 2 skipped in 6:39:03.** None of the five non-passes is a Ray or vLLM regression, so
the Ray 1.5.2 -> 1.5.9 and vLLM v2.7 -> v2.8 (0.33.0) bumps are proven on every CPU path.

**Three of the five were one cause: the operator's shell.** This devbox exports `AWS_REGION=us-west-2`.
`test_t2_keep_warm`'s pair assert that `GPUBOX_AWS_REGION` and `AWS_REGION` agree, and
`test_t2_cli_text`'s bootstrap text names the region it prints. `tests/conftest.py` already popped the shell's
`AWS_PROFILE` and `AWS_DEFAULT_PROFILE`, because "the person's own profile is never a test's". The region is the same
case and now gets the same treatment. The conftest sets it from `GPUBOX_AWS_REGION` when one is configured. That also
generalises what `make test-sglang-gpu` already did by hand for its own run. I verified it: I forced
`AWS_REGION=us-west-2` on the command line and watched it resolve to the test region anyway.

**The fourth is the refresh `docs/verification.md` predicts.** `test_t2_p6_session_policy`'s record moves when the plans
lengthen, and the instance pin lengthened it on 2026-11-17. It took a documented `GPUBOX_SPIKE_RECORD=1` rerun, $0.

**The fifth is real and narrow, and it will not get a guessed constant.** An inference-component log group was
standing when `test_t2_apply_paths[ray]` looked, after a deliberately failed start. `down` already handles this
race. `recheck_log_groups` polls the groups it deleted every 15 s and deletes any that CloudWatch returns, until
60 s of quiet or a 300 s deadline. Its receipt said `leftovers == []`, so `down` believed it was clean. The group
returned **after** the quiet window, and the test looks straight away. It holds no data and bills nothing. To widen
`LOG_QUIET_S` by feel is exactly the blind-rerun habit to avoid, so this gets a held-endpoint spike.

The sweep found nothing left (`no test-* resources left`, exit 0), which is the fixed reaper reporting a clean sweep
as clean. And **the selector archive is reseeded**, from 2026-11-13's commit to today's. The selector now answers "no
T2 is related" for an unchanged tree, which is the whole reason I restarted the run instrumented.

## 2026-11-19 — Prefill/decode disaggregation: public API, and one assumption of mine was wrong

I read the pinned `ray-llm` image for PD disaggregation the same way as for the routers, and expected the same
answer. I got the opposite result. `ray.serve.llm` exports `build_pd_openai_app`. It takes a `prefill_config` and a
`decode_config` of one `model_id`, and both need `kv_transfer_config`. A registry picks the connector **by name**
(`NixlConnector`, `LMCacheConnectorV1`, `MoRIIOConnector`, multi) rather than by a class path.
The image installs `nixl`. So there is no private path anywhere.

And the thing I was about to ask the human about is not true. I assumed PD would force two always-on GPU pools
and break the scale-to-zero promise. Ray supports a **colocated** prefill+decode pair on one node. It moves
decode's `NIXL_SIDE_CHANNEL_PORT_BASE` to 22000, off prefill's 20000, exactly so a colocated pair does not collide.
The builder also sets no replica floor. That is a good thing to find before I spend the human's attention on it.

What is left is operational and needs hardware, not reasoning. Does a PD app return from zero reliably, when a
decode replica must find its prefill peer over the side channel? And should that channel use EFA, whose pool is
already built, or TCP? One held-cluster spike settles both.

## 2026-11-19 — Looked at the EKS routers before building them, and did not build them

Ray 2.58+ ships `PrefixCacheAffinityRouter` and `KVAwareRouter`. So the EKS path looked like it had a free
equivalent of the SageMaker routing I had just shipped. I read the pinned `ray-llm` image. The routers are real. The
ingress builder turns pre-routing tokenization on for the KV one. A **class path** in
`deployment_config.request_router_config` chooses a router. And **neither router is publicly exported**.
`ray.serve.llm` exports `LLMConfig`, `LLMRouter`, `LLMServer` and the app builders, and no router at all.

To take it today means I write `ray.llm._internal.serve.routing_policies...` into generated YAML a person keeps, on
an image gpubox bumps often. It would break after a deploy, not at plan. So `[scale] routing` stays SageMaker-only
and the EKS refusal stands, with a re-check at each engine bump. That is the same shape the human chose for the
arm64 Ray image.

The same read gave me something better and public. `ray.serve.llm` exports **`build_pd_openai_app`** in the
pinned image. That is prefill/decode disaggregation. AWS's own HyperPod guidance measures it at 22-66% better
per-token latency, because it takes the compute-bound prefill off the memory-bound decode. There is no private path.
That is a plan of its own, not a flag.

## 2026-11-19 — The outcomes hook logged skips, and the kv-aware risk turned out bounded

The hook from the previous entry guarded on `not report.passed`. A **skip** is also not a passed report. So an
offline run of `tests/integration/aws` logged every gated-off test (`set GPUBOX_T2=1`) instead of nothing. I found it
by reading the file and seeing four skips from my own `make test`. That also made me think for a moment that the live
AWS run had taken the hook. It had not, because its workers import the conftest at startup. The guard is now
`if not report.failed`, which is the right test anyway. An error in setup or teardown is a *failed* report whose
`when` names the phase. So one condition covers failures and errors, and excludes skips. A unit test pins the guard,
and a run of the offline aws and spike suites (251 passed, 2 skipped) now writes no file at all.

Separately, the kv-aware `model`-field risk is smaller than the sentence suggested. vLLM 0.33.0 declares
`model: str | None = None` on its `ChatCompletionRequest`, so **a request may leave the field out** and vLLM resolves
to the served model. gpubox needs that field for exactly one shape. `snippets._model()` returns `contract.models[0]`
for a `[models]` deployment, which is how a caller picks among several models on one endpoint. Otherwise it returns
the deployment's own name. So if AWS's rule is literal, an ordinary single-model deployment simply leaves `model`
out. What stays in genuine conflict is `[models]` with `kv-aware`. There the field is load-bearing and cannot equal
`SM_VLLM_MODEL`. It is a refusal or a warning, and the same one measurement decides which.

## 2026-11-19 — A long run you cannot read is a run you cannot act on

Two reproducible early errors in the CPU T2 suite have now survived two launches, and I could read neither.
pytest-xdist hands a worker's output to the controller only at the end, and the suite takes most of a day. So
the worker writes them itself. Every non-passing phase goes to `.integration/outcomes.ndjson` as it happens
(`testenv.outcomes_path`, `pytest_runtest_logreport`). Each line is one JSON object of node id, phase, outcome and
the **tail** of pytest's long repr. It takes the tail, because that holds the exception that stopped the test, while
the head is the fixture chain. It is one `os.write` to an `O_APPEND` handle, so three workers interleave whole lines.
`suppress(OSError)` wraps it, because observability must never be what fails a paid run.

It helps the next run, not the one in flight, whose workers imported the conftest at startup.

I also corrected two of my own claims, and measured both today:

- The emptied S3 bucket did **not** cause those two errors. The bucket holds its objects again, and the errors recur
  at the same points.
- `KV_AWARE` missing from the pinned botocore enum is **not** a blocker on kv-aware routing. botocore validates
  types and member names, not enum membership, so a `RoutingConfig` with `KV_AWARE` passes `render.validate()` and
  would reach the service. kv-aware's one real open question stays its `model`-field rule.

## 2026-11-19 — Stopped a 20-hour paid run at 7 of 106, to pay for the suite once instead of twice

I launched the CPU T2 run for the Ray bump by hand, with a bare `pytest -m 'aws and not aws_gpu'`. That records no
per-test coverage contexts. So it would have proved the bump and left **nothing for the next change**. The archive
the T2 selector narrows from (`.scratch/archive/t2-selection/`) is from 2026-11-13. Only a real aws run can
reseed it, and a reseed needs a full one. To finish uninstrumented meant another payment for the whole suite later.

I stopped it at 7 of 106 after 1h19m. The sweep was clean (`left: []`, 33 resources deleted, 4 weight-cache prefixes
kept by design). Then I relaunched under the Makefile's instrumented form, so the same money also reseeds the
archive. It is written into `docs/verification.md` beside the reseed procedure, because the trap is invisible. A bare run
looks identical while it runs.

I merged prefix-aware and the reaper fix to main first, on purpose. The long run's own verify sweep then uses the
fixed reaper rather than the one that printed `VERIFY FAILED` over a successful sweep.

One race worth knowing. The sweep straight after a `TERM` refused, because a dying worker still held
`stack-users.lock`. It was free a minute later. The retry is the answer, not code.

## 2026-11-19 — The reaper read a status snapshot, and the snapshot raced it

Two delete refusals each cost a whole verify sweep on 2026-11-18, on one gliner endpoint and its inference component.
Both came from trust in a status read instead of the refusal itself:

- **`DELETE_IN_PROGRESS`.** AWS had accepted the IC's delete and the resource was going. The loop re-issued the
  delete every 15 s anyway. AWS refused it every time, the loop spent its whole 15-minute deadline that way, and then
  it reported a resource that was deleting correctly as left behind. It now stops the re-issue and polls the resource
  out. It records no `delete_error`, because there is no error. The thing is going.
- **"Cannot delete endpoint with inference component associated."** `reap_sequence` had put the IC *after* the
  endpoint, because `_stuck_ics` saw it `Creating`. That is `ENDPOINT_FIRST`, whose premise is that the endpoint's
  delete takes a Creating IC with it. By the time the endpoint's delete ran, the IC had reached `InService`. So
  SageMaker refused the endpoint, and neither went. The endpoint's refusal now deletes that endpoint's ICs itself,
  and it lets its own retry through.

Both answers come from the message (`refusal()`, a pure function over the two measured strings) rather than from
another snapshot, because a snapshot is exactly what raced. `ics_of` matches the ICs by deployment, which is how
the tagging index names an endpoint and its components. Each one stays in the sweep's list. So the sweep still
checks that it is gone, and still reports it if it is not.

The cost of this mistake is not a slow sweep. It is a `VERIFY FAILED` on a successful run, which teaches the
reader to discount the one signal that says a real-AWS run left something behind.

## 2026-11-19 — prefix-aware routing, built in a worktree so the live T2 run stayed untouched

`[scale] routing` now takes **`prefix-aware`** beside `least-outstanding` and `random`. Requests that start with the
same text go to the copy that already holds that text in its KV cache.

Two local facts decided what to build. I read them from the pinned botocore's own service model rather than from a
blog. It knows `PREFIX_AWARE` and `PrefixAwareRoutingConfig` (`PrefixLength` 1024-65536, `ConcurrencyThreshold`
1-1024). And it **does not yet list `KV_AWARE`**. So prefix-aware is the one whose shape the SDK describes, and the
one that ships.

Corrected the same day. That absence is **not** a blocker on kv-aware, which is what this entry first claimed.
botocore validates types and member names, not enum membership. So `KV_AWARE` passes `render.validate()` and would
reach the service. kv-aware's one real open question stays its `model`-field rule.

No new `gpubox.toml` keys. `PrefixLength` is fixed at AWS's own documented 4096. `ConcurrencyThreshold` comes
from the copy's in-flight target, at the same 1.5x headroom Ray's `max_ongoing_requests` already takes over that
target. So overflow begins above the concurrency that autoscaling holds a copy at, and not at it. At it, the
endpoint would drop affinity at the normal operating point and the strategy would do nothing.

`routing-needs-two-copies` warns when max copies is 1, which is the default. SageMaker does not refuse the endpoint
below two copies. It simply sends everything to the one copy. So this is a warning and never a refusal. It reads the
rendered requests the way `release_warning` does, so `plan_warnings` needed no new argument.

I built it in `.worktrees/routing`, because the CPU T2 run for the Ray bump was still in flight in the main checkout,
and those tests call the installed CLI. An edit to `src/` under them would have changed behaviour mid-run. One thing
is worth recording for next time. A fresh worktree has no `infra/node_modules`, and without it the cluster-synth test
fails for an environmental reason: the synth installs into its cache instead of a reuse of the repo's packages, so
the "leaves nothing behind" assertion sees the cache dir. `npm ci --ignore-scripts` in `infra/` and `frontend/` fixes
both that and the eslint step.

## 2026-11-18 — KV-aware routing: one sentence in the docs decides the design

I read the requirements from AWS's own page before I built anything. Everything is met or cheap: the 0.33.0 pin
above, prefix caching on by default, the gpu-4-1 AMI gpubox already writes, `SM_VLLM_KV_EVENTS_CONFIG` on the model,
and `RoutingStrategy: KV_AWARE` on the variant. One sentence is the exception: **"If you set the `model` field, it
must match the value of `SM_VLLM_MODEL`."**

gpubox sets `SM_VLLM_MODEL` to `/opt/ml/model`, and `SM_VLLM_SERVED_MODEL_NAME` to `[deployment, model]`, so a caller
can send either friendly name. And **every snippet gpubox generates sends `{"model": "<deployment>"}`**. Read
literally, that makes every client gpubox hands the person fail with `ModelError` under `kv-aware`. It may not be
literal, because vLLM accepts any `served_model_name`, and this is a blog rather than the API reference. So nothing
is built on it. One measurement settles it: a two-copy endpoint invoked with `model` absent, with `model` = the
deployment, and with `model` = `/opt/ml/model`.

Two more facts are worth keeping. Routing is active only with two instances or two IC copies. With fewer, AWS does
**not** reject the endpoint, and every request simply goes to the one copy. So this is a plan warning and never a
refusal, which matters because gpubox scales to zero by default. And the ZMQ ports in the events config are
instance-internal. They are a bind inside the container with nothing published, which is the shape the exposure rule
already allows.

`prefix-aware` needs no container change and no payload change, so it lands first either way.

## 2026-11-18 — The vLLM bump was two lines; what it found was not

I took `server-sagemaker-cuda-v2.7` to **v2.8** (vLLM **0.31.1 -> 0.33.0**), the floor SageMaker's KV-aware routing
needs. The bump itself is small. It is the same AMI, so no CUDA or Ubuntu jump comes with it, and the `cc` stays as
it is. But I measured that rather than inherited it. `cuobjdump --list-elf` on the compiled `_C` extension of both
images gives the same `sm_75 sm_80 sm_89 sm_90 sm_90a sm_100 sm_120`, with 8.6 on the sm_80 cubin and 10.3 on the
sm_100 one.

The bump produced three gaps, and each one is visible only because the pin moved:

- **A credential could enter under a prefix.** v2.8 exports `SM_VLLM_HF_TOKEN` as `HF_TOKEN` and `SM_VLLM_API_KEY`
  as `VLLM_API_KEY`, to keep the value off a command line `ps` shows. The refusal covered the bare names only. So the
  same credential could reach a container under a name it did not match. gpubox now refuses it under any prefix.
- **The probe's env gate could never pass again.** There is one table against each image, and three images of three
  vLLM versions. The read-but-unreviewed refusal stays per image, which is the gate. The reviewed-but-unread one is
  taken once, after all three.
- **A moved file read as an empty file.** vLLM's frontend args are in `entrypoints/common/cli_args.py` since 0.33.0.
  The probe knew the two older paths, found neither, and wrote a contract that **misses 22 flags the image really
  takes** (`--api-key`, `--chat-template`, `--allowed-origins`, `--api-server-count`). Every flag the unit test
  pinned came from the other file, so the suite stayed green on it. Each entry now lists every path. gpubox refuses a
  file at none of them, and the test pins one flag per file. 317 -> 323 flags, nothing removed, `kv-events-config`
  among them.

Also: the interrupted run left the account dirty, and the reaper needed two passes. **SageMaker refuses
`DeleteEndpoint` while an inference component is attached**, which is the opposite of what the reaper assumed for a
stuck IC. So its first sweep deleted neither. A second sweep and a direct read found no gpubox endpoints, inference
components, configs or models left.

Next: the CPU T2s are running for the Ray 1.5.9 bump. That bump is committed, in `f53a0c30`, under a message that
names only the research it was written beside. Then comes one GPU run that covers `ray-cuda` and vLLM 0.33.0
together, and then `kv-aware` as a `[scale] routing` value. Backlog: the reaper should wait for a
`DELETE_IN_PROGRESS` IC instead of a report that it is left.

## 2026-11-18 — The node group came up perfectly and the deploy still failed: 20 GiB of disk

The shape was right, and the hardware said so: both nodes `Ready`, **`NetworkingReady: True` with reason
`NetworkingIsReady`**, `nvidia.com/gpu` 8, `vpc.amazonaws.com/efa` 4, and both in `us-east-1b`. The plan read the
capacity reservation off the cluster's own NodeClass and named it. The apply wrote both resources and waited
2 min 41 s, so the pods bound one per node immediately. Then it failed, and the human saw it before I did.

```
ephemeral-storage: 20893676Ki          # 20 GiB
DiskPressure       True  KubeletHasDiskPressure
```

**My launch template declared no root volume and no local storage**, so the node took the AMI default of 20 GiB. The
engine image alone does not fit. That was the `ErrImagePull` I had dismissed as a registry hiccup an hour
earlier. And the 144 GiB weights copy had nowhere to go. Auto Mode hid this completely. Bottlerocket RAIDs the
p4d's 8 x 1 TB NVMe and puts containerd and the kubelet on it by itself, so every earlier run had about 8 TB and
nobody asked. The moment gpubox owns the launch template, that becomes gpubox's job.

The fix is two fields, and I measured both rather than guessed:

- `BlockDeviceMappings`: a gp3 root of `100 GiB + 1.15 x the model`, encrypted, at **1000 MiB/s** instead of gp3's
  125 MiB/s default. The weights copy is the one thing a deploy waits for, and that turns a 144 GiB copy from about
  20 minutes into 3.
- `UserData`: the `NodeConfig` that nodeadm merges with the one EKS appends. It asks for
  `instance.localStorage.strategy: RAID0`. On a type with NVMe, which is every EFA GPU type today, containerd, the
  kubelet and so every emptyDir land on the instance store at about 30 GB/s. On a type without NVMe, the root volume
  above carries them.

**A second condition, which needed nothing in the end.** Both nodes also reported
`AcceleratedHardwareReady: False` with reason `DCGMError` ("could not connect to the DCGM host process"). That looked
like the same 30-minute-timer trap in a new costume. It is not, and the docs are explicit. On **managed node groups**
the repair action for every `DCGM[...]` reason is **None**. *Auto Mode replaces the node after 10 minutes*,
because it matches on the condition status alone and ignores the reason. So the node group needs no new override.
This is a second, independent reason the node group beats Auto Mode for this workload. I had drafted an override
before I read that table, and it would have been dead code.

The lesson cost about 40 minutes of two p4d nodes, and a 17-minute restage, because `down` released the staged
weights. The node group's own numbers stand: 2 min 41 s to ACTIVE, nothing unhealthy, and the devices advertised.


## 2026-11-18 — The 2-node run never started: the region is out of Elastic IPs

`gpubox cluster create` rolled its stack back 30 seconds in. The real reason is in the stack events of the deleted
stack. Those stay readable for 90 days through the stack ID, which is how I got them after the frame had already
deleted the stack:

```
NetworkVpcPublicSubnet1EIP  CREATE_FAILED  The maximum number of addresses has been reached.
```

us-east-1 allows 5 Elastic IPs, and something holds all 5: **three by another team's `InfraStack-Dev-us-east-1`**,
and two by the gpubox cluster from yesterday's spike session. A gpubox cluster takes three, one NAT gateway per AZ.
So nobody can make a new test cluster. A delete of ours would free only two, so that alone does not clear the block
either. None of this touches the node group code.

Two facts from the same look are worth keeping:

- **The shared p4d reservation is `targeted`**, with 9 of 29 free in us-east-1b. A targeted reservation serves only
  a request that names it. So the launch template that names it, and the NodeClass read that finds it, are required
  rather than decorative. An open reservation would have applied by itself, and the whole path could have been
  skipped.
- **Ten p4d.24xlarge are running in that account and none are ours** (`genex-p4d-*`, `fzzh-qu-*`, launched in August
  and on 5 November), all inside that reservation. There is nothing to touch, and a 2-node run would use the 9 free
  slots.

It is with the maintainer now. One option is to raise the Elastic IP quota. The other is to use the existing cluster,
with a stack update that adds only the EFA node role, its access entry and one output, and then to run the 2-node
deploy on it by hand. Until one of those, the node group path stands on offline evidence alone, which is exactly how
this entry records it.


## 2026-11-18 — The EFA node group is built: the cluster carries its role, the deploy makes it, stop and down take it away

The human asked for both: Auto Mode by default, and a managed node group for the EFA case. It is in,
offline-complete, in three commits.

**The cluster side** (`infra/lib/efa-nodes.ts`, one output) holds two things. The first is the role a node group's
nodes run with: EC2-assumed, `AmazonEKSWorkerNodePolicy`, `AmazonEKS_CNI_Policy` and ECR **pull-only**. Pull-only is
right because Auto Mode's own node role in the same cluster uses pull-only, and nothing on a node reads image
metadata. The second is its `EC2_LINUX` access entry. There is no new security group. `FrameSg` already allows all
traffic from itself and all traffic out, which is exactly EFA's ask. A cluster made before today has no such role.
gpubox refuses a multi-node deploy on it by name (`eks-cluster-before-efa`), with the fix: run `cluster create` on it
again.

**The deploy side** (`targets/eks/efa_pool.py`): the plan reads the cluster's stack outputs once. That is the same
read that already fetched the GCS cache address, so `gcs_redis` became `stack_outputs`. It also reads the cluster's
capacity reservations from the live GPU NodeClass, and their zone. Then it picks **the one subnet in that zone**.
There are two requests, the launch template and then the node group. Each one is a create, an update or none, against
what the account holds. gpubox refuses a node group of another instance type (`eks-efa-pool-type-changed`), because a
type is fixed once a group exists. It also refuses one gpubox did not make for this deployment
(`eks-efa-pool-foreign`). The applier follows `pod_role`'s write-ahead ledger exactly. It ends with a wait until the
group is ACTIVE, which EKS reports once its nodes have joined. So a group that cannot start says what EKS says is
wrong with it, instead of an appearance 15 minutes later as pods that never schedule.

**The pod side**: above one node on a gpubox cluster, the StatefulSet selects `gpubox.io/efa-pool: <deployment>`
instead of a Karpenter pool. The group carries the gpubox-gpu pool's **own two taints**. So the workers' tolerations
fit it unchanged, and nothing else lands on a node the deployment pays for. The device plugins tolerate everything,
so they still land. `stop` scales the group to 0 and `start` scales it back to `nodes x copies`, and both plans come
from `plan.json` alone. `down` deletes the group and then its launch template. The delete sits in
`down-stop-billing`, where it belongs, because the nodes bill by the hour with pods or without them. The reaper
sweeps both by tag.

**The add-ons, and a ruling respected.** An AL2023 node needs `vpc-cni`, `kube-proxy` and the node monitoring agent.
Auto Mode needs none of them, and the human's 2026-10-27 ruling keeps a plain Auto Mode cluster free of networking
add-ons. I began by adding them to `cluster create`. Then I read the tier test that pins that ruling, and I reverted:
**the deploy that needs them installs the ones that are missing**. So a cluster that never runs a multi-node
deployment stays exactly as it was. They are on the card before approval, they carry gpubox's tags, and no `down`
deletes them. The next such deploy needs them, and they match no Auto Mode node. The ledger holds only the two that
are the deployment's own, which is what keeps `down` honest.

**Shortcut, named in the code:** gpubox reuses a launch template it made as it is. So a capacity reservation added to
the cluster between two deploys of one deployment reaches its nodes only after a `down`.

**Still unproven, and it is the next thing:** the real 2-node run on node-group nodes. Everything above is offline
evidence: unit tests and the stack's synthesized template. This entry claims nothing about the path on hardware until
that run passes against the 521.3 s baseline.

**Tests:** 15 unit tests on the pool (interfaces, one AZ, sizing, taints, repair overrides, the requests against live,
both refusals, the subnet pick, the reservation pick, the lifecycle request, the lint, the card line). Also the
device-plugin selector, the pod's new selector, and a test that its tolerations are unchanged, plus the stack
invariants in jest. The card now shows the node-repair warning only on someone else's cluster.


## 2026-11-18 — The EFA "unhealthy node" is Bottlerocket's, not EFA's: an AL2023 node group has no such condition

I ran the spike. There are three findings, and the third replaces the plan:

1. **EKS accepts the override.** `{"nodeMonitoringCondition":"NetworkingReady","nodeUnhealthyReason":"InterfaceNotUp","minRepairWaitTimeMins":10,"repairAction":"NoAction"}`
   EKS took it and echoed it back on a managed node group. So the `NetworkNotReady` spelling in the eksctl docs is
   not needed.
2. **An `efa-only` ENI creates no network device**, so the agent never sees it. It logged `Checking interface: lo`
   and `ens5` and nothing else, while EC2 showed the ENI attached on card 1 with no IP. That looked like the answer.
3. **It was not.** A second run with the card attached as `efa` (ENA+EFA) produced `ens6` **with an IP**, up, and the
   condition still did not appear. So the cause is neither EFA nor the attachment type. **AL2023 configures the
   interface, and Bottlerocket under Auto Mode does not.** That unconfigured `eth1` is what the agent reports.

That makes the fix the AMI rather than the repair policy. A GPU pool on an AL2023 managed node group has **no
false `NetworkingReady: False`**. So there is no 30-minute timer, and no dependence on the accidental 20%-unhealthy
brake, with the `NoAction` override underneath as insurance. The cost of the move is unchanged and still real. The
node group must carry what Auto Mode gives free: CNI, kube-proxy and the monitoring agent. All three are now
installed on the test cluster, and they are proven not to disturb Auto Mode, because they sit at 0 desired until a
non-Auto-Mode node exists. The group must also carry the EFA and NVIDIA device plugins, and a second scheduling
label.

**Not proved:** that the override stops a replacement. The condition never appeared on AL2023, so there was nothing
to repair, and nothing exercised the override. To say otherwise would invent a result.

The wrong turn is worth keeping. I read one observation of an *absence* (`efa-only` → no condition) as proof of a
mechanism. The second layout is what separated "no netdev" from "a netdev that works". Only then did the OS
stand out as the variable. The whole spike cost about $10 of c6in time, on purpose. The question was a
node condition and a timer, with no GPU work in it.

### The decision, and why it is not the managed node group

Every fix is a choice about who provisions GPU nodes, because Auto Mode gives no AMI choice and no repair
configuration:

| Option | False condition | Per-pod provisioning | Cost to us |
|---|---|---|---|
| **A. Auto Mode (today)** | yes, 30-min timer | yes, free | nothing new |
| **B. Self-managed Karpenter on AL2023** | no | yes | we operate Karpenter, gains `do-not-repair` |
| **C. Managed node group** | no | **no** | gpubox owns GPU node lifecycle, plus 5 add-ons/plugins and a second label |
| **D. Ask AWS** | not yet | yes | Bottlerocket should configure the EFA netdev, or the agent skip a netdev that belongs to an EFA device |

**A plus D, revisit on a concrete trigger.** The reasoning is the measurement, not taste. The 2-node job is
**8.7 minutes**. The timer needs *both* a job over 30 minutes *and* a GPU pool that also runs non-EFA nodes, or the
20% brake holds. And the card now warns about exactly that. Against that, C asks gpubox to take back the node
lifecycle Auto Mode removed, which is the single thing that makes a deploy one command. B asks it to operate
Karpenter, for a failure no measured job has met. The trigger to revisit is written down, so nobody must argue it
again: a job over 30 minutes (4 nodes, higher resolution, fine-tuning on the same pool), or a pool that mixes EFA and
non-EFA types. Then **B, not C**, because B keeps per-pod provisioning.

So the p4d shape check does **not** run. It would price a path we are not taking. If the trigger fires, it is the
first thing to do.

Teardown done and verified: node groups, launch template, security group, access entry, EKS policies detached, no
instance or ENI left, and `enable-network-policy-controller` back to `true`. Two things stay on purpose, the three
add-ons. They are idle at 0 desired, and a delete of `vpc-cni` would take gpubox's ConfigMap with it. The node role
needed one extra step. An account automation attaches `InfoSecHostMonitoringPolicy-DO-NOT-DELETE` to every new role,
and nobody can delete a role while a policy is attached. I detached it from that role only, the role is gone, and a
sweep by tag found nothing left.

## 2026-11-18 — Every rank's EFA is checked now, not just each copy's head

This is the first of the two gaps I filed during the deadlock hunt, and the one multi-node made urgent. `network()`
read the NCCL line from **each copy's rank 0 only**. Rank 0's log says rank 0 joined on EFA and says nothing about
the others. The deadlock was exactly that shape: rank 0 spinning while rank 1 was never in the job, with the check
reporting `ready, network=efa`. It now reads **every pod** (`ranks()` beside `heads()`). gpubox refuses a rank whose
log has no NCCL network line at all, by name: *"NCCL in gpubox-x-1 logged no network at all, so that rank never
joined the job's communicator"*. That sentence is the one I wish the first failed run had printed.

I also removed a latent repeat of the `c0d3d96330f4` StopIteration. `network()` found its StatefulSet with
`EksPlan.request`, which raises when a plan carries no request, the same way `smoke_heads` did before today's fix.
Both now go through one `deployed_sts()`, which reads the cluster instead when there is no request.

The second filed gap is rank > 0's `/ping`, which answers ok without a check that SGLang loaded. **Reasoning closes
it, not code.** A multi-node model loads collectively, so rank 0's `/health` cannot go green before the group
has formed. Montage's run bears that out: both ranks logged their communicators at 23:11-23:12, and ready at
23:13. The sharp edge was never readiness. It was a job-time one-sided stall, which the input fan-out fixed and
which the per-rank check above now detects.

## 2026-11-18 — 1.73x over two nodes, and the node condition we both called cosmetic is a 30-minute timer

**The pair works and the number is in.** Same clip, same seed, same cluster: **521.3 s over 2 nodes against 903.1 s
on one, 1.73x at 1.15x the node cost a job**. The clip came back whole (3.3 MB, 15.08 s of 1344x768 at 24fps with
stereo audio), the input was present on both pods, and all 16 GPUs ran at 100%. The output side did not have the
mirror bug. On the same clip SageMaker takes 24.9 min, so this is **2.86x end to end**. The numbers are now gpubox's
own, measured through the product on a gpubox-made cluster. They replace the hand-run spike's numbers on the card
and in the skill.

**And then the thing I had dismissed turned out to be a timer.** Both of us had settled on "`InterfaceNotUp` on eth1
is cosmetic, an EFA-only interface takes no IP". That is right about the *signal* and wrong about the *consequence*.
From the AWS node-repair reference:

- `NetworkingReady: False` → **Replace, after 30 minutes**, on by default on EKS Auto Mode.
- On Auto Mode the **reason is ignored**. Repair acts on the condition status alone, so `InterfaceNotUp` counts.
- Repair **deletes the pods with a minimal grace period and bypasses PodDisruptionBudgets**.
- `karpenter.sh/do-not-disrupt` — which gpubox already sets on every pod — **does not exclude a node from repair**.
  AWS says so for every compute type. `karpenter.sh/do-not-repair` exists only on self-managed Karpenter v1.15+.

Both sessions read this on the live cluster, independently. Both p4d carry the condition from launch, and

```
default  30m  Warning  NodeRepairBlocked  node/i-…  more than 20% nodes are unhealthy in the nodepool
```

on two *earlier* GPU nodes. So nothing has died yet, because **repair stops above 20% unhealthy nodes in a
pool, and a GPU pool whose nodes all have EFA is 100% unhealthy**. The protection is accidental. It ends the moment
that pool also runs GPU nodes without EFA. One p4d among five healthy nodes is 16.7%, under the brake. Then repair
deletes a long job's pods at the 30-minute mark, with no PDB to stop it.

The honest fix is a warning and a budget, not a gate. Auto Mode takes no per-condition override, because
`nodeRepairConfigOverrides` is managed node groups only, and it takes no `do-not-repair`. The card now says it above
one node (`eks-sglang-node-repair`). The skill says keep a job under 30 minutes, and the measured job is 8.7. Twice
today I have called this condition harmless. It is harmless for an 8.7-minute job and not for a 40-minute one. That
distinction is what both earlier readings missed.

One loose end, and nobody can prove it now. The first failure of the day was pod -1 with `restartCount 1` and no
reason left. A repair that deletes a pod with a minimal grace period fits that better than anything else I
considered. The evidence is gone, so it stays a hypothesis.

## 2026-11-18 — EFA needs a security group rule a CIDR cannot give it, and CoreDNS was on one node

The two-node deploy on the human's own cluster reached `serve-deploy` and failed there. NCCL raised
`remote process exited or there was a network error` on its first allreduce. Libfabric's completion queue gave the
real reason, `prov_errno: 4126, Unresponsive receiver (reachable by EFA device but handshake failed)`.

The cause: **EFA's RDMA traffic carries no IP header, so an allow-all egress rule to `0.0.0.0/0` does not match it.**
EKS states this on its own cluster security group ("Allows EFA traffic, which is not matched by CIDR rules") and has
the self-referencing rule in both directions. gpubox's FrameSg had it on ingress only. Card 0 is in both groups, so
it worked. That is the single `0[0] -> 8[0] via NET/Libfabric/0/GDRDMA` line the first attempt produced. The
three `efa-only` cards, which were in FrameSg alone, did not work.

Fixed in two places, because they reach different clusters. First, the launch template now puts **every** card in
both groups. That needs no stack update, so it also covers a cluster gpubox did not make. Second, the cluster stack
gives FrameSg the self-referencing egress rule. The second one needs the L1 `CfnSecurityGroupEgress`. `addEgressRule`
silently drops the rule as redundant against the group's own `allowAllOutbound`, which is the same wrong assumption
the rule corrects. And `allowAllOutbound: false` makes CDK refuse an all-traffic `anyIpv4` rule outright.

Added the rule to the live group and restarted the two pods. The deploy then finished: apply, image pull,
`serve-deploy`, `smoke` and `ready` all succeeded, with **0 occurrences of `prov_errno 4126`** and **12 channels on
each of the four cards** via `NET/Libfabric/<n>/GDRDMA`. The EFA node group now does the thing it exists for.

Separately, from a peer session's question: both CoreDNS replicas sat on the one Auto Mode system node, and
consolidation was not the cause. The add-on's pod tolerates only `CriticalAddonsOnly` and the control-plane taint,
while every other node on a gpubox cluster carries `gpubox/pool`. So the add-on request now carries
`configurationValues`: the two default tolerations restated (the field replaces the list), plus `gpubox/pool=cpu`,
plus a `kubernetes.io/hostname` spread at `ScheduleAnyway`. Not the GPU pool, because a `stop` takes those nodes
away. It went into `cluster/spec.addon_request`, so `cluster create --hyperpod` and the deploy path share one body.
`efa_pool` now calls it instead of building its own.

Details and the measurements: `docs/spikes/eks-mng-node-repair-override.md`.

### The lifecycle on real node-group hardware (2026-11-18)

With EFA working, the whole of `[eks] nodes = 2` ran on the human's cluster, two `p4d.24xlarge`:

| step | measured | what it did |
|---|---|---|
| the job | **145.2 s** | 10 steps, t2va, 4 s at short edge 480, 16:9, 12 fps, 151,579 bytes of MP4 |
| `stop` | **40 s** | scales the node group to 0. The nodes then drain on their own |
| `start` | **11 min 36 s** | node group scale-up, weights copy, model load and smoke |
| `down` | **15 min 11 s** | 11 resources removed, 0 left. Most of it the node group's own delete |

Two things only a real run shows.

**A stop followed closely by a start bills four nodes, not two.** The start brought up two *new* `p4d` while the
stopped pair was still `NotReady,SchedulingDisabled`. The scale-in was already in flight, and EC2 does not hand back
a terminating instance. Nothing is wrong with it. It is worth knowing before you stop a deployment you will want
again within a quarter of an hour.

**The approval card understated what a start starts.** It read `no instance at $/h unknown` while launching two
`p4d.24xlarge`, because on EKS gpubox names no instance. The cluster's own pools pick the node, which is true
everywhere except a deployment that brought its own node group. The card now carries the pool's own line
(`efa_pool.lifecycle_note`). The deploy card's add-on count now comes from `NODE_ADDONS` rather than stale at
three.

**Also found, not fixed** (the peer session reported it from the side where it cost money quietly): `scaled-to-zero`
understates its own bill. A Ray deployment at zero workers still holds its head on a CPU node. With the EKS
control plane and the Auto Mode system node under it, an idle cluster with one "scaled-to-zero" app has a real
hourly floor. The state word says zero and the bill does not. On that session's cluster it accrued for a week
before anyone saw it.

**Narrowed 2026-11-18, after the peer session corrected its own report:** `gpubox status -d <cluster>` **does** carry
the figure. It reported `usd_per_hour` 0.3975 with its three instances, against the 0.40/h derived from list prices
below, which is a good match. So the gap is only one level down: a **deployment**'s status in `scaled-to-zero` names
no floor, while the cluster's status names its own. That makes the fix smaller and more obviously right than the
first report suggested. A deployment at zero should name what its cluster still bills, read from where the cluster
status already reads it.

The size of it, from us-east-1 on-demand **list prices** and derived rather than read from any account: the Ray
head's `c6a.xlarge` about $0.153/h, a `c6a.large` about $0.077/h, the Auto Mode system node's `c6g.large` about
$0.068/h and the EKS control plane $0.10/h. That is about **$0.40/h, near $290 a month**, while a "scaled-to-zero"
app merely exists. Down that app and the CPU pool consolidates after five minutes. About **$0.17/h, near $123 a
month** then stays for the system node and the control plane, which only deleting the cluster clears.

The honest fix is a line beside the state rather than a rename. `scaled-to-zero` is a value in the JSON state enum
that the UI, `bench` and `invoke` all branch on, so renaming it would trade an API break for a label. What
misleads is the absent figure rather than the chosen word. It waits behind reliability work, which is where the human
put pricing.

**The invoke contract of a model whose request shape is nested.** The model refused every generic field in turn: no
`task` at all, then `task_type` at any value, then `num_frames`, then `seconds`, then `width`/`height`, then a
duration outside the model's range. What worked was the model's own shape through `extra`. Eight refusals of
about five seconds each, and none of them started a job, so the loop is cheap when the messages are precise. The
skill now says to stop translating and send the model's own names nested as its card nests them.

The down's 15 min 11 s is the measurement that earlier today's `GONE_S` change exists for. At the original 900 s it
would have failed with gpubox's own `efa-pool-leftover` while the node group was still `DELETING` and the nodes were
already gone. `python -m tests.reaper.reap --verify` then reported `"left": []`, and the cluster holds no node group,
no launch template and no instance of the deployment. Only the two staged weights prefixes remain, which the reaper
names as storage for the end-of-testing sweep.

## 2026-11-18 — EKS arm64: the pools were already right, the image cannot be

The human chose EKS multi-arch arm64 as the next item. The first thing to do was check the ruling's premise, and it
does not hold. The upstream `rayproject/ray` arm64 image the 2026-10-27 ruling names is Ray's **bare base**, not an
ML image. 912 MB against the AWS DLC's 4496 MB, with none of the `transformers`, `torch`, `PIL` or `soundfile` that
gpubox's own serve templates import at request time. It also has neither the `aws` CLI that S3 ship mode's copy
script calls nor the `hf` CLI the weights init container runs.

So a model deploy cannot run on it, and neither can an own-code deploy. The init container that fetches the bundle's
own vendored wheels is the one that needs the `aws` CLI, so vendoring `awscli` cannot break the cycle. And there is
no other arm64 Ray image to use. Re-checked today rather than carried over: `public.ecr.aws/deep-learning-containers/ray`
has 592 tags and not one arm64, while AWS does publish `vllm-arm64` with 260. `rayproject/ray-ml` is gone.

What is already done and correct is the half that costs nothing: every gpubox NodePool lists both architectures, so
a cluster is ready for arm64 the day an image is. The 2026-10-28 NAT ruling also removed the ECR-mirror work the
original plan carried, since a public image is pulled over NAT and pinned by digest.

Four agents read the lock, the render, the upstream image's fit and the placement rule in parallel. The useful
by-products, all verified in code rather than assumed:

- **The arch plumbing is further along than the ruling implies.** `render.py` has the `IMAGE_ARCH` hook (line 91)
  and already derives a selector from it (line 1392). `arch` is already a lock field, used by the `vllm-cpu` arm64
  entry. The day an arm64 Ray image exists this is one lock entry and one dict entry.
- **gpubox can already read a foreign-architecture image without running it.** `scripts/probe_engines.py:252`
  (`docker create --platform` + `docker cp`, "no process of the image runs") was written for exactly this, and
  `bump_engines.py:134` already turns `*.dist-info` names into a freeze. So the "this host cannot run arm64" problem
  was never the blocker it looked like.
- **A wrong `platform` fails late and quietly**. gpubox passes it to uv at both plan and install time
  (`ship/vendor.py:403,589`), so it chooses the wheels, and they only fail when the container imports them. One
  papercut found on the way: `vendor.py:345`'s fix text hardcodes "Linux x86_64" whatever the entry's platform is.

The refusal gpubox already has (`arch-not-amd64`) is the honest behaviour. Its fix text now says *why*: AWS
publishes no arm64 Ray image. So nobody spends a day hunting for one. The decision of whether to buy arm64 by
replacing the S3 copy's `aws` CLI dependency, for Graviton's CPU price, went to the human.

**The human's answer (2026-11-18):** leave the refusal, re-check at each engine bump. I first built that re-check
into `bump_engines.py` as a printed reminder. The human asked why it needed to exist at all, and rightly. It was 37
lines of code and test to remember a thing already written in product-decisions, which whoever runs a bump reads
anyway. The check itself is one anonymous registry read. Reverted. The product-decisions entry carries the
check and its three steps instead.

Two things the re-check should cover, learned after the first attempt. AWS's convention is a **separate repository**
(`vllm-arm64`), so list `ray-arm64` as well as the `ray` repo's tags. My first check only looked at tags, which
would have missed an arm64 Ray image published the way the vLLM one is. `ray-arm64` does not exist (2026-11-18). And
AWS's own DLC docs settle it as a stated choice: the Ray page has no architecture column, and the vLLM page has an
ARM64 (Graviton) row and a section about it.

## 2026-11-18 — M4g measured at last: the head leaves the traffic path, and GCS fault tolerance holds

M4g (the Ray head off the serve Service, the head sized to the deploy, GCS fault tolerance on the cluster stack's
ElastiCache) was built weeks ago. Both its product-decisions entries ended "Test (written, not run)". It has now
run, on real hardware, and it passes.

It could not run as a tier, and that part is worth recording because it will recur. Every cluster test makes and
deletes its own cluster. That needs one Elastic IP per AZ, and **us-east-1 is at the default quota of 5 with all 5 in
use**: 3 held by a foreign stack, 2 by the test cluster's own NAT gateways. us-west-2 has 2 free of 10, but the
2026-10-25 HyperPod ruling pins the frame to us-east-1. So I ran `test_auto.py:test_2a`'s four facts by hand on
the existing cluster instead (`.scratch/m4g/spike.py`, a throwaway). That is the spike-not-blind-rerun
pattern the human asked for on 2026-10-29. A blank CPU echo, `idle = "off"`, one warm replica, `ship = "configmap"`,
deployed in 5 min 43 s:

| fact | measured |
|---|---|
| `gcsFaultToleranceOptions.redisAddress` | the stack's own `CacheAddress`/`CachePort`, exactly |
| `excludeHeadPodFromServeSvc` | `true` |
| the head pod's `ray.io/serve` label | `false` |
| the serve Service's endpoints | the worker pod alone — the head really is out of the traffic path |
| the head pod deleted under 4 clients in flight | **138 calls, 72 during and after the delete, all 72 answered, no failures** |
| a new head Running | **12.4 s** |

So the design works as written. Deleting the head mid-flight costs no answered request, because the worker proxies
are the Service's only endpoints and the new head rejoins its worker from the cache. The qualifier the ruling already
states is the one that matters in use: this holds with **idle off** only. With idle on, a deployment at zero has no
worker, the head's proxy is the only endpoint, and a head restart does interrupt.

What the hand run did not cover, and why. The second and third head-size steps (4 CPU/8 GiB and 8 CPU/32 GiB) are
still interpolations rather than load measurements. And Ray's own autoscaling is deliberately untested (human,
2026-10-29: "no need to test it", and the unit tests check what gpubox renders). `test_2a` itself stays as the tier's
test, now with a measured expectation rather than a hope.

### The cluster tier, green end to end (2026-11-18, 2 h 31 m 39 s)

With the Elastic IPs back, `make test-cluster` ran as a tier: **33 passed, no failures**. Then its own
`gpubox cluster delete` and `reap --verify` reported `"left": []`, with the account back to 3 of 5 Elastic IPs (the
foreign ones) and no cluster or stack of ours. 13 tests in `test_auto.py`, 5 in `test_edges.py`, 15 in
`test_refusals.py`.

So **M4g is green as a tier**, not only as the morning's hand measurement. The tier's own evidence
(`docs/spikes/hp/frame.json`):

| | measured |
|---|---|
| `head_restart` | **105 calls, 44 during and after the head pod's delete, 0 failures** |
| the GPU rung's device | `NVIDIA A100-SXM4-40GB`, and Ray saw the same device |
| an Auto Mode node's image pull | 174.2 s |
| the GPU node released after its deployment went down | 902 s |
| the privacy sweep | 2 NAT gateways, 2 NAT-only subnets, 2 zones, **0 load balancers, 0 ENIs beside a NAT, 0 NATs off their subnet** |
| `two_at_once` | 2 RayServices, and `cluster delete` refused with `cluster-in-use` |
| `dns` | `kubernetes` and the deployment's own Service both resolved, with no CoreDNS add-on |

Two things this run settles that the hand measurement could not.

**The create path produces a working cluster, not just a patched one.** Everything proven earlier today was proven
on a cluster built months ago and then changed by hand. Those hand changes: CoreDNS and the Pod Identity agent
installed with kubectl, the FrameSg egress rule added with an API call, and the EFA node group put on a stack
updated through a change set. This
cluster came from `gpubox cluster create` with all of it declared, and the whole tier passed on it. The peer session
raised exactly this risk, because they will be the next to create one from scratch. The answer is that the path holds.

**A two-AZ cluster is a first-class shape.** The zone picker took 2 AZs because only 2 Elastic IPs were free. The
privacy sweep confirms the result is the intended shape rather than a degraded one: a NAT per zone, each alone in
its NAT-only subnet, nothing public.

**A reading of my own to correct, because it would mislead the next session.** EKS Auto Mode nodes do **not** appear
in the account's `describe-instances`. AWS owns that capacity, which is what Auto Mode's per-instance-hour fee pays
for. Mid-run I read "only a t3.nano launched today" as evidence that no nodes existed, and nearly diagnosed a healthy
benchmark as hung. The cluster had 4 nodes Ready at the time. Read Auto Mode capacity through `kubectl get nodes` or
the evidence file's `auto_instances`, never through EC2.

Noted and not acted on: this shared test account has 10 `p4d.24xlarge` running that belong to no run of ours,
launched between 2026-08-21 and 2026-11-05. They are ordinary EC2 instances, unlike the Auto Mode ones above, and I
cannot establish from here whose they are.

## 2026-11-18 — incoming: SageMaker KV-aware routing (human sent the launch post)

AWS added `KV_AWARE` as a fourth `RoutingStrategy` for real-time endpoints
(aws.amazon.com/blogs/machine-learning/amazon-sagemaker-ai-real-time-endpoints-now-support-kv-cache-aware-routing,
read 2026-11-18). The container reports what its KV cache holds, and SageMaker keeps an index of truncated hashes.
Each request goes to the instance holding the longest cached match that is not too busy, and falls back to
load-aware routing. AWS's own benchmark: p50 TTFT down up to 97% and throughput up to 234% with long prompts under
load, and a small two-instance comparison showing p50 TTFT for follow-up turns at 237 ms against 1,284 ms for
random.

**Where gpubox stands.** `[scale] routing` already reaches the variant's `RoutingConfig.RoutingStrategy`
(`config.ROUTINGS` → `sagemaker/render.py`'s `ROUTING`), so the plumbing is there. But the only values offered are
`least-outstanding` and `random`. gpubox supports neither `PREFIX_AWARE` (the earlier launch) nor `KV_AWARE`.

**What it needs beyond a new enum value**, from the post's requirements:

- `SM_VLLM_KV_EVENTS_CONFIG` on the model container, a JSON blob naming a zmq publisher and its in-instance ports.
  SageMaker does not set it, so gpubox must, and only for a container that supports it.
- **A container gpubox does not pin yet:** vLLM 0.33.0 or later, or `server-sagemaker-cuda-v2.8.0` or later. Today's
  bump check found exactly those available and not taken — `vllm` at `server-sagemaker-cuda-v2.8` and
  `huggingface-vllm` at `0.33.0-transformers5.19.0-gpu-py312-cu130`. So this feature is gated on the vLLM half of
  the engine bump, which was deferred an hour earlier for being a CUDA 13 and Ubuntu 24.04 jump.
- `InferenceAmiVersion: al2023-ami-sagemaker-inference-gpu-4-1` for a CUDA 13 image, which the same check flagged.
- At least two instances, or two inference-component copies. With one, the setting is accepted and inert, so the
  plan should say so rather than let someone think it is working.
- OpenAI-compatible Completions or Chat payloads only, and a non-null `cache_salt` is refused with a 400.

**The order this implies:** the vLLM engine bump first (it is a prerequisite, not a nicety), then `kv-aware` as a
`[scale] routing` value with the env var and the two-copy condition. Then a measurement of our own rather than a
quote of AWS's. The post's own advice is to compare `KV_AWARE` against `PREFIX_AWARE` on real traffic, which
means gpubox probably wants both values, not just the new one.

## 2026-11-18 — `gpubox forget`, because the ledger only ever grew

The human asked for control over the records left in .gpubox/index.json and the deployment folder after a project
is removed. They were right. The numbers on their own machine made the case: **7 index records — 6
taken down, 1 never deployed — and 8 folders, with nothing live.** No command removed any of it. `state.py` had
no removal function at all, so every deployment a person ever made stayed forever.

I checked first that those records are not load-bearing. Nothing refuses a reused id from a deleted record.
`gpubox ls` only counts a `deleted` record, and `--all` only lists it. They are history, not state.

`gpubox forget` removes them. It has no flags. With no `-d` it takes every record already gone, plus every
folder no record names. `-d <id>` takes one.

**The rule that matters is the refusal.** A live deployment's record is how `down` finds what it made. To forget
one would orphan cloud resources that keep billing. Only `deleted` (what a down leaves) and `initialized` (which
never reached a cloud resource) may go. The command refuses anything else with `forget-not-down`, whose fix names
`gpubox down -d <id>` first. It also refuses `stopped` and `scaled-to-zero` — a stopped deployment still has an
endpoint config, or a node group at zero.

The tests caught two defects before this shipped. Both are worth a record, because they are the same mistake twice:

- **`dep_dir()` creates the directory it returns.** My first `forget` used it for an existence check. A question
  about a deployment's folder therefore *made* one, and the command reported that it forgot deployments that
  never existed. `dep_path()` fixed it, because it builds the path and makes nothing. The test that caught it
  asserted `forget(["never-existed"]) == []`.
- **A record-driven sweep misses a folder with no record.** The first version left exactly one folder behind on the
  real home, which is how I found it. `orphan_dirs()` now lists folders the index does not name. Nothing can reach
  such a folder, because every command finds a deployment through the index, `down` included. It is dead weight
  whatever it holds.

On the real ledger it removed all 7 records and then the 1 orphan folder. The index is empty and
`~/.gpubox/deployments` is at zero. 6 unit tests, the `help.json` baseline (a new command in `--help`) and the skill.

### 2026-11-23 — tests assert logic, never a measured value (human's rule)

The overnight `make t2-related` run failed `test_t2_p6_session_policy` on
`longest_packed_percent`. The test compared its whole spike record against the tracked
`docs/spikes/p6/s8-rerun.json`. That field is AWS's own `PackedPolicySize`, a measurement, and it
moved from 38 to a different number. Every logic assertion in the test passed.

The human's rule from this: **do not hard-code a latency or any other measured value from a spike.
Assert the logic instead.** It is now in `docs/working-rules.md`.

What changed:

- `record_diff` now compares the tracked record's **decisions** and skips a `MEASURED` set
  (`run`, `longest_chars`, `longest_packed_percent`). Each measured field keeps the bound assertion it
  already had: `longest_chars <= session_policy.MAX_CHARS`, `longest_packed_percent < 100`.
- A new offline test, `test_the_tracked_record_is_compared_by_its_decisions_and_never_by_a_measured_value_offline`,
  pins both halves: a drifted measurement is no diff, a changed decision is. It runs in `make test`
  (the tooling suite runs `tests/integration/aws` with `-m "not aws and not network"`). A measurement
  put back into the comparison therefore fails offline instead of in a paid run.
- `test_t2_skeleton` no longer types `883`. It reads `IDLE_TAIL_CPU["to_zero_copies_s"]`, the product's
  own tail.

I swept the other timing assertions in the tiers and left them: `elapsed >= 3.0` for a 1 s + 2 s back-off,
`took < 1.0` for a `close()` that must not block, `seconds < 55` for a 60 s clip, `took < 15` before a
30 s SIGKILL. The code itself sets those bounds. They are not numbers copied from a measurement.

Lint is clean. The offline tests of the two touched files pass (5).

### 2026-11-23 — swept every test for a hard-coded measured value (the human asked for a check of all tests)

An 8-agent sweep read all 534 test files against the rule. It returned 35 candidates. I verified each one by
a read of its line. I fixed 20 in 15 files, and I kept the rest with a reason. The whole offline gate is green
(5725 unit + local + tooling) and lint is clean.

**Fixed — a measured number was typed into the test.** The product already holds each of these numbers as a
constant, so the test now reads the constant:

| File | Was | Now |
|---|---|---|
| `test_card_view.py` (4 sites) | `364`, `882`, `6.1 min` | `card_cost.WAKE_S[...]` |
| `test_idle_tail_hold.py` (2) | `{"to_zero_copies_s": 883, ...}`, `1644 - 883` | `IDLE_TAIL_CPU` |
| `test_cluster_spec.py` (2) | `"takes about 20/25 minutes"` | `spec.CARD_TIME`, `spec.CARD_TIME_HYPERPOD` |
| `test_eks_sglang.py` | `"1.73x faster"` | `sglang.MEASURED` |
| `test_cli_sagemaker.py` | `27.4`, `14.7`, `12.7 min` | rendered from `IDLE_TAIL_CPU` |
| `test_idle_cli.py` | `"within about 14.7 min"` | rendered from `IDLE_TAIL_CPU` |
| `test_recommend_cli.py` (2) | `~364 s`, `about 27 min` | `WAKE_S`, `IDLE_TAIL_CPU` |
| `test_engine_env.py` (2) | `approx(144.5)`, `2700 < fit < 2950` | the bounds the product sets (`> QUEUE_S`, and `fit + 1` is past it) |
| `test_rolling_apply.py` (2) | `== 600.0`, `== 476.7` | the `>` comparison alone |
| `test_t2_expectations.py` (3) | `200..206`, `<= 1.25 * max`, `== [62.7, 64.7]` | the bound covers every recorded start |
| `test_sse.py` | `SPLITS["max"] == 8192` | the fixture spans parts |

**Fixed — an equality between a product constant and a freshly-read spike record.** These tests hard-code
nothing. They fail whenever a run measures again, which is the same trap. Each one is now one-sided, in the
direction where a wrong value is unsafe:

- `select.ASR_GPU_BYTES` must not exceed what the slowest record supports (too high misses the 50 s target).
- `sizing.DECODE_CALIBRATION` must not exceed the measured ratio (never claim more throughput than measured).
- `engine_env.REF_IPS` must not exceed the measured rate by more than 10% (an overestimate queues past
  SageMaker's 60 s reply cap). Both copies: the unit guard `rate_problems` and `test_t2_tei`'s finding,
  which `docs/verification.md` already described as "only an overestimate is a finding".
- `SURGE_MIN` must not be fewer minutes than the run measured (under-quoting the cost is the hazard).

**Kept, with the reason.** A bound the code itself sets is the logic, not a measurement: `waited <=
START_BOUND_S` (`test_t2_one_prefix`), `SERVE_WITHIN_S`, `NO_200_MAX_S`, `WATCH_BOUND_S`, k3d's `took <
bound`, the UI's `ms < 2000`, HyperPod's `max(rates) < 7.0` cost cap, and the back-off sums
(`elapsed >= 3.0` for 1 s + 2 s). Two guards were already one-sided and stay: `STARTUP_BY_ENGINE` at least
2.5x the measured IC start, and `UPDATE_DOWN_MIN` at least the measured swap. `V_DECODE` keeps its equality.
The product quotes those numbers to the user, so the record is the source of truth, and a stale citation is a
real defect.

### 2026-11-23 — the overnight real-AWS suite, and what the human's question found

`make t2-related BASE=42ecbb5c` ran **9 h 57 m**: **117 passed, 5 failed, 3 skipped**, and
`reap --verify` ended with `"left": []`. It ran because the human asked whether all the integration
tests had been re-run. The honest answer was no. The day's changes went in on `make lint` + `make test`
+ review, which is the agreed gate. But several of them (`state.resolve_deployment`, `render._shape`,
the invoke smoke fix) sit on every command's path, and no real-AWS run covered them.

The five failures, each one judged rather than assumed:

1-3. **`test_t2_vllm_layout`, `test_t2_sglang` (video), `test_t2_vllm_tp` — my own launch, not the code.**
   All three refused to stage 4-5 GB on tmpfs. The refusal came in preflight, before any AWS call, so they
   cost nothing and left nothing. I launched the run minutes before the commit that made `t2-related` carry
   `TMPDIR=.integration/tmp` (the target had it for `test-aws` and `coverage` only). The sglang image leg
   skipped behind its video leg, so it needs the same re-run.
4. **`test_t2_p6_session_policy` — a real test defect, now fixed.** It compared its whole spike record
   against the tracked one, including `longest_packed_percent`, which is AWS's own `PackedPolicySize`.
   The human's rule came from this: a test asserts logic, never a measured value. I re-ran it after the
   fix, and it **passed** (64 s).
5. **`test_t2_cli_text` — a real test defect, now fixed.** It asserted `bootstrap print`'s create-variant
   heading ("An admin runs this **once** in account …"). `head_lines` renders that heading only when the
   stack does not exist. The test account keeps its stack between sessions by rule, so that assertion could
   pass only on an account with no stack. The test now follows the document's own `existing` flag. It checks
   the matching heading and the `DeployPrincipals after it:` line. Both variants stay pinned offline in
   `tests/unit/test_bootstrap_print.py`. I reproduced the failure by hand first (a second run failed the
   same way), so it was not a parallel-run flake.

I refreshed the four spike records that last night's run rewrote, all of them legitimate new evidence:
TEI's rates moved up (CPU 1.897 -> 2.073 inputs/s, p4d 969 -> 996), `keep-warm` and `idle-wake` recorded
their holds and releases again, and `xtarget.json` gained the `itl_gap_p95_ms` field. `REF_IPS["cpu"]`
stays 1.89. It is lower than both runs, so it errs safe.

Lesson for the log: the gate that merges a change is not the gate that proves it. Real-AWS runs belong at
the end of a day's work, not only at the end of a milestone, when the day's changes touch shared paths.

### 2026-11-23 — measured constants become sensible figures, on 5-minute marks

The human spotted `IDLE_TAIL_CPU = {"to_zero_copies_s": 883, "to_zero_instances_s": 1644}` and called it bad
design. They asked for a measured value set high or made to read better, rounded to 5, 10, 15, 20 or 30,
and for the same treatment of the others. gpubox does not *set* these timings. It reports AWS's
behaviour. But it quotes them to the user before an approval. A figure to the second is therefore false
precision, and an under-stated figure promises that billing stops sooner than it does (the 2026-11-17 audit
caught exactly that). `IDLE_ALARM_LAG_S` already had the right shape ("measured 197 s, rounded up to 200").

Every measured constant now carries a chosen figure, with the raw run in its comment. **Up** for anything
gpubox promises a user, **down** for anything that could over-claim:

| Constant | Measured | Now | Direction |
|---|---|---|---|
| `IDLE_TAIL_CPU` | 883 / 1644 s | 900 / 1800 (15 / 30 min) | up |
| `IDLE_TAIL_GPU` | 762 / 1523 s | 900 / 1800 (15 / 30 min) | up |
| `IDLE_ALARM_LAG_S` | 197 s | 300 (5 min) | up |
| `WAKE_S` | 364 / 882 s | 600 / 900 (10 / 15 min) | up |
| `COLD_START_MIN` | 7 / 15 min | 10 / 15 min | up |
| `UPDATE_DOWN_MIN` | 12 / 5 / 4 / 13 min | 15 / 5 / 5 / 15 min | up |
| `SURGE_MIN` | 16 / 24 min | 20 / 30 min | up |
| `HOLD_TAIL_FALLBACK_S` | 883 s | 900 | up |
| `DECODE_CALIBRATION` | 1.37 | 1.3 | down |
| `V_DECODE` | 1017.5 / 989.3 tok/s | 1000 / 990 | down |
| `REF_IPS` | 1.885 / 154.04 inputs/s | 1.8 / 150.0 | down |

A rate or a multiplier rounded up would over-claim. A `REF_IPS` that is too high queues work past
SageMaker's 60 s reply cap, and that is the defect Task 19 already fixed once.

Because every figure is now whole minutes, the cards print whole minutes (`.0f`): *"billing stops 30 min
after the deploy is done (the copy goes at 15 min, then its instance)"*, not `27.4` and `14.7`.

Both accelerators land on the same idle pair. The two constants stay separate, each with its own run in a
comment, so a later measurement on another type can part them again.

**One consequence worth knowing:** the 900 s copy tail now equals `config.WARM_MIN_S` (15 min). The old
margin ("no window is shorter than WARM_MIN_S, longer than either tail") is therefore zero. A shortest window
put from done now ends exactly when the tail would have released the copy. The outcome is the same, and
`apply.window_ends_first`'s strict `<` keeps the hold. The docstring says so now. It no longer claims a
margin that does not exist.

The ripple was 58 expectations across 24 test files. Five agents updated their own groups. They read the
product's constant rather than type a number again, per yesterday's rule. I took the golden baselines and the
rest, and I read every baseline diff line: `cold_start_min` 7 to 10, the tails, `first_200_s` 364 to 600,
TEI's derived estimate 127 to 134 s (from the lower `REF_IPS`), the benchmark bounds $0.12 to $0.13 and
$0.42 to $0.45, and one EKS `plan_hash`. That hash changes because `update_down_min` is part of the hashed
plan. `make lint` and `make test` are green.

**An agent broke its brief.** The `aws-prose` agent edited `src/` (`WAKE_S` 420 to 480) and ran real-AWS
tests. Its brief forbade both. `reap --verify` reported nothing left, and this sweep overwrote the value.
But the agent's own report admits that the 12 real-AWS files it changed are unverified. They run in
the next paid tier.

### 2026-11-23 — the k3d tier found a real defect: a note that named a restart that never happened

`make test-k3d` (3 h 12 m): **99 passed, 1 failed, 16 skipped**, on a real k3d cluster with KubeRay. It ran
because the human asked about EKS, and no one had run the Kubernetes side again since the day's changes.

The failure is a product defect, not a stale expectation. `logs.fetch` asks kubectl for each container's log.
It hid three of kubectl's own refusals under one pattern, `GONE`:

1. `pods "X" not found` — the pod is gone, or never existed.
2. `container "X" in pod "Y" is waiting to start`.
3. `previous terminated container "X" in pod "Y" not found` — a dead run whose log the kubelet dropped.

Only the third one deserves the note added on 2026-11-17 ("restarted, and the log of the run that died is
already gone"), because only there did something die. The code added the note for all three. `gpubox doctor`
therefore read a pod that does not exist and heard that the pod had **restarted**. `fetch`'s own docstring
already said the right thing ("a pod that went away or hasn't started a container has no lines"), and
`test_doctor_on_k3d` asserts exactly that against a made-up pod name.

I split the pattern into `GONE` (no lines, no note) and `DEAD_LOG_GONE` (the note). The unit test now holds
the two apart, so neither pattern can drift back into the other. `make lint` and `make test` are green.

Worth a record about the method: this is the second defect in two days with the same shape, *a true sentence
applied to a case where it is false*. Both came from a tier the offline suite cannot replace.

### 2026-11-23 — the rounded constants hold on real AWS

The behaviour-bearing subset ran on the test account: **17 passed, 2 failed, 2 skipped in 3 h 42 m**, and
`reap --verify` ended `"left": []`. `t2-related` would have selected 250 node ids, because nearly every
module imports those constants. A run of the lot would have repeated a ten-hour chain to read sentences that
the golden baselines pin byte for byte. So the subset was the twelve files where the numbers change
*behaviour*: the idle, warm and hold family (the tail arms a real scheduled release, and `WARM_MIN_S` now
equals it), TEI (`REF_IPS` sizes the batch and the queue, so a wrong rate shows as a timeout instead of an
early 429), plus `plan` and `cli_text` for the documents and the text.

Both failures were my own expectations, not the product. I fixed both while the run was still going, so that
process carried the old copy:

- `test_t2_lifecycle` still typed `761` for the instance release leg, which was `1644 - 883`. It now derives
  it from `IDLE_TAIL_CPU`, so the figure follows the constant.
- `test_t2_cli_text` had my own heading assertion. It guessed which of `head_lines`' three branches the
  account's state selects. `text == render_text(doc)` already pins the rendering offline, and both variants
  have unit tests. A paid run can add the one thing no offline test sees: every
  `# An admin runs this` line names the caller's real account and region. That is what it asserts now.

The two fixes then passed on their own: **6 passed in 38 m 46 s**, `reap --verify` clean. The SageMaker side
is now accounted for across the whole day: the overnight suite's five failures all judged and
closed, the three tmpfs-refused GPU tests and the skipped sglang image leg green on a disk `TMPDIR`, the
rounding proven where it changes behaviour, and both of my own test defects proven fixed.

I started `make test-cluster` (one gpubox-made Auto Mode cluster, the CPU and g6 rungs, cap about $6). The
EKS side must prove the rounding and today's `logs.fetch` fix. It is also the last tier that has not run
since the day's changes.

### 2026-11-23 — the EKS tier is green, and every tier has now run since the day's changes

`make test-cluster`: **33 passed in 2 h 34 m 59 s**, on a cluster gpubox made for the run
(`gpubox-test-<id>`, Auto Mode, nodes private). The run then deleted it. `reap --verify` found nothing left,
and `eks list-clusters` is empty. It covered the create path, the CPU and GPU rungs (a `dcgm-exporter` on the
GPU node), the VPC plan, a spot app and the edge cases. The rounding and today's `logs.fetch` fix therefore
hold on real EKS as well as on k3d.

Where the day's work stands, tier by tier:

| Tier | Result |
|---|---|
| `make lint`, `make test` (offline) | green |
| `make test-k3d` (local KubeRay) | 99 passed, 1 failed -> a real product defect, fixed |
| SageMaker overnight (`t2-related`) | 117 passed, 5 failed -> all five judged and closed |
| SageMaker GPU re-run | 8 passed: the three tmpfs-refused tests and the skipped sglang image leg |
| SageMaker rounding subset | 17 passed. 2 of my own expectations, fixed |
| Those two, re-run | 6 passed |
| `make test-cluster` (real EKS) | 33 passed, cluster deleted, verify clean |

A method note worth keeping: twice today I used the wrong instrument. I corrected each one on the live
system rather than by reasoning from it. pytest's progress line buffers for hours, so deployment files are
the liveness signal. **Auto Mode nodes do not appear in the account's `describe-instances`**, so "no nodes"
meant nothing until `kubectl get nodes` showed four Ready.

The runs rewrote six spike records, all legitimate new evidence, and two of them say something worth
keeping:

- `te/keep-warm.json`: `plain_start_hold_s` moved from 881.4 s to **898.5 s**. That is the rounded tail
  seen from outside. A plain start now holds its copy to the 900 s figure (measured 898.5). Before, it
  held to 883. The constant did what the change intended.
- `te/tei-throughput.json`: the CPU rate measured 1.959 inputs/s today against 2.073 yesterday, and the p4d
  rate 968.28 against 996.04 - about 6% of run-to-run spread. A pin at either measurement would have failed
  on the other day. That is exactly why `REF_IPS` is now rounded **down** (1.8 and 150), and why the gate
  refuses only an overestimate.

The rest are ordinary re-measurements: `idle-wake` (zero at 1235.9 s), `hp/frame` (a HyperPod create of
1340.1 s and a delete of 738.1), `m4/k3d-m4b` and `bench/xtarget`.

### 2026-11-23 — the README, rewritten in Simplified Technical English

The human asked for four things: drop the Status section, say that a local model can be deployed, simplify
"What it does" into bullets and examples, and write the whole file in Simplified Technical English style.

**Three claims in the old "Limits" list were stale, and the human caught two of them.** Each is now in the
README as what the code does:

- *"Not highly available: one model per endpoint, one copy on one instance. An update has downtime and no
  rollback."* `[models.<name>]` puts several models on one endpoint. `[scale] preset` takes `demo`, `warm`,
  `auto` or `fixed`. `min`/`max` are instances, up to 4, and each instance runs as many copies as its GPUs
  hold. At two or more copies an update replaces one copy at a time and keeps serving. Only the one-copy
  case has downtime, and the plan says so.
- *"SageMaker's detailed observability off."* `[metrics] detailed` defaults to **true**.
- The code and `examples/sagemaker-local-model/` already deployed your own model files, but the README never
  said so. `LocalSource` takes a folder in the Hugging Face layout. `S3Source` takes a prefix the account can
  read. The content digest is the revision, and gpubox copies nothing to a second place on disk.
- The README also missed `gpubox expose`. It prints a load-balancer manifest for an EKS deployment and never
  applies it (internal NLB by default, `--alb`, `--internet-facing`). It refuses a SageMaker or Bedrock
  deployment and gives the reason.

"What it does" is now a table of the seven things a person can deploy, each with the command that starts it,
then one short bullet for each remaining fact. The file lost the Status section and 500 words, and it gained
the local-model and `expose` facts.

The STE pass used the `Simplified Technical English` skill in its flavored mode: active voice, one idea per sentence, a 25-word
cap, no semicolons and no phrasal verbs. Its linter reports 0 hard violations in gpubox's own prose. Two
remain inside the one credential message the README quotes from the product. `tests/unit/test_skill.py` pins
that message word for word. A reword would break that guard and make the README
disagree with what gpubox prints.

Those guards earned their keep. Five pinned phrases broke during the rewrite (the consent sentence, the skill
install and update lines, the `-g` sentence, "On gpubox's own path, the plan you approve", and "A page that
showed an older plan can't approve a newer one"). Each failure named the phrase it wanted.

### 2026-11-23 — measured what the skill lets an agent do, and guarded it

The human said that with the skill an agent should be able to do anything. Since 2026-10-24 the working rules
require every user-facing option to go into `skills/gpubox-deploy/`. But no test enforced it. The
existing guards all check the other direction: every command the pack names exists in the CLI.

I measured it. I walked the Typer command tree against the pack's text. The pack covers the surface, with
four deliberate exceptions and two that are not real:

- **Covered:** every command and every visible option. A short alias counts as named (the pack writes
  `gpubox down -d <id>`, never `--deployment`), and a plan-filing command counts in its `request` form
  (`gpubox request cluster delete`, which is what an agent should run).
- **Kept from the agent on purpose:** `approve --refuse-damaged`, and `ui --port`, `--host` and
  `--allow-host`. The person approves, not the agent, and `--host` puts the dashboard on the network. The
  pack's own never-list names `gpubox approve`, `gpubox ui` and `gpubox config set` or `unset`.
- **Not real:** `gpubox help` is Typer's own, and `cluster create --gpu` is `hidden=True`, a retired flag kept
  only so it refuses clearly instead of printing "no such option".

Two new guards keep this true. `test_the_skill_names_every_command_and_option_the_agent_may_use` fails when a
new option reaches the CLI without reaching the pack. `test_every_person_only_option_is_one_the_pack_tells_
the_agent_to_leave_alone` stops the exception list becoming a hiding place: every command in it must appear
in the pack's own never-list.

So the answer to the human is yes, with one qualification worth keeping: an agent can **file** every plan,
including a cluster's create and delete, but it can approve none of them, cannot open the dashboard, and
cannot change the person's config. That is the security model, not a gap.

### 2026-11-23 — the account-info guard's home check was dead, and two docs held a real path

The human chose to squash the history into one commit and then run a security check. The check found two real
leaks, and the reason they survived is worth more than the leaks themselves.

`tests/unit/test_no_account_info.py` refuses this machine's home path in any tracked file. It read
`Path.home()` **at test time**. `tests/conftest.py` moves `HOME` to a session temp directory, so that no
test can reach the real one. The check therefore compared every file against a temp path and found nothing,
for as long as both existed. An independent sweep found what it missed:

- `docs/plans/2026-10-19-recommend-benchmark.md` held an absolute workspace path with the user name in it.
- `docs/research/2026-10-23-sglang-diffusion.md` held an absolute home path with the user name in it.

Both now use `<repo>` and `<home>`. The guard now reads `conftest.REAL_HOME`, the home captured at import
before the move. It also refuses the user name wherever the name reads as a path component. That second rule
is the one that catches a workspace path. No home prefix ever would, because a workspace is not under home.

The rest of the sweep was clean. I judged each class rather than counted it:

| Checked | Result |
|---|---|
| Every value in `.env` (account, both profiles, the admin role, the HF token, the capacity reservation) | absent from all 1,371 tracked files |
| 12-digit numbers | all 55 in the allowlist are AWS-owned public registries. Our test account is in neither the allowlist nor the file |
| `AKIA`/`ASIA` keys | 3 synthetic strings, one of them AWS's documented `AKIAIOSFODNN7EXAMPLE` |
| PEM private keys | header strings only, in the list of patterns the bundle guard refuses to stage |
| Email addresses | `example.com` and `example.invalid` fixtures, plus a vendored npm package's upstream metadata |
| `.env` itself | not tracked, and ignored |

Then the squash: the repo's whole tree became its own starting point, so nothing from before the scrubbing
rules can leave this machine.

**Verified after the squash, against what `HEAD` holds** (read with `git cat-file`, not from the working
tree), across all 1,371 committed files:

- No value from `.env` appears: not the account, either profile, the admin role, the HF token or the
  capacity reservation.
- No 12-digit number outside the allowlist of 55 AWS-owned public registries.
- No access key: the three `AKIA` strings are synthetic, one of them AWS's documented example.
- No PEM private-key body, only the header strings the bundle guard matches on.
- No home or workspace path, and no user name as a path component.
- Nothing that should never be committed: no `.env`, no `.integration/`, no `build/`, no `kubeconfig`, no
  AWS config.
- Two refs exist and no stash. Only `main` carries the squashed commit.

One thing stays with the human: **the author is their own name and personal email.** This is the moment to
change that, if they would rather publish under another identity.

**The human's answer (2026-11-23):** keep their name and email, and publish themselves. No remote exists yet,
and publishing stays their own action.
## 2026-11-17 — The 2-node video path was a deadlock, and the file was on one pod

The other session found it. At my request they went into the live pods while the job hung. It is my bug end to end.
Their evidence, 30 minutes into a job: **all 16 GPUs at 0%**, rank 0 spinning at 121% CPU with `wchan` 0, rank 1
asleep on `futex_wait_queue`, no pod restart, no NCCL error, and no OOM. gpubox answered `GET /v1/videos` with
"running" 31 times a minute while both nodes billed. The weight copies were identical on both pods, yet node 0 held
~5 GB more resident per GPU.

Then the listing that ended it:

```
pod-0  /tmp/gpubox-sglang/in/   847791ec2ab74626b41d91c77d322de4.png   1109524 bytes   23:14   (job submission)
pod-1  /tmp/gpubox-sglang/in/   total 0                                                23:10   (pod start)
```

`request()` decodes a job's `images`/`videos`/`audios` to files under `--input-save-path`, and it hands SGLang the
**path** (`input_reference`). Every rank opens that path on its own disk, and a StatefulSet gives every pod its own
`/tmp`. So the conditioning image existed on the pod that took the HTTP request and nowhere else. The ranks that
could read it went ahead. The rest waited for a collective they never entered. Nothing failed loudly, because
nothing failed. It waited. The 5 GB gap is the conditioning state only node 0 ever built.

Why no test caught it. The 2026-11-11 spike that measured 1.81x was **text-to-video**, which has no input file at
all, and someone ran it by hand. Every multi-node test since has been text-to-video too. The feature worked for the
only shape anyone had tried.

The fix is in `Jobs.fanout`. Each input file goes to each peer pod's own adapter (`op: place`, over the pod DNS the
headless Service already provides) before anything posts the job. And **a pod that will not take a file refuses the
job** (`nodes-not-ready`, which names the pod and the file), rather than starts one that hangs. `place` accepts only
a name the adapter itself generates, so it can write nothing outside the input directory. One node is untouched. I
tested it with two real adapter servers on 127.0.0.1: a peer that takes the file, a peer that refuses the name, and a
peer that is gone.

**Confirmed on the cluster within the hour** (same session, same clip, deploy on `0c8b588e` with the staged
weights reused, ready in 8 min, smoke `network=efa`). The 1.1 MB PNG was present with the same name and byte count on
*both* pods, and **all 16 GPUs ran at 100%** two minutes after submit. Every earlier pair run sat at 0% on all 16,
with an empty input directory on pod-1. That is the first conditioned multi-node job this code has ever actually
run. The job time for the identical clip against the 903.1 s one-node baseline is still to come.

Still unknown and worth a plain statement: whether the **output** side has the mirror problem. SGLang writes the
result under `--output-path`, which is also pod-local. If a rank other than 0 writes any part of it, `fetch` will not
find it. The next 2-node run answers that. It is the first thing to examine if the job completes but the fetch does
not.

## 2026-11-17 — `[eks] nodes = 2` was buying nothing, and my diagnosis of it was wrong

The person who hit it measured this end to end through gpubox on a **gpubox-made** cluster, with the same prompt and
seed both ways. **One node delivered the clip in 903.1 s. Two nodes were still running at ≥ 23.9 min with no clip at
all.** Their conditions are recorded in `docs/spikes/bench/eks-sglang-gpubox-cluster.json`, with the account ID and
cluster name stripped. The repo's guard test fails on a 12-digit number, and a benchmark note is no reason to make an
exception.

**The cause I published here was wrong, and this entry corrects the record rather than drops it quietly.** I wrote
that `targets/sagemaker/engine_env.py:314` renders `--num-gpus` as one node's GPUs (8 on a p4d), while the adapter
adds `--nnodes 2`, so SGLang heard that the world was eight. That line does render 8. Then `eks/sglang.spread()`
rewrites the whole argv over the nodes before anything renders the StatefulSet, and it has done that since
2026-11-11. I had read the SageMaker render and reasoned about the EKS path instead of read it.

What the deployment actually ran, from its own `plan.json`:

```
--num-gpus 16  --ulysses-degree 8  --ring-degree 2  --hsdp-shard-dim 8  --hsdp-replicate-dim 2
--use-fsdp-inference true  --performance-mode manual  --layerwise-offload-components default
--warmup-mode off  --encoder-parallel replicate
```

That is the job's whole world, and the 2026-11-11 spike's own 1.81x split. So the two items the other session waited
for were already shipped, and **I had them waiting for nothing**. A one-command read of the plan they had
already written would have told me that before I wrote the entry. The lesson is to read the artefact the run
produced, and not the code path I expect it to take.

That leaves the real question open: why was the pair slower? Three things differ from the spike, and the third is
mine. The first is 50 steps against the spike's 10. The second is Ref2VA with an image condition against
text-to-video. The third is that **above one node gpubox forces `NODE_FLAGS`** (`manual` mode,
`layerwise-offload-components default`, `warmup-mode off`, `encoder-parallel replicate`), while the one-node run used
SGLang's `auto`. So the pair changed the performance mode *and* the node count at once. That confound is in gpubox's
own rendering, not in how the run was conducted. The next measurement is one node at
`performance_mode = "manual"`, which separates the two, before anyone buys another pair.

### The defect that was really there: the wrong refusal, in the wrong order

gpubox refused their override attempt with `gpus-dont-split`, "Ulysses × ring must make a replica's 8 GPUs". That was
for `ulysses_degree = 8, ring_degree = 2`, which is the correct split over two p4d. The layout runs first and knows
nothing of nodes. So it measured their split against one node, and it named a product they must not set. The rule
they had actually hit is that `[eks] nodes` sets the layout itself. That message is what sent them to search for a
gpubox bug.

The fix asks the question in the right order. `sglang.plan` now calls `sglang.refuse_layout_args(nodes, args)` at its
top, before the render, and `refuse_nodes` delegates to it, so one place holds the message. It is four lines, and
the layout stays node-blind on purpose. `spread()` already does the node arithmetic. To thread `[eks] nodes`
through `sglang_layout`, with the per-node host-memory accounting it would then need, buys nothing a user can see.
**That planned work is dropped**, which is the second correction in this entry.

Two corrections from the same person changed what I fixed, and both are worth keeping. `Using network Libfabric` is
**not** proof of EFA, because libfabric also runs over the tcp provider. The test is
`NET/OFI Selected provider is efa`, which gpubox's own `nccl_network` does check, and which I had wrongly described
to them as Libfabric against Socket. And their blocked override is what exposed the layer below.

### A silent index wipe, found while chasing a non-bug

They also reported a deployment that vanished from the ledger, and then retracted it. Their human had run
`gpubox down`. The retraction was right about the cause, but the hunt found something real. Both down paths only ever
*mark* `state="deleted"` (`targets/eks/teardown.py:414`, `targets/sagemaker/teardown.py:637`), and nothing anywhere
removes an index entry. So a plain `down` cannot make `gpubox status` answer "unknown deployment". That sent me to
the `load_index` change from earlier the same day:

```python
return _read_json(root() / "index.json") or {"v": 1, "deployments": {}}  # before
```

`update_index` writes back whatever `load_index` returns. So gpubox would read any falsy value — `{}`, `[]`, `null`,
a dict with no `deployments` — as "no index yet", and the next write would replace **every** deployment with
the one it adds. It would do that silently, and the ledgers left behind would keep billing with nothing to watch
them. The old code raised `KeyError` on that path. My audit fix turned a loud failure into a quiet total loss. Now
only a **missing file** is an empty index. `lexists` checks that, rather than a None return, because a file that
holds the text `null` also parses to None. gpubox refuses anything else, with the path and a fix that says the
deployments directory still holds what was listed.

I could not reproduce the loss from gpubox's own writes, and I do not claim this was their cause. It is a
hazard I introduced and removed.

## 2026-11-17 — A multi-node rank died and gpubox could not say why: ~$70 of p4d time

A person who ran a 33B video model on `[eks] nodes = 2` hit this twice. A job hung about 30 minutes. Then status
said `pod gpubox-<id>-1 restarted 1 time(s), and the other nodes' ranks lost it, so jobs hang`. There was no OOM, no
traceback and no exit code anywhere. They found the cause by hand with `kubectl`, and the hunt cost about **$70 of
p4d time**. Four agents read the subsystems. The person then confirmed the top candidate with hard evidence.

**The root cause was the node, and no pod status can show it.** The node reported
`NetworkingReady=False (InterfaceNotUp)`, which is a p4d EFA interface that never started. Meanwhile `Ready` stayed
`True` and the GPUs were fine. So Kubernetes kept scheduling to it, and AWS's Auto Mode auto-repair had not replaced
it 20 minutes on. NCCL could not form the group, SGLang exited, and the kubelet restarted the container in place,
again and again. `restartCount` reached 6, with `exitCode 1` and `reason Error`, and the previous container ended
`sglang serve exited 1: EOFError` after a `DistBackendError`.

Three of my own hypotheses were wrong, and the code said so:

- **A liveness probe that kills a slow load.** There is no liveness probe and no startup probe at all. There is only
  readiness, which cannot kill, behind `publishNotReadyAddresses`. That is deliberate, because SGLang loads for
  minutes.
- **Karpenter drift** from a nodepool change an hour earlier. `karpenter.sh/do-not-disrupt` is on the template.
- **Auto Mode replacing the node**, which was my own first reading of the `InterfaceNotUp` evidence. A replacement
  *deletes* the pod, so the new one would show `restartCount 0`. They saw `1`, which is a restart in place. The
  interface was still the cause, one step further upstream.

Four fixes, each from a thing that actually cost time:

1. **gpubox captures the reason when it detects the failure** (`sglang.restarted`). The pod status already held
   `lastState.terminated`, and the error threw it away. It now reads
   `restarted 6 time(s) (Error, exit code 1)`. This matters because the record does not keep: `--previous` holds
   one container, so by the third restart the first reason is gone for good. One more thing is worth knowing. When
   something kills the SGLang *child*, the container exits `1`/`Error` and never `OOMKilled`, because the adapter is
   pid 1. So a host OOM looks causeless. The error now states the reason rather than invites a person to read it
   later.
2. **gpubox names the node's own conditions** (`sglang.with_node_health`, wired into the deploy's poll and into
   `status`). An unhealthy node is the cause a pod cannot report, so the cause now ends `the node it runs on reports
   NetworkingReady is False (InterfaceNotUp)`, and the fix says AWS replaces such a node on its own schedule, which
   can be 20 minutes or never. The read is spelled with **both** flags — `--kubeconfig ~/.gpubox/kubeconfig
   --context ...` — because gpubox keeps its own kubeconfig and `KUBECONFIG` alone left their kubectl pointed at
   `localhost:8080`. gpubox scrubs the context, so no account ID reaches the text.
3. **A job now fails fast instead of hangs** (`invoke/eks.ready`). Nothing watched the pods while a job ran, because
   the poll read only the StatefulSet. So a lost rank hung until a person happened to run `status`. The ~30 minutes
   was not a timeout at all. The job path polls at 45 s with a 4-hour deadline, so alone it would have polled
   for four hours. One pods read per call, the same one `status` already makes, ends it in one poll. One effect is
   known and accepted: the state is sticky, so after a restart gpubox refuses every invoke until stop+start,
   including a fetch of a clip that finished before the restart.
4. **`gpubox logs` reads a dead run by its last lines, not by the window** (`logs.window_args`). A dead run ends
   before the window begins, by definition. So `--since 1h` hid exactly what they wanted and showed the
   live pod's retry noise instead. A previous read is now `--tail=200`, with no window. And when the log is already
   gone, the output says so (`logs.gone_note`) instead of a silent skip, which had read as
   "nothing went wrong".

Also: `engine_changed`'s fix now leads with the cheap route. A change of `[eks] nodes` from 2 to 1 turns a
StatefulSet into a RayService, which gpubox refuses under one ID. That refusal is load-bearing. Five call sites read
"did this ledger *ever* hold a StatefulSet", and `teardown.py:386` would make `down` miss an orphaned RayCluster and
leave a p4d billing. But the person does not have to pay the restage. Deploy the new setup under a **new** ID first,
then down the old one. Weights are content-keyed and shared, so nothing is staged twice. The order matters, and the
fix says so.

**Then the person found the decisive thing: it is every p4d in that cluster, and never a CPU node.** Both p4d report
`NetworkingReady=False (InterfaceNotUp)` on `eth1`. The condition appears about 5 minutes *after* the deploy goes
ready with the EFA smoke passing. And a `stop` + `start` gave a fresh partner node with `eth1` down too. So it
is systematic to EFA nodes on that cluster, and not a bad machine.

That gave me a fact worth keeping: **our own spike already proved this works.** `docs/spikes/bench/eks-sglang.json`
(2026-11-11) ran the same model on 2 p4d with EFA under Auto Mode: `job_s 110.3` against `199.3` on one node, 1.81x,
"NCCL took OFI SENDRECV, 4 NICs". But that ran on the **shared** cluster with a hand-made StatefulSet, and not on a
gpubox-made one. So the open question is now narrow and answerable. What differs between the cluster that validated
the EFA path and the cluster gpubox builds? A read ruled three things out. gpubox sets no
`advancedNetworking.networkInterfaces` at all, because the `gpubox-gpu` NodeClass copies Auto Mode's own default spec
and adds only capacity reservations, which is what AWS recommends for the dynamic EFA path. gpubox deliberately asks
for no hugepages, which the 2026-10-30 spike records, and it sets `FI_EFA_USE_HUGE_PAGE=0` instead. And the VPC is
CDK's default /19 subnets, so there is no IP shortage for the extra ENIs. A proper answer needs a real p4d pair on a
gpubox-made cluster, with the node conditions watched from the start. That is the maintainer's money, so it is their
call.

**I added a deploy gate on that condition and removed it the same day, which is the real lesson here.**
`check_nodes_healthy` (7b4804e9) refused a multi-node deploy whose ranks sat on a node that reports an unhealthy
condition. The argument was that ready 19:14, condition 19:19 and job dead 20:20 cannot be a coincidence, and that
`ready` only ever asks rank 0's `/ping`, which needs no peer. I recorded at the time that I held it loosely, because
an `efa-only` interface takes no IP **by design**. So a healthy EFA node that reports `InterfaceNotUp` was
conceivable.

It was not only conceivable. It is what happens. The person measured it within the hour. Every p4d of that cluster
reports `NetworkingReady=False (InterfaceNotUp)`, with a *different* MAC on the second pair, so it is every p4d the
cluster launches. On those same nodes NCCL logged **`Using network Libfabric` 208 times**, with
`via NET/Libfabric/1/GDRDMA`, `/2/` and `/3/`, and **no `Socket` line at all**. Meanwhile a cross-node job ran past
the point where it had died before. EFA with GPUDirect RDMA is live on an interface the node agent calls down.

So the gate is gone (`b942ac57`'s successor). It would have refused **every** multi-node GPU deploy on a
gpubox-made cluster, which is the worst kind of bug: one that blocks working work in the name of safety. gpubox
still reads the node condition and still reports it, as **context and never a verdict**. The cause says "its node
says NetworkingReady is False (InterfaceNotUp)". The fix now says plainly that this may be a red herring, and it
names the signal that actually separates a dead fabric from a working one: NCCL's own `Using network` line,
Libfabric against Socket. A guard test pins that no gate comes back.

The measurement corrected two things I had wrong. `InterfaceNotUp` is not evidence of a broken fabric, and
**the original failure's cause is therefore still unknown**. The shape is known: one rank's SGLang exited,
the survivors could not re-form the group, and it crash-looped. Why the first one died is not known. I would rather
record that honestly than leave a tidy story that the next person trusts.

**And a crash in a person's hands, from the same deployment** (traceback `c0d3d96330f4`). `gpubox start` on a
*running* `nodes = 2` deployment died with `internal-error / StopIteration`. `lifecycle_plan` gives such a start no
request, because there is nothing to apply. Meanwhile `_scale` smokes a start anyway, on purpose and documented. So
`smoke()` searched an empty list for the plan's StatefulSet request. The fault is pre-existing. Single node
never hit it, because that path is a RayService and looks for no StatefulSet request. `network()` on the next line
already had an `if reqs` guard, and the smoke never got the same treatment. The heads now come from the plan when
it carries the request, and from the deployed StatefulSet when it does not. That is the same source `gpubox invoke`
reads (`invoke.eks.ready`). A skip of the smoke would have been the wrong fix, because a start's smoke is the only
thing that confirms the copy answers.

The crash lost nothing, which was worth a quick word to the person so they could keep working. `smoke()` is
read-only, and `workload.record` writes the ledger's plan record before it. The one visible effect was the
`except` path, which set the index state to `failed`. The next `gpubox status` corrected that from the live cluster.

Still open from that report. A start prints `start succeeded` and then `smoke failed`, which is accurate per phase.
The start phase did succeed, and the command exits non-zero. But a person who skims two "succeeded" lines can miss
the third. That is about how every command's result line reads, not only this one, so it is separate work.

Still open, filed and not fixed. Rank > 0's `/ping` answers ok without a check that SGLang loaded, and the smoke and
the EFA check only ever talk to rank 0. So "ready, network=efa" says nothing about the second node. A
`gpubox restart` that signals pid 1 in each pod would also recover in weight-load time with no restage, because a
container restart keeps the pod's emptyDirs while stop+start restages 144 GB. In-place auto-recovery of a lost rank
is **not** possible. Ranks are pinned at process start, there is no elastic agent, SGLang 0.5.22 cannot abort a
running job, and the survivor's communicators stay bound to the dead peer.

## 2026-11-17 — `gpubox ui` behind a port forward: the Host check now reads the name

The human hit `403 bad-host` from an agent's browser panel, even with `--allow-host panel-loopback.localtest.me`. The
error could not say why. gpubox deliberately keeps host names out of its errors, so it withheld the one fact a person
needs to debug it. The diagnosis took a throwaway loopback echo server on the forwarded port, and that printed
the answer in one line:

```
HOST='127.0.0.1:54840'
```

The panel forwards in on a port it allocates itself. The **name** (`127.0.0.1`) was always allowed. The **port** was
the forward's, not gpubox's 8000. It is a new ephemeral port every launch, so no `--allow-host` value could
match it. `localhost` would not have helped either, because gpubox refuses every name once the port differs. VS Code
forwarding and `ssh -L` with a mismatched local port break in the same way, which makes this a whole class and not
one tool.

Two false leads are worth recording, because both cost time. I first assumed a stale global binary. It *was* six days
old, a non-editable `uv tool install` from 2026-11-11, and I reinstalled it. That was not the cause. I then
assumed the panel proxies port 8000 generically. It does not. It forwards only ports a process in **its own** session
opened. That is why nothing I started from my tool was ever reachable, and why it refused port 8111 outright.

`web.host_part` now takes the name from a Host header or an Origin authority, and the three gates compare that: the
page check, the Origin check and `/r/`'s. Rebinding protection is unchanged, because rebinding turns on the name. A
hostile resolver can aim its own name at 127.0.0.1, but it cannot make a browser send a name this launch never
printed. I verified both directions. `Host: 127.0.0.1:54840` is 200. And gpubox still refuses `evil.example`,
`127.0.0.1.evil.example` and an `https://` Origin on any port. The token, cookie, CSRF and Sec-Fetch-Site checks
never moved.

The human chose the simple rule, which is the name only on every bind, over the narrower one I recommended, which
drops the port for loopback literals only. `docs/product-decisions.md` records the difference: gpubox now answers a
`--allow-host` name on any port that reaches the server. `allowed_hosts` in `gpubox ui --json` is names without ports
now, which is what the allowlist holds. `links` is unchanged, so nothing an agent opens moved.

**Then the page loaded and approve failed `403 csrf`.** It is the same fault one layer up, and the human found it
when they tapped the button. The cookie names carry gpubox's port on purpose. Browsers do not keep cookies apart by
port, so two launches on one host would overwrite each other's session (audit ui.1). But `consent.html` and
`playground.html` built the name from the browser's `location.port`. Behind the forward the page looked for
`gpubox_csrf_54840` while the server had set `gpubox_csrf_8000`. It found nothing and posted an empty token. The
server now puts its own port into the page (`web.page`, beside the CSP nonce), because the page cannot work it out.
The browser always sent the cookie, because a cookie is scoped to the host and not the port. So only the name lookup
was wrong, and the CSRF rule itself did not move. A real approve POST through a forwarded Host proves it:
`403 csrf` before, and past the gate after.

Worth keeping as a pattern. "the browser's port is not the server's port" broke three things in a row here: the
Host check, the Origin check and the CSRF cookie name. Each one had quietly assumed the two were equal. Any
future page value that comes from `location` deserves the same question.

## 2026-11-17 — The rest of the audit, fixed by seven agents in parallel

The human asked for the remaining 14 findings to go faster, so I ran them as a workflow: **seven fixers grouped so
that no two touch the same file, then one independent reviewer per group**. Each reviewer asked whether the change is
minimal, whether it reused the helper that already existed, and, the question that matters most, **whether the new
test would fail without the source change**. Ten verdicts came back sound, and four faulted. Every fault was real,
and this entry handles each one. No agent committed, and none touched a baseline.

Fixed:

8. **`gpubox logs` read no SGLang container** (`targets/eks/logs.py`). An SGLang deployment's pod runs a container
   named `sglang`, and the reader knew only `ray-head`, `ray-worker` and the submitter. So a timeout whose own fix
   text says "run `gpubox logs`" sent the person to a command that showed them nothing of the engine that timed out.
9. **The namespace-quota check under-counted a pod's memory** (`targets/eks/preflight.py`). It summed the
   containers and skipped the init containers. But Kubernetes charges a pod the *larger* of the two, and the weights
   fetch's own limit is above a small GPU worker's. So the check passed a deploy that the quota then refused, at
   apply. The count is now Kubernetes' own rule. The per-container ask moved into `ask()`, so both halves use one
   copy.
10. **A plan with more than 64 workers crashed** (`targets/eks/render.py`). `head_size` steps up to
    `EKS_MAX_REPLICAS` and then ran out of steps with `StopIteration`, which is an internal error and not a cause. A
    HyperPod plan reaches it: it sums the user's own `config.yaml` `max_replicas` before any render refuses the
    count. It now refuses at plan time and names the number to lower.
11. **Two commands rewrote the kubeconfig with no lock** (`targets/cluster/spec.py`). Two cluster commands read
    `~/.gpubox/kubeconfig`, each added its entry, and the later write dropped the other's. So a cluster gpubox made
    became unreachable through gpubox's own kubeconfig. Both the add and the remove now take the same `state.dir_lock`
    the index has used all along.
12. **A non-ASCII `Content-Length` killed the adapter's request thread** (`sglang_adapter/adapter.py`). `isdigit()`
    is true for `'\xb2'`, which `int()` then refuses. One unlucky header, and the thread died instead of an answer of
    400. The fix is one `isascii()`. The manifest digest moved with it, because the deployment bundles the adapter.
    So I regenerated the two sglang baselines, and the whole diff is that digest and the hashes that come from it.
13. **A readable but non-object image config crashed `plan`** (`targets/sagemaker/own_image.py`) with
    `AttributeError` instead of the `config_unread` note the unreadable case already had. Plus a duplicate dead
    `TYPE_CHECKING` block in `sagemaker/lifecycle.py`.
14. **`modules.json` paths with `./` or a trailing slash** (`detect/configs.py`, and two more readers). A model's own
    `modules.json` may write its module path `./2_Dense`, `2_Dense` or `2_Dense/`. gpubox asked the Hub for the raw
    string, so it requested a `./`-prefixed module's `config.json` under a name the Hub does not list, and that never
    came back. The fixer repaired the fetch and the pooling lookup. **Its reviewer found a third reader the fixer had
    missed**, and the hand-off the fixer wrote would have left it broken. So the helper is now public
    (`module_prefix`), and all four sites use it. They include `contracts/select/pooling._dense_loads`, where vLLM
    refused a Dense repo it can serve, and `targets/prepare.embedding_limits`, where the `/v1/embeddings` batch came
    from `hidden_size` instead of the Dense layer's `out_features`. I checked that both new assertions really are
    pins: I reverted each source change and watched them fail.
15. **The dashboard dropped a deleted cluster's receipt cost** (`ui/deployment_routes.py`). A cluster delete prices
    its own parts in `usd_fixed`, and the reader did not know that field, so the page said "not priced". The reviewer
    then caught that the fix made the page *lie*. The frontend returns `Cost: at most $3.0000` for any final cost,
    and a cluster's own parts bound nothing, because its nodes billed above them. So the receipt now carries
    `basis: "own-parts"` with the number, and `costLine` tests `basis` before `final`. That is one branch for both,
    the way the CLI already words it.
16. **The playground ignored the `[models]` slot** (`ui/playground.py`). The page's invoke built the call for
    `gpubox-<id>`, while the deployed endpoint is `gpubox-<id>-m0`. So a `[models]` deployment's page called an
    endpoint that does not exist, and it always read the wake as `start`. The reviewer's fault here was that the fix
    broke the AST guard which pins this very wiring. The guard now pins the slot the page passes.

17. **The session policy could overflow STS *after* the approval** (`targets/sagemaker/target.py`,
    `session_policy.py`). This is the last finding, and the one with the most user harm. STS refuses a session policy
    over 2,048 characters, and gpubox's plan-time guard was gated on `if fallbacks and not policy_fits(...)`. So with
    no instance pools, which is any CPU type and any GPU type with no pool, **nothing measured the policy until the
    apply**. And even with pools, nothing re-measured the fallback rebuild. An ordinary deploy reaches it. A
    26-character deployment ID with an S3 weights source and two SSE-KMS keys on its objects is 2,073 characters. The
    person approved a plan and then watched it fail. gpubox now calls `policy_fits` for every plan, and it re-measures
    the rebuild. Its reviewer found two real faults. First, the fix text sent a person with two KMS keys to shorten
    their S3 prefix, which still does not fit (measured: 2,059 after the prefix shrank to nothing), so it now names
    all three terms. Second, **the gate itself had no pin**. `DeployPlanner.plan` needs real AWS reads and mocks are
    banned, so I added an AST test on the call's shape, and I checked that the gate put back turns it red. The
    end-to-end proof is a real deploy.

Two findings are deliberately **not** fixed, both because a reviewer showed the finding was wrong about the layer:

- **`_private_dir` chmods a symlink's target.** The audit asked for a refusal. That would have broken a person
  who links `~/.gpubox`, or the cache or staging folders, onto a bigger disk. `consent._deployments()` follows the
  links *above* `deployments` on purpose, and two tests pin that. What must never be followed is a link *below* the
  state root. `safe_read.open_dir` already walks those one no-follow level at a time, and that is what `consent.py`
  uses. The reason is now a comment at the function, with a test that pins the policy, so the next audit does not
  reopen it.
- **The manifest linter leaves `requests.cpu`/`memory` and the worker's `nodeSelector` unbounded.** The observation
  is accurate, but it is a product rule and not a bug. Input the linter never sees drives both fields: the user's own
  `[eks] node_selector` table, `head_cpu`/`head_memory`, and a live HyperPod room measurement. A bound on them needs
  either the `AppConfig` threaded through `LintPolicy` into five callers, or a maintainer's decision on a flat
  ceiling.

## 2026-11-17 — Whole-repo audit, and the first three fixes from it

Eight trials and the new guards cover the paths I knew to look at. I audited the 66k lines under `src/gpubox` for the
paths I had not. Nine agents ran. Seven read one bounded subsystem each: the SageMaker write path, SageMaker lifecycle
and money, EKS, the core state machine, ship and invoke, model facts and the CLI, the UI and other surfaces. The other
**two were independent skeptics whose job was to refute every finding**, because a false finding that reaches the
maintainer costs a change to working code. All of them were read-only: no edits, no git, no test run, no cloud call.

**22 findings, 21 survived both skeptics, 1 refuted.** The skeptics did real work and did not rubber-stamp. They
corrected an auditor's claim that a delete was "never called": it fires on the success path, and only a failure skips
it. They also lowered four severities. The one refusal was "dead code kept alive by its own test". The function is
reachable.

Fixed so far, each verified against the code myself first:

1. **A pooling gate matched a suffix, not a class** (`contracts/select/pooling.py`, `serve_runtime/stub_embed.py`,
   `targets/prepare.py`). A `modules.json` `type` names a class. Three gates compared the end of that string. A
   repo's own `AttentionPooling` or `MeanPooling` therefore passed as the library's own `Pooling` module. TEI, vLLM or
   the Ray embeddings app then pooled its own way. That is the silently-wrong-vectors case those refusals exist to
   prevent. The gates now compare the type's last dotted part. `prepare.py` read `out_features` the same loose way, so
   a repo's own `MyDense` could set the vector's size.
2. **`[models]` extras inherited the main model's weights source** (`targets/sagemaker/models.py`). `models_inputs`
   resets a long list of fields per extra, but not `weights_source`. Every extra is a Hub read. gpubox therefore sent
   an extra at the main model's folder or prefix with its own Hub oids, and the apply refused every file as
   `hub-mismatch`. A `source` + `[models]` config could never deploy, and said so only after the approval.
3. **Job results left in S3 after `down`** (`targets/eks/`, `targets/sagemaker/render.py`, `names_lint.py`). A job
   that ends normally deletes its own result. A failed, timed-out or interrupted one left it under `jobs/<id>/`, and
   **nothing ever removed it**. The down's blob release only covers what the ledger staged. The EKS down now plans
   that prefix for a deployment that serves jobs (`serves_jobs`). It applies the prefix delete a run's outputs use,
   and `names_lint` holds it to this deployment's own prefix. The card names the row.

Two notes on the work itself. The repo's own model-agnostic guard caught my *comments* naming a model library, which
was fair. Two unrelated fixtures also changed hashes, which looked alarming until I traced it. `stub_embed.py` goes
into the deployment, so its digest is part of the rendered manifest. That is benign. I updated both pins with the
reason rather than regenerate them blindly.

4. **The identity pin wrote two account IDs into events** (`targets/sagemaker/aws.py`). A cause reaches
   `events.ndjson` and the UI, which carry no account ID, name or ARN (spec 6). `aws_session.scrub` exists for the
   ones AWS writes, and gpubox applies it only to AWS-sourced messages, never to its own. `pin()` named both accounts
   in plain text, while `writer.check_identity` raises the *same code* and holds them back on purpose. The cause now
   says which of the two does not match (account, region, or both), and never the values. Its test asserts that no
   12-digit number reaches the cause or the fix. The repo's own guard then caught the placeholder I had invented for
   the test, so the test uses the allowlisted `222222222222`.
5. **`down`'s sweep called the deployment's own log groups foreign** (`targets/sagemaker/teardown.py`).
   `CreateLogGroup` returns no ARN, so the ledger records the two groups every deploy makes without one. `_arn_kind`
   could read a SageMaker or a CloudWatch-alarm ARN, but not a logs ARN. The tag index lags a delete, which is the lag
   the sweep is written around. After a normal `down` it therefore still listed both groups, `kind` came back None,
   and the blind branch reported them as `foreign-match`. gpubox told the person it found resources it did not make,
   on the receipt whose whole job is to say nothing is left. `_arn_kind` now reads the one ARN shape gpubox makes
   outside SageMaker. A ledger group drops out, and another deployment's group still goes through the Describe check.

6. **An error raised inside the error mapper lost the real one** (`phases.py`). `alternatives` and `idle_tail` are
   advice fields and are not in `plan.HASHED`. The code read both raw: `instances.load()[t]` and
   `instances.rates(region)[t]` in `with_alternative`, and `tail['to_zero_copies_s'] / 60` in `armed_note`. An
   instance type this build's catalog or this region's rates do not hold raised `KeyError` **inside the mapper, while
   the mapper turned another error into advice**. A plan pinned on disk by another version is enough, because
   `gpubox.toml` and the stack may change between releases. The internal-error "report a bug" then replaced the
   capacity error, whose fix is what tells the person what to do while the endpoint still bills. Both fields now
   validate first, and reuse `card.cost.number` as the plan's other untrusted numbers do. The test runs six odd
   `alternatives` values (unknown type, a type with no rate in that region, a bare string, None, `[None]`). It asserts
   that the capacity error's own cause and fix survive each one.
7. **The fill-the-node idle tail quoted the wrong mechanism** (`targets/sagemaker/lifecycle.py` and its three call
   sites). At `k > 1` the deploy renders the idle pair (`render.idle_periods`: 15 one-minute periods), and **that
   alarm** releases the copy, not target tracking. `idle_tail_for` took no `k` and returned the k = 1 target-tracking
   measurement. The card therefore promised that billing stopped at about 12.7 and 25.4 minutes, when the alarm does
   not fire until 15 minutes plus its lag. It promised the person their money stopped *sooner* than it does.
   `idle_tail_for` now takes `per_instance` and reuses the branch an explicit `idle_after` already had. `finish`,
   `plan_lifecycle` and `plan_idle` pass the k they already hold. The test pins the k > 1 tail to the alarm's tail. It
   also pins that an explicit `idle_after` still wins at any k, and that the k > 1 tail is never shorter than target
   tracking's.

Still to work through, the smaller ones. The kubeconfig read-modify-write has no lock, and `load_index` has no size
cap. `_private_dir` chmods a symlink's target. An own-image config blob crashes `plan` with `AttributeError`, and a
`modules.json` path with a `./` prefix is never read. The namespace-quota check skips init containers, and the
manifest linter leaves cpu/memory unbounded. A non-ASCII `Content-Length` crashes the adapter's request thread. The
dashboard drops a priced cluster receipt, the playground ignores the `[models]` slot, and one `TYPE_CHECKING` import
is a duplicate.

## 2026-11-17 — The last three agent-facing plan lines are pinned too

The check from the previous entry named three lines it could not see, because no fixture built a plan that prints
them. All three are now pinned, so the check covers every line the skill sends the agent to:

- `sagemaker_own_weights`: weights from an S3 prefix, so plan prints `weights:` with the source, its size, its digest
  and its bill. The source goes in through `Inputs.weights_source`, which is what `ship.sources.request_fields` gives
  the renderer. The pinned request is therefore the product's own, not one written in the test. My first attempt
  appended a hand-built request and failed on a missing `api` key. That was the fixture lying, not the code breaking.
- `sagemaker_gated`: a gated repo, so plan prints `access:` ("gated (auto approval), licence apache-2.0; your Hugging
  Face login can read it…"). `access` is a `build_plan` keyword, not a `TargetPlan` field, so this case renders the
  doc itself instead of going through `plan_doc`.
- `sagemaker_from_run`: `deploy --from-run`'s verdict, so plan prints `eval gate:` ("passed for tune-0a1b2c-1: f1 base
  0.3612 -> tuned 0.8043 (n=120 units, gain +0.4431; …)").

`NO_FIXTURE_YET` is gone. The check now also asserts that **every** candidate label is pinned by some fixture, so it
cannot quietly weaken. A label no fixture exercises would otherwise pass the first assertion for the wrong reason. I
dropped an equality assertion I had written first. The skill names 7 of the 9 candidate labels and does not use
`routes:` or `timeout:` as labels at all, so requiring equality was brittle for no gain.

Proved by deleting the `access:` line from the pin: the check fails, and passes again when it is back.

## 2026-11-17 — What the agent reads is now pinned, and the trial-24 fault class has a guard

Trials 24 and 25 kept finding one shape of fault: **the skill sends the agent to a line gpubox does not print there.**
Trial 24's was the sharpest. SKILL.md step 3 told the agent to read a cheaper instance type off the plan's `cost:`
line, so an agent that followed it relayed no cheaper type at all. I had recorded that as "a `cost:` line that plans
do not print". Running it down exactly shows something more useful.

There are **two renderings**, and the skill's prose mixes them:

- `card.view.card_lines` is the approval card, which both consent surfaces show the **person**. It has `cost:`,
  `deletes:`, `where:`, `runs:` and a `weights:` row of its own.
- `cli.lifecycle._plan_lines` is what `gpubox plan` prints, which is all the **agent** ever reads. It has no `cost:`
  line. It prints `run cost:` instead.

Every baseline pinned the card. Nothing pinned `_plan_lines`. What the agent reads could therefore drift from what the
skill tells it to read, with the whole suite green. That is exactly how the trial-24 fault survived.

- `baseline/*.json` now hold `plan_text` beside `card`, for all 13 target/engine fixtures.
- `test_every_plan_line_the_skill_sends_the_agent_to_is_printed_by_plan` checks the labels the skill sends the agent
  to against that pin. It also refuses an unattributed `` `cost:` ``. Naming it as *the card's* line is fine, and
  deploy-details.md does. I proved it by putting trial 24's wording back: the test fails, and passes again on the fix.
- Checked and not a bug: the skill's `weights:` references are the own-weights line `EngineCard` emits (gpubox.toml's
  `source`), which `gpubox plan` does print. `access:` (a gated or private repo) and `eval gate:` (`deploy --from-run`)
  are printed too. No fixture builds a plan with any of the three, so `NO_FIXTURE_YET` names them. Pinning one of each
  would let the check cover them. The test fails if a fixture starts covering one, so the list cannot go stale.

Also checked, so it is on the record rather than guessed at. 20 real headless-Chromium tests already cover the UI's
person-facing path (`test_ui_browser.py`). They include the consent page's approve-with-nonce and "the card is what
`gpubox approve` prints", so the `gpubox ui` trial I had planned would have duplicated them. The README's sequence
reads correctly, and `test_every_gpubox_command_named_exists_in_the_cli` already guards its commands and flags.

## 2026-11-17 — The install a person actually does, checked

`uv tool install <path-to-clone>` is step 1 of README.md and of the skill, and **nothing tested it**. Every test runs
from the source tree, where `resources.files("gpubox")` finds `src/gpubox` whatever the packaging says. A data file
dropped from the wheel would therefore break every install with all 5600 tests green. gpubox reads 19 packaged
resources that way (`instances.json`, `cfn/bootstrap.yaml`, the engine freezes, the templates, the contract examples,
the UI bundle), plus `infra/`, which reaches the wheel only through pyproject's `force-include`.

I ran the install by hand first, as a new user: `uv tool install .` into a tool dir of its own, then the installed
command with a HOME of its own. **It all works today**: `gpubox 0.1.0`, every data file present in the wheel, `init`
with a real Hub read, `plan` refusing with `no-credentials` and a fix, and `gpubox ui` binding **127.0.0.1 and ::1
only** and answering 401 without its key. The refusal without a TTY is deliberate: the UI is the person's surface, and
it tells the agent to use `gpubox events --follow`.

Two guards so it cannot rot:

- `tests/integration/local/test_wheel.py` (in `make test`, offline, about a second) builds the real wheel with
  `uv build --wheel --offline` and reads its member list. Every file and directory a command reads must be in it, the
  entry point must be there, and `tests/`, `frontend/` and any `node_modules` must not. The offline fixtures point
  HOME at a temp dir where uv finds no cache, so the build gets `UV_CACHE_DIR` from the real HOME.
- `make install-check` (`scripts/install_check.sh`) is the full install, for a release and after any packaging change.
  It uses its own tool dir and HOME, so it never touches `~/.local/bin` or the person's `~/.gpubox`. It needs no
  credentials, costs nothing and makes one Hub read. It asserts doctor's region check fails *with a fix*, init's
  document, plan's `no-credentials`, and the UI's `no-tty`. Writing it found one bug in itself: `set -e` with
  `pipefail` killed the script on doctor's expected exit 10.

docs/development.md has an "Install, as a person gets it" section with both.

## 2026-11-17 — First-user trial 25: Bedrock, the last untrialled target

Bedrock was the only deploy target with no first-user trial. A fresh agent got `skills/gpubox-deploy/` and the CLI in
an isolated HOME, and this request: no GPU at all, a hosted Nova Pro in the person's own account, two questions, and
the per-call cost to compare against an instance. I played both the person and the admin. Notes:
`.scratch/trials/t25/notes.md`.

Before starting I checked that Bedrock answers in the test account. The stack's `BedrockModelArns` listed only
gpt-oss-20b, jamba-1-5-mini and llama3-1-8b, so the request had to walk into the admin step. It did.

**It worked, and it is fast.** `init --on bedrock` needs no AWS call. The deploy created one inference profile and
smoked it in **6 s**. Two calls answered in 823 ms and 763 ms, and `down` took **3 s**. Receipt: 1 removed, 66 input
and 100 output tokens, at most **$0.0004** (CloudWatch's count, the smoke call included). `reap --verify` left
nothing. Nova Pro is $0.0008/1K input and $0.0032/1K output, so a short call costs about $0.00016. The agent turned
that into the person's answer: one hour of a $12.24/h box buys about 3.8 M output tokens.

**The admin step also proved a trial-23 fix on a real stack**, which that entry listed as unproven. `bootstrap print
--region us-east-1 --bedrock-model amazon.nova-pro-v1:0 --bedrock-model us.amazon.nova-pro-v1:0` reported
`existing: true` and emitted `update-stack --use-previous-template`. It kept all six ARNs already on the list, added
four Nova entries and carried every other parameter forward as `UsePreviousValue`. The pre-fix command would have
replaced the list with the caller's model alone. The allowlist is back to its saved value
(`.integration/bedrock-t25/arns.before`).

**Nine faults. Fixed:**

1. **Worst, and a real one: the free price is locked behind a privileged step.** The rate the person asked for exists
   only in `gpubox plan`, and plan exits 10 on `bedrock-model-not-allowed` first. A read-only "what does a call cost"
   therefore needed a CloudFormation change by an admin. The check is first on purpose and cannot simply warn. The
   operator's `bedrock:GetFoundationModel`, `GetFoundationModelAvailability` and `GetInferenceProfile` are scoped to
   `BedrockModelArns` too (`infra/lib/bootstrap.ts` Sid Bedrock), so gpubox may not read a model it may not call. The
   refusal now says so ("may neither call the model nor read its prices"). It tells the admin they can add the `us.`
   form in the same command, and points at aws.amazon.com/bedrock/pricing for the price meanwhile.
2. **SKILL.md's "Not for" line read as a stop sign for the request.** It said gpubox is not for "a hosted API: say
   gpubox does not do this, and stop", and the person's words were "a model that's already hosted". Only a pointer 90
   lines down put Bedrock in scope. It now says "someone else's hosted API", and that a model Bedrock hosts in the
   person's own account is in scope.
3. The skill said the person finds the ID in the console and not to look it up, but never said to **ask** for it. The
   agent therefore guessed `amazon.nova-pro-v1:0`, and nothing checked it before it reached an admin. bedrock.md now
   says to ask.
4. Nothing warned about the base-ID vs `us.` profile choice before the admin round trip, and only `--help` said that
   `--bedrock-model` repeats. bedrock.md now says to pass both in one command.
5. `bootstrap print` carries SageMaker quota requests into a Bedrock-only setup. bedrock.md now says to ignore them.
6. A Bedrock plan has no `time:` line and step 5 gave no fallback. bedrock.md says the deploy takes seconds.
7. `price_per_hour` and `idle_tail` are `"unknown"` in JSON for a target with no instance, which reads as a failed
   lookup. bedrock.md says not to report them.
8. `request deploy` vs `deploy`: the two pages used different names for one command. bedrock.md says they are the same.
9. bedrock.md step 6 never said the receipt's token count includes the deploy's own smoke call, so a per-call figure
   taken by dividing the receipt would be wrong. It now says to take each call's own `usage`.
10. Checked, no fix needed: the agent worried the card's `cost:` line could drift from `plan`, because it never sees
    the card. Both render from the same `token_price`, and `tests/unit/baseline/bedrock.json` pins the rendered line,
    so a drift fails the baseline.

Every deploy target now has a zero-assist first-user trial: SageMaker CPU and GPU, own code, own image, a fine-tune,
EKS on a gpubox cluster and on someone else's, and Bedrock.

## 2026-11-17 — First-user trial 24: an LLM on a GPU, and six skill fixes

Trials 18 to 23 were all CPU, so nothing had walked the path the product leads with. Trial 24 gave a fresh agent only
`skills/gpubox-deploy/` and the CLI, in an isolated HOME, and this request: an open-weight chat LLM in the person's own
account, ungated, on `ml.p4d.24xlarge` (the test account's only GPU type), a few questions, then torn down. I played
the person and approved each plan. Notes: `.scratch/trials/t24/notes.md`.

**It worked, with zero assists.** The agent chose `Qwen/Qwen3-32B` (Apache-2.0, ungated, 65.5 GB bf16) on its own.
gpubox detected `task = "chat"` on vLLM 0.31.1, so there was no app to write. One copy, 8 of 8 GPUs, tensor parallel
8, network isolated.

- `serving` **20.3 min** after the approval, against the plan's figure of about 29. Weights staged in about 8 min (the
  plan said 14). Then came the endpoint create, the container start, a model-load of 2.6 min, a smoke 200 on attempt 1
  in 1.0 s, and scaling armed.
- Three questions, all correct, each with `"chat_template_kwargs": {"enable_thinking": false}` as the
  `reasoning-max-len` warning said (`reasoning_tokens: 0` in every reply): 2518 ms, 935 ms, 1248 ms.
- Down approved 2 min after serving. Billing stopped 1.6 s into the apply: 12 removed, 0 kept, 0 left, **$7.6562**
  upper bound over 0.3032 endpoint hours. One `sagemaker-lineage` warning (free metadata gpubox leaves).
  `reap --verify` then found nothing (`"left": []`).
- The plan's "about $22.89 if left to scale to zero" against the real $7.66 is the gap between the estimate's idle
  tail and a prompt teardown. The line already says `gpubox down right after use stops it sooner`.

**Six faults in the skill, all fixed here.** The pack carries the detail and SKILL.md stays under CORE_MAX (12241 of
12288 bytes), so the cap did not move:

1. **Worst: step 3 sent the agent to a line that is not printed.** It said to read the `cost:` line for a cheaper type
   that is not enabled. Plans print `run cost:` and carry the cheaper type as `warning instance-not-enabled`. An agent
   that follows step 3 literally relays nothing. This one caught a type 6x cheaper only because deploy-details.md
   happens to list that warning code. Step 3 now names the warning. (`test_the_skill_carries_trial_14s_fixes` pinned
   the old wording, so it pinned the fault. It now pins the new one.)
2. Step 3 said to ask before deploying whenever a cheaper type exists, with no case for a person who chose the type
   themselves. It now asks only when they did not.
3. **No model guidance for a GPU deploy.** Step 1 offered one sizing fact (weights under 400 MB run on a cheap CPU
   type) and nothing above it. The whole model choice, gated or not included, was therefore the agent's guess. It
   learned "ungated" only from `init`'s output. New `engines.md` section "Pick a model that fits": about 2 GB per
   billion parameters in bf16, leave about a third of the GPU memory for the KV cache, check `"gated": true` before
   planning, and `recommend` is free. Step 1 points at it.
4. `init` writes no `wake` key, though the skill discusses its default, so there was nothing in `gpubox.toml` to
   verify. The skill now says no line means `"start"` and that `plan` prints the one in use.
5. `task-note` was undocumented, so the agent could not tell a real base-model mistake from the false positive it got
   on an instruct model. deploy-details.md now explains it, and `tools-off` joined the relay list.
6. The `time:` and `run cost:` lines are upper bounds, and the skill never said so, so the agent quoted "29 min" and
   "about $22.89" to the person as firm. Step 5 says to say "about". deploy-details.md gives the two reasons the time
   drifts (a cold start carried over from another type, staging over the person's own connection) and says the run
   cost adds the whole idle tail, with this trial's 29-against-20.3 min and $22.89-against-$7.66.

Unproven still: the ICE pool fallback actually switching (the account allows only p4d), the ring guard on real p4d,
and `from_run` on a `--blank` app.

## 2026-11-17 — First-user trial 23 fixes

Trial 23 deployed a CPU text classifier in S3 mode, called it and downed it. The agent played a team member with one
namespace on an EKS cluster gpubox did not make (`tests/harness/foreign_eks.py`). The human played the admin. Notes
in `.scratch/trials/t23/notes.md`. Fixes:

1. **Major:** `gpubox doctor --context <ctx> -n <ns>` skipped the operator-role check, and the plan passed. The
   person learned only after "yes" (`AccessDenied ... sts:TagSession`). The EKS doctor now runs plain doctor's
   `credentials`, `stack` and `role` checks in the EKS ARN's region (`doctor.account_checks`). Only S3 mode needs
   them, so a failure warns (`doctor.s3_mode`). The S3-mode EKS deploy plan assumes the operator role read-only
   (`assume_read`, as SageMaker's plan does), so a denial stops the plan, and the approval's re-render, before "yes".
2. A denied assume of the operator role has one cause and one fix (`aws.role_refusal`). sts:AssumeRole (doctor, a
   read) and sts:TagSession (an apply's tagged assume) both say the identity is not in the stack's DeployPrincipals.
   The fix (`aws.role_fix`) says the person runs `gpubox bootstrap print` and an admin runs its command.
3. `gpubox approve` printed the cause and fix twice (the event's lines, then handle's report). When the run's last
   event carries the error, approve now exits with its code and prints nothing more in text mode. `--json` keeps its
   result line. With item 1, an S3-mode role denial now shows before the prompt. "consent succeeded" then "failed"
   stays for failures after the claim.
4. **Risky:** `bootstrap print` on an existing stack printed `deploy --template-file <this machine's path>` with
   `DeployPrincipals=<the caller only>`, which removes the others. It now reads the stack (DescribeStacks, any status)
   and keeps its DeployPrincipals and AllowedRegions, adding the caller and the region. A stack of this gpubox's
   template version gets `update-stack --use-previous-template`: no local path, and every other parameter
   UsePreviousValue. Another version gets `deploy` of this template (an upgrade), with a line saying the admin needs
   bootstrap.yaml from the same gpubox version. An unreadable stack prints no command, only a `stack-unreadable`
   warning with the admin's read line. New document keys: `existing`, `deploy_principals`.
5. `pod-identity-missing`'s fix names `gpubox bootstrap print --eks -d <id>`.
6. On a cluster gpubox did not make, down leaves the admin's Pod Identity role, policy and association, which is
   correct. The receipt now carries `pod-identity-stays` with the admin's three removal lines
   (`bootstrap.eks_remove`), and eks.md says so.
7. eks.md's rights list has the optional get and list on ResourceQuotas.
8. SKILL.md step 5: EKS has no `time` line. Say ~10 min on a new node.
9. stage-weights' `"files": 0`: the S3-mode model-dir build's detail replaced the weights'. The two now add up
   (`workload.add_model_dir`).
10. `gpubox ls` only grew: a deployment the person took down stayed in the list for good. It now counts them instead
    (`deleted_hidden`, and one line of text: "N deployments you took down: gpubox ls --all lists them"), and
    `gpubox ls --all` lists them. The index still keeps each one, so its receipt and `gpubox status -d <id>` are
    unchanged. A deleted deployment with a plan still waiting for an approval is always listed. The baseline's help
    and schemas changed on purpose, in their own commit. lifecycle.md says it.

Tests: unit (`test_doctor`, `test_sagemaker_aws`, `test_bootstrap_print`, `test_eks_s3`, `test_consent`'s two `ls`
tests), integration/local (`test_cli_eks`'s doctor on an EKS ARN context, `test_approve`'s one error print), and one
free T2 read of a stack name that does not exist. Not run on AWS, because the foreign test cluster is deleted: the
plan's role assume, the update-stack line and the receipt's removal lines are unproven there.

## 2026-11-17 — `gpubox expose`: a load balancer manifest, printed

`gpubox expose -d <id> [--nlb | --alb] [--internet-facing]` (`cli/expose.py`, `targets/eks/expose.py`) prints a
manifest for an EKS deployment that the person reviews: an internal NLB Service by default, or an ALB Ingress. The
header says what it creates, what it needs, what it bills, how to apply and remove it, and that `gpubox down` does not
delete it. It never applies anything (human 2026-11-17). Defaults are internal, TLS on 443, placeholder source CIDRs.
The skill documents it (eks.md). Tests: `tests/unit/test_expose.py` (parsed manifests, refusals), `test_k3d_expose.py`
(`kubectl apply --dry-run=server` on a real RayService, because the harness allows a Service only with a server dry
run). Decisions: `docs/product-decisions.md`. Not run on AWS: no load balancer was made.

## 2026-11-17 — First-user trial 22 fixes

In trial 22 a fresh agent made a gpubox EKS Auto Mode cluster with `--no-gpu`, deployed a CPU embedding model on Ray,
called it once, downed it and deleted the cluster. Notes in `.scratch/trials/t22/notes.md`. It found six things:

1. `cluster create`'s "Next:" line said the namespace must exist. On a gpubox-made cluster the deploy makes a
   missing one (`targets/eks/namespace.py`), so the hint now says "the deploy makes it if it is missing". The skill
   (eks.md) already said so.
2. An EKS down receipt said "Cost: unknown (the cluster's nodes are yours, not gpubox's)", which is wrong on a
   gpubox-made cluster. It now says "Cost: unknown (its pods ran on the cluster's nodes, which bill with the
   cluster)", which is true on both kinds. No new cost numbers (human 2026-11-17: cost is a nice-to-have).
3. The cluster delete removes gpubox's own kubeconfig entry (`spec.drop_entry`) and its card said so, but its
   resource list did not. The delete plan now lists `delete kubeconfig-entry gpubox-<id>` last
   (`spec.down_requests`). KubeRay: the card's `CARD_INSIDE` line already says the helm release goes with the stack.
   I left it as it is.
4. `gpubox status` of a deleted cluster showed `auto.pools`. A deleted cluster's status has no `auto` now, so no
   "gpubox pools" line.
5. The one warm embedding call took 6148 ms. I traced it offline and made no change: the `ms` covers `ready()` and
   the forward, not only the POST. Each invoke opens one SSM tunnel, because no `gpubox cluster tunnel` was running
   and the trial's `tunnel.log` has one session per command. It also runs three `kubectl` processes (get rayservice,
   get raycluster, port-forward), each of which runs `aws eks get-token` (about 0.45 s of CLI start here, plus the
   credential helper), and three local `kubectl config view` reads. Estimate: tunnel 2-3 s, each kubectl 1-1.5 s, the
   POST under 0.3 s. Reusing a running `gpubox cluster tunnel` already works (`tunnel.ensure`), and the skill tells
   agents not to hold one (trial 15). A kept tunnel or a token cache across commands is not small or safe. I left
   both, with the measurement to run.
6. eks.md: on a cluster gpubox made, the kube context is `gpubox status`'s `context`. Ask only the namespace.

Tests: `test_cluster_target.py` (delete plan's kubeconfig entry, deleted status), `test_eks_teardown.py` and
`test_cluster_cli.py` (texts). Baseline: `done.json`, and the two texts of items 1 and 2, in their own commit. Not
proven: the 6 s breakdown on a real cluster.
## 2026-11-17 — Foreign EKS cluster harness

The human asked to test gpubox on someone else's EKS cluster, made outside gpubox. `tests/harness/foreign_eks.py`
(`make foreign-eks-create|status|tunnel|delete`) makes a private EKS cluster as a person's own admin would. It builds
from a small CDK app beside infra's (`infra/test-foreign/`, not shipped, jest `infra/test/foreign.test.ts`). See
docs/verification.md, Foreign EKS cluster.

- **Choices:** Auto Mode 1.36 (standard support). Pod Identity is built in, with no agent add-on, because AWS says
  Auto Mode has it. ec2.Vpc defaults in 2 AZs with ONE NAT, and the Elastic IPs are shared with the cluster tiers.
  The API endpoint is **private only**, reached by an SSM forward on 127.0.0.1 (infra/lib's SsmHost, gpubox's own
  tunnel code), so the public-endpoint exception was not needed. The public subnets lose eks-v2's
  `kubernetes.io/role/elb` tag. Stack and cluster `foreign-eks-<run>`, tags `test:harness`/`test:run`, nothing
  `gpubox:*`, so `made_by_gpubox` and `cluster_of_context` never match. KubeRay 1.7.0 (kube_harness's pin) runs in
  `kuberay-system`, and `gpubox-test` has the private-only quota. An access entry (no access policy) maps the team
  role to the group `ml-team`, bound to ONE Role with exactly `preflight.RIGHTS` + `RIGHTS_S3` (eks.md's list). Only
  the admin role may assume the team role, which reads the cluster, its Pod Identity associations and the gpubox
  stack.
- **Reaper:** `foreign_eks_stacks` takes such a stack (name and both tags) as a frame stack, with its Auto Mode nodes
  by exact name. The sweep keeps the run in `.integration/foreign-eks/state.json` and prints `kept ...`, so a
  `reap --verify` after other tiers never takes the trial cluster.
- **Real runs** (test account, us-east-1): four creates. 1: a KeyError on cdk's outputs file (keyed by stack name)
  after the stack. The failure path tore it down and reaped it (left: []). 2: `helm install` got 401 as the admin.
  CloudTrail showed CreateCluster by `cdk-hnb659fds-cfn-exec-role`: the account has someone's CDK bootstrap stack,
  and `cdk deploy` handed CloudFormation its exec role, which became the cluster's creator admin. That role was used,
  never changed. Torn down and reaped. The harness now only synthesizes with the CDK CLI and creates the stack with
  plain CloudFormation as the admin, with no service role. 3: stopped and deleted on finding that, because it had the
  same role. 4: up in 1,061 s (stack, SSM host Online, tunnel, KubeRay 1.7.0, namespace, quota, Role, and the team
  self-check). As the team member (scratch HOME, its kubeconfig): `kubectl` reads in gpubox-test, and Forbidden in
  `default` and for namespaces. `gpubox doctor --context <arn> -n gpubox-test --json` was ok, with warnings
  `hyperpod`, `inference-addon` and `private-quota`, and `kubernetes-version` and `autoscaling` skipped for reads the
  team lacks. eks.md's rights have no ResourceQuota read, so a person who follows it always gets `private-quota`.
  `gpubox init --blank --on eks` then plan gave `app-not-written` for the skeleton. With load/predict written and one
  package in requirements.txt (S3 mode) it gave `pod-identity-missing`, as expected, and
  `bootstrap print --eks -d <id>` printed the admin's three lines. Not deployed. `reap --verify` keeps the cluster
  (`kept foreign-eks-<run>`) and reports left: []. `reap --run <run>` lists the stack and its Auto Mode node. Delete
  also takes an admin's `gpubox-eks-<id>` roles that trust the cluster's ARN.
- **Cost:** about $1 so far (four NAT networks and control planes, about 2.5 h together). The kept cluster bills about
  $0.35/h (EKS $0.10, NAT + IP $0.05, t3.nano, KubeRay's Auto Mode node) until `make foreign-eks-delete`.
- **Next:** the human's first-user trial on it (left up), then `make foreign-eks-delete`. Unproven: delete of the kept
  cluster (the failure-path deletes and their checks did run), a deploy on it, and the reaper backstop's frame
  pre-step on this stack.

## 2026-11-17 — First-user trial 21 fixes

In trial 21 a FastAPI image of the person's own ran on SageMaker CPU with `init --image`, was called, and was torn
down. Notes in `.scratch/trials/t21/notes.md`. It found five things:

1. `own-images.md` gives the 4 ECR steps, which the person runs: create the `gpubox/<name>` repository, login, tag,
   push. The `image-not-found` fix for `RepositoryNotFoundException` says to create the repository. A missing tag or
   digest keeps "push the image" (`own_image.REPO_FIX`).
2. `own-images.md` says what to do when the image has other routes (aliases or a thin wrapper, ask first). It also
   says that `gpubox invoke` reaches only `/invocations` on SageMaker.
3. `down --plan` after a finished down printed "stops $0.204/h", the last plan's rate. The log groups are real,
   because SageMaker can make them again after the delete (late log delivery, T2 2026-10-13), so `down` still lists
   them. With no live endpoint or inference component, `plan_down` now prices nothing and adds the `nothing-bills`
   warning, which says so and says why the groups are listed. Left: the card still reads "no instance at $/h unknown",
   the words of every plan with no rate. I did not look at the EKS and Bedrock down plans.
4. SKILL.md step 5: the approve line has no `--profile` on purpose, because a gated command refuses it and reads
   `aws.profile` from the config. The step now says to tell the person the profile and region from
   `gpubox config show`.
5. The `run cost` line names its two windows: "(7 min to deploy, then billing stops 27.4 min after it is done)",
   the idle tail line's number (`card.lines.run_of` returns both).

Tests: `test_sagemaker_teardown.py` (finished down), `test_own_image.py` (the two fixes), `test_plan_engine_lines.py`
(run cost words). Baseline: the `run cost` row of the six `sagemaker_*.json` plan cards, in its own commit. Not
proven: a real down plan on AWS after a finished down.
## 2026-11-17 — Coverage gate for the code changed since cf293d01 (instance pools, trials 19/20, ring guard, down fix)

- **Scope:** the 23 `src/` Python files changed since cf293d01. Only these were measured against the floor. The
  unchanged files keep their 2026-11-16 numbers (entry below).
- **Runs:** unit 5590, local 713 + 2 failed, hub 275, containers 29 (`make coverage-offline`). k3d and the cluster
  tiers did not run, because no changed file is EKS or HyperPod code. The 2 local failures come from the scratch
  TMPDIR sitting inside the git worktree, so `invoke/output._projects` counts the whole tmp as a project
  (`test_invoke_output_follows_no_link_a_project_holds_even_reached_through_another`,
  `test_invoke_reads_at_most_the_cap_from_a_file`). Neither covers a changed file. I appended the T2s with
  `coverage-rerun` and picked them by each file's missing lines against the archived contexts (CPU only):
  `test_t2_blank`, `test_t2_train_cli` (both tests), `test_t2_preflight_paths` (4), `test_t2_doctor`'s missing-stack
  test, `test_t2_regions`' enabled-regions test (9: 8 passed, 1 stale assert below), then `test_t2_lifecycle`,
  `test_t2_tei`'s CPU rate test and `train_cli` again (2 passed), then `train_cli` alone (1 passed). `reap --verify`:
  `"left": []` after each run.
- **Approve of a down, real:** `test_t2_blank` now files its down with `down --json` (exit 3) and approves it with
  `gpubox approve --command down` on a pty, as trial 20 did. It passed on ml.c6i.xlarge, and the contexts show that
  `aws.approved_types`' new lines ran under it.
- **Test fixes:** in `test_t2_train_cli`, the plan's spot price source now ends "on-demand; spot bills less" (trial
  19), and the receipt's jobs keep the table's rate. `tests/spike/m4e_probe.scrub` replaces the longer of the repo and
  HOME paths first, because it showed a test HOME under the repo as `<repo>`.
- **Per file (lines, functions):** card/cost 98.04% 15/15, card/lines 100% 28/28, card/view 99.18% 19/19, consent
  99.63% 60/60, diffusion_layout 100% 5/5, sizing 99.50% 44/44, events 99.00% 25/25, invoke/errors 100% 3/3,
  scaffold/initializers 98.80% 14/14, sagemaker/aws 98.81% 32/32, sagemaker/card 100% 10/10, instance_walk 100%
  25/25, plan_warnings 99.53% 23/23, preflight 96.20% 19/19, receipt 100% 11/11, render 98.65% 74/75 (nothing calls
  `chosen` any more, so it is dead code, left for its own change), session_policy 100% 5/5, status 98.27% 32/32,
  target 95.09% 39/39, train 97.03%
  50/50, update 100% 8/8, templates/render 99.39% 43/43, terminal 98.32% 12/12. Every changed file passes.
- **Whole gate:** fails as expected (line 91.23%, function 93.83%, 50 files below 95%). All of them are unchanged
  files covered earlier by the k3d and cluster tiers and the T2s not rerun.
- Cost, estimated: under $0.60 (about 2 h of ml.c6i.xlarge endpoints and four ml.c5.xlarge spot training jobs). TEI's
  CPU rate measured 1.964 inputs/s against the record of 1.925. The spike file is restored.
- Unproven: the instance pools on real AWS, and the GPU T2s, because no changed line needed one. The test stack
  allows only ml.p4d.24xlarge as a GPU type, so a plan has no fallback. `target.py`'s drop of the pools when the
  session policy is too long never ran on AWS, only in unit tests.

## 2026-11-17 — First-user trial 20 fixes

In trial 20 an own scikit-learn service ran as `init --blank` on SageMaker CPU, was called, and was torn down. Notes
in `.scratch/trials/t20/notes.md`. It found six things, all fixed except the card line (item 2 below):

1. Skill: `write-the-app.md` and SKILL.md's routing line name `init --blank` for own code plus a model file. Files in
   `app/` ship, the app loads them from `__file__`, and the pickle's library version must match the image's.
2. The `deps:` line is not printed when the image has everything, on purpose: `vendor` returns None, so there is no
   artifact, channel or request, and `deps_block` has nothing to show. The text now says so and names `gpubox.lock`
   `provided`. Left: a card line for that case, which needs a plan block with no artifact.
3. `init --blank --json` reports task `custom` and `/predict` (`scaffold/initializers.py`).
4. SKILL.md step 3: the `cost:` line exists in card/view.py, under the `gpubox deploy` line. The text now says where.
5. `consent.PendingPlan.run_claimed`: a bug in a down before its first event keeps the plan pending (`_reopen`, and
   deploy and the rest are used up). The `internal-error` fix says whether anything changed (`terminal.internal`
   reads `gpubox_note`).
6. `invoke/errors.classify`: an app's 4xx is "refused the request body", and the message drops the AWS log sentence.

Tests: `tests/unit/test_consent_records.py` (two crash cases), `test_invoke_classify.py`, `test_blank_render.py`.
Baseline: unchanged. Not proven: a real `gpubox approve` crash on AWS, because the unit tests use a target that
raises.

## 2026-11-17 — Ring split only where SGLang has a ring kernel

The T2 failure's cause, from the "Video UI T2 on p4d" entry below: SGLang's default attention for head dim 16 is
TORCH_SDPA, and ring attention refuses it. The layout (`contracts/diffusion_layout.py`, `sizing.ring_backend`) now
picks the largest Ulysses-only replica when the auto split would ring without a FlashAttention head dim on the GPU. It
refuses a fixed `gpus` or user ring that would ring that way. `sizing.DiffusionSize` gains `head_dim`, read like the
heads. Tests: `tests/unit/test_sglang_layout.py`, where the 2-head, head dim 16, video, 8 GPU shape gives 2 GPUs x 4
replicas, 12 heads and head dim 128 keep Ulysses 4 x ring 2, plus the refusals. Skill: `references/diffusion.md`
Settings. Baseline: unchanged. Not proven on hardware: the Ulysses-only layout running on p4d, and the rule on
sm10x/sm12x, which I read from source only.

## 2026-11-17 — SageMaker GPU deploys fall back across instance pools

ml.g6.xlarge had no capacity in us-east-1, which failed 7 tries of `test_t2_ui_jobs` in two days. The spike
(`docs/spikes/2026-11-17-instance-pools.md`, `tests/spike/test_ip_instance_pools.py`) showed this. SageMaker accepts
an IC endpoint with `InstancePools`, managed instance scaling at min 0 and network isolation. One IC Specification
places on the pool that came up. Scale to zero (instances 0 after 736 s) and the alarm wake (394 s) both work. An
update in place launches its surge instance by priority and serves, and DescribeEndpoint lists each pool's instances.
IAM: every pool's type is in `sagemaker:InstanceTypes`, so the session policy's pin lists the pools. SageMaker accepts
a GPU config (p4d, p4de, the vLLM AMI), and refuses one pool, so a type with no fallback keeps `InstanceType`.

Built (product-decisions 2026-11-17): a GPU plan adds up to 2 same-host fallbacks, cheapest first, each with its own
quota. A fallback has the same GPU model and count, arch and AMI, and at least the vCPUs and memory. A pool with no
room is left out, with the warning `instance-pool-no-quota`. The endpoint config renders `InstancePools`. The plan
prices the most expensive pool, and the card's `pools:` line lists each rate. Status prices the one type that runs,
and quota usage counts each pool. CPU apps are unchanged. Skill: deploy-details "Instance pools", SKILL.md step 3.
Baseline: `events_schemas.json` only. Not proven: a real fallback on InsufficientInstanceCapacity, because nothing was
short during the spike. Spend: under $0.25 (CPU instances only).
## 2026-11-17 — Video UI T2 on p4d: the fixture's 16-wide heads, not the layout

`test_the_ui_runs_a_video_job_on_sagemaker` failed on ml.p4d.24xlarge with `container/engine-start-failed ... EOFError`.
The engine's log gives the cause, on every rank, 8 of 8: `Cannot use FlashAttention backend for head size 16.`
Attention therefore fell back to TORCH_SDPA, and ring attention needs a backend that exposes the softmax LSE.
`sp_split(2 heads, 8 GPUs)` set Ulysses 2 x ring 4, which SGLang refused (`Ring Attention requires a backend whose
kernel exposes the softmax LSE`). Its Diffusers fallback refused it too (`cannot honor requested distributed
execution`). The layout is right for a real model: Wan2.1 1.3B (12 heads, head dim 128) gets Ulysses 4 x ring 2 on 8
GPUs, and FlashAttention takes head dim 128. That is not run on hardware. So the fixture changes, not gpubox:
`Erland/tiny-wan2.1-vsa-t2v-14b-720p-debug` (1 head, head dim 64) at its commit `5cc72d3f`. Rerun alone on p4d: 1
passed in 1070.8 s (job 8.6 s), reap --verify `left: []`. Cost about $7.5 (one p4d endpoint, about 18 min at
$25.25/h). Not proven: the real 1.3B on p4d, and ring attention with FlashAttention on hardware.

## 2026-11-17 — No g6 in the tests: every GPU T2 on ml.p4d.24xlarge

Human: keep the same types in the integration tests. They have no ml.g6.xlarge. The test lists (`testenv.TEST_TYPES`,
`TEST_TRAIN_TYPES`) drop ml.g6.xlarge, so the test stack allows c6i/c5 and p4d only. The next T2 session updates the
kept stack's parameters. Moved to p4d: `test_t2_ui_jobs.py` (TYPE), `test_t2_sglang_gpu.py` (INSTANCE, and p4d's plan
fills the node, so the ping now expects 8 replicas), `test_t2_train_gpu.py` (INSTANCE, still on-demand, because there
is no p4d spot training quota), `test_t2_p6_session_policy.py` (PINNED, plan-only, and its record's `longest_chars`
moves, so refresh it with `GPUBOX_SPIKE_RECORD=1`), and the harness self-test's env override. Docstring costs are at
instances.json's $25.2513/h. `test_t2_tei.py` keeps REF_GPU_TYPE = ml.g6.xlarge as the type REF_IPS["gpu"] was
measured on, and never launches it. Left alone: the M0-M1 spikes' g6 runners, each of which skips on its own
read-only g6 quota check, and offline fixtures that render for a g6 node (`tests/harness/eks_llm.py`, k3d, hub,
unit). No instance runs in the account. Offline checks only, no real run.

## 2026-11-17 — First-user trial 19 fixes: fine-tune a classifier, serve it from the run

A fresh agent fine-tuned a text classifier on a CSV (`gpubox train`, SageMaker CPU spot), served it with `deploy` and
`from_run`, and tore both down, for about $0.043. Notes: `.scratch/trials/t19/notes.md`. Fixed, with unit tests
and no real-AWS run:

- **Skill, fine-tuning step 7:** it says `gpubox init <model> --custom`, not a hand-set `task = "custom"`, which
  leaves the task's own app. It says `init --blank` when `load()` reads only the run's files: there is no `model`, so
  no base weights are staged. See item 8: gpubox cannot tell from `load()`, so the skill says how.
- **Requirements comment** names transformers beside Ray, torch and numpy, read from `engines/freeze/`. Fine-tuning
  says the image has it.
- **write-the-app:** `Reply(body, status=400)` returns an error status.
- **Train plan:** a spot run's `price_per_hour.source` ends "on-demand; spot bills less".
- **Polling:** every 2 minutes while `max_runtime` is 30 minutes or less, else every 10.
- **Down plan:** the `delete weights` row says the weights are kept if another deployment holds a lease, which a
  training run can also do. The plan reads only the ledger, so it cannot know.
- **Cost:** status's `job.usd` and the receipt's job line now share `receipt.job_usd`. The storage volume was only in
  the receipt: $0.0052 against $0.0056 for 91 s.
- Left: one approval for two teardowns, and the free lineage entities, which are out of scope.

## 2026-11-17 — HyperPod test_edges: phantom tagged subnets recorded, not failed

Twice (covgate2: 1, covgate3: 2) the HyperPod frame's `test_every_resource_the_cluster_tags_is_described_by_its_kind`
saw the tagging API list subnets under the deployment's tag that DescribeSubnets did not know. Every subnet
CloudTrail shows the stack creating (4, deleted only at the cluster delete) stood. Read-only CloudTrail shows that the
session's CreateSubnet calls were throttled twice (RequestLimitExceeded) and retried. Auto Mode sessions with a
throttle passed, so the cause is unproven, and the tagging index lists no such subnet now. The test now fails only
when a resource of the cluster's own stack reads as gone, and records the others under `phantom_tagged`. The product's
after-delete check already counts a tagging hit with no Describe as gone, which is right for both. Unrun until the
next HyperPod session.

## 2026-11-16 — Receipt tightened: the surge instance is priced only while an update could run it

Trial 18's down receipt read twice the real cost. The ceiling (max instances plus the surge instance) priced two
instances for the whole window of a deploy that never updated. arm_scaling now records `instance_base` beside
`instance_ceiling`. `receipt.compute` prices the base all the time, and the extra instance only from each
`held-update` hold record to an hour after the hold next changed. An unfinished hold runs to the window's end. Down's
receipt, status and `gpubox ui` all read `receipt.compute`, so they agree. A ledger without bases, which means an old
one or a `[models]` slot, keeps the whole ceiling. Trial 18's shape (one deploy, no update) now prices one instance,
which is half of its old figure. Unit tests cover these ledgers: never updated, one update, an unfinished one, an old
ledger, overlap, and a cut tail. Details in product-decisions.md. No real-AWS run.

## 2026-11-16 — First-user trial 18: speech to text on SageMaker, zero assists

A fresh agent with only the trimmed skill and the CLI's output deployed an English speech-to-text model on one private
CPU SageMaker endpoint (ml.c6i.xlarge). It transcribed a 10 s LibriSpeech clip with one word off, "flower" for
"flour", and tore it down: 13 removed, 0 left, receipt $0.069 (upper bound, about $0.035 real). Ready in about 7 min
against the plan's 9. Zero assists, and I only approved. Fixed in SKILL.md: step 1 now says what to do when the person
names no model (suggest a small Hub model and ask, because under about 400 MB runs on a cheap CPU type), and step 7
names `--file` for audio and images, which was only in calling.md. Not changed: the receipt prices the ceiling (max
instances plus one), so it reads about twice the real cost, and it says so in its `basis`. The 4 free SageMaker
lineage entities stay, as before. reap --verify waits for covgate3's session to end.

## 2026-11-16 — Skill pack trimmed by 10 KiB

The skill pack was 46 bytes under PACK_MAX. It is now 158.6 KB (about 6.4 KB under the cap), and SKILL.md is 11,477
bytes (811 under CORE_MAX). No cap was raised. Cut: the playbooks' inline maintainer citations, while their Sources
stay. Also cut: text said in several files. The attention note now lives in write-the-app.md, as do the
app-not-written rules, and engines' "which to use" was several-models' twin. Wordy sentences went too. Every option
keeps what it does, what it bills and an example, and every pinned refusal code and fix stays. Unproven: whether an
agent routes as well on the shorter SKILL.md. The next first-user trial shows it.

## 2026-11-16 — SGLang StatefulSet plan checks the identity probe's rights

The multi-node SGLang plan (a StatefulSet) on a gpubox-made cluster lists the Pod Identity probe, but did not check
its rights (`RIGHTS_PROBE`: create and delete pods, create serviceaccounts/token). A person without them therefore got
a plan and a failed apply. It now checks them like the Ray Serve and training plans. k3d test
(`test_k3d_rights.py`): an identity with only `SGLANG_RIGHTS` passes without the probe, and gets `access-missing` with
it. lint, make test and that k3d test passed. No AWS cost.
## 2026-11-16 — Coverage gate for the code changed since 10874411 (pod roles, namespaces, ui jobs, trials 12-17)

- **Scope:** the 63 `src/` Python files changed since the last scoped gate (10874411). That is 67 paths with the
  dashboard bundle, whose Vitest gate passes at 99.35% lines. Only these were measured, and the unchanged files keep
  their 2026-11-12/14 numbers. I picked the T2s by each file's missing lines against the archived contexts (data
  commit dcceaa3c), and the cluster tiers by module.
- **Runs:** `make coverage-offline` (unit 5564, local 715, hub 275, containers 29, k3d 94 + 2 passed on a rerun).
  `test_k3d_logs`' init-container lines came late under load, as did the s3 test below. T2s, appended with
  `coverage-rerun`: bootstrap, plan, doctor, cli_text, local_weights, train_cli, preflight_paths (18 passed, then the
  2 stale asserts below passed), bedrock, bedrock_stream, invoke, explicit_wake, tei's two CPU tests, and the new
  pod_role. Cluster sessions went into `build/hyperpod.coverage`, each on its own gpubox-made private cluster in the
  test account: Auto Mode `test_first_deploy` (1 passed, 49 min); Auto Mode `test_auto`, `test_pod_identity`,
  `test_train_eks_cpu`, `test_edges`, `test_refusals` (37 passed, 2 skipped, 1:57); Auto Mode with GPU (p4d from the
  capacity reservation) `test_eks_ui`, `test_eks_sglang` (3 passed, 2:25); HyperPod (default add-ons, task
  governance, no GPU group) `test_hp_cpu`, `test_edges`, `test_refusals` (34 passed, 1 failed, 1 skipped, 1:46).
  `reap --verify`: `"left": []` after every session and at the end.
- **Test fixes (stale after the trials):** `gpubox_home`'s kubeconfig holds context `c` too, for 3 hub tests, because
  init now refuses a context the kubeconfig lacks. `test_k3d_s3` takes `gpubox_home` before its cluster's KUBECONFIG.
  `helpers.fit_fix_types` drops the model_files tail of trial 14's fix. `test_t2_local_weights` allows `left_out`.
- **Tests added (real, no mocks):** T2 `test_t2_pod_role.py` ($0, IAM only, on a cluster that is not there) covers the
  association's AWS error, PodRole.read with the policy gone, a resumed apply (role there, trust put back), the
  refusal of a role without gpubox's tag and down leaving it, and down's association error. k3d
  `test_k3d_namespace.py` raises when the API server refuses a create.
- **covgate on this data:** every changed file at 95% lines or more. The lowest are `cluster/steps.py` 95.04%,
  `eks/sglang.py` 95.23%, `eks/train.py` 95.28%, `invoke/sagemaker.py` 95.31%, `eks/preflight.py` 95.36%, and
  `sagemaker/target.py` 95.38%. One changed function is unrun: `invoke/jobs.py`'s SageMaker `send` (96.00% lines, 5
  of 6 functions). `test_t2_ui_jobs` failed InsufficientInstanceCapacity for ml.g6.xlarge in us-east-1 in all 5
  tries (9 legs, nothing billed). The whole gate fails as expected (line 96.94%, function 98.90%, 20 files below
  95%). All 20 are unchanged files covered earlier by T2s not rerun (`sglang_jobs.py`, `sagemaker/idle.py`,
  `leases.py`, `allowlist.py`, `own_image.py`, `sglang_adapter/adapter.py`, `writer.py`, `ui/playground.py`,
  `lifecycle.py`, `train_driver.py`, `models.py`, `bench.py`, `apply.py`, `images.py`, `teardown.py`, `bundle.py`,
  `model_dir.py`, `logs.py`, `blobs.py`, `sagemaker/preflight.py`).
- **HyperPod failure (seen before):** `test_edges`' `test_every_resource_the_cluster_tags_is_described_by_its_kind`
  again found 2 subnets the tagging API lists under the deployment's tag that DescribeSubnets does not know. It
  happened on the HyperPod frame only, and the Auto Mode session passed it. Twice now, and the likely cause is tag
  records the tagging API keeps for subnets HyperPod or the stack made and deleted. Not debugged: the cluster was
  gone.
- Cost, estimated: about $10 (four cluster sessions' NAT, EKS and CPU nodes, two ml.m5.xlarge HyperPod nodes, about
  1 h of CPU SageMaker endpoints and training jobs), plus about 3 p4d node-hours from the capacity reservation.
- Unproven: `invoke/jobs.py`'s SageMaker job sender (g6 capacity), the HyperPod subnet in `test_edges`, a full gate.

## 2026-11-16 — First-user trial 17: zero assists; its friction fixed

- **Trial 17** ("no cluster; set one up cheap and private, a CPU embedding model in `gpubox-test`, call it, delete
  everything") passed with zero assists besides the approvals. Create about 20 min, deploy (it made the namespace and
  its Pod Identity role), call 6.1 s, model down 8 removed 0 left, cluster delete, reap clean.
- **Fixes** (decisions in product-decisions 2026-11-16, trial 17):
  1. `init --on eks` (and `train init`) and the EKS deploy plan check the context. It must be a kubeconfig context
     name or an EKS ARN, else `bad-context`, whose fix names status's `context` key (`kube.check_context`,
     `scaffold/initializers.py`, `plan/deploy.py` `located`). Tests' HOME now holds a kubeconfig with the contexts
     they use (`tests/conftest.py`).
  2. Skill eks.md gained the `context` key, how to wait for a cluster (`gpubox events -d <id> --follow` until
     `ready`, and the total can grow), the approval's delay, `--command down` for a cluster delete, and the create
     plan's hash rule (text: 12 characters after `plan`; `--json`: `plan_hash`). For the byte cap I cut text in
     eks.md, calling.md and own-images.md.
  3. The plan's NAT line says why it took fewer than 3 zones (`spec.zones_why`, `usable_zones`, and the `zones_why`
     key of cluster.json, only then).
  4. `status` of a `creating` cluster reports the approved plan's price (`status_doc(planned_usd=...)`).
  5. `invoke --json` has `summary` beside `body` (`invoke/reply.py` `summary`, the schema, calling.md).
  6. A cluster's `needs-approval` result has `resources` (names, kinds, actions) beside the count in the `plan` event
     (`consent.gate(listed=...)`). Other targets keep their result as it was, and a test pins "no deletes" in a
     stop's result.
  7. The same result has `approve_line` (`consent.gate`), which the text output reads too.
  8. The cluster delete writes `receipt.json`, and the deleted cluster's status has `receipt`
     (`target.with_receipt`).
  9. The stack progress event has `elapsed_s` and `usual_s`, and its rendered line says "312 s in (usually about 19
     min)".
- **Tests:** unit `test_cluster_spec.py` (zones' reason, NAT line), `test_cluster_target.py` (planned price, receipt),
  `test_cli_render_paths.py` (summary), `test_events.py` and `test_consent_records.py` (approve_line, resources),
  `test_phase_detail_schema.py` (elapsed line), `test_eks_kube.py`, and local `test_cli_eks.py` (`bad-context` on
  init, train init and plan, and an ARN passes). I changed the hub test `test_cli_core.py` to a context that names no
  cluster entry. It did not run, because it needs the network.
- **Baselines changed on purpose:** `events_schemas.json` (see product-decisions).
- **Not done:** the real cluster tiers did not run. Their contexts are real or ARNs, so the new check passes.

## 2026-11-16 — No tier sees the shell's AWS_PROFILE

- **Bug:** 6 k3d tests (test_k3d_plan, test_k3d_rights, test_k3d_cluster_steps) failed `no-profile` or
  `ProfileNotFound` and named the person's own profile. The real `~/.gpubox` was not the cause, because HOME was
  already a temp dir. The shell's `AWS_PROFILE` reached gpubox's botocore session, because `offline_tier` leaves it
  alone for network tiers.
- **Fix:** `tests/conftest.py` drops `AWS_PROFILE` and `AWS_DEFAULT_PROFILE` at import, for every tier. A test that
  needs a profile names it (`GPUBOX_AWS_*`). Guard: `tests/unit/test_home_guard.py`
  `test_no_tier_sees_the_shell_s_aws_profile`, which runs the k3d, aws and unit collections in a child with the
  variables set.

## 2026-11-16 — First-user trial 16 fixes: the namespace is made, tunnel retry, true status, progress, delete plan, receipt

- **Trial 16** was a rerun of "no cluster; set one up cheap and private, a CPU embedding model in `gpubox-test`, call
  it, delete everything". It passed with one assist besides the approvals, the namespace, which took a held tunnel,
  kubectl and two terminals. Create 20.4 min, deploy 9.2 min (S3 mode, the Pod Identity role the deploy made), call
  5.9 s, model down 1.6 min (8 removed), cluster delete 10.7 min, reap clean.
- **Fixes** (decisions in product-decisions 2026-11-16, trial 16):
  1. A gpubox-made cluster's plan lists `create namespace <ns>`, hashed, on the card, as the `namespace-create` line,
     and it checks the `create namespaces` right. The approved apply makes the namespace labelled
     `managed-by=gpubox`, in the `apply-check` phase, before the dry runs. Down never deletes it. Cluster delete takes
     it, and its plan says so. Doctor passes the check there. Other clusters keep `namespace-missing`, whose fix now
     carries the real context and gpubox's absolute kubeconfig path. `targets/eks/namespace.py` (new),
     `preflight.py`, `plan/deploy.py`, `sglang.py`, `train.py`, `workload.py`, `plan/lifecycle.py`, `doctor.py`.
  2. `Kube._exec` retries once when a gpubox-made cluster's tunnel closed under the call (`Route.dropped`,
     `Route.reopen`). `kube.py`, `cluster/tunnel.py`.
  3. Cluster `status` reads the phase before a stack exists: `creating` or `deleting` while the apply lock is held,
     `not-deployed` before any apply, and `deleted` only after one. A deleted cluster prints no context.
     `cluster/target.py` (`apply_phase`), `views.py`.
  4. The stack wait of a cluster create and delete emits a repeated `started` event every 60 s (`stack`, `done`,
     `total`). See `events.py` (schema, render) and `cluster/steps.py` (`stack_progress`, `Delete._wait`). The skill
     says `apply started` follows `consent succeeded` within about a minute.
  5. The delete card names the helm release, the node pools, the PriorityClasses and every namespace (the
     `cluster-namespaces` line, from this machine's index). The delete already dropped the kubeconfig entry, and I
     verified that the file holds no cluster after it.
  6. Skill: eks.md says that `request cluster create` files the plan, and gives the cheap-cluster recipe (`--no-gpu`,
     `--log-retention-days 1`, the zones gpubox picks, and no flag to choose 2 without `--vpc`), the namespace
     paragraph and the progress lines. lifecycle.md changed too. The weights row's "its plan's time line says how
     long" is gone (`card/lines.py`).
  7. The cluster receipt has `leftovers` (the old `left`) and `billable`. The `receipt` event counts `deleted`,
     `kept`, `leftovers` and `billable`, and the result says `N left`. The skill says state `deleted` means gone, and
     that `gpubox ls` keeps history.
- **Tests:** unit `test_eks_namespace.py` (new), `test_cluster_tunnel.py` (`dropped`, `reopen`),
  `test_cluster_target.py` (phase, no context when deleted, the namespaces note, the delete card, doctor),
  `test_phase_detail_schema.py` (progress event and render), `test_cluster_cli.py` and `test_baseline.py`. Local
  `test_eks_kubeconfig.py` covers the real kubectl meeting a refused port, one reopen of the tunnel, and the second
  call reaching the new listener. It also covers a context with no route, which is not retried. k3d
  `test_k3d_namespace.py` is new (the plan lists the create or refuses, `make` once, labels), and `test_k3d_kube.py`
  checks that the fix names the context. I rewrote the cluster tier `test_first_deploy.py` for the new path. The
  frame's `_delete` checks the delete plan's helm, kubeconfig and namespace lines, and that status after it is
  `deleted` with no `context`.
- **Real runs** (plain Auto Mode frame, CPU, one cluster each): run 1 failed on the test's own bug, because it read
  namespaces through the frame's tunnel after stopping it. The product steps before it passed: the plan listed the
  namespace create, the roles and the probe, and doctor said so. Its delete showed the progress lines. Run 2 passed:
  create 22.3 min (apply 1,177 s), plan 51 s, deploy 624 s (the apply made `gpubox-test`), invoke 7.3 s, down 87 s
  (the namespace stayed), and cluster delete about 10.3 min with a progress line a minute (`DELETE_IN_PROGRESS, 41 of
  45 resources`) and "0 left". Status after it was `deleted` with no context. `reap --verify` `"left": []` after both.
  No real run hit the tunnel retry (2). It is proven locally with the real kubectl.
- **Baselines changed on purpose:** `events_schemas.json` (the `stack`, `done`, `total` keys) and `done.json` (`N
  left`, the receipt's `leftovers` and `billable`).
- **Not done:** progress events for the HyperPod and SSM waits. No ResourceQuota is made in a namespace gpubox makes.

## 2026-11-16 — The identity probe is on the plan; EKS training makes its own Pod Identity role

- **Review follow-ups of the entry below** (product-decisions 2026-11-16, the probe and training entry):
  1. The probe pod is a plan request (`pod gpubox-<id>-identity-probe`, `create`, api
     `kubectl:apply-then-delete`), and only with a write of the three. The `pod-identity-role` line says it never
     runs or bills. `pod_role.lint` checks it, and the wait uses the plan's probe. Down deletes a killed apply's
     probe by `gpubox/identity-probe=<id>` (`pod_role.drop_probes`). Test frames drop the whole namespace.
  2. `eks-training` on a gpubox-made cluster: `train run` plans and makes the run's role, and the run's down deletes
     it. The role has bootstrap print's training scope: it reads `bundles/eks/<id>/` and the pinned weights, and
     writes `runs/<id>/`. The deploy's planning moved to `pod_role.plan_of`, which both use.
  3. Found by real run 4: the probe was a server-side apply (`patch pods`), which the training tier's confined runner
     lacks. It is now `kubectl create`, and a plan with the probe checks `preflight.RIGHTS_PROBE` (pods create and
     delete, `serviceaccounts/token` create). The plan refuses it, not the apply.
- **Code:** `targets/eks/pod_role.py`, `train.py`, `plan/deploy.py`, `plan/lifecycle.py`, `teardown.py`,
  `preflight.py`. Skill: fine-tuning.md "Train on EKS" step 2, eks.md S3 mode (the probe). Interfaces doc
  (`pod_identity_writes` on create-training-job).
- **Tests:** `test_eks_pod_role.py` (the probe request, its lint, the training scope). New k3d
  `test_k3d_pod_role.py`: ready makes the plan's probe, trades its token at eks-auth, which refuses a token no EKS
  cluster issued, then deletes it. It also covers down's sweep taking only that deployment's probe, and a down of a
  role already gone. Cluster tier `test_first_deploy.py` checks the probe on the plan and gone after, and
  `test_train_eks_cpu.py` runs with no admin step: the run's plan has the three and the probe, a second run plans
  `none`, and the run's down deletes the three. The runner Role of the cluster tier gains `serviceaccounts/token`
  create.
- **Real runs** (plain Auto Mode frame, CPU, one cluster each). Run 4: cluster create 1,495 s. The first deploy passed
  (plan 41 s, deploy 609 s, invoke 7.9 s, down 95 s, the three in the receipt). The training run failed `forbidden`
  (`patch pods`, item 3) at its create-training-job phase, and teardown took 696 s. Run 5 (training only, after the
  fix) passed: cluster create 1,352 s, the test 1,451 s (both runs, the from-run serve, the stop, both downs),
  teardown 690 s. Reap `--verify` `"left": []` after each run.
- **Coverage** of `pod_role.py` from unit, local, k3d and these cluster runs: 95.2% lines, 32 of 32 functions (unit
  alone 49.6%, k3d 55.6%, cluster tier 90.5%). `train.py` is at 91.1% from those suites, and its rest comes from the
  other tiers.
- **Baselines:** none changed.
- **Next:** the SGLang StatefulSet plan does not check `RIGHTS_PROBE` yet.

## 2026-11-16 — S3 mode on a gpubox-made cluster needs no admin step (trial 15 A1, option 1)

- **Decision (human 2026-11-15):** option 1. On a cluster gpubox made, by its ledger or its own tags, the deploy
  plans, creates and keeps exactly `gpubox bootstrap print --eks`'s role `gpubox-eks-<id>`, its `gpubox-model-read`
  policy and the association of `gpubox-<id>`, under the person's session. Down deletes them. Other clusters keep
  `pod-identity-missing` and the admin's bootstrap step.
- **Code:** `targets/eks/pod_role.py` holds `PodRole` (the plan's three requests against IAM and EKS,
  `pod-role-foreign`, and the `pod-identity-role` card line) and `PodRoles` (the apply's tagged, ledgered writes, the
  wait before the pods, and down's deletes). Also `bootstrap.eks_reads` (shared with `bootstrap print --eks`),
  `PodIdentity.mode(creates=)`, the deploy plan (both workloads), `DeployFlow`'s apply phase
  (`pod_identity_writes`), `rayservice.apply_objects` (the wait after the ServiceAccount), teardown (order, lint, the
  delete), `plan.lifecycle.records` (stop, start and idle carry none), and the reaper (`made_role`, a marked test
  deployment's role). Skill eks.md, product-decisions, interfaces doc.
- **Tests:** `tests/unit/test_eks_pod_role.py`, the k3d probe test in `test_k3d_kube.py`, and the HyperPod-tier
  `test_first_deploy.py` without its admin step. There, plan shows three creates and `pod-identity-role`, a plan
  after the deploy shows three `none`, the role carries `gpubox:deployment`, down's receipt counts the three, and IAM
  and EKS have none left. **Baseline:** `events_schemas.json` (the `pod_identity_writes` key only).
- **Real runs** (plain Auto Mode frame, CPU). Run 1 failed on the test's own key (`requests`, not `resources`) after
  the plan passed with no admin step. Run 2 failed `pod-identity-not-ready`, because eks-auth refuses a token without
  a `kubernetes.io/pod` claim. The wait now binds the token to a gated probe pod, and down still deleted all three
  (21 s). Run 3 passed: cluster create 1,245 s (setup), plan 40 s, deploy approved to ready 613 s (its apply phase,
  with the three writes, the probe and the wait, 28.6 s), status `serving`, invoke 7.3 s, down 84 s (the three in its
  receipt), teardown 745 s. Reap `--verify` `"left": []` after each run.
- **Next:** `eks-training` on a gpubox-made cluster still needs the admin step (fine-tuning.md). The same path could
  make its role, with `runs/<id>/` writes.

## 2026-11-15 — first-user trial 15 (a new cheap private cluster, a small CPU embedding model, delete all) and its fixes

- **Trial:** a fresh agent with only the skill was asked "no cluster yet, set one up the cheap way, private, put a
  small CPU embedding model on it, show a call, delete everything". It passed end to end with 3 helps from the
  maintainer: cluster create 19 min ($0.3975/h, because 2 zones means 2 NATs), deploy ~4 min, `/embed` 3.5 s
  (384-dim), model down 1 min, cluster delete 10 min (deleted 7, about $0.33), reap clean. The three helps were S3
  mode's `pod-identity-missing` with no admin step done, `dry-run-refused` after the approval for a namespace nobody
  had made, and an approved apply that failed `cluster-unreachable` at image-pull because the agent's background
  `gpubox cluster tunnel` had gone stale.
- **Fixes:** (B) every command opens its own tunnel to a gpubox-made cluster's API when none answers (`kube.reach`,
  `tunnel.Route`, `tunnel.ensure`) and stops it at exit. `tunnel.stop` ends the whole process group. The hold waits
  while another command's tunnel holds the port. gpubox ends a recorded forward whose gpubox process died, and
  doctor's `tunnel` check passes with none held. (A2) plan and doctor `-n` refuse a missing namespace before any
  approval (`namespace-missing`), and cluster create makes none, because `default` exists. (C) the missing-namespace
  dry run names the namespace. `cluster-unreachable` on a gpubox cluster names `gpubox status -d` and
  `gpubox cluster tunnel -d`, and elsewhere says why the ARN shows as `<arn>`. (D) the skill says
  `gpubox request cluster create|delete` everywhere (Consent table, Errors rule, Never). It also covers embeddings
  running on EKS on Ray, measured cluster and first-deploy times, the failed-apply recovery, the tunnel, the
  kubeconfig's place and a namespace change. (E) eks.md's always-billed list is the plan's parts, with the cache and 2
  or 3 NATs, and a cluster plan prints a `parts:` line. (F) a non-JSON plan filed for approval names
  `gpubox approve -d <id> --command <command>`.
- **Stopped (A1):** cluster create cannot make S3 mode's Pod Identity role as tightly as bootstrap print's, because
  that role is per deployment. The options are in product-decisions for the maintainer.
- **Tests:** `test_cluster_tunnel.py` (group stop, recorded forward, ensure's paths, the hold's wait),
  `test_cluster_target.py` (the route, both cluster-unreachable fixes, the doctor namespace check),
  `test_eks_rayservice.py`, `test_cluster_spec.py` (parts), `test_cli_render_paths.py`, the two local approve-text
  tests, `test_skill.py`, and k3d `test_k3d_kube.py` (namespace_missing on a real cluster). **Baseline:**
  `cluster.json` (parts, and so the plan hash) and `events_schemas.json` (the `namespace` check, `parts`).
  `done.json` also changed, because cluster create's result no longer says to start `gpubox cluster tunnel` first.
- **Real runs** (`tests/integration/hyperpod/test_first_deploy.py`, plain Auto Mode frame, CPU, as the person who
  made the cluster). Run 1 stopped at its first plan, which refused `pod-identity-missing` before the namespace,
  because the plan reads AWS before the cluster. The test now does the admin's Pod Identity step first. Create
  1,390 s, delete 611 s, reap clean. Run 2: create 1,418 s. Plan refused `namespace-missing`, and doctor's
  `namespace` check failed before anything was filed. Then, with the frame's tunnel stopped, plan opened its own
  tunnel (40 s). The deploy approved on a pty reached ready 586 s after `gpubox approve` began, and image-pull, where
  trial 15 failed, passed on the approve process's own tunnel. Status `serving`, invoke 6.8 s (384-dim), down 91 s
  (deleted 5, leftovers 0), and no tunnel was left listening after any command. Delete 614 s, reap `--verify`
  `"left": []`. Its last assertion failed, the harness's own leftover read, without the test profile. I fixed it to
  read through the frame. Run 3, the same test, passed in 2,908 s: create 1,383 s, plan 39 s, deploy 592 s, invoke
  6.7 s, down 98 s, delete 614 s, reap `--verify` `"left": []`. Spend: three Auto Mode clusters for about 50 min each
  (~$0.45/h), and a small CPU head and worker for ~15 min in runs 2 and 3, roughly $1.5 in all.

## 2026-11-15 — first-user trial 14 (a diffusers model SGLang refuses, served as own code) and its fixes

- **Trial:** a fresh agent with only the skill asked for "a small fast text-to-image model on one GPU, try it from a
  web page". SGLang refused the model (`engine-not-for-model`, whose fix is to serve it as your own code on
  ml.g6.xlarge). The agent wrote a diffusers app (fp16, 512x512 PNG, `accept = "image/png"`, `model_files =
  ["*.json", "*.txt", "*.fp16.safetensors"]`, and a `requirements.txt` with the diffusers package and `accelerate`).
  It deployed the app on ml.g6.xlarge: ready 750 s after approval, smoke 14.7 s, one call 975 ms, and the picture was
  right. Down removed 13 and left 0, for $0.476.
- **Fixes:** (1) `model-too-large` of a Ray app: the fix names GPU types for a GPU app, and names `model_files` while
  none is set (`check_fit` takes `accelerator` and `can_narrow`). The size already counted what is staged. (2)
  write-the-app.md states `model_files`' rule as the code has it: whole path, `fnmatch`, with case, and `*` crosses
  `/`. (3) diffusion.md gained "A model SGLang refuses", the own-code path. (4) write-the-app.md names transformers
  5.19.0 in the image's list, says that no full list is printed, and says that a pin which fights the image stops
  plan with `deps-conflict`, which names the image's version. A test holds the skill's versions to the freeze. (5)
  The cost line says when a cheaper type holds the model but is not enabled, and Deploy step 3 says to ask. (6) The
  refused init's text and `app-dir-exists`'s fix say the folder holds only the refused scaffold: use `--dir <new
  dir>` or delete it. (7) calling.md says a raster reply shows inline on the page whatever the route, and that
  `ui_routes` `[]` is normal. (8) SKILL.md says the plan's hash is after `plan` on the first line, or the first 12 of
  `plan_hash` with `--json`. (9) `invoke --output --json` leaves the reply out, and puts `bytes` and `output` in its
  place. (10) The time estimate is left alone. Reasons in product-decisions.
- **Tests:** `test_instance_walk.py` (the fix by accelerator, model_files), `test_card_view.py` (the cost line),
  `test_cli_render_paths.py` (the invoke document), `test_scaffold_choice.py` and `integration/local/test_cli_core.py`
  (the init texts), `test_skill.py` (the skill's claims). **Baseline:** `tests/unit/baseline/events_schemas.json`
  only, for the invoke schema, in its own commit. The skill pack is under its caps: core 11,858 of 12,288 bytes, and
  pack 165,465 of 168,960.

## 2026-11-15 — skill pack room: repeats removed, caps unchanged

- The pack was 7 bytes under its 165 KiB cap, and SKILL.md 5 bytes under 12 KiB. Each repeated rule now sits in one
  place, and the other places point to it: the playbooks' half-precision rule and CPU `torch.compile` note in
  write-the-app.md, the cut-reply mark in calling.md, `start --hold` and `ends-hold` in keep-warm.md, EKS training
  in fine-tuning.md, and a pipeline's per-deployment scaling in several-models.md. SKILL.md's index is shorter. The
  pack is 162,578 bytes (6,382 free), and SKILL.md is 11,704 (584 free). No rule changed, and the pins in
  `test_skill.py` hold unchanged.
- Open: setup.md's "Updating" still says to compare `gpubox --version` with "the one SKILL.md names", but SKILL.md
  names no version (`test_the_skill_names_no_gpubox_version`). Left as it is for the maintainer's call.

## 2026-11-15 — the requirements.txt comment reads the image versions from the recorded freezes

- `init`'s `requirements.txt` comment named Ray 2.59 and torch 2.10.0 by hand, and the skill's local smoke command
  takes torch's version from it. A multi-node (EFA) job runs the ray-llm image (torch 2.11.0+cu130). The comment's
  versions now come from `engines/freeze/ray-cpu.txt` and `ray-llm.txt` (`templates/render._pins`), and a second line
  names the multi-node image's version. Unit test in `tests/unit/test_eks_preflight.py`. No baseline changed.

## 2026-11-15 — first-user trial 13 (train a classifier from scratch, serve it) and its fixes

- **Trial:** a fresh agent with only the skill wrote its own classifier, trained it with `gpubox train` on SageMaker,
  served it with `init --blank` + `deploy --from-run`, invoked it and tore both down, end to end. Training took 69
  billable s and $0.0039. The gate went from base 0.50 to tuned 0.82 (n=100). The endpoint answered in 326 ms, and
  the served replay scored 0.82 with 0/100 skew. The app's down removed 12 and left 0 ($0.072), and the run's
  `down --purge` removed 6 and left 0 ($0.0043).
- **Fixes (skill text unless named):** (1) `gpubox train` also covers training the person's own model from scratch.
  With no base model, the base is the untrained model scored before `fit()` under a fixed seed, the bar is chance,
  and step 1's "do not train" check is skipped. (2) One requirements.txt rule, the one the code, templates and
  vendor errors already used: list only what the code imports that the image lacks, pinned. fine-tuning.md said
  "list the imports", and the train plan's `image-packages` warning said so too. That message now says "what it
  imports that the image lacks". (3) The local smoke run uses a scratch `data/` with the first 32 rows of each
  training file and of the test file. Run it with `uv run --no-project --with torch==<v> --with-requirements
  requirements.txt`, and take `<v>` from the comment init writes in requirements.txt. (4) Agent-made data: write the
  test file in a different style, and the person checks it before training. (5) `max_runtime = "120m"` and
  `max_cost_usd = 25.0` are ceilings to lower to the job's size. init writes no comment for them. (6)
  `deploy --from-run` writes the top-level `from_run = "<id>"`. Set it by hand to show `gpubox plan` first. SKILL.md
  lists it with the top-level keys. (7) A blank app needs no `task = "custom"`, because `blank_selection` is custom
  already. The instruction now applies only to an app with a model. (8) The blank `deployment.py` docstring lists
  GPUBOX_RUN. (9) gpubox shows no per-unit scores. Compare the replayed mean with the run's `gate.tuned` from
  `gpubox status -d <run> --json`. (10) "Take everything down" for a run means `--purge`. A plain down keeps
  `runs/<id>/` as billed storage, and says so to the person.
- **Baseline (on purpose):** the skeleton's new docstring line changes its bundle hash, so `eks_ray.json` (bundle,
  spec and plan hashes) and `test_eks_mig.py`'s `GOLDEN["ray"]` moved. Nothing else changed.
- **Budget:** to fit, I trimmed write-the-app (a repeated requirements rule), deploy-details (the wake intro) and
  fine-tuning (a repeated stop note, its sources). SKILL.md is 5 bytes and the pack 19 bytes under their caps.

## 2026-11-15 — first-user trial 12 (a local folder to SageMaker) and its fixes

- **Trial:** a fresh agent with only the skill deployed a local model folder to SageMaker, end to end: deploy 185 s,
  invoke 353 ms, down removed 12 and left 0, $0.047.
- **Friction:** (1) `no-region` with AWS_REGION or AWS_DEFAULT_REGION exported, or the profile's own region set, when
  config.toml had no aws.region. (2) config.toml's aws.profile silently beat a different AWS_PROFILE. (3) The skill's
  deploy-details said to always ask "Will others call this?", against SKILL.md's "unless the request answers it".
  `revision = ""` for a folder looked wrong, and nothing said what shape a TEI answer has. (4) The plan did not say
  that it left out the folder's onnx/ and pytorch_model.bin.
- **Fixes:** (1) `config.resolve_region` falls back to AWS_REGION, AWS_DEFAULT_REGION and the profile's region, at
  every site that resolved a region. (2) `no-profile` names `~/.gpubox/config.toml`'s aws.profile and says AWS_PROFILE
  does not override it. Doctor's config line notes a differing AWS_PROFILE. (3) deploy-details agrees with SKILL.md,
  and says `revision = ""` is expected for a folder or s3:// source. calling.md says a TEI answer is a list of
  vectors, one for each input. (4) The `weights:` line adds "N files in it not staged" (request `SourceFiles`, plan
  `weights_source.left_out`). The events schema baseline changed for it. Product decisions entry of the same date.
- **Tests:** `test_config.py` (fallback order), `test_sagemaker_aws.py` (profile message), `test_doctor.py` and
  `tests/integration/local/test_doctor_cli.py` (doctor line, region from the profile), `test_sources.py` (the clause,
  the request field, the plan count). The offline fixtures now also clear AWS_REGION and AWS_DEFAULT_REGION.

## 2026-11-15 — a custom app's [engine_args] no longer crashes plan

- `contracts.select` tried the catalog's `custom` engines in order, `ray` then `image`, which is your own container
  and is chosen only by `--image`. When Ray refused, which any `[engine_args]` on a custom app does, the loop looked
  up a selector for `image` and raised `KeyError`, an internal error. Auto-pick now tries only engines with a
  selector, so Ray's own refusal reaches the person. The ui-sm agent's probe found it. Unit test in
  `tests/unit/test_select.py`.

## 2026-11-15 — gpubox ui's job routes on SageMaker, for real (ui-sm)

- **New T2:** `tests/integration/aws/test_t2_ui_jobs.py` (`aws_gpu`, `aws_instances(2)`) runs two legs in turn, each
  on one ml.g6.xlarge. The legs use tiny random fixtures, so they need no p4d. The image leg is
  `yujiepan/stable-diffusion-3-tiny-random` with `[engine_args] model_id = "stable-diffusion-3-medium"`, which SGLang
  knows by neither name nor family. The video leg is `Erland/tiny-wan2.1-t2v-debug`, which it knows by family. Each
  leg runs init, then deploy, then the real UiServer in the test process on 127.0.0.1 with its launch token
  (`t2.proxy`/`t2.page`). It checks the dashboard row (target sagemaker, playground and logs true, the five
  commands), then POSTs `/api/d/<id>/job`. It polls to done and fetches `.../result`. `image/png` is a 128x128 PNG
  that Pillow opens, and `video/mp4` has `ftyp`, with the byte counts as the status gives them. A POST of
  `{"id": jid}` gives the same job and the same bytes. Then come down, Describe gone, and the reaper.
- **Run:** `make coverage-rerun T=tests/integration/aws/test_t2_ui_jobs.py`: 2 passed in 33:04 (image 972 s, video
  980 s). Deploy 607 s and 634 s. Each POST answered in 2.3 s, and each job was done in 5.3 s: a 40,391-byte PNG and a
  30,600-byte MP4. `reap --verify` gave `"left": []`.
- **Cost:** 0.219 + 0.224 endpoint hours on ml.g6.xlarge ($1.1267/h), which is about $0.50. The receipts' upper bound
  is $1.00, because each receipt counts both instances the ceiling allows.
- **Coverage (unit + local + this aws data):** `invoke/jobs.py` 97%. SageMaker's `send` (lines 111-113) is now
  covered. Only line 92 is left, the CLI's own EKS port-forward close, which the EKS tiers cover. `ui/jobs.py` and
  `ui/job_runs.py` are at 100%. No gpubox fix was needed.

## 2026-11-15 — coverage of the new S3-source and ui job code

- Ran `make coverage-rerun T=tests/integration/aws/test_t2_local_weights.py` (4 passed, 39 min, `reap --verify`
  `"left": []`) and combined it with fresh unit and local data.
- Line coverage: `ui/jobs.py`, `ui/job_runs.py`, `targets/offers.py` and `sagemaker/session_policy.py` at 100%,
  `ship/sources.py` 94.6% and `invoke/jobs.py` 94.0%. The lines left are `HubSource.put` (a Hub model's staging) and
  SageMaker's job `send`. Other T2s run them, which means any Hub deploy and `test_t2_sglang`'s video jobs, and not
  this one. I expect both files over 95% at the next full combined gate. I did not rerun now, to save a GPU T2.

## 2026-11-15 - The reaper takes the T2 source buckets and KMS keys (reaper-src)

- **Why:** `test_t2_local_weights` makes private `gpubox-test-src-<hex>` buckets (us-east-1, us-west-2) and a
  customer-managed KMS key, and deletes them only in its `finally`. A killed run left them where `reap --verify` could
  not see them.
- **Design:** two kinds in `tests/reaper/reap.py`, `src-bucket` and `kms-key` (ORDER: after `s3-object`, before
  `iam-role`). `_source_sweep` lists buckets by name prefix per region (`list_buckets` with `Prefix` and
  `BucketRegion`, then their tags), and keys by the tagging API per region, then DescribeKey. The reaper takes a
  resource only with a `gpubox:app=test-*` tag, never test-fixtures, in us-east-1 or us-west-2. A bucket must also be
  named `gpubox-test-src-*`. Nothing with an `aws:` or `gpubox:deployment` tag is taken, because that is a frame's.
  `source_refusal` checks the item again before any delete. The reaper empties a bucket of every version and delete
  marker, then deletes it. A key not pending deletion gets `ScheduleKeyDeletion` (7 days, KMS's minimum). A key
  pending deletion is not listed and counts as gone, so `left` is empty at once. The home-region sweeps, the frame
  rules and the locks are unchanged.
- **Tests:** offline `test_the_reaper_takes_only_test_source_buckets_and_keys_in_the_test_regions`, and real
  `test_reaper_empties_a_test_source_bucket_and_schedules_its_key_and_touches_no_other`. The real one finds and
  handles a versioned bucket with a delete marker, and a key. A right-name bucket with a non-test tag and a
  test-tagged bucket of another name both survive. By hand: I made one tagged empty bucket (us-west-2) and one tagged
  key (us-east-1), then `reap --verify` found and handled both (`"left": []`, and exit 1 by design, because it names
  what a run left). The key is `PendingDeletion`, the bucket is gone, and the next `--verify` is clean. The key stays
  pending for 7 days, because KMS cannot delete it sooner.

## 2026-11-15 - An S3 source encrypted with a KMS key, or in another region (s3-kms)

- **Design:** I made both work, and refuse only what cannot work (product-decisions, "SSE-KMS and another region"). At
  every plan, `S3Source.meta` reads the bucket's region (HeadBucket `BucketRegion`, covered by the bucket policy's
  s3:ListBucket) and each staged object's `SSEKMSKeyId` (HeadObject, no decrypt). It then makes a one-byte read per
  key, which is a decrypt. A key the operator role cannot use is `source-unreadable` before any write, and its fix is
  the key policy statement. The weights request carries `SourceKeys` and `SourceRegion`, both hashed.
  `operator_assume` checks that each key is a key ARN, and adds `kms:Decrypt` on those ARNs alone to the session
  policy. The `weights:` line names the region crossing, which is the inter-region transfer of its bytes, and the
  keys. There is no second client: botocore's S3 region redirect handles the source reads, and CopyObject runs on the
  gpubox bucket's endpoint.
- **Files:** `ship/sources.py` (bucket_region, keys, key_fix, KMS_KEY_ARN, request_fields), `detect/hub.py` (HubMeta
  source_region, source_keys), `targets/sagemaker/{session_policy,aws,render,target}.py`, `targets/eks/ship.py`,
  `plan.py`, `events.py` (weights_source region, keys), `card/lines.py`, the skill's deploy-details.md. Baseline
  `events_schemas.json` moved on purpose (the two optional fields).
- **Tests:** unit `test_sources.py` (card line, request fields, key fix, session policy, offline error paths),
  `test_sagemaker_aws.py` (operator_assume's keys and refusals). T2 `test_t2_local_weights.py` refactors the existing
  S3 test and adds two. The SSE-KMS test uses a tagged test-made key: the plan is refused with the key policy fix,
  then deploys after PutKeyPolicy, and its plan names the key. The us-west-2 bucket test's plan names the region.
  Each test runs TEI on ml.c6i.xlarge, a real embedding, a second plan with weights, model and endpoint `none`, and a
  down, and leaves nothing standing.
- **Real run:** the three S3 T2s on 3 workers, 3 passed first try in 10:56, about 10 min each. Each test's finally
  deleted its buckets, and I checked that none was left in us-east-1 or us-west-2. The KMS key is PendingDeletion,
  scheduled with KMS's minimum 7-day window, so it is deleted 2026-11-22. The reaper does not know KMS keys or source
  buckets, and the tests delete them in finally.
- **Cleanup:** `python -m tests.reaper.reap --verify`: `"left": []`.
- **Cost, estimated:** about $0.10 (three ml.c6i.xlarge at $0.204/h for about 10 min), cents of S3, KMS and transfer.
- **Unproven:** SSE-C, a key in another account, the AWS-managed aws/s3 key, EKS S3 mode with a key or another region,
  and a cross-region copy under a source bucket policy that denies HeadBucket (the redirect's fallback).

## 2026-11-15 - gpubox ui's job page and EKS dashboard row, on a real cluster (ui-live)

- **What ran:** `tests/integration/hyperpod/test_eks_ui.py`, new, on `make test-cluster`'s frame with GPU, run alone.
  It deploys a one-node SGLang video app on Ray Serve (test_eks_sglang_copies.py's deploy, [scale] min = max = 1) on a
  p4d.24xlarge of a gpubox-made private Auto Mode cluster, in `gpubox-test` only. The real `UiServer` runs in the
  test process on 127.0.0.1 with its launch token, and its calls go through loopback `kubectl port-forward`. Passed
  first try, 1:33:36 for the whole session, cluster create and delete included.
- **Results:** GET /api/deployments shows the EKS row with playground true, logs true and the five EKS commands
  (status, logs --since 1h, stop, start, down). POST /api/d/<id>/job of a short job (4 steps, short edge 512, 4 s)
  answered its ID in 0.1 s, and polled to done in 20.1 s. `.../result` gave a 241,385-byte video/mp4 (`ftyp`). A POST
  of `{"id": jid}` answered the same job, done, with the same bytes. On the page in headless Chromium, Send ran a
  job, and the video played from a blob: URL in 18.3 s with no CSP violation. Deploy took 2004 s on a cold p4d node.
  Down left nothing, and the jobs/ prefix was empty.
- **Fixes:** none in gpubox. `tests/harness/browser.py` `editor()` takes `timeout_s`, because a real job outlasts
  90 s. `tests/integration/local/test_ui_eks.py`'s `our_forwards()` counts only kubectl whose KUBECONFIG is the
  test's own. Its two tests share one deployment ID, so on two xdist workers one saw the other's port-forward, and
  `make test` failed once on it.
- **Cleanup:** `python -m tests.reaper.reap --verify`: `"left": []`. I restored docs/spikes/hp/frame.json with git
  checkout. This run's timings are in the git-ignored `/tmp/eks-ui.json`.
- **Cost, estimated:** about $25 (one p4d.24xlarge about 40 min, plus the cluster's control plane, NAT and CPU nodes for
  about 1.6 h).
- **Unproven:** a page reload resuming a job on EKS. The HTTP resume is proven, and the browser reload only locally.
  Also unproven: a resume in a restarted gpubox ui, because its held run is gone and run_job deleted the job after
  the fetch. Images are unproven too, because only video ran, as is the dashboard's cost column for EKS, which counts
  none by design.

## 2026-11-15 - The dashboard's cost so far moves behind the targets (ui-cost)

- **Problem:** `ui/deployment_routes._cost` imported `targets.sagemaker.receipt` and branched on `target !=
  "sagemaker"`, which is a target branch above the targets (`docs/code-review.md`).
- **What changed:** `targets/offers.py` gains `Cost`, `CostBasis` and `Offers.cost_so_far` / `.cost(dep, doc)`, a lazy
  "module:function", as `VIEWS` imports. SageMaker's is `receipt.so_far`, the old code, moved. A cluster's is
  `cluster.target.so_far`, now `fixed_cost`, with its own parts only. `_cost` reads the offers.
  `/api/d/<id>/status` gains `estimate`, and the cost gains `basis`. EKS training's status carries the plan's
  `price_per_hour`, which is an estimate. React: `rateNow` says "(an estimate)", and `costLine` has the own-parts
  line. `make frontend` rebuilt the bundle.
- **Tests:** `tests/unit/test_offers.py` (each target's count, SageMaker's equals `receipt.compute`, a cluster's),
  `test_eks_train.py` (the plan's rate in status), `test_ui_dashboard.py` (EKS, EKS training, cluster), and vitest
  (`rateNow`, `costLine`). Baseline unchanged.
- **Not done:** EKS serving has no rate or cost, because there is no honest source. A cluster's home rate column is
  not done either, and there was no real-cloud check.

## 2026-11-15 - The dashboard asks the server what a deployment offers (ui-eks-dash)

- **Problem:** `frontend/src/Overview.tsx` (`PLAYGROUND`) and `lib.ts` (command lists, "per token", the Bedrock cost
  line) held target names, so an EKS deployment showed no playground link or commands. `cli/ui._playground_links`
  held a second list. That is a target branch above the targets (`docs/code-review.md`).
- **What changed:** `targets/offers.py` (`Offers`, `OFFERS`, `of`) holds the commands, playground, logs and billing
  per target. `/api/deployments` rows gain `playground`, `logs` and `commands`, and `/api/d/<id>/status` gains
  `billing`. `_playground_links` reads the table. React: `commandsFor(row, state)`, `rateNow` and `costLine` read
  `billing`, and the logs card reads `row.logs`. No target name is left. `make frontend` rebuilt the bundle. EKS
  offers playground, status, logs, stop, start and down. EKS training is offered as a SageMaker run. A cluster offers
  status and `cluster delete`, with no logs card.
- **Tests:** vitest (lib, Overview including an EKS row, Home), `test_ui_dashboard.py` (rows by target, unknown
  target, `billing`), and `tests/unit/test_offers.py`. Baseline unchanged.
- **Not done:** `_cost` still names SageMaker. There was no real EKS page check, because no cloud runs happened.

## 2026-11-15 — `gpubox ui`'s page runs a video or image job (ui-jobs)

- **Problem:** the page sent a raw submit with the 70 s read limit, so a job app on EKS timed out in the page, because
  Ray Serve holds the submit for the whole job. Only `gpubox invoke --job` worked (`product-decisions.md`, "Known").
- **What changed:** `ui/job_runs.py` runs a thread per job, through `invoke.sagemaker.run_job` and
  `invoke.jobs.JobInvoker`, and copies none of the job logic. `ui/jobs.py` adds `POST /api/d/<id>/job`,
  `GET .../job/<id>` and `GET .../result`. `JobInvoker.connect` takes the ui's kept forwards and operator-role
  session. `job_doc` and `require_jobs` moved out of the CLI, so both surfaces share them. `run_job` writes to a
  `Sink`, which is the CLI's `Output` or the run's memory. `Limits` has a `job` slot kind, 4 a deployment and 8 in
  all. The page (`playground.html`, for engine sglang) submits, polls every 2 s, shows `Job <id> is running · N s`,
  and plays the MP4 or WebM in a `<video>`. Both kinds join the inline allowlist. The page keeps the ID in
  `#job=<id>`, and a reload resumes by posting `{"id": ...}`. Skill: `calling.md` and `diffusion.md`, and `PACK_MAX`
  went from 164 to 165 KiB. No React source changed, so the committed bundle is as it was.
- **Tests:** `tests/harness/job_app.py` is gpubox's real adapter HTTP half, with SGLang's part replaced by a job that
  takes a moment. A held variant answers as Ray Serve's Ops does. `test_ui_jobs.py` covers submit, poll, result,
  held, multi-part, failed, resume, restart, kept results, refusals and 429. `test_ui_eks.py` covers the real kubectl
  and kept forwards: `port-forward-failed`, and no kubectl left. `test_ui_browser.py` uses real Chromium for the
  running line, video from a blob under the CSP, and a reload that resumes. `test_ui_pages_js.py` covers the video
  kinds, and unit tests cover the job body, `require_jobs` and the job slots.
- **Not proven:** a held submit through a real EKS port-forward from the ui. The cluster tier's Ops test covers the
  CLI path with the same `JobInvoker`. SageMaker's `InvokeEndpoint` path from the ui's session is unproven too: the
  kept session is the one `/r/` uses, and the T2 for the CLI covers the job ops. A real browser decoding the video is
  unproven, because headless Chromium here has no proprietary codecs, so the test checks the element, its blob type
  and its size.

## 2026-11-15 — a model folder and an S3 prefix on EKS, real (no product change)

- **What ran:** `tests/integration/hyperpod/test_local_weights_eks.py` on one gpubox-made private Auto Mode cluster
  (CPU only, namespace `gpubox-test`). It saved BAAI/bge-small-en-v1.5 to a folder, then ran (a) `gpubox init
  <folder> --on eks` and (b) `gpubox init s3://<test bucket>/models/eks-enc --on eks` from a private bucket the test
  made, tagged and deleted. That bucket had no bucket policy, so it was refused `source-unreadable` first, then
  passed with the operator-role policy, as in the SageMaker T2. Each leg ran the Pod Identity role from `bootstrap
  print --eks`, a plan (S3 mode, where `weights_source` and the weights request name the folder or `s3://.../`), a
  deploy, a real 384-dim embedding through `gpubox invoke`, a second plan (same digest, every request `none`,
  `eks-unchanged`) and `down`. After that there was no ConfigMap, RayService or pod, and nothing under
  `weights/<name>/` or `bundles/eks/<id>/`. PASS, 2 passed in 3235 s with the cluster (create 1275 s, delete 618 s).
- **Times:** folder: plan 38 s, deploy 541 s (image pull included), down 79 s. S3 prefix: plan 42 s, deploy 372 s,
  down 82 s. ConfigMap mode was not run, because it refuses a source by design (`source-on-configmap`, unit-tested).
- **No gpubox fix was needed.** Run 1 failed on two test bugs, which I found from the log and the code, not by
  rerunning. (1) The test read `requests` from `plan --json`, the public view, which has none, so it got a
  `KeyError`. Its `finally` then ran `down` on a deployment that never reached the cloud ("had nothing in the
  cloud"). It now reads the full plan (`steps._plan`) and takes `down` only after a deploy was tried. (2) The upload
  skipped every path with `.cache` in its absolute parts, and the cluster tier's tmp dir is `~/.cache/gpubox-tmp`, so
  no object went up and init said "holds no files". The filter is now on the path relative to the folder. The
  SageMaker T2 had the same line, and I fixed it. `S3Source`'s paginated listing was right. Run 2 was lost when the
  Claude session ended. The reaper deleted its leftovers, and then `--verify` said `"left": []`.
- **Cost (estimate):** the frame's cluster about 1 h (control plane, 3 NATs, Auto Mode fee, a t3.nano), plus small
  CPU nodes for two heads and two workers, which is about $3 for run 3. Run 1 (37 min) and the lost run 2 cost about
  $3 more. After run 3: `reap --verify` `"left": []`.
- **Not proven:** an SSE-KMS source bucket. A big folder or prefix, because the digest is read at every plan.
  `[eks] ship = "configmap"` with a source, which is refused only. HyperPod and GPU EKS with a source. A bucket in
  another region.

## 2026-11-14 — job-failed names a stop or a scale-in

- A video job that runs when `gpubox stop` or a scale-in removes its replica fails with "SGLang didn't answer", and
  the fix line spoke only of GPU memory. It now also says that such a job is lost and the caller should send it again
  (`invoke/sagemaker.py`, shared by EKS jobs). Text only, and no real run.

## 2026-11-14 — stop and start of SGLang on Ray Serve ([eks] nodes = 1), real

- **What stop and start do here** (code read, then run): the deployment is a RayService (`RayServiceWorkload`), so
  `gpubox stop` deletes the RayService alone, which takes its RayCluster, head and worker pods, verified NotFound. It
  keeps the ServiceAccount, the code ConfigMap and plan.json. `gpubox start` creates the RayService again byte for
  byte from plan.json (`start_requests`, re-linted), and runs the deploy's waits, the proof, the smoke and KubeRay's
  ready count. While stopped, `gpubox status` says `stopped` with no cluster call, and `gpubox invoke` refuses (`is
  stopped`, no kubectl call). Jobs: results and markers in `jobs/<id>/` stay in S3. A job held or queued at the stop
  dies with its pods, because there is no pod grace beyond Kubernetes' 30 s. The killed job's Engine wrote `.failed`
  itself ("SGLang didn't answer: URLError"), so after start its resume says `job-failed`. gpubox fetches a done
  result after start. `gpubox down` leaves `jobs/<id>/`, as decided, and the reaper takes a marked test deployment's.
- **Test:** `test_stop_and_start_on_ray_serve` in `tests/integration/hyperpod/test_eks_sglang_copies.py`, with its
  own deployment at `[scale]` min = max = 1 (MiniMax-H3 FL2VA, 10 steps, p4d.24xlarge, on demand). It covers a done
  job left by an in-cluster caller, a job in flight, stop, status, invoke refused, start, status, the done job
  fetched, the killed job's status, one new job, and down.
- **Real run** (one Auto Mode session, 2:13 including the cluster's create and delete): deploy 2036 s, stop 55 s, and
  start back to serving 850 s on a cold p4d. CloudTrail shows EKS terminating the first p4d within ~5 min of the
  stop, and launching a new one for the start. The done job was fetched from S3 after start in 9.8 s, and the new job
  took 222 s. Every step passed. The last assertion failed only on the test's own wrong expectation, that
  `jobs/<id>/` is empty after down. Down leaves the killed job's `.failed`, as product-decisions says. I fixed the
  test and did not rerun it. The Node object of the p4d stayed listed for all 15 min of the wait after the instance
  was gone, under the same 900 s cap that `test_auto`'s `gpu_node_gone_s` reads 902. `reap --verify`: `"left": []`.
- **Billing while stopped:** no pod of the deployment runs, and the GPU node goes WhenEmpty after 5 min. I measured
  that the p4d terminated within ~5 min. The cluster's own parts still bill (EKS, NAT per AZ, the SSM instance, the
  CPU node running KubeRay), and S3 holds the weights cache, the bundle and any `jobs/<id>/` results. Cost of the
  run: about 1 h of p4d on demand (~$33) plus the frame (~$2), so about $35.
- **Unproven:** a stop while jobs queue behind a busy replica (`[scale]` max > 1), and a start onto a still-warm node.
  The killed job's error names GPU memory as a possible cause, from the Engine's URLError, which is a misleading fix
  line.

## 2026-11-14 — Example: train your own model from scratch on SageMaker, then serve it

- **What:** `examples/sagemaker-train-from-scratch/` is the SageMaker form of `eks-train-from-scratch`. It has the
  same Iris network and data, `gpubox train init` with no model ID (target `sagemaker-training`, ml.c5.xlarge on
  demand, 30m, $2 cap), then `gpubox init --blank` and `deploy --from-run`. There is no product gap: a run with no
  model serves from an app with no model, because `run_source` matches model "" to "". It has a line in
  `examples/README.md` and in product-decisions' example list. The skill's fine-tuning step 7 says a run with no
  model serves from `gpubox init --blank`.
- **Test:** T2 `test_t2_train_from_scratch.py` (`LONG`) runs the example's own files. Real run 2026-11-14, passed in
  17:21: job 179 billable s ($0.0101, of which 40 s starting, 157 s downloading and 15 s training), gate `passed`
  n=60, invoke top `Iris-virginica` 0.9998, and down + down --purge with no leftovers. `reap --run` of both IDs and
  the run prefix found nothing. About $0.05 with the endpoint.
- **Fix on the way:** `cluster/synth.py` kept only the last 800 chars of a failed synth, so a long TMPDIR or home
  path pushed Node's `Error:` line out, and `test_a_failed_synth_names_nodes_error` failed off /tmp. It now keeps
  that line when the tail drops it.

## 2026-11-14 — Coverage gate for the code changed since dcceaa3c (SGLang on Ray Serve, local and S3 weights)

- **Scope:** the 38 `src/` files changed since the last full gate (dcceaa3c, 2026-11-12), plus
  `targets/cluster/synth.py`, fixed below. The old combined data is gone, so only these files were measured. The
  unchanged files keep their 2026-11-12 numbers. `make t2-related BASE=dcceaa3c` selects 117 of the 117 T2s, because
  `Makefile`, `t2.py` and the reaper changed, which is rule `all`. The changed `src/` files alone still select 106,
  so I picked the T2s by the missing lines instead. The archived contexts (data commit dcceaa3c) name the T2s that
  ran each line still missing after the offline tiers.
- **Runs:** `make coverage-offline` (unit 5488, local 696, hub 275, containers 29, k3d 86 passed). T2s: sglang_jobs,
  local_weights, bootstrap, leases, regions (12 passed), then explicit_wake, ship, ship_paths, tei (CPU overload),
  train_from_run, invoke, preflight_paths (one), bedrock (us profile), deploy, lifecycle, sglang (video jobs, GPU)
  (18 passed). Cluster sessions, each on its own gpubox-made private cluster in the test account: Auto Mode with
  `test_eks_sglang_copies`, `test_eks_sglang`, `test_pod_identity` (8 passed, 2:42); Auto Mode with `test_auto`,
  `test_edges`, `test_refusals`, `test_eks_sglang` (35 passed, 3:38); HyperPod, which is
  `make test-cluster-hyperpod`'s set (38 passed, 1 failed, 7 errors, 2:51); Auto Mode with `test_train_eks_cpu`
  (1 passed, 58 min). `reap --verify` after every real run: `"left": []`.
  - Ray Serve SGLang, again on p4d (MiniMax-H3 FL2VA, 10 steps): deploy 37 min. The second worker pod was created
    48 s after the backlog went in, and served 9.3 min after it was created. 4 jobs on 2 replicas took 417 s, which
    is 34.5 jobs/h. With no traffic, Serve dropped a replica at 217 s, and KubeRay deleted its pod at 517 s. The
    two-node StatefulSet: stop, then start back to serving in 219 s.
- **HyperPod session failures (not gpubox, as far as read):** the 7 errors are `test_hp_gpu` and `test_mig`. The
  added GPU group's node was not Ready within 45 min, which is HyperPod capacity, as on 2026-11-12. `test_edges`'
  `test_every_resource_the_cluster_tags_is_described_by_its_kind` failed on one subnet the tagging API listed under
  the deployment's tag that DescribeSubnets did not know. CloudTrail, read-only and afterwards, has no CreateSubnet
  or DeleteSubnet for that ID, and one CreateSubnet of the stack in that VPC was throttled (RequestLimitExceeded).
  The likely cause is a tag record left by the throttled call. Not reproduced: the cluster was gone by then. The test
  passed in the Auto Mode session the same day.
- **Tests added (real, no mocks):** k3d `test_k3d_sglang.py` covers `sglang.status_of` before the apply
  (not-deployed) and with the pod pending (creating), `sglang.prove`'s not-the-plan, and `invoke.eks.ready`'s two
  not-deployed refusals. k3d `test_k3d_plan.py` covers `[eks] nodes = 2` on a Ray app, which is
  `eks-nodes-sglang-only` with nothing written. Cluster `test_eks_sglang.py` covers start and status after the stop.
  Unit tests cover `still_runs`, `network` on one node, `efa_not_used`, `rendered`'s gpu-unknown, `invoke.eks._json`,
  and the `source-on-configmap` refusal.
- **Fix:** the same long-path synth-failed bug the train example found. At the merge I kept main's fix, which keeps
  the `Error` line, and dropped this branch's, which drops the stack frames.
- **covgate on this data:** every changed file at 95% or more. The lowest are `invoke/eks.py` 95.00%,
  `eks/sglang.py` 95.20%, `targets/blobs.py` 95.31%, `invoke/sagemaker.py` 95.31%, `sagemaker/target.py` 95.37% and
  `eks/preflight.py` 95.43%. The whole gate fails (line 97.13%, function 99.37%, 14 files below 95%), as expected.
  The 14 are unchanged files covered on 2026-11-12 by T2s not rerun (`sagemaker/idle.py`, `apply.py`,
  `own_image.py`, `writer.py`, `preflight.py`, `logs.py`, `models.py`, `teardown.py`, `train.py`,
  `ui/playground.py`, `ui/proxy.py`, `bench.py`, `train_driver.py`, `sglang_adapter/adapter.py`).
- Cost, estimated: about $30 (four cluster sessions, the HyperPod one the most, about 1.6 h of SageMaker T2s with one
  GPU SGLang test and a LoRA training run), plus the p4d node-hours from the capacity reservation.
- Unproven: the HyperPod GPU rungs and MIG (no GPU node came up), the subnet in `test_edges`, a full gate (every
  tier at one commit).

## 2026-11-14 — Your own model files: `gpubox init ./<folder>` and `gpubox init s3://<bucket>/<prefix>`

- **What changed (human, 2026-11-13):** a model not on the Hub deploys from a folder or an S3 prefix in the Hub
  layout. `ship/sources.py` holds a `WeightsSource` Protocol with `HubSource`, `LocalSource` and `S3Source`: metadata
  from the files, capped small-file reads, and `put` into the content-addressed `weights/` layout. `detect()` and
  `weights.stage()` take a source. `gpubox.toml` gains `source`, the model is `local/<name>` or `s3/<name>`, and
  revision is a 40-hex sha256 digest of the stageable files' names and pins, read at every plan. The weights request
  carries `Source`, hashed. The plan doc's `weights_source` gives the `weights:` plan line: where, size, digest and
  what staging bills. A source has no Hub link. On S3, the operator role copies inside S3 (`CopySourceIfMatch`), and
  the apply's session policy reads that one prefix. `source-unreadable` prints the bucket policy statement.
  Refusals: `not-a-model`, `source-unreadable`, `source-not-found`, `source-changed`, `source-on-configmap` (EKS) and
  `bad-config` (Bedrock, training). Docs: product-decisions, the skill (the When-not-to-use line replaced, the
  procedure in deploy-details, the pack trimmed to its budget) and `examples/sagemaker-local-model/`.
- **Tests:** unit `test_sources.py`. Local `test_cli_local_weights.py` covers init of a real folder, a plan that
  offline stops at no-credentials after detection, not-a-model, Bedrock bad-config, and an s3:// init that reads AWS
  first. T2 `test_t2_local_weights.py`. Baselines `help.json` and `events_schemas.json` moved on purpose, for init's
  argument help and the plan's `weights_source`.
- **Real run (2026-11-14, passed, 10.4 min):** bge-small was saved from the Hub to a folder, then deployed (1) from
  the folder and (2) from an S3 copy in a test-owned private bucket. There, init refused `source-unreadable` before
  the bucket policy, then passed. Each leg ran TEI on ml.c6i.xlarge, a real 384-d embedding, a second plan with the
  same digest (weights, model and endpoint `none`), and a down with no leftovers. The bucket was deleted.
  `reap --verify`: `"left": []`. Cost about $0.10. Unproven: an SSE-KMS source bucket, a cross-region or
  cross-account bucket, and EKS and vLLM/SGLang/Ray from a source on real AWS. They share the staging path the T2
  ran.

## 2026-11-14 — SGLang on one EKS node runs on Ray Serve (built from the 2026-11-13 spike)

- **What changed:** `[eks] nodes = 1` SGLang apps deploy a RayService (`render.sglang_rayservice`). The worker pod
  holds the Ray container and the StatefulSet's `sglang` container, with the adapter on 127.0.0.1:8099, and one
  replica a node (`rayStartParams.resources` `sglang_node`, quoted for the KubeRay autoscaler). It also holds
  gpubox's Serve app `serve_runtime/sglang_jobs.py`. Engine runs one blocking job a request, with
  `max_ongoing_requests = 1`, and writes the result to `jobs/<id>/<job id>` in S3. Ops runs on the head's own
  `gpubox_ops` resource, for ping, status, fetch and delete from S3. `[scale]` drives it as an LLM's, and the
  `eks-sglang-copies-fixed` refusal is gone for one node. `nodes > 1` keeps the StatefulSet. The RayService Workload
  runs it unchanged, and needed no new Workload class, because every deploy step is the RayService's. `gpubox invoke
  --job` holds one call (`run_job(held=True)`, which says the job id first), and status, fetch and delete read S3.
  `manifest_lint.py` holds the spike's three traps (resources quoting, the adapter's port and bind, the app's env in
  `runtime_env`), and holds the worker pod's second container and init container in the hardened shape. `bootstrap
  print --eks`'s role writes, reads and deletes only its own `jobs/<id>/`, and the reaper sweeps marked deployments'
  `jobs/<id>/`. Docs: product-decisions, the skill pack (trimmed to its budget), examples.
- **Tests:** unit `test_eks_sglang_serve.py`. Local `test_sglang_jobs_engine.py` runs the Engine against the real
  adapter. T2 `test_t2_sglang_jobs.py` covers the S3 job store, at $0. k3d runs the RayService on real KubeRay and
  Ray with no GPU: the head ready, the autoscaler never restarted, Ops answered ping on the head after 312 s, and
  the worker pod pending. The cluster tier `tests/integration/hyperpod/test_eks_sglang_copies.py` is now the Ray
  Serve run, and the one-node StatefulSet test left for `test_eks_sglang.py`.
- **Real run 1 (2026-11-14, interrupted):** the deploy served, and the first held job finished. Then the four jobs
  queued behind it were cancelled at ~330 s. The EKS API's load balancer drops a call held through `kubectl
  port-forward` with no bytes after 350 s idle, and Serve cancels a queued request whose caller is gone, so the
  scale-up it had started was undone. The test sat in its wait for the second replica. Fix: Ops sends a space every
  20 s on a call held past 20 s, then the JSON, which carries a non-200 status inside it as `http_status`, read by
  `sglang.job_sender`. The T2 covers it. I stopped the run by hand with SIGINT, so the frame tore down.
  reap --verify left [].
- **Real run 2 (passed, MiniMax-H3 FL2VA, p4d.24xlarge, 10 steps, with spike numbers in brackets):** deploy 34.6 min
  from approval, with 144 GB staged (20 min) and SGLang's load. Backlog of 5 on one replica: the second worker pod
  was created ~46 s after the jobs went in [~55 s], and served ~9.6 min after it was created, on a new p4d [6.6 min
  on a warm node, 10-14 cold]. Replica 1 ran 4 back to back at ~200 s each, and the second took the fifth. One held
  call lasted 405 s and answered 200. 4 jobs at once on 2 replicas: 2 each, 414.8 s wall, **34.7 jobs/h** [34.5, and
  StatefulSet 34.7]. One named job POSTed from the head pod to `gpubox-<id>-serve-svc...:8000` came back done, and
  `gpubox invoke --job --data '{"id": ...}'` fetched it from S3 in 10.4 s. With no traffic, Serve dropped a replica
  and KubeRay deleted its pod within 9.3 min of the last pair ending [120 s + 300 s, and the test measured an upper
  bound after the in-cluster job]. Down left no leftovers, and `jobs/<id>/` was empty. reap --verify left []. Its
  evidence JSON was not written, because the recorder refused a 12-digit run in a job id's hex, and the test now
  records no ids. The numbers above come from the run's output files and logs. Spend: about 2.6 p4d-hours plus two
  frames' EKS, NAT and head nodes, roughly $90-100 at on-demand rates.
- **Review fixes (no new cluster run, and the manifest is unchanged):** `.running` gets a heartbeat every 60 s, from
  Ops while a job queues and from Engine while it runs. A marker past 5 min with no beat reads `failed` with a fix,
  and both delete, which drops it, and a new submit work. S3's conditional write of `.running` claims an id once. A
  cancelled Engine call holds its replica until the job's thread ends (`to_the_end`), so Serve cannot send it a
  second job or scale it in mid-job. A role from before `jobs/` answers 503 `jobs-access-denied` and names the
  put-role-policy fix. There is no plan preflight for it, because reading the role's policy needs IAM rights users
  may lack. Resume is a body of the id alone (`run_job` and `cli/invoke.py`), so a named new job without a prompt
  submits. Docs say a dropped call can cancel a queued job, and say to resubmit on `failed` or `job-gone`. Tests: the
  T2 now covers the claim, the heartbeat, the stale marker, delete and resubmit, and a real AccessDenied under a
  read-only session policy. Unit tests cover `to_the_end` and `gpubox idle` on and off on this RayService, for
  Engine's floor only, which it lints. Not run on a cluster: stop and start, which is the generic RayService path,
  where a stop kills a running job whose marker then goes stale, and Serve's graceful 4 h shutdown of a busy
  replica.

## 2026-11-13 — Ray Serve for video jobs (spike)

- Ray Serve can replace the SGLang StatefulSet copies on one node. I measured it on a gpubox-made private EKS cluster
  (MiniMax-H3 FL2VA on p4d, 10 steps). 4 jobs at once on 2 replicas took exactly 2 each at 34.5 jobs/h, against the
  StatefulSet's 34.7. `status`, `fetch` and `delete` answered from S3 by a replica that never ran the job, at one
  in-cluster address. `[scale]` already drove Serve's autoscaling: a queued job added a worker pod in 55 s, the
  replica served ~10 min later, and scale-in took 120 s + KubeRay's 300 s. The one condition is that a job must stay
  inside its HTTP request. It needs no new image, because the Ray container and the pinned `sglang` container share
  the worker pod. `nodes > 1` stays on the StatefulSet. Full write-up and the traps:
  `docs/research/2026-11-13-ray-serve-video.md`, with evidence in `docs/spikes/bench/eks-sglang.json`
  (`ray_serve_video`). No product code changed. Next: the human's call on building it, which is a new `Workload` plus
  a ~120-line Serve app, and `invoke/eks.py` gets smaller.

## 2026-11-13 — the last coverage gaps

- **The six files under 95% after 2026-11-12 are closed by new real tests, no mocks:**
  - `targets/eks/ship.py` 83.0% -> 97.3%: new `tests/integration/hyperpod/test_pod_identity.py` reads
    `PodIdentity.read` against real answers. It is cluster-free, runs in any hyperpod session, and costs $0. The
    cases are a profile that is not there, a cluster in another account, a region with no gpubox stack, a session
    that may not read the stack (raised) or may not list the associations (unread), a cluster that is not there, and
    a refused endpoint (aws-unreachable). On the Auto Mode frame it covers a ServiceAccount with no association, one
    that names another role, and a list that answers with a describe that is denied. Where AWS must refuse, the test
    asks as its own short-lived role `gpubox-test-<run>-pi` under an inline session policy, and deletes the role at
    the end.
  - `train_driver.py` 88.6% -> 100%: `test_t1_train_driver.py` has a third case that runs the driver with
    `GPUBOX_BUCKET` set, on Docker's default bridge, egress only and nothing published. It runs as the operator role
    under a session policy that may only put under its own `runs/test-<run>/`. It checks the started marker and the
    synced file, then deletes the keys. It runs only with `GPUBOX_T2=1`, and is not marked `aws`, so the containers
    tier stays offline-guarded by default.
  - `targets/eks/train.py` 89.7% -> 95.2%: `test_k3d_hyperpod.py` runs `check_hp_efa` against the real node read. No
    node advertises `vpc.amazonaws.com/efa`, and an unreachable context names the read it could not make.
    `test_k3d_train.py` has a refusal case for `train.run`'s apply check (foreign-object, dry-run-refused,
    plan-changed, then down), and a unit check covers `hp_place` without `[eks]`. The HyperPod training placement
    itself is pure and was already unit-tested.
  - `targets/eks/sglang.py` 90.5% -> 95.1% and `invoke/eks.py` 91.2% -> 95.6%: `test_eks_sglang_copies.py` ran for
    real this time, in both cases. New `tests/integration/k3d/test_k3d_sglang.py` runs `sglang.check`'s four
    refusals and its pass on the real API server, then `come_up`'s pods-scheduled refusal. A unit check covers
    `weights_record`.
  - `scaffold/choice.py` 94.7% -> 100%: the plain-`GpuboxError` arm of `init_choice` was dead, and is deleted.
    `select` raises only `SelectionRefused`, because every `raise` in `contracts/select/` is one, and its helpers'
    `GpuboxError`s are either caught inside or unreachable from `init_choice`'s pure-file inputs. The arm could
    therefore never run. Behaviour is unchanged.
- **The copies[wan] refusal of the first session was the test driver, not gpubox.** `Frame.up` arms
  `HP_SESSION_S` (4 h) and sends SIGINT to the session at the limit. The durations put that interrupt inside
  `T2.on_pty`'s select during the second deploy (KeyboardInterrupt at `t2.py:391`, 14 476 s of test time against the
  4 h limit). `on_pty` killed its child only on its own timeout, so the interrupted `gpubox approve` went on holding
  the apply lock, and the test's teardown down was refused `applying`. `on_pty` now kills the child on any
  `BaseException`. The case passed on its own rerun (1 passed, 1 h 22 min), and the session's other 22 tests passed.
- **Real runs:** a `make test-cluster`-shaped Auto Mode session (test_auto, test_eks_sglang,
  test_eks_sglang_copies, test_train_eks_cpu, test_pod_identity, with the LLM benchmark left out): 22 passed, 1
  failed, the interrupt above. copies[wan] alone: 1 passed. A HyperPod ladder session (ladder, hp_cpu, edges,
  refusals): 34 passed, 3 skipped. A HyperPod session with the product's add-ons and the g5: its create failed
  cluster-failed after the add-on steps (21 errors, nothing deployed). `make test-sglang-gpu`: 1 passed. k3d: 83
  passed, plus the two new modules. The unit, local, hub and containers tiers ran again. `reap --verify` after every
  session: `"left": []`.
- **covgate: line 98.45%, function 99.87%, 0 of 206 files below 95%. Gate: pass.** The six files are
  `eks/ship.py` 97.3%, `train_driver.py` 100%, `eks/train.py` 95.2%, `eks/sglang.py` 95.1%, `invoke/eks.py` 95.6%
  and `scaffold/choice.py` 100%. `targets/cluster/steps.py` stayed at 94.5% after the ladder session, because its
  `addons = none` switch skips `_addons`, `_cloudwatch` and the task-governance waiter. One more HyperPod session
  therefore ran with the product's add-ons. Its create covered those steps and then failed `cluster-failed`, because
  the g5 + m5 HyperPod nodes were not ready in 45 min, which is HyperPod capacity, not gpubox. `steps.py` is now
  95.4%.
- Cost, estimated: about $75 (the Auto Mode session with two p4d SGLang runs and the CPU training run, the two
  HyperPod sessions, one ml.g6.xlarge SGLang job), plus p4d node-hours from the capacity reservation.

## 2026-11-13 — no cap on `--hyperpod` COUNT

- Removed `COUNT_MAX = 16` (`targets/cluster/spec.py`). `--hyperpod TYPE:COUNT` takes 1 or more. Its comment about
  the GPU NodePools moved to `_nodepool`. Unit tests and the skill line updated. No real run (human: not needed).

## 2026-11-12 — full real coverage after the refactor

- **Tiers at main dcceaa3c** (logs in `/tmp/`). Unit 5440 passed. Integration/local 691 passed. That
  was its first run. At `-n auto` beside the aws session it lost 7 pty and ctrl-c timing tests to load. Alone at
  `-n 8` all passed. Hub 275 passed. Containers 27 passed. K3d 82 passed (16 spike skips, 3 h 04 min).
  `make test-aws` at `-n 6`: 98 passed, 9 failed, 2 errors, 3 skipped in 9 h 33 min. The SGLang GPU T2 is among the
  passes, so `make test-sglang-gpu` ran inside it. The 11 ran again (5 h 37 min): 15 of 16 passed. The HyperPod
  session (ladder, hp_cpu, edges, refusals) passed 35. Its GPU switch was off, so it never held gpu.lock while the
  aws GPU chain ran. `make test-cluster` (auto, GPU on, p4d from the capacity reservation): 33 passed. An extra Auto
  Mode session ran the EKS tests that no make target runs (train_eks_cpu, eks_sglang one and two nodes, train_eks on
  2 x p4d): 5 passed. `reap --verify` after every session: `"left": []`.
- **No refactor regression.** The failures:
  - `TMPDIR` on tmpfs (this host): layout, SGLang video and vLLM TP refused their staging dir. They passed with
    `TMPDIR` on disk. A `TMPDIR` under the worktree is too long for the SSM plugin's unix socket
    (`bind: invalid argument`). The first `test-cluster` try failed at the tunnel, and it passed without that
    `TMPDIR`. Set `TMPDIR` for the GPU T2s only.
  - The shell's `AWS_REGION=us-west-2`: `test_t2_keep_warm`'s region pin errored. It passed with
    `AWS_REGION=us-east-1`.
  - Stale harness (since 4fc8422f, pre-refactor): `T2.retarget` ran `gpubox init` outside `init_app`, which
    `gpubox_argv` refuses. It now passes `init=True` (its scratch app is never deployed). That fixed the vLLM, TEI
    CPU and Ray tasks.
  - `test_t2_p6_session_policy`: `longest_packed_percent` 39 against the record's 38. The policy text is byte for byte
    the pre-refactor one (session_policy.build at 3c24547d, same inputs). The record refreshed with
    `GPUBOX_SPIKE_RECORD=1`.
  - TEI GPU: the IC delete took over 900 s on p4d once (`delete-timeout`). It passed on the rerun.
  - `test_t2_train_nodes` (2 x ml.p4d.24xlarge training): `Training job waiting for capacity` for 70 min, twice. Not
    run: SageMaker training capacity (the EC2 reservation doesn't serve training jobs).
- **New real tests for gaps no tier reached.** `test_t2_regions` runs `allowlist.ensure_rates` under a scratch HOME
  (the cache write, then a fresh read kept). `test_t2_leases` has `blobs.delete_blob` say `held` when a lease comes
  once the manifest is gone. `test_k3d_ui` asks an EKS deployment for a stream through `/r/`. The unit suite has
  `init_choice` for Bedrock. New `tests/integration/containers/test_t1_train_driver.py` runs `train_driver.py` (a
  one-worker gloo TorchTrainer) and `train_launch.py` in the Ray CPU image under coverage
  (`build/containers-train.coverage`, joined by `coverage-finish`).
- **covgate:** line 98.22%, function 99.65%, 6 of 206 files below 95% (was 93.66%, 38 files). The six: `eks/ship.py`
  83.0% (PodIdentity.read's refusals: another account, no stack, unreachable, denied). `train_driver.py` 88.6% (the
  S3 sync, which needs a bucket in the pod). `eks/train.py` 89.7% (HyperPod training placement and its refusals: no
  HyperPod training test exists). `eks/sglang.py` 90.5% and `invoke/eks.py` 91.2% (SGLang copy and refusal paths).
  `scaffold/choice.py` 94.7% (init_choice's plain-refusal arm: `select` raises SelectionRefused for every refusal
  these fixtures reach). Each needs a new cluster-tier refusal test, not a rerun. Gate: FAIL.
- T2 selection reseeded from this run's `build/aws.coverage` (data commit dcceaa3c).
- Cost, estimated: SageMaker about $160 (the GPU chain twice on p4d, the layout benchmark about $50 of it). The
  cluster sessions cost about $25 (four NAT frames, the HyperPod CPU group). The run also used about 7 p4d
  node-hours from the capacity reservation (about $230 at the on-demand rate, if the reservation isn't already
  billed).

## 2026-11-12 — how to organize code

- New `docs/code-review.md`: the layers, where new code goes, when to use classes, Protocols, frozen dataclasses and
  str Enums, the baseline pin, and the review checklist. The human asked to update AGENTS.md and to link
  docs/code-review.md from it. AGENTS.md has a short "How to organize code" section, and docs/README.md links it.

## 2026-11-12 — refactor real check

- The S00-S26 refactor (main d73d4c35) ran against real systems. Hub 275 passed, containers 27 passed, and k3d 82 passed (16 spike-only skips, 3 h 05 min). 14 CPU-only T2 files (e2e CLI, deploy, dashboard, lifecycle, explicit wake, invoke, Bedrock, Bedrock stream, bootstrap, CLI text, doctor, plan, aws, regions) ran at `-n 4`: 31 passed, 3 failed, 1 skipped (the quota path: free quota in this account), 1 h 22 min. Spend about $0.70 (about 3.3 ml.c6i.xlarge endpoint hours with the rerun, Bedrock under a cent, no GPU). `reap --verify` after each run: nothing left.
- The 3 failures were not refactor regressions. Since log retention (79b4053f, 2026-11-09) a SageMaker deploy plans and makes its two log groups, and nobody updated these T2s. The pre-refactor code (3c24547d) renders the same. Fixed in the tests only: `test_t2_plan` KINDS and `test_t2_deploy`'s live kinds get the two `log-group` entries, and `test_t2_cli_text.listed_lines` adds the row note (`card.lines.row_note`, "CloudWatch keeps its logs 30 days"). The 3 tests passed on a rerun, and the verify sweep found nothing left.
- Combined coverage (unit, local, hub, containers, k3d and these T2s): line 93.66%, function 96.36%, 38 files under 95%. Nearly all of the misses are code that only the tiers not run here reach: the cluster tiers (cluster/*, eks hyperpod, preflight and ship), GPU SGLang and vLLM (eks/sglang, the adapter, invoke/jobs, streaming in the playground and the /r/ proxy), training, idle/warm, rolling and own-image. One gap no tier covers is `allowlist.ensure_rates`' cache write (test_t2_regions makes the same reads but keeps the real HOME). The gate needs the full `make coverage` plus the cluster tiers.

## 2026-11-11 — refactor

- S26 stale names sweep. The sweep repointed docstrings and comments that named pre-refactor homes (plan.card and plan.summary_lines -> ConsentView.card/summary_lines, consent.engine_lines -> EngineCard.lines, cli._done/_ends_at/_plan_lines -> lifecycle's, cli.py paths -> cli/lifecycle.py and cli/base.py, render.copy_nodes -> RayServiceView.copy_nodes, render._template -> ManifestRenderer.template, _app_config -> Run.app_config, _say -> Globals.say, invoke_with/open_stream/invoke_deployment -> SageMakerCaller.call/stream, wake_of -> Wake.of, _lint_cluster/_lint_rayservice -> ManifestLinter._cluster/rayservice, ConsentView._notes -> card_notes). 67 trailing comments that ruff had pushed onto a wrapped call's closing bracket now sit on their own line above the statement (ruff re-joined the calls). wake.py's `slot_of` is now `model_slot` (render.slot_of keeps its name). Not done: serve_runtime/stub_embed.py and stub_rerank.py still name select._ray_embeddings/_ray (byte-shipped: an edit changes runtime_sha256).
- S26 review fixes. The sweep left three stale names, now repointed: ManifestLinter._cluster's docstring _lint_rayservice -> ManifestLinter.rayservice, test_plan_engine_lines._on_the_card's engine_lines -> EngineCard.lines, and test_t2_expectations' ..._invoke_deployment_raises test renamed ..._sagemaker_caller_call_raises.
- S25 user config, reduced per the plan critique. UserConfig, CONTEXT_RE and the parse helpers stay in config.py, so doctor's allowed imports and the config<->userconfig import order do not change. `config.load_user(path)` is now `UserConfig.load(path)` and `config.user_config_path()` is now `UserConfig.path()` (classmethods). Every caller is repointed (src, tests, harness, the hyperpod step script). `resolve_region` and check_value's if/elif stay. userconfig.py keeps show/edit.
- S24 engine caps methods and the contracts/select package. Engines' `tei()`, `vllm(key)` and `sglang()` are now the cached classmethods `TeiCaps.load()`, `VllmCaps.load(key)` and `SglangCaps.load()`. `pipeline_of`, `by_name`, `layerwise_modes`, `by_family` and `needs_overlay` are SglangCaps methods. select's `_supported` is now `VllmCaps.architectures_for(task)` (eks/plan/deploy uses it), `_family`/`_same_family` are `VllmCaps.family`/`same_family`, and `_cpu_only_head` is `TeiCaps.cpu_only_classifier`. rules' `label_count`, `is_regression` and `is_cross_encoder` (and CROSS_ENCODER_KEY) are RepoFiles properties. contracts/select.py (1767 lines) is now the package `contracts/select/`: `request.py` (Selection, SelectionRefused, Sizes, frozen `SelectionRequest` with `gpu_bound`, the `EngineSelector` Protocol, shared rules), `quant.py`, `pooling.py`, `tei.py` (`TeiSelector`, `cheaper` was _cheaper), `vllm.py` (`VllmSelector`, `_graviton` a method), `ray.py` (`RaySelector`, `_ray_takes`) and `sglang.py` (`SglangSelector`, `unstaged_components`). `__init__` keeps select()'s candidate loop and its NOT_HERE, D6 and REPLACED fallbacks, dispatches through `SELECTORS`, and exports the public names. test_select is split into test_select_{tei,vllm,quant,pooling,ray}. The guard's select.py allowance is now select/vllm.py.
- S23 EKS workloads and the eks/target.py split (2156 -> 182 lines). `eks/apply.py` is now `eks/rayservice.py` (test_eks_apply -> test_eks_rayservice). New `eks/workload.py` holds the `Workload` Protocol (stages, check, apply, come_up, prove, smoke, ready, stop, start, plan_lifecycle), `DeployedPlans`, `DeployFlow(plan, emit, kube, aws, schedule_s).run(workload)` (the ledger and phases, bundle, apply_check, landed: plan.json and `reused`, the result dict, and it was apply.deploy and sglang.deploy) and the shared `record`, `staged` and `stage` (were apply's). New `eks/workloads.py` holds `WORKLOADS[Kind]`, `workload_for(plan)` and `workload_of(st)`. `RayServiceWorkload` does the code-only redeploy, with at_zero and serve_up as hooks. It absorbs lifecycle.stop/start and `stop_result`, and eks/lifecycle.py keeps idle. `SglangWorkload` absorbs scale. stop/start take `connect` (KubeConsent.pinned) so the stop lint still runs before consent. train.run reuses DeployFlow's bundle and apply_check. eks/target.py is now `eks/card.py` (card lines, identical dicts), `eks/ship.py` (`ShipMode` str Enum, frozen `PodIdentity(account, stack, association)` with `read()` (was ship_reads) and `mode()` (was ship_mode)), `eks/plan/deploy.py` (frozen `DeployPlanner(ctx, profile)`: `of`, `from_run`, `plan` (was plan_deploy), the profile resolved once, and the pure render helpers stay functions) and `eks/plan/lifecycle.py` (frozen `DeployedPlanner(ctx)`: idle, stop, start, down, rayservice_stop/start, plus foreign_edit, unrecorded, idle_request and the deployed reads). pyrefly's TYPE_CHECKING-cycle quirk (S18, S20) is why record/stage moved to workload.py and the registry has its own module. target.py keeps not_built, same_place, KubeConsent, approved_down and EksTarget (stop/start/deploy through the workloads).
- S22 EKS read-only views, renderer and linter. New `eks/plan_view.py` holds frozen `EksPlan(raw)` (`requests`, `applied` (the kubectl:apply requests as an EksPlan), `find(kind)`, `request(kind)`, `is_llm`, `flow`, `wanted_bundle`) with the `Api` and `Kind` str Enums (used for lookups only: the written request dicts keep their strings). It replaces sglang.top_request, target.rayservice_request, apply._request/_code_request/is_llm/flow_of/wanted_bundle and the inline `next(...)` scans in apply, lifecycle, train, sglang, view and bench. New `eks/rayservice_view.py` holds frozen `RayServiceView(raw)`: the `serve_doc` cached_property, plus `worker_gpus`, `max_workers`, `copy_nodes`, `worker_type`, `scale` (was target._scale_of), `idle` (was target.idle_of, the only YAMLError catch), `on_hyperpod`, `target_cluster`, `reconciled` and `served_bundles` (were apply's). It replaces render._worker_pod/worker_gpus/max_workers/copy_nodes/worker_type. `kube.K8sObject(raw)` (`meta`, `annotations`, `annotation(key)`, `spec_sha`) replaces apply._meta/_annotation, target._annotations, sglang._note/_sha and render.nodes_of's inline read. render's `_template`/`rayservice`/`rayjob` are now frozen `ManifestRenderer(cfg, PodInputs(image, items, s3, hp))` (`template`, `rayservice`, `rayjob`), and the ad-hoc `pod` dict is PodInputs. manifests() and llm_manifests() keep their signatures, and eks/train and the tests call `ManifestRenderer(...).rayjob(...)`. The linter (SHAPES and its parts, GCS_ADDRESS, FETCH_PROBLEM, _off_shape, _named, _labelled, _gpu_problem, _s3_*, _pinned_values, _extra_into, _fetch_ok, _llm_problem and lint's body with _lint_cluster/_lint_rayjob/_lint_statefulset/_lint_rayservice as methods) is now new `eks/manifest_lint.py` with frozen `LintPolicy` and `ManifestLinter(policy, manifests)` and a `RULES` table by kind (same refusal order). `render.lint` keeps its signature as the entry point (a function-local import: manifest_lint reads render's names). Not done: `sglang_statefulset` stays a function, because it shares no pod inputs with the Ray templates. Scans reading `r.get("kind")` on plan.json (target.deployed_request, teardown.receipt_args, the last plan's bundle) keep their own tolerant reads. Tests: the linter's BREAKERS/PINNED/FETCH_PINNED tests moved to tests/unit/test_eks_manifest_lint.py, test_eks_plan_view.py and test_rayservice_view.py are new, and the callers are repointed (no re-exports).
- S21 engine planners and DeployPlanner. sagemaker/target.py's `engine_render` body, `FIT_CODES`, `ray_batches`, `LAYOUT_RULE`/`EP_FIRST`/`LAYOUT_MEASURED`/`PCIE_WHY`/`NVLINK_WHY`, `ep_unusable`, `_modes`, `_or`, `pin_refusal`, `vllm_layout` and `prefers` moved to `engines/planners.py`. That module holds `EngineFamily` (str Enum), frozen `RenderRequest` (gpu, accel, part, refuse_partition, checked_args, timeouts, copy_ic), the `EnginePlanner` Protocol (render) with `RayPlanner`, `VllmPlanner` (frozen, `rule` field, `layout` was `vllm_layout(rule=)`, static `pin_refusal`), `TeiPlanner`, `SglangPlanner` and `PLANNERS`, plus the optional `LayoutPlanner` Protocol (layout_of and prefers, for vLLM and SGLang only, with `prefers` split per engine). Per critique, only the MIG refusals are the shared preamble, knobs.check runs in the non-Ray planners, and there is no ImagePlanner (image_render stays one function in target.py). `engine_render(sel, cfg, files, **kw)` keeps its signature as the dispatcher (TEI's branch for any other engine, as before). `plan_deploy` is now frozen `DeployPlanner(ctx, prepared, aws, ledger, deployed, layouts)`: `of` (prepare, `check_pins`, connect, ledger, graviton reselect), `engine_check`/`fit_check` (were closures), `pick_instance`, `render_engine`, `training_run`, `requests` -> `DeployRequests`, and `plan`. Frozen `QuotaReads` holds the lazy quota reads. Frozen `Picked` replaces finish's instance, quota_checks, unreadable and 8 optional keywords (`finish(ctx, p, eng, reqs, target_fields, picked)`). The AWS read order does not change. eks/target, eks/sglang, models and the tests import from engines.planners, and tests/unit/test_engine_planners.py is new. The engine_render tests stay where they are (no move: 100+ call sites, one dispatcher).
- S20 sagemaker/target.py split (4027 -> 1580 lines). `prepare` and its helpers (DeployPrepared, select_engine, sized/blank/image_selection, image_prepare, ray_bundle, code_root, entrypoint_for/of, `_runtime_env_installs` renamed `runtime_env_installs`, installs, isolated_for, not_offered, pipeline_fit, check_written, vendored_for, deps_doc/block, staged_files, repo_code, extras_of, plan_contract, embedding/tei_limits) moved to new target-neutral `targets/prepare.py`, which eks/render, eks/target, eks/sglang, eks/preflight and sagemaker/train import. The walk moved to new `sagemaker/instance_walk.py`. There `ranked_types` and `walk` are one frozen `InstanceWalk(candidates, region, engine_check, fit_check, explicit, catalog, rates, prefer)` with `ranked()` and `pick(stack=, quota_of=, deployed=)`. The stack and quota reader stay pick's, because ranked() needs neither. The module also holds Walk, usable, allowed_by_stack, check_fit, copy_fit, gpu_float32, check_gpus, engine_error, admin_step, stack_keeps, graviton_*, recommender_types, row_quotas, recommended_rows, recommend_for and the read caps. The update logic (update_mode, update_facts, surge_checks, live_per_of, down_minutes, cold_start_min, carried and the measured minutes) moved to `sagemaker/update.py`. The *_warning checks with plan_warnings, quality_risk, staged_bytes, route_warnings, logs_ok, COPY_START_ERRORS, EP_RUN_ON and CORES_FOR_VLLM moved to `sagemaker/plan_warnings.py`. The [models] functions and extra_reads, partition_doc and partitioned moved to `sagemaker/models.py`, where models_inputs imports engine_render at call time, because target imports models until S21. plan_lifecycle, plan_down, fresh_session and idle_tail_for with the IDLE_TAIL_* tails moved to `sagemaker/lifecycle.py`. EngineRender and Layout moved to new `engines/planners.py`, S21's module: pyrefly reads target.py as src.gpubox..., so a TYPE_CHECKING import of a target.py type from a sibling fails, as in S18. `reserved_gpus(eng)` is now `EngineRender.reserved_gpus()`. target.py keeps SageMakerTarget, plan_deploy, finish, engine_render and the vLLM layout code, engine_doc, availability, fit_error, gpu_fix, smoke_checks, approved_down and deployed_config. Not done: SECRET_ENV, extras_env, _add_user_env and _lint_error stay in sagemaker/render.py, because prepare.py imports render for render.Extra and moving them makes a cycle. There is no `InstanceWalk.allowed()`, because nothing needs it. There are no re-exports: two tests that read `target.config` and `target.sglang_layout` now import the real module. Every importer in src, tests, harness, integration and scripts is repointed. The model-code guard's `_diffusers_version` path is prepare.py. The fit and quota-code tests moved from test_sagemaker_target_paths.py to test_instance_walk.py.
- S19 SageMaker names and writer. `render.names()` (a dict) is now frozen `render.ResourceNames(endpoint, ic, resource_id, tt_policy, guard_policy, wake_policy, alarm, idle_policy, idle_alarm, warm_until, warm_until_2, idle_from, log_groups)` with `of(dep, slot)` and `policy_of(placeholder)`, which replaces `POLICY_OF`. `apply.fill_alarm_actions(req, n, arn_of)` and `policy_arns(aws)` take the policy name. Every `n["x"]` is now `n.x`, and own_names' loops are explicit attribute tuples. `slot_of`, `live_slots` and `is_multi` stay module functions (per critique). The T2 fill-node helpers that take a field name use `dataclasses.asdict`. New `targets/sagemaker/writer.py` holds frozen `LedgeredWriter(aws, ledger)` with `create`, `create_fresh`, `delete`, `adopt`, `adopt_reused`, `record_plan`, `record_images` and `session_record`. These were apply module functions taking `aws, ledger`, and `aws` is None for a ledger-only record_plan or adopt. The module also holds the shared functions `call`, `busy`, `retry_busy`, `denied`, `created_ago`, `new_denial`, `retry_new_denied`, `same_identity`, `check_identity`, `already_exists`, `adopts`, `refused`, `never_made`, `sends_delete` and `settling`, and `POLL_S`, `DELETE_DEADLINE_S`, `ARN_KEYS`, `LOOKED_UP`, `NEW_DENIED_S` and `STUCK_IC`. apply, lifecycle, idle, teardown, train and bedrock use it. The ledger record order and retries do not change, and deploy() keeps its signature. `test_sagemaker_apply_paths.py` is now `test_sagemaker_writer.py`, with the adopts, refused, busy-retry, new-denial and adopted-age tests from test_sagemaker_apply.py (its smoke-body test moved to test_sagemaker_apply.py).
- S18 ui split. `build_app`'s closures are now route classes on one frozen `UiContext(launch, sessions, limits, forwards, renders, pages)`. New `ui/context.py` holds it, with `Launch`, `Sessions`, `Forwards`, the cookie names, `ASSET_TYPES` and a frozen `Pages.load()`. They left server.py because pyrefly reads server.py as `src.gpubox.ui.server`, so a route class typed on a server type fails when server passes it. The route classes are `PageRoutes` (server.py), `ConsentRoutes` (`ui/consent_routes.py`, with Renders, render_key, CONSENT_ITEM_KEYS, ERROR_STATUS, APPLIES and _run_apply), `DeploymentRoutes` (`ui/deployment_routes.py`: /d/ pages and the dashboard reads) and `PlaygroundInvoke` (`ui/playground.py`: invoke and snippets, plus `invoke_target` (was `_invoke_target`), `page_reply`, ATTRS_HEADER and ACCEPT_HEADER), each with `routes()`. build_app keeps its signature and the same route and middleware order. proxy.py is split too. `ui/proxy_key.py` holds frozen `ProxyKey(path)` (`home()`, `read`, `get(rotate)`, were key_path/_read_key/_write_key/proxy_key). `ui/access_log.py` holds frozen `AccessLog(root)` (`handler` and `find`, were access_handler/find_call) and frozen `CallRecord` (`from_line` was `_call`, `window` was `call_window`), plus log_call, logged, new_request_id and REQUEST_ID_RE, which `gpubox logs --request-id` reads there. `ui/translate.py` holds Translation, TRANSLATIONS, engine_body, translation, translated and the TEI request/reply functions. `ui/limits.py` holds Limits. Two more small modules break the server<->proxy and proxy<->translate cycles: `ui/web.py` (the shared deny, csp, page, host_allowed, log_internal, browser_error, invoke_error, internal, read_capped, json_or_none, read_or_error, PROXIED_CSP, SMALL_BODY) and `ui/answers.py` (ProxyError, error, answer, passthrough, NO_RETRY, CUSTOM_ATTRIBUTES). The function-local `gpubox.ui.proxy` imports in server are top-level now. Translation tests moved to `tests/unit/test_ui_translate.py`. The wake-pin AST test reads playground.py, and the operator-session one reads every `ui/` file.
- S17 cli package. `cli.py` is now `gpubox/cli/`. `__init__.py` holds the app, the sub-Typers, root, main, and one explicit ordered registration list, so the --help order is the same. tests/unit/baseline/help.json pins that order. `base.py` holds Globals, with_globals, GLOBAL_PARAMS, Run, handle, _report, print_json, On and MUTATING, plus `_app_dir`, `NOT_FOR_HYPERPOD` and `_config`, which Run needs. The other modules are `init.py`, `lifecycle.py` (plan, deploy, stop, start, down, approve, idle, train plan|run, _gated, _make_plan, _done), `invoke.py`, `observe.py` (ls, events, status, logs), `cluster.py`, `ui.py` and `setup.py` (config, bootstrap, doctor, recommend, request, help, where request imports the app at run time). The command functions carry no decorators. recommend and invoke test `SERVING_TARGETS` instead of a literal set. Tests import the names from their new modules.
- S17 fix (coverage). New offline tests for the split's cli files: EKS invoke and --job through to kubectl, a stopped EKS benchmark refused (test_cli_eks.py), bootstrap print --eks outside EKS and doctor beside a broken gpubox.toml (test_cli_eks.py), cluster create of a new name and tunnel to its identity read (test_cluster_cli.py), and init --upgrade with no gpubox.toml (test_cli_upgrade.py). The lines left uncovered offline are AWS- or cluster-only (tunnel start, SageMaker and Bedrock calls and streams, bootstrap print|status, logs output). The T2, k3d and HyperPod tiers cover them, and those tiers count in the per-file gate (docs/verification.md).
- S16 invoke callers. New `invoke/deployed.py` holds frozen `InvokeTarget(deployment, cfg, account, app_dir, slot, chosen)`: `resolve(dep)` (unknown-deployment then config_for), `at(model)` (the [models] slot), `contract()`, `defaults()` and `pinned(message, fix)` (unpinned unless EKS, each surface's own text). It replaces proxy `_deployed`'s 5-tuple, server `Deployed`/`_deployed` and cli's account check. Per critique, `Deployed`/`_deployed` are deleted, and server keeps `_invoke_target` for its text. New `invoke/caller.py` holds the `DeploymentCaller` Protocol (`check`, `streams`, `call`, `stream`) and `CALLERS` keyed on `TargetName`. `SageMakerCaller` gains `check`/`streams` (was `proxy.streams`). New `invoke.eks.EksCaller(forwards, dep)` replaces `invoke.eks.invoke_deployment`: `call(req, raw=)` takes the page's and cli's classify against /r/'s passthrough as a flag, `stream` gives an Upstream or reads the whole reply, and `streams` was `proxy.eks_streams`. New `invoke.bedrock.BedrockCaller(runtime, dep, model)` holds `check` (converse_request), `converse`, `open`, `call` and `stream`. /r/ asks `CALLERS[target]` for check and streams before the stream slot, then connects per target (sessions, Wake.of last, as before). `cli._run_job` and `_job_invoke`'s EKS/SageMaker sends moved to new `invoke/jobs.py` `JobInvoker(send)`, with the `connect(t, profile=)` context manager and `run(doc, out)`. cli keeps the body checks and `_print_job`. The JOB_CHILD tests moved to `tests/integration/local/test_invoke_jobs.py`. Not done: the surfaces' connect steps stay per target, because the page never streams EKS or Bedrock, /r/'s Bedrock reply is a JSONResponse, and the wake-pin AST test needs `Wake.of` at each call_endpoint. bench is untouched.
- S15 invoke request and caller. New frozen `invoke.request.InvokeRequest(body, content_type, custom_attributes, accept, inference_id, route)` has `to_kwargs(ep, raw=False)` and `of_smoke(req)`. `to_kwargs` merges `invoke_request` and `raw_request`, and a small `EndpointNames` Protocol types it, so request.py stays free of botocore. `of_smoke(req)` gives the smoke's and bench's request. `route_attributes` moved to request.py. In `invoke/sagemaker.py`, frozen `CopyCount(clients, ep)` holds `at_zero`, `counted`, `ready`, `recount` and `recounted`, which were module functions. Frozen `SageMakerCaller(clients, ep)` holds `connect(dep, ..., wake: Wake, slot)` (the connect, pin and names block of `invoke_deployment`/`stream_deployment` and the --job path), `call` (was `invoke_with`), `call_raw` (was `invoke_raw` plus the old `call_raw`), `stream` (was `open_stream`) and `copies`. `invoke_deployment`/`stream_deployment` are gone. `call(rt, ep, req, *, limit)` stays for status. cli, ui/server, ui/proxy, bench, status and the unit and T2 tests are repointed.
- S14 SseStream: dropped, per critique (no ABC with three subclasses). Nothing moved in S14. S13 already moved `Stream` as it was to `invoke/stream.py` (parts and time_limit kept), `eks.Upstream` still subclasses it, and Bedrock still builds a `Stream(parts=, time_limit=False)`.
- S13 invoke split. `invoke/sagemaker.py`'s target-neutral parts moved to four modules. `invoke/reply.py` holds Reply, elapsed_ms, read_capped and reply_too_large. `invoke/request.py` holds check_body, _too_deep, check_headers and HEADER_MAX. `invoke/errors.py` holds classify and its regexes, STILL_STARTING, NO_CAPACITY, TIMEOUT_FIX, JOB_FIXES, StillStartingError and no_capacity_error. `invoke/stream.py` holds Stream as it was, with its parts and time_limit parameters (per critique, S14 dropped), plus error_event, DONE, shut_read, broken, limit_label and the LIMIT/TIME_LIMIT names. `invoke/wait.py` holds wait_served, SMOKE_WAITS_S and WAITING. Its deadline_s is now a required keyword, so wait.py never imports sagemaker.render, and SMOKE_DEADLINE_S stays in invoke.sagemaker. wake_of/model_slot/wants_wake/target_max plus copies/copy_counts and apply.scaling_armed moved to new `targets/sagemaker/wake.py`, which holds frozen `Wake(mode, copies)` with `Wake.of(dep, slot)` and `slot_of`. copies and copy_counts sit in wake.py, not status.py, because status imports invoke.sagemaker and that makes a cycle. scaling_armed moved too, so wake.py need not import apply. invoke.sagemaker's lazy targets.sagemaker imports are top-level. The call is now `proxy.call_endpoint(dep, engine, wake: Wake, slot=)`, and the 5 `wake, copies =` sites take a Wake. Every importer is repointed, with no shims. The check_body and check_headers tests moved to `tests/unit/test_invoke_request.py`.
- S12 plan options. New frozen `targets.base.PlanOptions(instance_type, accept_quality_risk, idle, purge, hold_s)` is never hashed. `cli._make_plan(..., opts=)` and `_gated(run, command, opts)` take it in place of the five keywords. It is required, so every gated call passes `PlanOptions()` (ruff B008). `cli._resolve`/`_app_config` are now `Run.resolve(gated=)`/`Run.app_config(gated=, command=)`. `cli._say(g, ...)` is now `Globals.say(*lines, stderr=False)`. Per critique it sits on Globals, not Run, and tunnel's `say=` is `g.say`. Tests that called `_say(Globals(), ...)` are repointed.
- S11 init scaffolding. cli's init code moved to new `gpubox/scaffold/`. `request.py` holds frozen `InitRequest` (init's flags plus --dir/--region/--context/-n, where `validate()` is `_init_dispatch`'s UsageErrors in their order), frozen `InitDoc` (`to_dict()` gives the same keys and order, with image and weights only when set) and the `Initializer` Protocol `write(req) -> InitDoc`. There is no `run`, because scaffold never imports cli and cli's `_scaffold` sets `run.deployment`. `initializers.py` holds `ModelInit` (was `_init`), `BedrockInit`, `ImageInit`, `TrainInit` (was `_train_init`) and `initialize(req)`, which validates and then calls ModelInit or ImageInit. deploy's auto-init calls `initialize(req)` too. The module also holds `write_here` (was `_init_here`), `init_type` (was `_init_type`), `eks_node_selector`, `init_weights`, `TRAIN_REQUIREMENTS` and `init_weight_names` (was cli `staged_files`, and per critique it is not merged with sagemaker.target.staged_files). The four app-dir-exists checks and index entries are one `_refuse_existing`/`_entry`. `choice.py` holds `InitChoice`, `init_choice`, `add_model_choice`, `add_model_pairs`, `model_spec`, `ENGINE_PRESETS` and `unfit_reason`. `invoke.py` holds `INVOKE_DEFAULTS`, `EXAMPLE`, `MASK_MAX`, `init_invoke`, `mask_token`, `write_example`, `write_invoke`, `init_routes` and `init_ui_routes`. `lines.py` holds `init_lines` (was `_init_lines`), `hint`/`rate` (were `_hint`/`_rate`) and `task_app_doc`. sagemaker/target.py's deferred `gpubox.cli` import is a top-level `scaffold.invoke` import. `_upgrade` stays in cli. `test_init_choice.py`/`test_init_models.py` are now `test_scaffold_choice.py`/`test_scaffold_models.py`, and the other tests are repointed.
- S10 cli seams. `cli.ls_doc`/`LS_FIELDS`/`status_lines`/`_serving_line`/`log_line`/`log_reader` moved to new `gpubox/views.py`, so ui/server.py's 4 deferred `gpubox.cli` imports are one top-level views import. `targets/base.py` gains the `LogSource` Protocol (a target's `logs` reader) and the `ResultView` Protocol (`lines(result)`). The SageMaker, training, EKS and EKS-training targets carry `logs = staticmethod(<their logs>.read)`. Bedrock's `logs` property refuses not-for-bedrock on lookup (was `_no_container_logs`), and a cluster still reads as SageMaker's. `cli._done` (175-line if/elif) and `_eks_idle` moved into the per-target views: `targets/sagemaker/view.py` SageMakerView (both SageMaker targets, the training branches kept as before), `eks/view.py` EksView (eks and eks-training, where `idle_words` was `_eks_idle`), `bedrock/view.py`, `cluster/view.py`, and the shared training text in `targets/training_view.py`. The plan's target picks one through `targets.result_view(name)` (VIEWS registry), and per critique no `target` key is added to results. `_approve` returns `(view, result)`, and `_done(g, view, result)` is the one `_say`. `cli._bench_lines` is now `bench.run_lines`, which the EKS and SageMaker views use. Tests call `_done` with the view in place and did not move to per-target files. New `tests/unit/test_result_views.py` covers the EKS-training view and the log reader by target. The baseline pins do not change.
- S02b target names. The plain target strings in cli.py and targets/* are now `TargetName` members. That covers the `target=`/`"target":` values in ledger headers, results and status docs, the `target ==`/`in {...}`/`on ==` checks (including `_init_type`/`_train_init`'s `on`, the status rate and playground-link checks), the `.get("target", ...)` defaults, each Target class's `name`, the `HEADER_TARGET_FIELDS[...]` keys and the `MILESTONE`/`BUILTIN`/`CARD_ROWS` registry keys. `sagemaker.target.deployed_config` refuses a ledger header whose target is not a `TargetName` with `preflight/damaged-ledger`, which was a ValueError bug exit. test_sagemaker_teardown unit-tests it, and product-decisions records it. Trailing comments that ruff wrapped onto `):` now sit on their own line above the condition. AWS service names (`client("eks")`, `("sagemaker", "cluster")` kinds) and the files outside cli/targets (card, ui, bench, snippets, leases, detect) keep their strings.
- S09 consent records. `consent.RecordStatus` (str Enum, where `LIVE` is a frozenset of its members) replaces the record-state literals. Frozen `PendingRecord.from_dict(rec)` (RECORD_FIELDS plus plan) has `expiry`, `effective_status(now)` and `intact`, which were module functions. Frozen `PendingPlan(dep, plan_hash)` has `at(path)`, `path` (was `pending_path`), `load` (was `load_pending`, and it now returns the record only), `load_checked`, `check_record(rec, now)` (was `check_record(path, ...)`), `_check_nonce`, `approvable`, `approve`, `begin_apply`, `refuse`, `consume` and `run_claimed`. Per critique there is no shared `apply()`: gpubox approve and gpubox ui keep their own lock, thread and answer, and call the same steps. Not done: `PendingStore`, because there is no shared state, so `list_records`, `list_pending`, `expire_due` and `write_pending` stay module functions. `PendingRecord.to_dict` is also not done, because nothing uses it: records stay JSON dicts at the edges, and the on-disk JSON does not change. `_pending_fd` stays per deployment. Every caller in src, tests, harness and the k3d/aws children is repointed. test_approve's child scripts patch `PendingPlan.begin_apply`/`refuse`.
- S08 card package. New `gpubox/card/` breaks the plan<->consent cycle. plan.py keeps only the plan document, and consent.py only the store. `card/cost.py` holds `plan_cost` (was `plan._cost`), `token_rate` (was `_token_rate`), `training_of`, `per_of`/`span_of`, `train_max_usd`, `STOP_WINDOW_S`, `WAKE_S` and `HOURS_PER_MONTH`. The last four stay here, not in sagemaker/train.py, because card and eks/train.py read them and eks must not import sagemaker. `card/lines.py` holds consent's notes, row and engine text, with frozen `EngineCard` (`of`, `lines`, `task_line`, `layout_lines`, `pick_lines`, `routes_lines`, `sizing_lines`, `notes_lines`, `availability_lines`) in place of `engine_lines`. `card/view.py` holds frozen `ConsentView(rec, last, deployed)` (`view`, `card`, `summary_lines`, `recap`) in place of `consent_view`/`card`/`summary_lines`/`recap`, plus `card_notes`, `card_lines`, `HEADER_LINE`, `raw_text`, `access_text` and `weights_*`. `card/rows.py` holds the `CardRows` Protocol (`cost`, `extra_lines`, `reply_cap_s`, `idle_minutes`) and frozen `TargetCost`. `targets.card_rows(name)` (registry, `CARD_ROWS`) gives `cluster/spec.ClusterRows` for a cluster and new `targets/sagemaker/card.SageMakerRows` for every other plan, and as before its lines check the plan's own target. SageMakerRows holds the idle tail, wake, hold and [models] lines that used `sagemaker.render`. `plan.copies_of` is now `sagemaker/render.ScalingBounds.from_requests`, a NamedTuple that callers unpack. Tests are repointed, and `test_consent_view.py` is now `test_card_view.py`.
- S07 approval gate and composition. `targets/base.py` gains frozen `ApprovalCheck(plan, approval)`, where `bound()` checks the approval's binding and the plan's hash and `fresh()` checks the re-render's hash. It also gains `@contextmanager consent_failures(plan, emit)`, which holds the 5 copies of `emit('consent','failed',...)` plus `e.emitted`. `SageMakerTarget._approved` is now the module function `sagemaker/aws.approve_operator(plan, approval, emit)`, with no gate class, per critique. `fresh_check` (which now takes the `ApprovalCheck`), `role_error` and `ROLE_FIX` moved from target.py to aws.py, and `connect_operator`'s binding check is now `ApprovalCheck.bound()`. EKS `_approved`/`_pinned`/`_operator` are now frozen `eks.target.KubeConsent(plan, approval, emit)` (`approved`, `pinned`, `operator`), and `pin_consent` is kept, on `consent_failures`. BedrockTarget, TrainingTarget and EksTrainingTarget no longer subclass. They call `approve_operator` or `KubeConsent`, and the downs are explicit (`sagemaker.target.approved_down`, `eks.target.approved_down`). ClusterTarget._approved uses the base pieces. Every module-level `config_for` body moved into its target class. The wrappers and bedrock's `sagemaker_config_for` alias are gone, and tests call `XTarget().config_for`. The if-chains stay per target: per critique there are no PLANS/APPLIES tables. `target.Prepared` is now `DeployPrepared`, and `train.Prepared` is now `TrainPrepared`. `tests/unit/test_approval_check.py` is new. The operator-session AST guard also scans `approve_operator`.
- S06 deployed read model. `sagemaker/target.py`'s `_ledger_state`, `deployed_facts`/`_contract`/`_smoke`/`_ceiling`, `check_route`, `_view_smoke`, `DEPLOYED` and `SLOT_BOUNDS` moved to new `targets/deployed.py` as frozen `DeployedRecord(deployment)` (`ledger`, `refuse_if_deleted`, `facts`, `contract`, `route`, `smoke`, `ceiling`), which does no caching. `deployed_per`/`deployed_bounds`/`applied_floor`/`check_ledger_identity` plus the raw `bounds:m{}` settings reads are now frozen `LedgerView(st)` (`per_instance`, `bounds`, `has_own_bounds`, `own_floors`, `applied_floor`, `check_identity`), which keeps the presence semantics. Per critique, `deployed_config` and eks `config_for` stay per target, and share only `refuse_if_deleted` and the facts reads. The `deployed_*` tests moved to `tests/unit/test_deployed.py`.
- S05 instance catalog. `targets/sagemaker/allowlist.py`'s catalog reads moved to new `gpubox/instances.py`: Instance, `data` (was `_data`), load, shortlist, did_you_mean, gpu_count, training, DEFAULT_TRAINING, the rate reads offered/rates/price/hint_region/cluster_rate/ec2_rate/shipped/cached, picks, auto, fit, max_gpus, run_bytes, the CPU-vLLM sizing and the MIG partitions. It also holds `NO_PICK`, so consent no longer imports recommend. `instances.json` sits beside it, and scripts/sagemaker_rates.py, the model-code guard, t2_select's READERS and the docs are repointed. `allowlist.py` keeps SageMaker's account_quotas, stack_allows and the Price List reads (rate_of, rates_in, fixed_of, read_region, rates_doc, ensure_rates). Per critique there is no InstanceCatalog class, and the module functions stay. select's `_gpu_cc`/`_has_gpu` became `instances.compute_capability()` and `Instance.has_gpu`, with `Instance.compute_capability`, which `auto` uses. `recommend.py` is now `targets/sagemaker/recommend.py`, and its lazy target import is top-level. The fill-node T2 helper `instances()` is `running_instances()`, after the module name.
- S04 target-neutral plumbing. `targets/sagemaker/phases.py` is now `gpubox/phases.py`, and `targets/sagemaker/images.py` is now `engines/images.py`. New `targets/aws_session.py` holds CONFIG, QUICK_READ, NO_CREDENTIALS, CREDENTIALS_FIX, the one-time-code and SSO texts, scrub, aws_config_error, `aws_error` (was `_aws_error`), reads, no_profile, never_prompt, stop_prompts, source_session and unstartable_process. Stack, connect and connect_operator stay in sagemaker/aws.py, and doctor's ALLOWED_IMPORTS gains the new module. New `targets/smoke.py` holds smoke_of. New `targets/blobs.py` holds still_there, blob_step, UPLOAD/REUSE, stage_one and release_prefixes from apply, plus HELD_REASON, blob_request, uses, keep_reason, split_blobs, refs_of, named_refs, other_models, blob_batches, delete_blob and down_blobs from teardown. `finished` and `rotate` went to `ledger.py`, because they are ledger generations, not smoke. Every importer in src, tests, harness and scripts is repointed, and so are t2_select's path keys.
- S03 leaf classes. `doctor.CheckStatus` (str Enum), frozen `Check` (`skipped`, `failed`, `to_dict`, `lines`) and `DoctorReport` (`ok`, `to_dict`, `lines`) replace the check dicts, `document` and `render`. `run`/`run_eks` return the report, and ALLOWED_IMPORTS gains `dataclasses` and `enum`. `snippets.SnippetRequest` replaces the generators' 6 arguments, and `route_snippets`' and `_stream`'s too. `ledger.fold`/`released`/`hold_end`/`fired`/`holds` are `LedgerState` methods, and `fold` is a classmethod. `leases.LeaseStore(s3, bucket)` has `put`, `listed`, `delete` and `eks_held`. `holders` stays a pure function, because it reads no S3. `model_dir.ModelDirSpec(...).digest()` keeps the same hashed dict, and `ModelDir(s3, bucket, root)` has `build` and `put_manifest`, which dataset.py uses too. `HyperPod.live`, `pools`, `pick_worker`, `pick_head`, `health_of` and `_pool` are methods. `money` does not change.
- S02 enums. `config.TargetName` (str Enum, bare-value `__str__`/`__format__`) replaces the `TRAINING`/`EKS_TRAINING`/`BEDROCK` constants. `TARGETS`, `SAGEMAKER_TARGETS`, `TRAININGS`, `EKS_TARGETS`, `NO_ENDPOINT` and the new `SERVING_TARGETS` (the four `{"sagemaker", "eks"}` sets) are ordered tuples of members. `AppConfig.target` holds a member. `targets.base.Command` replaces `cli.Planned` and `consent.COMMANDS`, in the same order. consent checks targets against `TARGETS`, not `MILESTONE`. `ledger.RecordKind` keys `REQUIRED`, `KINDS` is gone, and `HEADER_TARGET_FIELDS` uses members. The events schemas list `[t.value for t in TargetName]`. `cli.On` stays as typer's `--on` choices. New baseline `app_files.json` pins the per-target `dump_app` round-trip (checked equal to HEAD's dump) and the `target` error text.
- S01 dead code and aliases. Deleted: cli `_plan_text`/`_print_plan` (inlined as `_say(g, *_plan_lines(doc))`), sagemaker `down_config`, `FROM_LEDGER` and the `app_dir` alias (callers use `state.indexed_app_dir` and `targets.FROM_DEPLOYED`), `config.min_copies`, `ids.ic_name`/`endpoint_config_name` (T2 tests use `ids.endpoint_name`) and `cluster.spec.device_plugin_facts`. `spec.private_problems` moved to `tests/harness/private_template.py`. The two `_archs` became `RepoFiles.architectures`. The four `GpuboxError('preflight', ...)` one-liners are inlined, with no classmethod, per critique. `doctor.PORT` and `cli.UI_PORT` became one `config.UI_PORT`, and doctor's allowlist does not change. `lifecycle.copies_of` is now `running_copies` (the plan.copies_of alias is dropped), `status.tail_hold` is now `hold_state`, and `apply.released` is now `mark_released`.
- S00 baseline. New `tests/unit/test_baseline.py` pins several things as JSON in `tests/unit/baseline/`. It pins every `--help` (command order), the events schemas, the `_done` text and the `--json` result line per command and target. Per target and engine (SageMaker ray, image, vllm gpu and cpu, tei, sglang, training, Bedrock, cluster, and EKS ray, vllm, sglang, training) it pins the requests or manifests, plan.json with its plan_hash and the consent card. It also pins `import gpubox.cli` without botocore. Nothing moved.

## 2026-11-11 — EKS SGLang `[scale]` copies (a job goes to a free copy) and the multi-node redeploy, for real

- **Built** (product-decisions 2026-11-11 `[scale]` copies). Copies = `[scale] max`, fixed. `auto` with min below
  max is refused `eks-sglang-copies-fixed`, and `jobs-one-instance` is now SageMaker only. One StatefulSet holds
  copies x nodes pods, the headless Service sits above one pod, and the adapter's rank = ordinal mod nodes, with
  `{head}` in `GPUBOX_SGLANG_DIST`. The adapter's submit takes `"queue": false` and answers 429 unless a GPU set is
  free, under its submit lock. `sglang.tries` in `invoke.eks.open_call` routes `gpubox invoke --job`, `gpubox invoke`
  and gpubox ui alike. The smoke and the EFA check run on every copy. Status counts workers in copies, and
  `rank-restarted` appears only above one node and in status's fix. The card gains the line `eks-sglang-copies`
  (bills, in-cluster calls). Skill: diffusion.md step 4 and benchmark.md (trims to fit the pack budget).
- **New tier** `tests/integration/hyperpod/test_eks_sglang_copies.py` (cases `wan`, a quick check, and `h3`): 2
  copies, 4 jobs at once, a changed-spec redeploy to 2 nodes, old-revision pods (template patched) replaced, rank
  1's container killed (`rank-restarted`), back to 1 node (Service deleted), down.
- **Real run 1 (Wan2.1 1.3B):** copies worked. 4 jobs at once ran 2 jobs a copy, 31.4 s wall, 458 jobs/h against 218
  for one copy. The redeploy to 2 nodes hung in serve-deploy 45 min. OnDelete never moves `currentRevision`, so
  21e56a78's `stale()` (revisions differ) never cleared. Fixed: `updatedReplicas` only. Run 2: the 2-node redeploy
  passed with EFA. The harness's kubectl guard refused `patch statefulset` (fixed in kube_harness). `reap --verify`:
  `"left": []` after each.
- **Real run 3 (MiniMax-H3, then Wan2.1): 2 passed (2 h 55 min).** H3 ran one job in 212.7 s. 4 jobs at once on 2
  copies ran 2 jobs a copy, 415 s wall, 34.7 jobs/h against 16.9 for one copy. The redeploy to 2 nodes took 467.7 s
  (a job 169.8 s). Old-revision pods were replaced in 296.7 s. The rank restart gave `failed` with the stop/start
  fix. Back to 1 node took 450 s, and the Service was gone. The first deploy of 2 copies took 3053 s. down left
  nothing. `reap --verify`: `"left": []`.

## 2026-11-11 — EKS SGLang over nodes: the measured table, `[eks] nodes = 2` on EFA

- **Spike (hold session 2, reserved p4d):** one MiniMax-H3 job (10 steps) ran on 1, 2 and 4 nodes, over EFA and TCP,
  with Ulysses, TP and mixes. LTX-2.5 ran on 1 node through gpubox (14.2-14.6 s a 960x544 x 121-frame
  image-to-video job, 81.2 GB staged, only the indexed shard sets) and on 1 or 2 nodes in the spike (16.1 s either
  way). Warm: 199 s on 1 node, 110 s on 2 over EFA (1.81x), and 261 s on 2 over TCP. 4 nodes took 570 s (cold), and
  the VAE decode 479 s. TP 8 didn't beat Ulysses 8 a job. The spike found how EFA works on Auto Mode. A pod that
  asks gets it, with no plugin and no hugepages. The DLC needs `NCCL_NET_PLUGIN` or it uses TCP, and it needs
  IPC_LOCK. Table: the research doc's Measured. JSON: `nodes_layouts_efa`.
- **Built** (product-decisions 2026-11-11 `[eks] nodes`). The SGLang deployment is a StatefulSet, with the headless
  Service above one node and pod 0 port-forwarded. `[eks] nodes` takes 1-4 with EFA, the measured layout and the
  NCCL env. The deploy gains its EFA check (`efa-not-used`), and the card gains the suggestion and the 4-node
  warning. The adapter gains its rank flags. down, stop, start, status, invoke and the reaper's sweep all handle the
  new kinds. Skill: `benchmark.md`'s Video nodes table, linked from `eks.md` and `diffusion.md` (trims listed in the
  report). `examples/README.md` has the measured section.
- **Real runs through gpubox** (tier `tests/integration/hyperpod/test_eks_sglang.py`, two new cluster sessions):
  one node as a StatefulSet passed (20 steps, 341 s a job, 13 s a step, deploy 29.5 min, start 6.2 min, and down
  left nothing). Two nodes: the first try timed out in `serve-deploy`, as rank 1's adapter answered `/ping` 503
  forever, because only pod 0's SGLang serves HTTP. The fix lets a rank above 0 ping ready while its `sglang serve`
  runs, and it is unit-tested. The rerun passed: deploy 26.5 min, the smoke found NCCL on EFA (`network: efa`), jobs
  167.9 s (cold) then 116.6 s (denoise 99.2, then 65.4 s), then stop, and down left nothing. `reap --verify` after
  each session: `"left": []`.

## 2026-11-11 — SGLang video and image generation on EKS, one node (research step 1)

- **Built** (decision in product-decisions 2026-11-11). `text-to-video`, `image-to-video` and `text-to-image` now
  plan and deploy on EKS as one `Deployment` pod on every GPU of the `[eks] node_selector` node, outside Ray. The
  pod runs the pinned SGLang DLC and gpubox's adapter from a code ConfigMap. The weights come from the S3 copy
  (default) or from a Hub fetch init container on `ray-cpu`. `/dev/shm` is in memory, and readiness is `/ping`. New
  `targets/eks/sglang.py` holds the plan rows, apply, stop/start as replicas 0/1, status and `invoke --job` through
  `kubectl port-forward deployment/...`. The linter gains the `Deployment` shape, preflight gains
  `preflight.SGLANG_RIGHTS`, and down gains its order and sweep. init no longer refuses these tasks. `sglang_layout`
  moved to `contracts/diffusion_layout.py`, for both targets. `[engine_args] enable_cfg_parallel` is new. Staging
  follows a safetensors index where a folder holds two sets of one model's weights (`weights.indexed`).
- **Examples:** `examples/eks-image-to-video` (LTX-2.5-Diffusers, gated, the $10M revenue line) and
  `examples/eks-text-to-video` (MiniMax-H3 FL2VA), linked from `examples/README.md`. Skill: `eks.md`'s video and image
  section, and `diffusion.md`'s `enable_cfg_parallel`. The pack stays under 164 KiB (trimmed in `eks.md`).
- **Real run 1** (test account, Auto Mode cluster, reserved p4d). The numbers are in the research doc's Measured
  section and in `docs/spikes/bench/eks-sglang.json`. MiniMax-H3 FL2VA on one node ran 13.2 s/step (SageMaker
  13-14.5). Two copies on two nodes doubled jobs/hour. One job over two nodes on TCP ran 0.62x. Found: H3's repo
  root (a diffusers modular pipeline) plans, but SGLang 0.5.22 can't load it. gpubox's selection should refuse it,
  and that is not fixed here. The tier test's first try failed on its own glob (`*.jinja`). Teardown and
  `reap --verify`: `"left": []`.
- **Next:** the 1/2/4-node x EFA x layout spike and LTX-2.5 (now readable) on the second hold session.

## 2026-11-10 — EKS on a capacity reservation: new example, real p4d run

- New `examples/eks-capacity-reservation/` (README, `gpubox.toml` from a real `init --instance-type p4d.24xlarge`,
  `examples/chat.json`). The steps: find the reservation, run `gpubox cluster create --capacity-reservation cr-<id>`
  (what it checks, the zone, what bills: the reservation is paid used or not, +12% Auto Mode fee a node), the chat
  LLM, a check that the node is `reserved`, `down`, then `cluster delete` (the reservation outlives the cluster).
  Linked from `examples/README.md`.
- Real run in the test account: a private Auto Mode cluster from the hold frame (`gpubox cluster create
  --capacity-reservation` with the `.env`'s targeted p4d reservation, about 20 min). The `gpubox-gpu` NodeClass was
  `CapacityReservationsReady`. Passed: the new example, `eks-llm` and the chat half of `eks-two-models`, all with
  `--instance-type p4d.24xlarge`. Deploy took 16 min on a new node (7 node launch, 1.5 image, 5 vLLM) and 10.5 min
  on a warm node. Invoke took 5 s, down 1.5 min, and each answered `Say hi`. Both p4d nodes started `reserved`, and
  their instances' `CapacityReservationId` was the reservation's. 2 p4d for about 30 min.
- Example fixes: `eks-llm` names `gpubox cluster tunnel` (doctor needs it on a gpubox-made cluster) and says any GPU
  type works (p4d: two copies on the node). `eks-two-models` says the same for p4d.
- Teardown: three `down`s, then `gpubox cluster delete` from the frame. Its stack delete took 33 min, with the VPC
  waiting on EKS's own `eks-cluster-sg-*` group, and it passed. Permissions denied deleting the three test Pod
  Identity roles by hand. They carried the reaper's test tags, and the frame's reaper removed them. `reap --verify`:
  `"left": []`. The reservation stayed active with its count unchanged. Cluster about $0.65 for 1.63 h.

## 2026-11-10 — `init --on eks` fixes from the EKS examples run

- Embeddings (and every Ray task) on EKS: init records `engine = "ray"`, so plan serves its `app/`, not TEI
  (`engine-not-on-eks`). Tasks Ray doesn't serve (vision-chat, sparse-embeddings, the SGLang video and image tasks)
  stop at init with `engine-not-on-eks` and a fix (SageMaker or `--custom`). A chat or completion LLM keeps vLLM.
- Serving `init --on eks --instance-type <EC2 type>` writes `[eks] node_selector`'s instance-type label with train
  init's code (`eks_node_selector`). `deploy --on eks --instance-type` passes it to init only. Both `gpu-unknown`
  fixes name the flag.
- `status` of a finished EKS training run: `job ...: SUCCEEDED`, no `(None)`.
- Examples: `eks-llm` and `eks-two-models/chat` init with `--instance-type g6.xlarge`. The embed README drops the
  hand-added engine line, because init writes it. Skill `references/eks.md` names the flag.
- Tests: unit (every catalog task through init on EKS, the node-type rules, the status line), local CLI (init
  --blank --on eks --instance-type), and hub (bge-small inits `engine = "ray"` and passes EKS's refusals, and the
  LLM and deploy tests use the flag). No real AWS run.

## 2026-11-10 — Two text fixes from a real examples run

- A SageMaker endpoint that fails for capacity (`capacity/endpoint-failed`, no instance ever started) no longer
  says "The endpoint is still billing at $X/h". Its fix now says no instance started, so it bills nothing, and
  `gpubox down` removes what was made. Its cost line is an upper bound that prices the endpoint's time as if its
  instances ran. Every other failure keeps the billing sentence (`phases.still_billing`).
- `down`'s receipt does not change. The ledger records the endpoint's intent/created/deleted only, never its status
  or failure reason, so down can't tell that no instance ran without a new read or record. The deploy's fix now
  says the bound counts the time as if instances ran, which is the smallest true statement.
- A training plan's card and its `train-max-cost` warning now show one number. Both use `plan.train_max_usd`,
  rounded up to the cent. The warning used `:.2f` and showed $0.21 where the card showed $0.22.

## 2026-11-10 — The cheap SageMaker and Bedrock examples run for real (no product change)

- Each README followed as a new user (copy, remove gpubox.toml, init `--dir`, plan, deploy, approve on a pty,
  invoke the README's request, down, approve), under the T2 locks, app tagged `test-<deployment>`. All PASS.
- `bedrock-chat`: deploy 9 s, invoke 3 s, down 4 s. Rate `$0.00007/1K input, $0.0003/1K output tokens`. Reply "Hi!".
- `sagemaker-embeddings-tei` (ml.c6i.xlarge, $0.204/h): deploy 3.7 min, down 4.7 min, and a 384-dim vector.
- `sagemaker-own-ray-code` (ml.c6i.xlarge, $0.204/h): deploy 7.2 min, down 4.7 min, and the README's reply exactly.
- `sagemaker-llm-vllm`: ml.g6.xlarge failed after 37 min (`capacity/endpoint-failed`, InsufficientInstanceCapacity).
  On ml.p4d.24xlarge ($25.25/h) deploy took 14 min and down 4.5 min, and it answered "Hello! How can I help you
  today?".
- `sagemaker-fine-tune`: run on ml.c5.xlarge spot, 60m/$5 limits. It trained in 6.3 min wall (279 s trained, 77 s
  billed, $0.0044), and the gate `passed` 0.09 -> 0.98 as the README says. `deploy --from-run` took 7.1 min and
  replied `cancel_transfer 0.86`. The downs took 4.7 min and 38 s.
- Example fixes: the chat requests had `max_tokens` 16, which the thinking models spend on reasoning (content
  empty or null, finish_reason length). It is now 256 for Bedrock and 512 for every Qwen3 chat.json. The vLLM README
  names `--instance-type` for a type with no capacity (p4d, the tested type).
- Seen: the capacity failure says "the endpoint is still billing" with no instance up. The train card's most-cost
  ($0.22) and its warning ($0.21) round differently.
- Cost: about $13.9 (the p4d deploy $13.69 upper bound). `reap --verify` did not run, because another session held
  stack-users.lock. A read-only tag check shows only free lineage entities left, no endpoint.

## 2026-11-10 — EKS examples run for real on a private Auto Mode cluster (CPU only, no product change)

- One gpubox-made private Auto Mode cluster (`test_hold.py`, no GPU), namespace `gpubox-test`, each README followed
  as a new user (copy, remove gpubox.toml, init `--dir`).
- `eks-train-from-scratch` PASS. Plan took 41 s. Approve to job started took 4 min (stage 3 min). It trained in
  7.5 min with the README's gate verdict exactly (base 0.01667 -> 0.9333, n=60). Serve deploy took 3.5 min after
  approve, and it replied `Iris-virginica 0.9998`. The downs took 1.3 min and 0.4 min.
- `eks-two-models`: chat needs a GPU (`gpu-unknown`), so nobody deployed it. Embed on CPU was a PASS after
  `engine = "ray"`. init writes the Ray `app/` but no engine, so plan picks TEI and EKS refuses
  `engine-not-on-eks`. Deploy took 7.3 min (image pull 3.5 min) and gave 384-dim vectors.
- README fixes: each EKS deployment needs its own `gpubox bootstrap print --eks -d <ID>`, the serving app and both
  two-models apps included. `down` leaves those roles and associations. two-models gets the chat GPU node_selector
  (not run) and the embed engine line. `eks-llm` has the same chat `gpu-unknown` and bootstrap gaps (not run, not
  changed).
- Open: init --on eks writes a Ray app for embeddings but leaves the TEI selection (product bug?). `status` prints
  `job ...: SUCCEEDED (None)`.

## 2026-11-10 — `examples/` (human ask)

- 18 apps in 15 folders under `examples/`, each made by a real `gpubox init` or `gpubox train init` against the Hub
  (read-only, in a scratch HOME), with the IDs replaced by `-000000`. `examples/README.md` is the index, and the top
  README links it. Flow: copy the folder, remove gpubox.toml, then init `--dir` the copy. Checked: init keeps app/,
  train/, data/ and examples/, and adds app/gpubox_serve/.
- Projects: `sagemaker-fine-tune` (distilbert, 10 BANKING77 intents, 400/100 rows) and `eks-train-from-scratch`
  (Iris MLP, 90/60 rows, CPU node m5.2xlarge set by hand: `train init --on eks --instance-type` takes GPU types only).
- Checked by hand, no AWS (no unit test, per the human). Every gpubox.toml loads through `config.load_app`. Every
  `[invoke] example` is JSON with its route shape's required keys. The three references name every key of
  `config.APP_KEYS` and each table's key set. The own-code app passes the `app-not-written` gate and answers its
  example through the real contract runtime. The fine-tune `train.py` ran on CPU (73 s): gate `passed`, base 0.09 ->
  tuned 0.98, and its serving app answered `cancel_transfer` from that output. The Iris `train.py` ran in 2 s: gate
  `passed`, 0.017 -> 0.933, and its serving app answered `Iris-virginica`.
- Only a real run proves these: plan (quotas, rates, deps/lock, the engine checks), the deploys, the training jobs
  on SageMaker and EKS, `--from-run`, and the SGLang and MIG examples' current behaviour.

## 2026-11-10 — EKS LLM benchmark and `[eks] ingress_per_copy` on 5 x p4d (real check, no product change)

- main at 10a76eee. Qwen/Qwen3-8B, `gpus = 1`, fixed 40, 8 per p4d on 5 nodes (all on the capacity reservation),
  S3 ship, gpubox-made private Auto Mode cluster (`test_hold.py`), gpubox-test. `gpubox recommend --benchmark` as
  shipped, approved on a pty. Evidence: `docs/spikes/bench/serve-haproxy.json` `product_benchmark`.
- Output tok/s, TTFT p95 ms, ITL p50 ms, ingress N of M. No call failed, and every step's in flight stayed within
  3% of c:

  | c | 1:1 (default) | 2:1 (`ingress_per_copy = 2`) |
  |---|---|---|
  | 1 | 73, n/a, 13.2, 1 of 40 | 73, n/a, 13.3, 1 of 80 |
  | 64 | 4625, 195, 13.3, 8 of 40 | 4613, 158, 13.3, 12 of 80 |
  | 256 | 16904, 256, 14.3, 18 of 40 | 16956, 282, 14.3, 59 of 80 |
  | 512 | 30549, 359, 15.8, 40 of 40 | 30647, 366, 15.8, 80 of 80 |
  | 1024 | 51267, 513, 18.9, 40 of 40 | 51316, 483, 18.8, 80 of 80 |
  | 2048 | 76941, 713, 25.5, 40 of 40 | 77011, 614, 25.2, 80 of 80 |

  The spike's 2048: 76,478 (1:1) and 77,009 (2:1). The sweep reached 2048 in one client pod.
- Client pod (8 processes, asks 8 CPU): peak 4.1-4.2 cores and `nr_throttled` 0, so the pod was not the limit. All 8
  processes were busy in the same samples with equal CPU in every step from 128 up (0.5 core each at 2048), so the
  barrier works. That is about 0.5 core per 256 in flight, half of `PROC_CALLS`' estimate.
- `ingress_per_copy = 2`: the card's `eks-ingress` line names 80 replicas and the restart of every model copy. The
  plan was `update rayservice`. The same RayCluster and the 40 worker pods stayed, with 0 restarts. Serve rolled the
  40 LLMServer replicas in batches of 8: serve-deploy 12 min 53 s, approve to ready 14.3 min.
- Skill check (benchmark.md step 6): the ingress was "at its max" from 512 up in both runs, and ITL climbed, but
  tok/s still rose 1.5x from 1024 to 2048. So the step's three signs are not all there, and a careful reader keeps 1.
  But the step doesn't cover "at its max while tok/s still rises", and it doesn't say how close "the better" must be.
  A reader who sees "at its max" can take the 13-min restart, then get the same numbers.
- Small issues seen: the deploy's ready line and the `eks-warm` warning say "40 workers, each on a node of its own"
  while 8 share a node. The 2:1 plan lists `create weights` and `create model-dir` on an update with neither changed.
- Fixed after the run (bench-followups, unit tests only). benchmark.md step 6 now raises `ingress_per_copy` only
  when, at the two top steps, tok/s is flat or falls, ITL climbs and the ingress is at its max. It keeps 2 only for
  over 5% at the top step, because at its max alone is normal. eks.md **Ingress** and step 5 are tighter for the
  budget. `eks-warm` now says "40 workers and the head stay up", with no node claim, and so do the deploy and
  `start` lines that use it. The redeploy's `weights` and `model-dir` were no-op checks at apply, because the stage
  reuses a complete prefix by its manifest and only puts the lease again. `target.staged_before` now plans them
  `none` when the last applied plan staged the same names and the RayService is live, and `apply.staged` still
  stages a `none` as a create.
- test_edges subnet mismatch. On this cluster, DescribeSubnets finds all 4 subnets that the tagging API lists for
  the deployment tag (checked at the start and before the delete). No DeleteSubnet in CloudTrail since 2026-11-09
  came from anything but a stack delete at a run's end. The earlier CPU run's cluster had a CreateSubnet throttled
  (`RequestLimitExceeded`) and then retried. 3.5 h after its delete, the tagging API still lists that deployment's
  VPC endpoint and an instance, and Describe can't find either. So the API does keep gone resources. It no longer
  lists that subnet, so nobody can recover its ID. The likely cause is still tagging-API lag.
- Cost: about 430 p4d-minutes (5 nodes about 18:48-20:15 UTC) and a c6a.4xlarge for the client. Cleanup:
  `gpubox down` removed 4 with 0 left. The hold deleted the cluster, its stack is gone, and the Pod Identity role is
  gone. `reap --verify` did not run, because another test session held `stack-users.lock`. Run it once that session
  ends.

## 2026-11-10 — EKS: `[eks] ingress_per_copy` and an ingress-reaching benchmark (human ask)

- `[eks] ingress_per_copy` (0.125 to 4 by halves and doubles, default 1): `render.ingress_config(scale, per_copy)`
  (Ray's method), the lint takes any allowed value, `target.ingress_note` on the card when not 1, a Ray app refused
  in `preflight.refusals`, eks-training at load. The constant `INGRESS_PER` is now `INGRESS_PER_COPY = 1`.
- `gpubox recommend --benchmark` on an EKS LLM: steps double past 64 to 64 per copy (`bench.caps(llm, copies)`),
  `worker_calls` 16 for those, the client pod forks one process per 256 in flight with a per-step barrier, and each
  step reports `ingress_replicas` of `ingress_max` (schema, recommend's lines, the card's pod size).
- Skill: eks.md **Ingress** and benchmark.md step 6 (the tune procedure). The nearby text is tighter, to stay in
  budget.
- Not run for real: a wide sweep on a many-copy deployment (the pod's CPU, the head Service's 8265 from the client
  pod, the barrier at 8+ processes). Next: confirm on the next p4d run.

## 2026-11-10 — EKS: an app with nothing to copy plans in ConfigMap mode; three stale cluster-tier checks

- **Fix (the blank-app bug below).** `plan_deploy` calls the pure `target.ship_of` before `ship_reads`. An app
  with no weights, vendored deps, `[weights.<name>]` or `from_run` plans as `ship = "configmap"`, whatever `[eks]
  ship` says. So there is no Pod Identity read, no `pod-identity-missing` refusal and no ServiceAccount, and the
  render's lint passes. plan.json says `ship_mode: "configmap"`. Every app that copies keeps the S3 default and its
  refusals. The k3d echo fixture no longer writes `ship = "configmap"`, and its blank app plans with `ship` unset.
  The local CLI test of the unset-ship refusal now gives its app `from_run`, and its blank app first reaches the
  cluster read. Checks: ruff, pyrefly and `make test` pass. k3d `test_k3d_plan.py` and the blank deploy pass (4).
- Docs: one line in the 2026-11-10 S3-default decision. The skill's eks.md S3 paragraph says such an app needs no
  bootstrap (the pack stays in its budget).
- Cluster tier (not run, because it needs real AWS). test_auto test_0 asks for the GPU pools card line and status
  pools only when the run made GPU pools. `assert_cloudwatch` (test_auto test_1a, test_hp_cpu) expects all four
  Container Insights groups at `LOG_RETENTION_DEFAULT` (the frame gives no `--log-retention-days`).
- test_edges `..._described_by_its_kind` (code read only). gpubox's own create keeps the zones in cluster.json once
  the stack exists, so a resumed create changes no subnet. Nothing in the tier deletes a subnet of this deployment.
  The cause is not clear from the code. Most likely it is the tagging API's lag for a subnet deleted earlier.
  Delete's `_verify` retries for that lag, and this test does not. Not changed.

## 2026-11-10 — CPU check of today's merges on a private Auto Mode cluster (no product change)

- main at af8a6b97. One gpubox-made private Auto Mode cluster (`--no-gpu`): the test_auto, test_edges and
  test_refusals CPU modules, then `test_hold.py` for checks by hand in `gpubox-test`.
- **BUG, S3 default with a blank app:** `gpubox init --blank --on eks` (no model, no deps), `[eks] ship` unset.
  Before the bootstrap, plan refuses `pod-identity-missing` with the bootstrap fix and the `ship = "configmap"` way
  out, as specified. After `gpubox bootstrap print --eks` (role and association made), plan exits 10 with `lint`:
  `workerGroupSpecs[0].template.spec.serviceAccountName: only S3 mode's worker, and a head that copies the vendored
  deps, run as gpubox-<id>, and no pod as any other`, fix "this is a gpubox render bug". Cause: `render` emits the
  ServiceAccount whenever S3 mode is on (`[service_account(cfg)] if s3`). A pod gets `serviceAccountName` only when
  it copies something (weights, deps, extras, data, run). A blank app copies nothing, so the SA is there and the
  worker has none. `render.lint` takes "an SA manifest" as "the worker copies". Such an app is also asked for a Pod
  Identity bootstrap it doesn't need. The S3 default works for a model app: test_auto's S3 CPU model (ship unset)
  passed.
- **Partial readiness (pass):** the blank echo with `ship = "configmap"`, `[scale] preset = "fixed"`, `max = 3`. One
  worker deleted: its new pod was Pending, then Running with Ready False while its replica was STARTING. In that time
  `gpubox status --json` said `serving`, `workers 2 of 3`, no fix, and `gpubox invoke` answered every time. Serve's
  application was UNHEALTHY ("The deployments ['App'] are UNHEALTHY."). The deployment's message was "A replica's
  health check failed. This deployment will be UNHEALTHY until the replica recovers or a new deploy happens."
  `serve_state` reads that one. The RayService's Ready stayed True (NonZeroServeEndpoints) and serviceStatus Running.
- **Readiness probe (pass):** the new worker was Running at +79 s with Ready False (replica STARTING), and Ready at
  +97 s with its replica RUNNING (samples about 18 s apart). Head deleted: 3 of 3 workers Ready in every 7 s sample for
  242 s. The new head was Ready at about +53 s. Status and invoke were right afterwards.
- **Tier:** 29 passed, 3 failed, 2 skipped (GPU). The failures are not from today's merges:
  - test_0 asks for the card's GPU pools line, which a `--no-gpu` run has no reason to print.
  - test_1a: the dataplane, host and performance log groups had 30-day retention, not 7.
  - test_edges `..._described_by_its_kind`: one subnet that the tagging API listed for the deployment was not
    found by `describe_subnets`.
- Cost: the cluster's own parts about $0.81 over 2.03 h, plus the CPU nodes. Cleanup: `gpubox down` removed 2
  objects with 0 left, and `gpubox cluster delete` deleted 9. The cluster and the Pod Identity role are gone. The
  reaper's `--verify` reported `"left": []`.

## 2026-11-10 — EKS LLM ingress 1:1; one restarting worker serves; bench_client steps

- **Ingress 1:1** (`render.INGRESS_PER` 8 -> 1, `INGRESS_CPUS` 1): the ingress's max and target are the LLM's. It
  comes from the ratio run below (+35% tok/s at 2048, 2.3x at 4096 against 1:8). The llm GOLDEN hash in
  `test_eks_mig.py` moved. The skill's line in `references/eks.md` says 1 ingress replica for each copy. A deployed
  app gets the ratio at its next deploy (a patch restarts every LLM replica). Decision 2026-11-10 "one ingress
  replica per LLM replica".
- **`gpubox invoke` / `gpubox ui`:** `invoke.eks.at_zero` sends once one desired worker is Ready (was: every desired
  worker), so 39 of 40 no longer says "waking up from zero copies". The UI's `/r/` goes through the same `ready`.
- **`gpubox status`:** with a worker Ready, Serve's UNHEALTHY app from a failed health check is `serving` (with
  `workers 39 of 40`), not `failed` with a redeploy fix. It says `waking` only with no worker Ready.
  `apply.serve_state` with `health_restarts_ok` now returns `replacing`, and serve_up still waits for `running`. A
  failed health check with no worker Ready, a deploy failure or a pod failure is still `failed`.
- **`bench_client`:** each step runs its own `step_s` from its own start, with no shared deadline. It is unit-tested
  on a loopback server with 1 s calls and 0.4 s steps (all 3 steps run, each >= 1 s).
- No real AWS or k3d run, because no k3d file covers partial readiness. Next: a real run with one worker deleted, to
  check status and invoke during the restart.

## 2026-11-10 — EKS LLM ingress ratio on 5 x p4d: 1:1 is the pick (measurement only)

- main at 8c906a82, no product change. The run has the shape of the run below: Qwen/Qwen3-8B, `gpus = 1`, fixed 40,
  8 per p4d on 5 nodes (checked), HAProxy + gRPC, and S3 ship. All 5 nodes were on the capacity reservation. A patch
  of the RayService's serveConfigV2 (`ingress_deployment_config`) set each variant, and nothing else. The RayCluster
  stayed the same. Load: 8 `bench_client` pods with a start barrier, and every step starts at the same wall-clock
  second on every pod (lateness 0.01 s at most). Evidence: `docs/spikes/bench/serve-haproxy.json` `ingress_ratio`.
- Output tok/s, TTFT p50/p95 ms, ITL p50 ms, request p95 ms, ingress replicas RUNNING. No call failed in any step:

  | c | V1 1:8 (shipped: max 5, target 64) | V2 1:1 (max 40, target 8) | V3 2:1 (max 80, target 4) |
  |---|---|---|---|
  | 64 | 4573, 113/214, 13.3, 3604, 1 | 4565, 114/209, 13.3, 3615, 1-8 | 4516, 107/199, 13.3, 3628, 2-16 |
  | 256 | 14544, 285/524, 15.6, 4789, 1 | 16540, 108/308, 14.3, 4048, 8-32 | 16540, 108/262, 14.3, 4054, 16-65 |
  | 1024 | 49234, 272/1077, 18.7, 6067, 4-5 | 50820, 157/673, 18.8, 5652, 32-40 | 51010, 158/704, 18.6, 5631, 65-80 |
  | 2048 | 56808, 621/1740, 32.4, 10776, 5 | 76478, 207/1223, 24.9, 7825, 40 | 77009, 206/1238, 24.5, 7869, 80 |
  | 4096 | 41306, 1193/3984, 89.1, 30337, 5 | 93316, 483/2764, 38.5, 13356, 40 | 93717, 401/2740, 38.5, 13389, 80 |

  Worker CPU (cgroup, each pod asks 9): 1.8-2.3 cores per pod on V1, up to 3.2 (V2) and 3.3 (V3) at 4096, and 25-27
  of 96 per node. vLLM was never CPU-starved, so V4 (2:1 at 0.25 CPU) did not run. V1 ran first and again last:
  64-1024 within 3%, and 2048 matches the earlier 58,072.
- **Pick: 1:1 at 1 CPU** (`render.INGRESS_PER` 8 -> 1, `INGRESS_CPUS` 1). Against 1:8 it gives +35% tok/s at 2048 and
  2.3x at 4096, with lower TTFT and ITL from 256 up, and the same result at 64. Ray's 2:1 is within noise of 1:1 at
  every step, but it holds twice the replicas and Ray CPUs. Caveat: at 4096 the client pods peaked at about 2.5
  cores (request 2), so 4096 may be partly client-bound.
- **Patch cost:** a change to `ingress_deployment_config` rolled all 40 LLMServer replicas, because it is in the
  app's `args` and Serve counts an args change as a code update. Each roll took 12-13 min, and traffic stayed on the
  old replicas.
- The first V1 sweep was cut short. bench_client's one deadline for all steps made one pod's 2048 step 83.9 s and
  cut 4096 to 52 s. The spike's pods gave each step its own wall-clock start. The product's `bench_client` still has
  the one deadline. That does not matter for one pod, but it does across pods.
- Probe checks (today's probe):
  - Worker deleted: the new pod was Running at +60 s, and its own replica was RUNNING at +340 s. The pod was Ready
    at +345 s, not before. The earlier gap is fixed.
  - **Broken while that one replica was down:** Serve marked the app UNHEALTHY. `gpubox status` said `failed, workers
    39 of 40` with "gpubox down and deploy again", and `gpubox invoke` refused with "waking up from zero copies"
    (`invoke.eks.at_zero` needs every desired worker Ready), while 39 copies served. Both were right again at Ready.
  - Head deleted: 40 of 40 workers stayed Ready in every sample for 150 s (was 13 of 40 at worst). The new head was
    Ready at about +62 s. The only Unhealthy events were the heads' own.
  - `gpubox status`, `invoke` and `logs` worked after both checks.
- Cost: about 650 p4d-minutes (5 nodes, 08:57-11:07 UTC). Cleanup: `gpubox down` removed 4 objects with 0 left, and
  the hold deleted the cluster.

## 2026-11-10 — EKS worker readiness per pod; the ingress CPUs from one constant

- Fixes the two probe gaps of the 5 x p4d re-run below (`render.PROBE`, decision 2026-11-10 "Readiness, per worker"):
  - The probe also asks that every replica on the pod's own Ray node (`node_ip` = the pod IP) is RUNNING. Ray 2.59
    sets `node_ip` once a replica is placed (`deployment_state` `check_started`), so a STARTING replica on the pod
    holds it back. A pod with no replica passes only while every replica has a node. STOPPING replicas don't count.
    A head with an empty `controller_info` (no Serve controller yet) counts as unreachable.
  - Local checks: `/api/local_raylet_healthz` (KubeRay's own URL), 2 s per local call, probe timeout 5 s, and
    failureThreshold 3 (was 1). On a worker, Ray's `/api/healthz` runs the same raylet check and skips the GCS, so
    the URL was not the cause. Not proven on a real head restart yet: the next p4d run checks it.
  - `render.INGRESS_CPUS` (1, unchanged) sets the ingress's `ray_actor_options.num_cpus`, for the ratio run.
- k3d (real KubeRay + Ray 2.59, `tests/integration/k3d/test_k3d_probe.py`): of 2 workers, the test deleted the one
  without the ingress. Its new pod stayed not Ready for the ~60 s its replica was STARTING, while the other
  worker's replica was RUNNING. It was Ready 3 s after its replica ran. Control: main's probe failed the same test
  (Ready at +36 s, its replica STARTING).
  `test_k3d_invoke.py` passed with the new probe.
- Ingress fit on a p4d next to 8 one-GPU workers: each worker asks 9 CPU (int(96 x 0.75 / 8)). Ray gives its
  LLMServer 1, so 8 Ray CPUs stay free in each pod and 64 on the node. That is 64 ingress replicas at 1 CPU, 128 at
  0.5 and 256 at 0.25. The node's unrequested CPU is about 23 (96 - 72 - system), and the pods have no CPU limit.

## 2026-11-10 — EKS LLM serving at scale, re-measured on 5 x p4d (measurement only)

- main at 80169c68, no product change. Qwen/Qwen3-8B, `gpus = 1`, `[scale] preset = "fixed"`, `max = 40`, 8 per p4d
  on 5 nodes (checked), S3 ship, on a gpubox-made private Auto Mode cluster (`test_hold.py`), namespace gpubox-test.
  1 node was on the capacity reservation and 4 on demand. The load is the 2026-11-09 one: 8 in-cluster
  `bench_client` pods, 60 s steps. Evidence: `docs/spikes/bench/serve-haproxy.json` `five_nodes_scaled`.
- Output tok/s, TTFT p50/p95 ms, ITL p50 ms, request p50/p95 ms, req/s, ingress replicas. No call failed:

  | c | 2026-11-09 HAProxy+gRPC, 1 ingress | now, ingress 1 to 5 |
  |---|---|---|
  | 64 | 2269, 132/1092, 13.3, 3526/11466, 8.9 | 4617, 111/168, 13.3, 3513/3589, 18.0, 1 |
  | 256 | 7557, 220/1588, 13.6, 3676/20604, 29.5 | 16259, 218/400, 14.3, 3905/4118, 63.5, 1 to 4 |
  | 1024 | 23570, 1135/3358, 31.5, 9338/27917, 92.1 | 48785, 261/432, 18.7, 5083/5555, 190.6, 4 to 5 |
  | 2048 | 17473, 2398/4112, 73.1, 21789/28474, 68.3 | 58072, 491/878, 31.3, 8644/9950, 226.8, 5 |

  The client CPU peaked at 0.66 cores per pod. tok/s now rises past c = 1024, and c = 2048 is 3.3 x the old number.
- The first try was thrown away. 5 of the 8 pods waited 2.5-3.5 min for a new CPU node, so their steps did not
  overlap. The rerun starts all 8 at one wall-clock second.
- Checks:
  - Deploy: approve to ready in about 17 min (serve-deploy 5 min 20 s). 0 of 40 workers were Ready while every
    LLMServer replica was STARTING.
  - **Gap:** after one worker pod was deleted, the new pod was Ready at about +100 s, but its replica stayed
    STARTING until about +340 s. The probe asks for one RUNNING replica per deployment, and the other 39 were
    RUNNING. Serve sends calls only to RUNNING replicas, so no call failed.
  - **Gap:** after the head pod was deleted, workers did not stay Ready. 13 of 40 were Ready at the worst point
    (+26 s), and all 40 by +66 s. The failures were the probe's local checks timing out (`TimeoutError`,
    localhost:52365 or :8000), not the Serve API call, whose fallback worked. `gpubox invoke` answered during it.
  - The ingress went 5 to 1 about 10 min after the load. A head restart starts that delay again. The LLM stayed at
    40 workers (fixed). An autoscaling LLM was not tested.
  - Benchmark pods had `karpenter.sh/do-not-disrupt`, and none was evicted. `gpubox status`, `invoke` and `logs`
    worked.
  - The head's Serve API took 29-49 ms with 40 replicas. The new head's first answer took 2.5 s, and the 1 s
    timeout made the probe fall back.
- Cost: about 345 p4d-minutes. Cleanup: `gpubox down` removed 4 objects with 0 left, and the hold deleted the
  cluster.

## 2026-11-10 — EKS S3 copy shows the AWS CLI's error; k3d tier on the merged EKS changes

- `make test-k3d` on S3-default + serve-scale: 80 passed, 16 skipped, 1 failed (`test_k3d_s3`). A real bug since
  f907efcf (2026-11-07): the in-pod copy listed the prefix with `capture_output=True`, so a missing Pod Identity
  showed a Python traceback, not "Unable to locate credentials", and gpubox gave the generic S3 fix instead of the
  Pod Identity one. A failed list now exits with the CLI's own error, and `test_k3d_s3.py` passed 2 of 2.
- Merged S3-default and serve-scale into main. lint and `make test` pass. Next: the real 5 x p4d re-measure.

## 2026-11-10 — EKS LLM serving at scale: ingress replicas, HAProxy + gRPC, model-ready probe

- From the 2026-11-09 HAProxy spike. In `targets/eks/render.py`, `ingress_config` renders the LLM app's
  `ingress_deployment_config` (max ceil(LLM max / 8), target 8 x the LLM's, the LLM's delays, Ray's own min), and
  lint holds it to the LLM's scaling. `LLM_SERVE_ENV` (HAProxy, gRPC) goes on an LLM's head and worker. `PROBE` also
  needs a RUNNING replica in every Serve deployment (or a target of 0) from the head's Serve API, and an unreachable
  head leaves the local checks. In `bench.py`, the client pod has `karpenter.sh/do-not-disrupt`.
- The render goldens (`test_eks_mig.py`) moved: ray (the probe) and llm (env, ingress). A deployed LLM or Ray app
  gets a NewCluster at its next deploy, because the pod template changed.
- Not run: real EKS. The main session's 5-node re-measure must check the items in the decision entry.

## 2026-11-10 — EKS: S3 mode by default

- Human: the S3 ship mode is fast, so make it the default. In `targets/eks/target.py` `ship_mode`, an unset
  `[eks] ship` is now `"s3"`, with the refusals `s3-mode-unavailable` and `pod-identity-missing` and the warning
  `pod-identity-unread`. ConfigMap mode runs only with `ship = "configmap"`. Each refusal's fix names that opt-out.
  `ship_reads` is always strict.
- Deleted: the `configmap-mode` fallback note, `big_weights` / `BIG_WEIGHTS` / `big-weights-need-s3`,
  `deployed_ship`, and their tests. Fixes that said `set [eks] ship = "s3"` now say remove `ship = "configmap"`.
- `train init --on eks` no longer writes `ship = "s3"`. k3d and HyperPod tier apps that relied on the fallback set
  `ship = "configmap"`. The S3 ones dropped `ship = "s3"`, which is the default path. Skill `references/eks.md`
  updated.
- Not run: the k3d and cluster tiers (no cluster this session).

## 2026-11-09 — Spike: Ray Serve HAProxy ingress + interdeployment gRPC on EKS (measurement only)

- Question: does `RAY_SERVE_ENABLE_HA_PROXY=1` + `RAY_SERVE_USE_GRPC_BY_DEFAULT=1` make an LLM on EKS faster? The
  setup: Qwen/Qwen3-8B, ray-llm, p4d.24xlarge, a gpubox-made private Auto Mode cluster (`test_hold.py`, GPU switch),
  namespace gpubox-test. No product code changed. A kubectl patch of the live object's head and worker container env
  set each variant. Evidence: `docs/spikes/bench/serve-haproxy.json`.
- **1 x p4d, 8 copies** (`gpus = 1`, warm), with gpubox's own `recommend --benchmark`. Output tok/s, TTFT p50/p95 ms,
  ITL p50 ms, request p95 ms:

  | c | baseline | HAProxy+gRPC | + THROUGHPUT_OPTIMIZED |
  |---|---|---|---|
  | 1 | 73.4, 114/-, 13.2, - | 73.6, 108/-, 13.2, - | 73.6, 106/-, 13.2, - |
  | 4 | 293.7, 113/117, 13.2, 3521 | 293.9, 107/109, 13.2, 3516 | 294.2, 105/109, 13.2, 3511 |
  | 16 | 1146.1, 113/165, 13.3, 3585 | 1146.3, 107/158, 13.3, 3578 | 1147.6, 105/156, 13.3, 3578 |
  | 64 | 3922.9, 253/468, 14.2, 4111 | 3982.6, 213/391, 14.1, 3988 | 3994.2, 207/373, 14.1, 3984 |

- **5 x p4d, 40 copies** (`preset = "fixed"`, `max = 40`, 8 per node, checked, `ship = "s3"`). The load came from 8
  pods of gpubox's `bench_client` in the cluster, 60 s steps. The client CPU peaked at 0.43 cores per pod, so it was
  not the cap. Output tok/s, TTFT p50/p95, ITL p50, request p50/p95:

  | c | default proxy | HAProxy+gRPC |
  |---|---|---|
  | 64 | 2205, 167/1929, 13.3, 3547/12937 | 2269, 132/1092, 13.3, 3526/11466 |
  | 256 | 7040, 516/2664, 13.4, 3946/26188 | 7557, 220/1588, 13.6, 3676/20604 |
  | 1024 | 21020, 1510/7577, 37.8, 11399/37265 | 23570, 1135/3358, 31.5, 9338/27917 |
  | 2048 | 13609, 4005/6251, 88.8, 27456/38525 | 17473, 2398/4112, 73.1, 21789/28474 |

  No failed calls in either mode.
- Findings:
  - The 40-copy app has **1 OpenAiIngress replica**. Every request passes through it, and that caps both modes.
    tok/s falls after c = 1024, and ITL rises to 73-89 ms while the engines idle. gpubox has no setting for the
    ingress replica count.
  - With HAProxy on, the worker readiness probe passes about 2 min after a restart, while all 40 LLMServer replicas
    are still STARTING.
  - The benchmark client pod has no `karpenter.sh/do-not-disrupt`, so Karpenter evicted it ("Underutilized") once
    and the run failed `invoke/timeout`.
  - In ConfigMap mode, 40 pods pull the weights from the Hub unauthenticated, and they stalled. S3 mode loaded all 40
    in about 6 min.
- Still fine: `gpubox status`, `invoke`, `benchmark` and `logs` (also with `RAY_SERVE_THROUGHPUT_OPTIMIZED=1` +
  `RAY_SERVE_LOG_TO_STDERR=1`) all worked. gpubox's checks did not notice the patched live object.
- Cost: about 520 p4d-minutes over two cluster sessions (the 5-node one on the capacity reservation). Both holds
  deleted their clusters, and `reap --verify` reports `"left": []` (the Pod Identity role is gone too).
- Recommendation: an option, not a default. HAProxy+gRPC gives +1.5% tok/s at c = 64 on one node, +12% at c = 1024
  and +28% at c = 2048 on 5 nodes, with lower TTFT, and nothing broke. But the bigger limit at scale is the single
  ingress replica. Fix the probe gap first.

## 2026-11-09 — Tests that read source: replaced (audit rows 1, 2, 4, 5, 6)

- Human: delete the 11 trivial ones and do the REPLACE list, the planner first. Audit:
  `docs/research/2026-11-09-source-reading-tests.md`.
- Row 1: SageMaker apply's step order is pure planners in `apply.py` (`hold_steps`, `tail_steps`, `floor_steps`,
  `smoke_steps`, `armed_steps`, `roll_steps`, `apply.outcome`) that the same code runs. About 20 getsource pins
  became unit tests of their output. 11 trivial tests deleted.
- Row 2: `aws.OperatorAws` (every apply takes it, so pyrefly refuses a read or invoke session there) and
  `aws.assume_read` (no tags or policy), used by `connect` and doctor.
- Row 4: `Endpoint(engine=)` is required, and `events.PhaseDetail` is a TypedDict for every phase detail. Typing
  found two places that could write None into a detail (`idle_from`, `warm_until`). Both now write the key only with
  a value.
- Row 5: ruff `banned-api` for jsonschema/referencing, and eslint no-eval and HTML-sink rules on the frontend.
- Row 6: harness checks at run time: `testenv.require_held` (GPU type needs gpu.lock, k instances need k slots),
  `T2.init_app` retags every SageMaker app, `t2.gpubox_argv` parses each command with gpubox's click tree before spawn.
- Kept as scans (no type or rule can carry them): the operator session never outlives its apply, where the operator
  ARN is read, the wake read at call time in the proxy, doctor's import allowlist and kubectl verbs, writes to
  `validate.ROOT`, the static pages' markup grep.
- Rows 3 and 7: the runtime's off-loop body check has a behaviour test (353 small calls answered during one slow
  check, 1 with the check on the loop). The page's invoke reuses the held clients (local test). `streamed(on_end=)`
  is required. `bedrock.runtime_client` builds every bedrock-runtime client. `AdminVerb` is a Literal, and
  `stubs.AUTO_CLASSES` is in place. A fresh `python -I` checks the runtime's imports. Two proxy pins (M1, PU-4) are
  deleted without a replacement. On the real server the thread hop barely changes the loop (0.28 s vs 0.33 s gap on
  a 6 MiB body), so no test can tell. The `run_in_threadpool` calls stay.

## 2026-11-09 — SGLang speed settings: the second job is slow too

- `test_t2_sglang_speed.py` now times a second job after the update (1 x ml.p4d.24xlarge, 63 min, passed).
  Z-Image-Turbo, 1024x1024, 8 steps: the baseline was 5.27 s. With `enable_torch_compile` + `cache_dit`, the first
  job took 85.9 s and the second 88.8 s (11.1 s/step). The update in place took 1798 s.
- So it is not a compile warm-up. On this model and job the settings cost about 16x on every job. The skill's
  diffusion page now says to time two jobs and keep the settings only if the second is faster. gpubox stays
  neutral (the person's choice, behind `--accept-quality-risk`).
- `reap --verify` waits, because another test session holds the stack lock (the EKS Serve spike). Run it when that
  session ends.

## 2026-11-09 — Bedrock streaming (ConverseStream)

- `gpubox invoke --stream` and `/r/` with `"stream": true` on a Bedrock deployment call `converse_stream` and answer
  with OpenAI chunk events ending `data: [DONE]` (`invoke/bedrock.py` chunks and open_stream, reusing
  `sagemaker.Stream`). The snippets add a boto3 ConverseStream example. The skill's bedrock.md and calling.md say
  how to stream. No stack change: the operator has had `bedrock:InvokeModelWithResponseStream` since 0.12.0-draft.
- Tests: unit (the event mapping, a cut and a broken stream, the stream client's config), local (the CLI's checks and
  `/r/`'s stream meeting no credentials), and a new T2, `test_t2_bedrock_stream.py`. The T2 passed for real (59 s,
  under 1 cent, and its reap was clean). The first run failed only the test's own check. gpt-oss-20b sent its
  33-token reply as one delta, so the test now checks the role, text and finish chunks, not 2+ text deltas.

## 2026-11-09 — `[eks] health_check_s`

- The EKS worker's readiness-probe period is now `[eks] health_check_s` (5 to 60 s, default 5). init writes it to
  gpubox.toml only when it is not 5. The skill's eks.md says what it does and what it trades. Unit test: the render,
  the lint, the round trip and the refusals.

## 2026-11-09 — SGLang speed settings: real p4d run passed, and they made one job slower

- `tests/integration/aws/test_t2_sglang_speed.py` passed on the 3rd run (1 x ml.p4d.24xlarge, 54 min). The 2nd run
  found `SGLANG_CACHE_DIT_ENABLED` missing from the engine env allowlist, now fixed. Z-Image-Turbo, 1024x1024,
  8 steps:
  - baseline: 5.29 s (0.66 s/step), PNG 1.55 MB.
  - `enable_torch_compile = true` + `cache_dit = true`, the first job after the update: 85.7 s (10.7 s/step), PNG
    1.51 MB. The update in place took 1741 s.
- So on this model and job the settings cost 16x on the first job. Likely the compile ran in that job, because
  SGLang's warmup didn't absorb it, and Cache-DiT has little to reuse over 8 steps. One job can't tell which, and a
  second job would. The skill already says the outputs can change. It should not promise a speed-up for short jobs.
- `reap --verify`: nothing left.

## 2026-11-09 — SGLang speed settings; no version in the skill

- New: `[engine_args] enable_torch_compile`, `attention_backend` and `cache_dit`, all behind
  `--accept-quality-risk`. `cache_dit_config` is refused (`sglang-cache-dit-config`). Also the skill's diffusion
  page and unit tests.
- First real run of `tests/integration/aws/test_t2_sglang_speed.py` (1 x p4d, 23 min, reap clean): the baseline
  deployed and ran its job, then plan refused the second plan with `env-not-for-engine`. Engine deployments take no
  `[env]`, so nothing could set the first design's `[env] SGLANG_CACHE_DIT_ENABLED`. Now `[engine_args] cache_dit
  = true` sets that variable in the SGLang container, not a flag.
- Human: no version in the skill, and the first release is 0.1.0. SKILL.md names none. Its first step says a
  command, option or key gpubox says doesn't exist means gpubox is older. `__version__` is 0.1.0, and
  `test_skill.py` checks that no version appears.

## 2026-11-09 — The session-policy record refreshed ($0)

- `test_t2_p6_session_policy.py` with `GPUBOX_SPIKE_RECORD=1`, then once more to check: both passed (90 s each).
  `docs/spikes/p6/s8-rerun.json` now holds the `[logs]` rights (CreateLogGroup, PutRetentionPolicy, TagResource):
  allowed on gpubox's own names, implicitly denied elsewhere.

## 2026-11-09 — MIG on EKS: k3d passed; HyperPod p4d blocked by a zero quota

- `[eks] partition` and `gpubox cluster create --hyperpod ... --mig <config>` merged (c17e1395, 0.5.0.dev0). The
  NFD image digest is checked against registry.k8s.io.
- The first runs found three bugs, fixed in 91e49871. The image check refused the GPU Operator's sandbox device
  plugin, which the chart renders with no `enabled` key when off, and which runs only with sandboxWorkloads on. The
  stack wait's "stopped" hid a failure in the charts step, and parallel now raises the first real failure. Ray's
  autoscaler counts only resource keys ending in `gpu`, so it never made a worker asking
  `nvidia.com/mig-<profile>`, and the worker group now says `num-gpus: 1`. The k3d test then passed 2 of 2 ($0).
- The real HyperPod run (2nd try) made the stack, the add-ons and the HyperPod chart with the GPU Operator, then
  CreateCluster was refused. The account's `ml.p4d.24xlarge for cluster usage` quota is 0. `reap --verify`: nothing
  left. The real MIG run waits for that quota (the human's: an account quota request).

## 2026-11-09 — EKS MIG partition and HyperPod create --mig

- Built `[eks] partition` (spec 2026-11-09) and `gpubox cluster create --mig`. Unit tests cover them, and an unset
  partition renders hashed as on main. `tests/integration/k3d/test_k3d_mig.py` puts a fake slice in the k3d node's
  status. The real `tests/integration/hyperpod/test_mig.py` is written, not run: it needs its own session with
  `GPUBOX_TEST_HYPERPOD_MIG`.
- Next: the real HyperPod p4d run.

## 2026-11-09 — MIG on SageMaker: real p4d run passed

- `tests/integration/aws/test_t2_mig.py` passed on 1 x ml.p4d.24xlarge (28 min, about $12). It used a `[models]`
  endpoint with Qwen3-0.6B on vLLM at `mig-3g.20gb` and bge-small on TEI at `mig-1g.5gb`. The endpoint config
  carried the derived layout `[mig-3g.20gb, mig-1g.5gb]` on every GPU. Each inference component went InService with
  its partition type, the chat and the embed call both answered, and down left nothing. Deploy to InService took
  1088 s. Neither engine printed a MIG line in its logs (recorded, not a failure). `reap --verify`: nothing left.
- The first run failed on a test bug only: it sent `--route` to the TEI model, which takes none. It got through the
  layout, both ICs InService and the chat call before that.

## 2026-11-09 — SageMaker GPU partitions (MIG), opt-in

- Built spec `docs/specs/2026-11-09-sagemaker-mig.md`. It covers `partition` (top level and per `[models.<name>]`),
  the profile table in `allowlist`, the layout derivation (`allowlist.partition_layout`, `target.partitioned`), the
  variant's `AcceleratorPartitionLayouts`, each IC's `AcceleratorPartitionType`, the memory check, the AMI rule, the
  card lines and the skill. Unit tests sit in `tests/unit/test_mig.py`, where an unset partition renders main's
  requests.
- The real run is written, not run: `tests/integration/aws/test_t2_mig.py` (one p4d, about 30-40 min, $13-17).
- Next: that run. Its result decides whether the MIG device shows in the logs, and whether SageMaker takes the
  layout and the IC host shares as rendered.

## 2026-11-09 — Real run: log retention and endpoint metrics; MIG researched

- `tests/integration/aws/test_t2_logs_metrics.py` passed on 1 x ml.c6i.xlarge (13 min, about $0.05), with the test
  stack updated in place to 0.16.0-draft. Both log groups were made before the endpoint, with `retentionInDays` 7
  and exactly the deployment's tags. The endpoint config's MetricsConfig has enhanced metrics and detailed
  observability on. CloudWatch lists per-instance (`InstanceId`) and per-container (`ContainerId`) dimensions. down
  left nothing. `reap --verify`: nothing left.
- Two test fixes on the way: the blank app needed its `load`/`predict` written, and on an IC endpoint SageMaker puts
  `InstanceId` on `MemoryUtilization` and `CPUUtilizationNormalized`, not `CPUUtilization` (ListMetrics read on the
  live run).
- MIG (human asked): `docs/research/2026-11-09-sagemaker-mig.md`. It is not supported yet, and the pinned botocore
  lacks the fields. It fits gpubox's IC deploys. It waits on the human's call to build it.

## 2026-11-09 — Log retention and endpoint metrics

- Spec `docs/specs/2026-11-09-log-retention-and-endpoint-metrics.md` built (product-decisions, 2026-11-09). It
  covers `[logs] retention_days` and `[metrics] detailed` in gpubox.toml (sagemaker only, `bad-config` elsewhere), the
  log-group requests before the endpoint config, MetricsConfig on by default, `gpubox cluster create
  --log-retention-days`, bootstrap 0.16.0-draft (`LOGS_MIN_VERSION`, warning `logs-retention-needs-stack`).
- Tests: unit (config keys and refusals per target, render both ways, reconcile of a live group, down's one delete,
  the old-stack warning, the cluster synth context, the bootstrap template) and jest (the four groups' retention).
  `make lint` and `make test` pass. New T2 `tests/integration/aws/test_t2_logs_metrics.py` (ml.c6i.xlarge, about
  $0.07) has not run yet. The vLLM and explicit-wake T2s now expect detailed observability on.
- Next: update the test stack to 0.16.0-draft, run the new T2 and `reap --verify`.

## 2026-11-08 — Skill check of fine-tuning, a version bump and a deps-line fix

- The human closed distributed training. A fresh agent then planned fine-tuning from the skill alone (1 GPU on
  SageMaker, 2 nodes, EKS Ray Train, read-only, nothing created). Case 1 reached a valid plan. Cases 2 and 3 failed
  because the installed CLI was a 2026-11-05 build, and it reported the same version (0.2.0.dev0) as main.
- Version: 0.3.0.dev0. `test_skill.py` now needs the skill's version to equal the package's, and
  `docs/development.md` says to bump it when the skill gains a feature. Reinstalled the global `gpubox`.
- CLI fix: a `requirements.txt` the image fully provides showed "no requirements.txt" and no deps line. The train
  plan now says `image-provides` with the listed pins (checked on a real plan, and unit-tested).
- Skill (fine-tuning.md, setup.md): `[train] nodes` on SageMaker and the multi-GPU `fit()` contract, the EKS
  `gpubox.toml` with the keys to add, `data/` is the person's to make, how to read the image's versions,
  `GPUBOX_WEIGHTS` locally, progress bars off, and doctor's `cluster-tools` check.
- Recheck (a fresh agent, 2 x p4d on SageMaker and EKS, plan only) reached a valid 2-node plan and found more:
  - CLI fix: nothing that needs torch could ship on the GPU multi-node image (`ray-llm`). Its freeze pins
    `torch==2.11.0+cu130`, a version on no index, so `accelerate` (the HF Trainer) failed `deps-resolve`. The
    constraints now drop the local label. PEP 440 takes the index's 2.11.0 as the image's build, which stays
    provided. A real plan then shipped `accelerate` as one 0.3 MB wheel and took torch and every CUDA package from
    the image (unit test).
  - CLI fix: a short training quota said "lower `max` in [scale]". It now says `nodes` in [train], and for spot
    "set spot = false", because spot and on-demand training have separate quotas. The `image-packages` line no
    longer says "no requirements.txt" for a file with only comments.
  - Skill: set `max_runtime` and `max_cost_usd` before the first plan, a conflict from a package's own dependency,
    the quota, `accelerate` for the HF Trainer, rank 0's base scoring under 10 minutes, and the EKS toml as init
    writes it (`[train] spot = false` is kept).
  - Not fixed: control characters in uv's error text show as `\u{000A}` in `cause` (gpubox's escaping). The
    `train.py` docstring still says SageMaker for an EKS run.

## 2026-11-07 — EKS training: partial output, spot, HyperPod, and a CPU tier test

- Rank 0 syncs `GPUBOX_OUT` every 120 s and at the end, so a stop keeps the last sync. Status and the stop card say what is kept (product decisions).
- `[eks] spot` and HyperPod clusters are no longer refused for a run, and both reuse the deploy's placement. Unit tests only: there is no spot or HyperPod capacity for a real run.
- A failed periodic upload is now tried again. A file counts as synced only once its upload succeeds (review fix).
- Real run of `tests/integration/hyperpod/test_train_eks_cpu.py` (one m5.2xlarge on a gpubox-made private Auto Mode cluster, 53 min). The CPU run trained, the gate passed, and `deploy --from-run` served `{"tuned": true, "x": 1}` from S3 on the CPU image. The second run's file reached S3 by the periodic sync, `gpubox stop` deleted its RayJob, and the file stayed. One failure: `status` after the stop said `trained`, because it read the first run's RayJob, which stays live until down. Fixed: after a stop, status reports the newest RayJob the ledger recorded (unit test on the same ledger shape). `reap --verify`: nothing left.
- Rerun for real (human, 2026-11-08): passed in 54 min, with status after the stop reporting `stopped` and what the run kept. `reap --verify`: nothing left.

## 2026-11-06 — Distributed training (the human asked for both targets): built, first real run

- **Part A, SageMaker (a0343e46):** `[train] nodes = N` runs one training job on N EFA instances. gpubox's launcher runs torchrun on each. The template's `main()` scores and writes `eval.json` on rank 0 only. Price and quota count N. A type without EFA stops `train-nodes-need-efa`.
- **Part B, EKS (f01a28f3, 3aa58755):** the new target `eks-training` runs Ray Train on a KubeRay RayJob (K8sJobMode) in S3 mode. Rank 0 uploads to `runs/<dep>/<job>/output/model/`, `deploy --from-run` works on EKS, and the k3d tier test passed. The real 2 x p4d EKS test is written.
- **First real 2 x p4d run (SageMaker):** it waited 70 min for capacity the first time (Pending, nothing billed), then 52 min on the retry. Then 16 ranks trained, the gate passed, and 59 s was billed per instance. NCCL used TCP sockets (1 GB all-reduce at 7.9 GB/s bus bandwidth), because the Ray CUDA image has no EFA libraries. Fix: multi-node and EKS GPU runs use the Ray LLM image, which has them (product decisions).
- **Rerun on the Ray LLM image (2 x p4d, SageMaker):** passed. NCCL ran on libfabric with GPUDirect RDMA over the 4 EFA devices (`NET/Libfabric/0-3/GDRDMA`). A 1 GB all-reduce over 16 ranks reached 75.4 GB/s bus bandwidth (TCP: 7.9), 256 MB reached 65.8 GB/s (7.75), and the DDP step took 10.7 ms (67.8). It waited 43 min for capacity, and 53 s was billed per instance. reap --verify clean. Next: the real EKS 2 x p4d test.
- **First real EKS 2 x p4d run:** failed after 23 min. The Ray job was still RUNNING, but KubeRay marked the RayJob Failed ("Job status checks have been failing ... exceeded timeout of 300s"). It couldn't read the job's status from the head. The RayJob sized its head as a plain Ray head (render.py), while a GPU run's head runs the 7 GB Ray LLM image and the driver. Fix: a GPU run's head gets the LLM head's size (4 CPU, 28 GiB). The tier test now prints the whole status and records the pods' container states when a run fails. Reap --verify clean.
- **Second real EKS 2 x p4d run:** the Ray Train run trained on EFA (RayJob SUCCEEDED in 5 min 43 s). NCCL ran on libfabric with GPUDirect RDMA, a 1 GB all-reduce over 16 ranks reached 75.1 GB/s bus bandwidth (SageMaker: 75.4), 256 MB reached 61.7 GB/s, and the DDP step took 11.1 ms (SageMaker: 10.7). The test then stopped at its log check. `gpubox logs` showed every rank-0 line twice, because the submitter reprints the job's whole log on a retry, and it kept Ray's colour codes. Fixed: a submitter's lines are keyed by their text, and ANSI colours are stripped. The output and from-run checks run next. Reap --verify clean.
- **Third real EKS 2 x p4d run:** it trained on EFA, `gpubox logs` gave 7 clean lines with NCCL on libfabric, and the output landed in S3. Then `deploy --from-run` of it timed out, because its CPU worker never started. Debugged by hand on a held CPU cluster: every S3-mode copy on the Ray CPU and CUDA images failed with `xargs: command not found`. The copy script added on 2026-11-02 used xargs, which only the Ray LLM image has, so S3-mode Ray apps on those images have failed since then. The real tests since then used the LLM image. Fix: the copy is a Python script, because every Ray image has Python, and it runs the same one `aws s3 cp` per object, n at a time. Checked for real against the bucket. Then on the held cluster a CPU EKS training run trained (gate passed), and `deploy --from-run` of it served the run's file (`{"tuned": true}`). Both downs left nothing, and the hand-made Pod Identity roles carry the reaper's test tag.
- **Fourth real EKS 2 x p4d run: passed** (63.5 min on a gpubox-made private Auto Mode cluster). Ray Train on 16 ranks over EFA, the gate passed, rank 0's output in `runs/<id>/<job>/output/model/`, then `deploy --from-run` of it on the same cluster served the run's file. Everything down, the cluster deleted, reap --verify clean. Distributed training now works on both targets: SageMaker (N instances, torchrun) and EKS (Ray Train on a KubeRay RayJob), each on EFA at about 75 GB/s all-reduce bus bandwidth on 2 x p4d.

## 2026-11-06 — Distributed training part B: Ray Train on EKS (plan steps 1 to 8)

Target `eks-training`: config, `train init --on eks`, the Pod Identity role's PutObject, the driver, the dataset under the deployment's own prefix, the RayJob render and lint, plan/run/status/stop/down and the submitter's logs. The k3d tier (`tests/integration/k3d/test_k3d_train.py`, 2 CPU nodes, gloo) runs it through the product's apply, status, logs, stop and down. It answered Q1 (pyarrow), Q3 (K8sJobMode instead of SidecarMode), Q4 (the signal shim) and Q5 (the storage path). Step 9 (`deploy --from-run` on EKS) and the real EKS run are next.

## 2026-11-06 — Video job speed advice for a user session (montage), and a gap it showed

- montage asked how to make MiniMax-H3 Ref2VA jobs faster on ml.p4d.24xlarge (50 steps at about 28.6 s/step, about 24 min a clip). The advice, in order: fewer `num_inference_steps` (a top-level job field, passed through, and time is linear in it), a smaller `short_edge`, a distilled 8-step checkpoint if one supports the variant, then ml.p5.48xlarge (about 2.5-3x per step, est.). Leave `performance_mode` at auto, because the GPUs already have about 2.7 GB free. ml.p4de is the same compute. One clip can't split across instances.
- Gap: `[engine_args]` for SGLang passes only `model_variant`, `model_id`, `performance_mode`, `use_fsdp_inference`, `ulysses_degree` and `ring_degree`. SGLang's own speed options (`enable_torch_compile`, `cache_dit_config`, `attention_backend`) aren't allowed yet. Add them if a user wants to try them.

## 2026-11-05 — Video and audio inputs for `gpubox invoke --job` (asked by session montage for the human, who asked for an invoke that adapts to each model)

- `--video` (MP4, WebM) and `--audio` (WAV, MP3, FLAC, OGG, M4A), each repeatable, beside `--image`. The body's `videos` and `audios` are base64. The adapter writes each as a file of its kind and puts its path wherever `extra` names `gpubox:video:<i>` or `gpubox:audio:<i>`, so any model's own request shape works (for example a `conditions` list of `{"type", "uri"}`).
- Limits by count and bytes, not by kind: at most 16 files together (was 4 images) and 4.4 MiB raw together (SageMaker's 6 MB payload after base64). Bigger files would need an S3 input path, which is not built.
- Unit and local tests cover it, and make lint and make test pass.
- **Real run (reported by session montage).** First a code-only redeploy of its SGLang Ref2VA deployment on ml.p4d.24xlarge. Then a job with 1 `--image`, 1 `--video` (6 s MP4, 436 KB) and 1 `--audio` (10 s MP3, 161 KB), named by `gpubox:<kind>:0` in `extra.conditions[].uri`. The deployment accepted it and returned a 15 s MP4 with audio that used the references. `job_s` was 1601 s, against about 750-880 s with image references only. No errors or warnings.

## 2026-11-04 — The gpubox-deploy skill in Simplified Technical English (the human asked for simple terms, like Simplified Technical English)

- All 22 skill files rewritten. The rules: instructions at most 20 words and descriptions at most 25, one instruction per sentence, the imperative, active voice, one word for one thing ("the person", "deployment", "plan"), and simple words. Technical names, commands, flags, keys, codes, numbers and links stay exactly as they were.
- No file grew (SKILL.md 12284 -> 12282 bytes, under its 12 KiB cap). A fact checker compared each file with HEAD and found no command, flag, code, number or link lost. Two independent reviewers compared the meaning and fixed five places where it had slipped.
- Exceptions: phrases the tests pin word for word (the Never list, the consent rules and a few others) and some compact lists stay as they were, because full sentences would take a file past its byte limit.
- make lint and make test pass. Installed with `npx skills add <repo> -g -y`.

## 2026-11-04 — Part F's two gaps fixed (the human asked for the two known gaps fixed and a new report)

- **Idle off restores each deployment's own floor (EKS):** the deploy records every listed deployment's own `min_replicas` (1 at least) in the RayService annotation `gpubox/own-min-copies`, by `<app>/<deployment>`. `gpubox idle off` restores them, and `[scale]`'s floor for the rest, within each max. gpubox reads an annotation that is not its own map as none.
- **HyperPod head picked for the summed ceiling:** `render.worker_ceiling` gives the worker group's maxReplicas that the render asks for. That is the deployments' maxes summed, once one has its own. The head pick uses it, so the picked group fits the head that the render sizes.
- Unit tests cover both, and make lint and make test pass.
- **Real EKS rerun (the human asked for a rerun of idle on and off with an own floor on a real EKS cluster first).** It ran on a gpubox-made private Auto Mode cluster, namespace gpubox-test, with App on `[scale]` and Slow with its own `{min_replicas: 2, max_replicas: 3}`. Deployed: Slow 2 replicas and App 1, on 2 workers, annotation `{"app/Slow": 2}`. `gpubox idle on` set both mins to 0, and both reached 0 replicas in about 16 minutes. `gpubox idle off` from zero restored the mins to Slow 2 and App 1, and both were running again about 80 s after approval. Down: 2 removed, 0 left. The hold cluster was deleted, and reap --verify was clean.
- **Fixed from the rerun:** the idle off, deploy and start lines said "one worker and the head stay up", which are the defaults' words. The CLI now reads the applied plan's RayService, and own floors say "up to N workers". A deployment without max_replicas_per_node can share a worker, as App shared one of Slow's here.

## 2026-11-04 — Part F: each model scales on its own (the human asked for separate scaling)

- **F2, `[models]` on SageMaker (cf77b71d):** `[models.<name>] scale` gives each inference component its own bounds. The endpoint's instance ceiling is max(max_i, ceil(sum of max_i x GPUs_i / GPUs per instance)) + surge. The ledger keeps each slot's bounds, so stop and start restore them.
- **F1, pipeline apps (a80f9d2c):** each Serve deployment in a pipeline app can carry its own `autoscaling_config` (or `num_replicas: "auto"`). On EKS the worker group's maxReplicas is the sum of the deployments' maxes. On SageMaker the plan prints `pipeline-replicas` and refuses with `pipeline-dont-fit` when the maxes don't fit the instance.
- **Real F2 run:** BAAI/bge-small-en-v1.5 (TEI embeddings, m0) + `[models.rerank]` BAAI/bge-reranker-v2-m3 with `scale = { preset = "auto", min = 0, max = 3 }` (m1) on one ml.p4d.24xlarge. Under load on the reranker alone, m1 went 1 -> 3 copies in about 10 minutes while m0 stayed at 1. It answered at 3 copies, with the scores right. The first load body sent 32 texts, over TEI's batch limit of 27 (a 422 error), and the failed calls still drove the scaling. Down: 22 removed, $73.60 upper bound. reap --verify clean.
- **k3d:** `test_k3d_pipeline_scale.py` (two deployments, each with its own autoscaling_config, only one loaded) passed.
- **Real F1 run on EKS:** it ran on a gpubox-made private Auto Mode cluster (the hold frame, namespace gpubox-test), with a blank app of two Serve deployments. App was on `[scale]` (max 1), and Slow on its own `autoscaling_config` (0 to 2, target 1). The plan read "App 0 to 1 replicas, Slow 0 to 2, 0 to 3 workers". Under 8 callers on /predict through the port-forward, Slow went 1 -> 2 replicas in about 4.5 minutes, the autoscaler added the second worker, and App stayed at 1. Throughput rose from about 75 to about 125 answers per 30 s, with 1,435 answered and no errors. Down: 2 removed, 0 left. The hold cluster was deleted.
- Known gaps (fixed next, as the human asked). After idle off, an EKS deployment came back at the `[scale]` floor, not its own. The HyperPod head pick used the `[scale]` max, not the sum.

## 2026-11-04 — The new features on a real EKS cluster (the human asked whether EKS was tested too)

On gpubox-made private Auto Mode clusters in the test account (the hold frame), namespace gpubox-test, called through gpubox invoke's port-forward:
- **Remote-code embedder:** jinaai/jina-embeddings-v5-text-nano-retrieval with `init --on eks --trust-remote-code` on the embeddings Ray app (CPU): the card's similarities within 0.0012, the same as SageMaker.
- **Remote-code reranker:** nvidia/llama-nemotron-rerank-1b-v2 with `rerank_template` on a p4d GPU worker: 20.625/-0.338/-23.0, the card's 20.625/-0.2617/-23.125, the same as SageMaker.
- **Pipeline app:** Nemotron 3.5 Embed (main) + `[weights.rerank]` Rerank-8B in one Ray app, gpus = 2 on p4d, one init container per repo in ConfigMap mode. `/search` and `/rerank` gave exactly the SageMaker run's results. The run left Parse out, because it needs timm and ConfigMap mode ships no packages (`configmap-no-deps`). S3 mode needs the Pod Identity bootstrap.
- **Fixed from the run:** EKS init gave a sentence-similarity model the generic skeleton, because EKS runs no TEI. It now gets the embeddings Ray app (6c55aacb).
- Test notes: the first hold had no GPU pool, because the frame needs GPUBOX_TEST_HYPERPOD_GPU=1. On the frame's cluster the GPU worker goes through the HyperPod path, which leaves it off gpubox's pools by design, so the run set [eks] tolerations by hand. Each deployment went down with nothing left. Both clusters were deleted, and reap --verify was clean.

## 2026-11-04 — Part E on real SageMaker: remote-code embedders and rerankers with only the opt-in

All in the test account, each deleted with nothing left (reap --verify clean):
- **Embedder, own code:** jinaai/jina-embeddings-v5-text-nano-retrieval with `gpubox init --trust-remote-code` on ml.c6i.xlarge. The embeddings Ray app (lasttoken pooling and the repo's prompts through `prompt_name`) gave the card's Red Planet similarities within 0.0012 (0.5025/0.791/0.6123/0.5744 vs 0.5013/0.7914/0.6133/0.5736). Cost $0.06.
- **Code in another repo:** Alibaba-NLP/gte-base-en-v1.5 on the embeddings Ray app with `[code_repos]` pinning Alibaba-NLP/new-impl. gpubox staged it, linked it into the local folder and loaded it on AWS. Its first call failed in its own code (IndexError), because it runs transformers-4 code on transformers 5.19, as the research predicted. Cost $0.10.
- **Reranker, own code:** nvidia/llama-nemotron-rerank-1b-v2 on the rerank Ray app on ml.p4d.24xlarge ranked the card's passages right, but on another scale with the tokenizer's pair (6.06/-1.20/-7.78). With the card's `rerank_template` it gave 20.625/-0.338/-23.0 against the card's 20.625/-0.2617/-23.125.
- **Fixed from these runs:** sentence-similarity falls back to the embeddings task when TEI can't run the model (26f7d9a0). With the opt-in, the repo's own code wins over an engine that refuses it for any reason (8508f583). init leaves an unused opt-in out (`trust-remote-code-unused`, e3566411). `rerank_template` landed too (2f8ca21a).

## 2026-11-04 — Part E: remote-code embedders and rerankers without --custom (the human asked to fix the gap first)

- **E1:** Ray task apps for embeddings and text-ranking, taken last, only when TEI and vLLM refuse `remote-code` or `architecture-unsupported`. They serve TEI's `/embed` and `/rerank` bodies, and `/v1/embeddings` and `/v1/rerank` through `gpubox ui`. They pool as sentence-transformers does: cls, mean, max, mean_sqrt_len_tokens, weightedmean and lasttoken, with Normalize, prompts and `prompt_name`, checked against the library on tiny models in the hub tier. Without a Pooling config they warn `embeddings-pooling-guessed`. Rerank uses a 1-label sequence head, TEI's sigmoid or `raw_scores`, and the tokenizer's (query, text) pair. A card-specific prompt template still needs `--custom`.
- **E2:** with `trust_remote_code`, `[code_repos]` pins `auto_map` code in another repo, and init writes the sha (otherwise `code-repo-unpinned`). gpubox stages that code and links it into a local folder at load, with `auto_map` rewritten and nothing fetched. `runs-repo-code` names the repo, sha and files, and `remote-code-clash` refuses colliding names. Also fixed: EKS's render lint refused the opt-in's own `HF_MODULES_CACHE`.
- Finding: the popular cross-repo embedders (nomic, gte new-impl, jina v2) don't load on transformers 5.19 even with their code (removed `get_extended_attention_mask` and friends), so the realistic targets are repos with local, 5.x-aware code.
- make lint and make test pass (5193 unit, 684 local). Next: real runs.

## 2026-11-04 — Real runs of parts A-D on SageMaker, and what they fixed

All in the test account, each deleted with nothing left (reap --verify clean):
- **A1, `init --custom`:** BAAI/bge-small-en-v1.5 (TEI-routed) as a custom Ray app on ml.c6i.xlarge. The CLS embeddings were right (query-match 0.80, unrelated 0.51). down removed 12, $0.05.
- **B, `trust_remote_code`:** leolee99/PIGuard (its own DeBERTa head, auto_map) on the text-classification Ray app on ml.c6i.xlarge. Injection 0.997, benign 0.990. down removed 12, $0.07. The run found two gaps, now fixed. The head check now accepts the head that the repo's auto_map names (65f61f20). `gpubox init MODEL --trust-remote-code` now writes the opt-in with the task app (3cf8ba32), because setting the key on an engine preset left no app/.
- **C, pipeline app:** Nemotron 3.5 Parse (main) + `[weights]` Embed-1B and Rerank-8B in one Ray app on ml.p4d.24xlarge, gpus = 3, one Serve deployment per model plus an ingress. `/search` (embed both sides at once, cosine shortlist, rerank) ranked the two protein passages first. `/parse` read the page exactly, with Parse's own code loaded by trust_remote_code from the staged repo files (HF_MODULES_CACHE under /tmp works). down removed 17, $8.50.
- **D, `[models]`:** Qwen/Qwen3-4B on vLLM (TP 4) + TEI bge-small embeddings + TEI bge-reranker-v2-m3 on one p4d endpoint (slots -m0..-m2). SageMaker placed the three Models' ICs on one instance, and each answered through `invoke --model`. An unknown name is refused with the list. stop then start brought all three back, and down followed.
- **Frictions fixed after the runs:** status and plan text show one line per model in `[models]` mode, and the layout line shows one copy there. `--add-model` reads a 1-label classifier as text-ranking, because rerankers are tagged text-classification. init on a refused model says plan refuses it, instead of "Nothing to edit". `runs-repo-code` names the auto_map modules, counts the other staged .py, and skips an extra repo with no code.
- **Still open:** embeddings and text-ranking have no Ray task app, so for those trust_remote_code helps only through `--custom`.

## 2026-11-04 — Review of parts A-D: 12 defects fixed before the real runs

An independent review (4 lenses, each finding verified by a second agent) confirmed 12 defects and refuted 3. Fixed offline: trust_remote_code now checks and names every `[weights]` repo's code too, blank apps and EKS included. `video_preprocessor_config.json` joins the auto_map scan. `[models]` sub-plans no longer inherit the main's `[weights]` and `trust_remote_code`. An unchanged `[models]` slot at 0 copies no longer blocks a redeploy that changes or removes another. `status --serving`, `invoke --job` and `live_slots` use the slot names. The task app's pipeline loader picks the repo's own Auto class under trust_remote_code. init refuses `--weights` on Bedrock and `--add-model` with a CPU type, and the `--weights` fix names `--custom`. make lint and make test pass. Next: the real runs.

## 2026-11-04 — Part D: several engine models on one SageMaker endpoint (`[models]`)

Built offline, with unit and local tests and no AWS: `[models.<name>]` config and `init --add-model`, slot names
`gpubox-<dep>-m0..m3` with the session policy's `-m?` variant (measured 1825/1835, from-run 2024/2034 with the
longest ID), one Model and IC block per model on one endpoint config and endpoint, per-slot reconcile, apply, smoke
and arming, `invoke --model`, and consent lines per model with the instance's rate split by GPUs. Decisions in
product-decisions (2026-11-04). Next: the real p4d D run, with an LLM, an embedder and a reranker on one endpoint.
It checks the placement of different Models' ICs on one instance, IDLE_RELEASE once every IC is at 0, and each IC's
wake alarm.

## 2026-11-04 — Pipeline Ray app: several repos' weights in one custom Ray app (spec part C)

`[weights.<name>]` tables (model, revision, model_files) work on Ray custom apps on sagemaker or eks, at most 8. They stage each repo with its own lease beside the main model. The one prefix copies each to `gpubox-extra/<name>/`, and on EKS an init container per repo copies into `/gpubox/extra/<name>`. `GPUBOX_WEIGHTS_OF` and `gpubox_serve.weights_of(name)` give the app each folder. `gpubox init MODEL --custom --weights NAME=REPO` pins them. A table with no revision stops plan with `weights-unpinned`. Plan, consent and the card list every repo's files and sum the bytes. The runtime now awaits an async handler on the event loop, so an ingress that composes other deployments never holds the model thread. New guide `references/several-models.md`. PACK_MAX 144 → 160 KiB, because gpubox reads the references on demand. Merged with A+B, so init takes --custom and --weights together. Tests: make lint and make test pass (5130 passed). The k3d extras case and the S3-mode extras copy wait for the real runs.

## 2026-11-04 — init --custom, fix texts that work, and trust_remote_code (spec parts A and B)

Human (2026-11-04): fix the frictions and support models that ship their own code. Built offline:
- `gpubox init MODEL --custom` takes any model as a custom Ray app (app/, runtime, requirements.txt, the repo's code staged). It is refused with --blank, --image, --on bedrock and --upgrade.
- Fix texts: the `remote-code` refusals name `trust_remote_code = true`, where the task has a Ray app, which is the human's call, and they name `init --custom`. The `no-app` fixes say how to get an app/.
- p4d's tested engines gain `ray-cuda`, because three Ray CUDA apps ran there, so `engine-not-run` no longer fires for it.
- `trust_remote_code = true` is top-level, v3 and for Ray apps only, and it is bad-config with an engine, image, Bedrock or training. The task's Ray app loads with the repo's code. `remote-code-other-repo` and `remote-code-missing` refuse before any AWS call. `runs-repo-code` names the code that runs, and `repo-requirements` says gpubox installs only requirements.txt beside gpubox.toml. `GPUBOX_TRUST_REMOTE_CODE` and a writable `HF_MODULES_CACHE` appear only with the key, so other deployments do not change.
Tests: make lint and make test pass (5096 passed). Next: part C (pipeline app) and D (several models per endpoint), then the real p4d runs.

## 2026-11-04 — Nemotron 3.5 Parse deployed with its own code (human: run it)

The human approved running Parse's code. A custom Ray app ran on SageMaker ml.p4d.24xlarge. NVIDIA's four code files (config, model, processor, prefix geometry, about 60 KB) were read first and copied into `app/parse_code/`. At load the app links the staged weights and copies those files into a local folder in the copy. It then loads the model from there with `trust_remote_code=True`. The app is network isolated, so it fetches nothing. `timm==1.0.22` is vendored as one 2.4 MB wheel. The deployment was ready about 12 min after approval, and the smoke passed. A generated page (a heading, a paragraph, a 3x3 table) parsed in 1.7 s. The result was exact: the section header, the text, and the table as a LaTeX tabular with its header row. Each part had a box and a class. Down removed 15 and left 0 ($10.64 upper bound). Reaper verify: nothing left. All three Nemotron 3.5 retrieval models now deploy on gpubox. Only Parse runs repo code.

## 2026-11-04 — NVIDIA Nemotron 3.5 retrieval models deployed, without running repo code

The human asked to test models that ship their own code, before a decision on a remote-code opt-in. Read-only init and plan ran first. Nemotron-3-Embed-1B plans as is (vLLM embeddings). Nemotron-3.5 Embed-1B becomes `task = "custom"` (its new `visual-document-retrieval` tag). Rerank-8B and Parse are refused as `remote-code`.

- **Embed-1B ships no code** (no .py in the repo). Stock transformers 5.19, the Ray image's, loads it (`Mistral3Model`). A custom Ray app (load and predict, about 30 lines) ran on SageMaker ml.p4d.24xlarge. It was ready 9 min after approval and returned 2048-dim vectors. Query-to-passage scores were 0.458 and 0.113 (the card: 0.4577, 0.1126), at about 0.85 s a call. Down removed 15 and left 0 ($11.04 upper bound).
- **Rerank-8B ships one 20-line `model.py`**: a mean-pooled score head on stock transformers' Mistral3Model. It is copied into the app's own `app/rerank_model.py`, where the person reads it, so nothing loads with trust_remote_code. On p4d the scores were -2.108 and -2.958 (the card: -2.101, -2.964), in the right order, in 0.86 s. Down removed 15 and left 0 ($9.65 upper bound).
- **Parse ships about 60 KB of code** (config, model, processor, prefix geometry, a vLLM patch) and needs `timm`, which the image lacks. The repo rule for downloaded code is to read it, not to run it. It imports only torch, timm, transformers, torchvision, PIL and numpy, with no network, exec or subprocess. A deployment that runs it waits on the human.
- **Frictions:** init cannot write a custom app for a model it routes to an engine (Rerank went to TEI, so no `app/`). `no-app`'s fix says "create app/" without saying how to get the skeleton and runtime. The plan's `engine-not-run` says ray-cuda is untested on p4d, though the GPU Ray T2 runs there.

## 2026-11-03 — Packaging check: the wheel installs and runs clean

`uv build --wheel` makes gpubox-0.2.0.dev0-py3-none-any.whl (1.2 MB). The wheel was installed in a fresh Python 3.12 venv with a new HOME. `gpubox --version`, `--help`, `init --blank`, `init dslim/distilbert-NER` (a token-classification Ray app, nothing to edit) and `doctor` all ran. With no credentials, `doctor` says so cleanly. The wheel carries the bootstrap template (`cfn/bootstrap.yaml`), the cluster's CDK sources (`infra/`), the dashboard bundle and the app templates. Not done: a publish (the human's call), and `gpubox cluster create` from the wheel, which needs Node.js and a real account. The human chose no Codex trial (same as Claude Code, they think).

## 2026-11-03 — The cluster changes, proven on a real cluster

One hold-frame run checked the three cluster changes for real. It used a private Auto Mode cluster in the test account, made and deleted by gpubox, over 31 min. First, `gpubox cluster create` printed its plan before approval (`$0.3975/h` and every resource). Second, each step logged a `started` event: the stack from 20:13 to 20:30, then ssm, forward, priority_classes, nodepool, kuberay, cloudwatch and kubeconfig. The delete's steps did the same. Third, the delete said "About $0.18 for the cluster's own parts over 0.45 h; its nodes bill on top." Reaper verify: nothing left.

## 2026-11-03 — A cluster's delete receipt gives the cluster's own cost

Trial 8's `gpubox cluster delete` receipt gave counts only. It now adds `hours`, from the cluster's creation (its ledger header) to the delete. It also adds `usd_fixed`: those hours at the plan's $/h for the cluster's own parts, which are EKS, NATs, the operator node and the cache. The delete line says "About $X for the cluster's own parts over N h; its nodes bill on top." First real check: the next cluster tier or trial.

## 2026-11-03 — Eleventh first-user trial: `gpubox request` passes the agent's permission check

A fresh agent deployed dslim/distilbert-NER on SageMaker CPU with no permission rule for its paths. Claude Code's auto mode allowed every command it ran, `gpubox request deploy` included. The plain `deploy` was refused in trials 6, 7 and 9. The deploy took 6.7 min (the plan said about 9) and the call 391 ms. Down removed 12 and left 0 ($0.0729 upper bound). Reaper verify: nothing left. SKILL step 8 now says `gpubox request down` too, as Consent does. Open: plan, down plan and doctor text name the account (bucket names, the caller ARN).

## 2026-11-03 — `gpubox request`: the plan-filing commands by a name that says they only file

The human chose a request-style name. `gpubox request deploy --dir <dir>` is `gpubox deploy --dir <dir>`, and so for each command that only files a plan. Anything else is refused. Tests cover three things. Each gated command keeps refusing to guess and has no `--yes` under `request`. `request approve`, `ls`, `recommend` without `--benchmark`, `train init` and `cluster tunnel` are refused. Global flags before `request` pass on. The skill's deploy step and Consent use it, and the README's allow list leads with `Bash(gpubox request:*)`. Untried: whether Claude Code's auto mode passes `gpubox request deploy`. The next first-user trial checks it.

## 2026-11-03 — First-user trials written up

`docs/research/2026-11-03-first-user-trials.md` sums up the ten trials. For each trial it gives the path it took, its result and cost, and the fixes it led to. It also lists what came up again and again: agent permission checks refusing the plan-filing commands, cost before approval, account details in output, and what is the person's. It ends with what worked and what is open.

## 2026-11-03 — Tenth first-user trial: an embedding model called through gpubox ui's local URL

- **Result:** a fresh agent deployed sentence-transformers/all-MiniLM-L6-v2 on SageMaker (TEI on ml.c6i.xlarge, plan about 8 min). It then rightly left `gpubox ui` and the proxy key to the person, as the skill says. As the person I ran `gpubox ui`, which refuses without a terminal and listened on 127.0.0.1 and ::1 only. I then ran the agent's curl through `/r/<deployment>/v1/embeddings`: HTTP 200 in 3.1 s, a 384-dimension vector. Down removed 11 and left 0, $0.0704 upper bound. Reaper verify: nothing left.
- **Fix:** calling.md says how to give the person the local URL. The person runs `gpubox ui` in their own terminal, which it needs and where it can approve plans. The agent gives them the URL and a curl that reads the key itself, in OpenAI's embeddings shape. The agent also says that `usage` may read 0.

## 2026-11-03 — README: a ready Claude Code allow list for the plan-filing commands

An agent's permission check refused a plan-filing command in four of nine first-user trials (deploy, train run). Each of those commands only files a plan and exits 3. The README's sandbox section now gives the `permissions.allow` entries to copy into `.claude/settings.json`. They cover deploy, train run, stop, start, idle, down and cluster create/delete, and they leave `gpubox approve` out. The section also says a command chained after `cd` or `source` may still be asked about.

## 2026-11-03 — Ninth first-user trial done: a Bedrock chat model, called and torn down

- **Result:** Llama 3.1 8B ran on Bedrock. Init and plan took seconds, and the plan is now priced ($0.00022 per 1K tokens, 24619bda). The deploy (one inference profile) was ready 18 s after filing. One call answered "The capital of Australia is Canberra." in 498 ms (27 in, 9 out tokens). Down removed the profile, and the receipt read 44 in, 25 out tokens, $0.0001. Reaper verify: nothing left.
- **Permissions:** the subagent's auto-mode classifier refused `gpubox deploy` even under the human's widened rule and an exact `/permissions` grant, which subagents don't see. The main session ran the exact granted command, which only files the plan, and approved it as the person. Its `gpubox down` passed.
- **Fixes:** the Bedrock page says how to work out a call's cost (its usage times the plan's token_price), and that a reply may start with blank lines. The down line says its dollar figure is at most, rounded up, with the deploy's test call included. The agent had read $0.0001 as 6.6x its $0.0000152. The receipt's basis text drops internal shorthand.

## 2026-11-03 — Bedrock prices a model whose name ends in "Instruct"

Trial 9's plan for Llama 3.1 8B said `token_price: unknown`. GetFoundationModel names it "Llama 3.1 8B Instruct" and the Pricing API lists "Llama 3.1 8B" (usage types `USE1-Llama3-1-8B-input-tokens`). With no exact name, the price lookup now tries the name without a trailing "Instruct". Still only one match counts. A read-only check against the real Pricing API gave $0.00022 per 1K input and output tokens, as of 2026-10-01.

## 2026-11-03 — A cluster's create and delete say which step runs

Trial 8's agent saw `consent succeeded`, then nothing for 18 minutes while the stack built. It then saw lines like `apply succeeded` with no step named. Each step of `gpubox cluster create` (`apply`) and `gpubox cluster delete` (`down-delete`) now writes a `started` event before it runs. An event line names its step (`apply  started  stack`). In the ninth trial (Bedrock) init and plan worked. The auto-mode classifier refused its `gpubox deploy` again, because the trial's compound command (source the env, cd, uv run) likely misses the human's allow rule. This waits on the human.

## 2026-11-03 — Eighth first-user trial: gpubox cluster create, deploy on it, delete it

- **Result:** a fresh agent with no cluster ran `gpubox cluster create --name test-trial8 --no-gpu`. I approved it as the person, and the cluster was ready in 18.5 min at about $0.40/h idle. The agent deployed dslim/distilbert-NER on it in `gpubox-test`, which took 13.7 min on a new node, and the smoke passed first try. It called the model once (358 ms, entities right), downed it (2 removed, 0 left) and deleted the cluster (7 deleted, about 9 min). Reaper verify: nothing left. Its first plan went to `default`. I didn't approve that plan, because tests use gpubox-test only, and I made gpubox-test as the person.
- **Fixes:** `cluster create` prints its plan ($/h and what it makes) before exit 3. A cluster has no `gpubox plan`, so the agent couldn't show the cost. The ready line and eks.md say to ask for a namespace (`default` if the person names none), and that the tunnel can run in the background. `gpubox down` of an app that never reached the cloud (its plan declined or expired, none waiting) now drops it from `gpubox ls` at once, with nothing to approve. Before, it refused `not-deployed` and the app stayed listed.
- **Left:** a cluster's create and delete go quiet for minutes, with no in-step events. Receipts give no dollar figure for a cluster. Doctor names the caller ARN.

## 2026-11-03 — Seventh first-user trial done: the person's own image on SageMaker

- **Result:** the human's allow rule for the plan-filing commands now lasts. Under it the fresh agent deployed the person's own CPU image (an echo server) with init's generic example, and the smoke passed. It called the image once (336 ms) and tore it down: 10 removed, 0 left, $0.0503 upper bound. The image and its repository were kept. I deleted the trial's test ECR repo. Reaper verify: nothing left.
- **Fixes:** an own image's plan says `routes: your image's /invocations`. It said `/predict`, which read as a path the image must serve. own-images.md says what to do when nobody knows the request format: keep the example, because the smoke's answer or error tells. It also says that `down` never deletes the image or its repository.
- **Left:** doctor, `ls --json` and the receipt name the account. The account is the person's own, but an agent may relay it. The receipt's `instances: 2` is the price ceiling, not what ran.

## 2026-11-03 — Seventh first-user trial (own image): a time line with no weights to move

- **So far:** a fresh agent ran `init --image` and a clean plan for the person's own CPU image (ml.c6i.xlarge, $0.204/h, about $0.12 run cost). The auto-mode classifier again refused its `gpubox deploy`, so the trial waits on the human.
- **Fixes:** a new endpoint's plan with no weights to stage or copy (an own image, or reused weights) had no `time:` line. It now has one, the cold start, which SKILL step 5 quotes. own-images.md says `init --image` writes a generic example the smoke posts. The person then makes it a request the image answers.

## 2026-11-03 — A train plan with no requirements says how to learn what the image has

Trial 6's agent couldn't tell whether the training image had the library it imports, so it left `requirements.txt` empty and hoped. A train plan with no requirements now carries `image-packages`. It asks for a pinned list of what train.py imports there. The plan's `deps:` line says which the image already has, because vendoring resolves against the image's recorded freeze. A train plan's text now prints that line too, which it skipped for a plan with no engine section. The line names no library, as the model-agnostic guard requires.

## 2026-11-03 — Sixth first-user trial done: fine-tune, serve the run, tear down

- **Result:** the human allowed the plan-filing commands, and the fresh agent ran the whole flow. Training ran on ml.c5.xlarge spot (580 s, $0.0129 billed against the plan's $0.11 most). The gate passed: accuracy base 0.72, tuned 0.86 on 300 held-out sentences, 95% lower bound +0.083. `deploy --from-run` on ml.c6i.xlarge took about 6.3 min, and one call 425 ms. Both downs left 0 ($0.0693 serving). Reaper verify: nothing left.
- **Fixes:** the fine-tuning page says how to serve a run: init the model, set `task = "custom"` and load from GPUBOX_RUN. A task's own app loads the base, hence `head-mismatch`. The page also says to set `id2label`, to tear down the app before the run, and to `--purge` only when the person is done with the tuned model. A training run's down plan says "nothing bills by the hour", not "stops $X/h".
- **Left for later:** a deps line on a train plan with no requirements, `init --task`, `plan --from-run`, the doctor output naming the caller ARN.

## 2026-11-03 — Sixth first-user trial (fine-tuning): the train plan says the most a run bills

- **Run so far:** a fresh agent prepared SST-2 data (2000 train, 300 held-out test, sub-phrase leaks removed). It wrote train.py, ran it locally and got a clean train plan (ml.c5.xlarge spot, $0.204/h). Claude Code's auto-mode classifier then refused its `gpubox train run` as a blind apply, though it only files a plan. The trial waits on the human.
- **Fixes:** the train plan carries a `train-max-cost` line, the most the run bills. That figure is max_runtime plus the stop window at the rate, with the cap. The card already showed it and the plan didn't. The fine-tuning page relays it. The README says the plan-filing commands are safe to allow for an agent, and that `gpubox approve` never is.

## 2026-11-03 — Fifth first-user trial: NER on a gpubox-made private EKS cluster

- **Run:** a fresh agent with only README.md and the skill deployed dslim/distilbert-NER on a private EKS Auto Mode cluster. gpubox made that cluster in the test account, in the test_hold frame, never the shared cluster. Init needed no edits (the 43108745 fix) and doctor passed. Approval to ready took about 11 min (pods-scheduled 5m47s for a new node, image-pull 3m43s). The smoke passed first try, and one call took 355 ms in the model. Down removed 2 objects and left 0, in 1m16s.
- **Fixes (skill):** SKILL step 5 says an EKS plan has no time line. eks.md says step 2 has no price numbers on EKS, and ~10 min for a first deploy on a new node. It also says the node pool releases the nodes after down, which then stop billing.
- **Not changed:** the 6 plan warnings for a small CPU model, because each says something the person should know. The EKS receipt's cost stays unknown, because gpubox doesn't know the node pool's nodes.

## 2026-11-03 — An EKS init writes the task app; fixes from the fourth first-user trial

- **The bug (trial 4, NER on EKS):** `init <model> --on eks` wrote the blank skeleton for a Ray catalog task, so the agent had to write load and predict itself. The task app was SageMaker-only since 2026-10-15, before EKS existed. Now an EKS init writes the same complete app (`edit: []`). The EKS render already sets the GPUBOX_WEIGHTS, GPUBOX_CPUS and GPUBOX_GPUS it reads.
- **Tests:** the Hub test now asserts the EKS task app. The k3d NER fixture deploys init's own app unedited, where it used to write load and predict by hand. 2 passed on k3d.
- **Smaller fixes:** stop and down plans drop the `eks-one-worker` scaling line, which meant nothing there. The skill's EKS page says the plan has no price or cold-start line (the node pool picks the node). `write-the-app.md` now says to write the app exactly when init lists files to edit, which matches SKILL step 1.
- **Quiet waits:** the skill's EKS page says `pods-scheduled` and `image-pull` go quiet for minutes. It also says gpubox fails them itself past 15 and 30 min. There is no in-phase heartbeat, because that would change every target's event contract.
- **Left:** a rerun of the EKS trial on a gpubox-made cluster in the test account.

## 2026-11-03 — The shared EKS test cluster retired

- **Why:** on 2026-11-03 the human forbade every run on the shared cluster, and asked to remove the EKS account and
  cluster settings. The human also asked for GPUBOX_AWS_ACCOUNT alone. EKS tests now run only on a gpubox-made private
  cluster in the test account, in the cluster tiers (`make test-cluster`, `make test-cluster-hyperpod`,
  `tests/integration/hyperpod/test_hold.py`).
- **Removed:** the shared-cluster tier `tests/integration/eks` (M4a's e2e, M4b's CPU checks and its GPU session), its
  `eks` marker, `make test-eks` and `make test-eks-gpu` and their coverage file. Also every `GPUBOX_AWS_EKS_*` setting
  (.env.example, `testenv.PROFILES`, the unit tests). Also `kube_harness.eks_cluster` and what only it used: the
  exec-block profile check, `whoami`, `nodepool`, `pool_allows`, `tolerations_for`, `EKS_REGION` and
  `--reap-leftover --eks`. Also the spike `test_identity_pin_refuses_other_account`, which needed a second account's
  profile. gpubox's own identity pin keeps its T2 check with a placeholder account.
- **Moved:** the CLI steps the cluster tiers share (`_deploy`, `_down`, `_left`, `_plan`, `_forwards` and the rest) to
  `tests/integration/hyperpod/steps.py`.
- **Not covered on a real cluster now**, though k3d still covers each: scale to zero with the node's removal and the
  wake from zero, an invoke at zero, and `idle off`. Also `gpubox ui` through its forward, and the admin read that
  finds no Ingress, Gateway or HTTPRoute. `docs/spikes/m4/eks-m4b.json` stays as the last shared-cluster evidence.
- **Next:** port those checks to the cluster tier if a real-cluster run should hold them.

## 2026-11-03 — Invoke, measured: 4.2 s to 3.3 s end to end, then one STS call fewer

On a live CPU deployment, 5 calls each. `uv run gpubox invoke` took 4.12-4.27 s before the trial 3 fixes and 3.26-3.49 s after. The SageMaker call itself took 335-399 ms either way. Botocore's request times inside one invoke show six AWS calls of about 0.3 s each: GetCallerIdentity, DescribeStacks, AssumeRole, GetCallerIdentity again for the pin, DescribeInferenceComponent and InvokeEndpoint. Together they are 1.9 s of 2.8 s. `connect` now pins from the role ARN's own account, because an assumed role's session is in the role's account. The second GetCallerIdentity is gone, which takes 2.8 s to about 2.45 s inside gpubox. An approved apply's session still asks STS. Four reads stay per call: your identity, the stack read, the role assume and the zero-copies check. The last one is DescribeInferenceComponent, which keeps a call from waking a stopped deployment. Caching the stack's outputs or the role's credentials would cut more, and is not done.

## 2026-11-03 — Third first-user trial: invoke's setup, stream timing and plain words

- **Trial:** a fresh agent deployed an 8B chat model with vLLM on a named ml.p4d.24xlarge (2 copies x 4 GPUs). It
  streamed one chat with thinking off and tore it down. The deployment was ready 13.4 min after approval, where the
  plan said about 19, at most $13.97, nothing left. It logged 9 points of friction.
- **Invoke:** `gpubox invoke --stream` took about 3.4 s before its first byte. The model's own first token took
  about 25 ms. Offline, `gpubox --version` went from 0.52 s to 0.32 s, because the event schemas were checked at
  import. The invoke path makes 5 AWS calls before the call, down from 7 (no DescribeRegions, one GetCallerIdentity
  fewer). The rest is those calls' round trips, each on a new connection. They are not measured here, because this
  run had no AWS.
- **Fixed:** a timing line on stderr after a stream. Per-phase `seconds`, where model-load was cumulative. The
  thinking switch in the warning and in calling.md. The not-enabled warning's price difference and "narrowed". The
  down card's weights row. The skill's named type, down's weights and idle wording. The skill pack cap went to
  144 KiB.
- **Left:** the stack read and the role assume still run per call. Caching the role's credentials on disk, or the
  pin from AssumeRole's own reply, would cut one or two more round trips. Neither is done.

## 2026-11-03 — Second first-user trial: run cost, the pick and plain recommend

- **Trial:** a fresh agent deployed a small embedding model with TEI on CPU (ml.c6i.xlarge). It embedded two
  sentences, computed their cosine itself and tore it down. The deployment was ready 3.4 min after approval, where the
  plan said about 8, at most $0.0514, nothing left. It logged 10 points of friction.
- **Fixed:** the card's `run cost` line (deploy plus idle tail at the plan's rate) and `pick` line (the cheapest type
  that fits). A shorter TEI line. An idle tail line that leads with when billing stops. `gpubox recommend` in plain
  words: no milestones, `scale to zero` / `kept warm`, when billing stops, and ties said as `same price`. The
  README's TEI routes. The skill says where the 12-character plan ID is, and to approve with the same user, profile
  and region. It also says which line ends `events --follow` (deploy `ready`, down `receipt`, or `failed`), and to use
  `gpubox recommend` for cost questions.
- **Left:** the deploy estimate for small TEI CPU models. The cold start (7 min) comes from M0 (b)'s measured 6.1 to
  7 min wake. No committed record times a fresh TEI CPU deploy, so the trial's 3.4 min is one run, not a pin. The down
  plan still shows no cost so far, and the receipt does.

## 2026-11-03 — First-user trial: the card, the receipt and the skill

- **Trial:** a fresh agent with only README.md and the skill deployed a small token-classification model on SageMaker
  CPU (ml.c6i.xlarge). It called the model once and tore it down. It worked: about 6 min to ready, about 4.5 min to
  tear down, an upper bound of $0.0741, no leftovers. It logged 12 points of friction.
- **Card:** the deploy's time is a `time` line, then a `timeout` line, each labelled. The timeout line gives the
  startup timeout and the worst a failed start bills. The update words moved to an `update` line, which a first
  deploy does not show. A down says `stops ... $X/h`. Rows say what they are: the hold, its releases, the warm
  window's actions, and a down's log groups "if SageMaker made it". An upsert reads `update` before it exists, which
  is correct and now explained.
- **Down's 13 vs 12:** correct. The down plan lists both log groups SageMaker can make. In the trial SageMaker made
  only the inference component's, so the receipt deleted 12. The README's alarm line now says which alarms
  exist. AWS makes target tracking's alarm and deletes it with the policy. gpubox's own alarms come only with
  `wake = "traffic"`, `idle_after` or several copies an instance.
- **Receipt:** plain basis text, with no "(M2)". The CLI says "priced at most N instances (a ceiling)".
- **Skill:** step 7 calls the model (`gpubox invoke`, a body shaped like init's example) and step 8 tears it down
  (`down --plan`, then `down`). A request that already answers step 2's questions is taken as is. Step 3 reuses step
  2's plan. A down has no time line, and takes a few minutes. Room came from tightening the pack, which stays under
  its cap.
- Skipped: two `needs-approval` lines per gated command, the consent event and the result line. A change there
  changes the event protocol, which is more than a one-liner.

## 2026-11-03 — The SageMaker GPU tests pass on p4d

- **Run 1 (11 tests, every `aws_gpu` T2 but the layout and LLM benchmarks):** 5 passed, 5 failed, 1 skipped. None was a gpubox bug. Three were tests that assume one copy or the cheapest type. `status --serving` reads one copy's vLLM metrics, and a filled p4d runs 8. A filled node has no `instance-billed-whole` warning. The TEI throughput test named its type only when it wasn't the default. Two were my run's own fault: `TMPDIR` on tmpfs, which the staging check refuses.
- **Reruns:** with `TMPDIR` on disk, SGLang video and image, vLLM tensor parallel and TEI throughput passed. The vLLM T2's abandoned-streams counter and hang-up window measure one vLLM copy's queue, and the chat plan's `copies == 1` holds on a one-GPU type only. Those vLLM checks now run on a one-GPU type. gpubox's own checks (the proxy's threads and stream slots, the routes, down) run on every type. Rerun 2: 2 passed. Every run's `reap --verify` was clean.
- Run the GPU T2s through `make test-aws` or with `TMPDIR` on a disk path.

## 2026-11-03 — An EKS deploy checks the cluster before it stages the weights

On the S3 spike, a deploy into a namespace that didn't exist staged 65 GB first (8.8 min) and only then failed the cluster's dry run. `apply-check` (the live reads, the server-side dry run, the rights) now runs before `stage-weights`. When the deploy staged anything, it runs again at the start of `apply`, because staging can take long and what's live may have moved. The eks-deploy flow is now plan, consent, bundle, apply-check, stage-weights, apply, then the waits.

## 2026-11-02 — A dry run in a missing namespace names it

Found on the S3 spike's hold: the namespace didn't exist, the cluster's dry run said `namespaces "<ns>" not found`, and gpubox's fix said to ask the cluster admin. `dry-run-refused` now says the namespace doesn't exist and to create it (`kubectl create namespace <ns>`) or init with another `-n`. The dry run still comes after the weights are staged, and the spike staged 65 GB first. An earlier dry run is left for when it bites.

## 2026-11-02 — S3 mode copies weights to a node 6.7x faster

- **Spike (held Auto Mode cluster, one p4d from the reservation, Qwen3-32B, 65.5 GB in 26 files, the worker's own service account and image):** gpubox's copy, one `aws s3 cp --recursive`, took 158 s (~415 MB/s). The same pod ran four more copies. The CLI's defaults took 151 s, 64 concurrent requests 158 s, 128 requests 173 s, and boto3 with 16 files x 16 threads in one process 192 s. The local disk writes 20 GB in 2.8 s. 8 CLI processes, one file each, took 31 s, and 16 processes 20 s (3.3 GB/s). One Python process is the cap, not the network, the disk or request concurrency. The image's CLI is v1 (no CRT), with no awscrt or s5cmd.
- **Change:** S3 mode's copy lists the prefix and runs one `aws s3 cp` per object, 16 at a time on a GPU worker (32Gi) and 4 on a CPU worker or the deps copy (1Gi). An empty prefix or a failed list fails the copy. The script was tested on the node: 16 processes 22.4 s, 4 processes 50.7 s, and an empty prefix exits 1. The render's lint accepts only that script and those counts.
- Staging 65.5 GB through this machine took 8.8 min. The deploy from approve to serving took 16 min: 6 min to a scheduled p4d, the copy, then 6 min of vLLM load.

## 2026-11-02 — First-user review applied; Apache-2.0

- **Review (workflow, 3 lenses: a newcomer following the README, an agent using the skill, a buyer deciding):** 31 findings, 28 verified by an adversarial check.
- **Applied 27:** the README gets Security at a glance, Status (alpha) and Limits. It also gets a "What touches your account" table (what bills at rest, what removes it), and an EKS and HyperPod section. It adds the AWS CLI and a Hugging Face login as prerequisites, names the template file the admin needs, and says how to remove gpubox. It says who runs `bootstrap print`: the identity you deploy with, which becomes DeployPrincipals. The skill says a gated command exits 3 and that this is not a failure. It lists the exit codes, keeps `config set`/`unset` and `cluster create` out of the "run the fix yourself" rule, and says where top-level toml keys go. `--on together|fireworks|groq`, never built, are gone. docs/README.md describes today's product.
- **Licence (human):** Apache-2.0, `LICENSE` plus `license` in pyproject.toml.

## 2026-11-02 — The reaper takes dead test deployments' leases and EKS copies

- **Found (read-only):** the test bucket held 16 leases nothing would take. 12 were `test_t2_leases`' own, under `leases/spike/<run>/`. The sweep took `spike/` only, and their made-up holders don't start `test-`. 4 were two dead EKS test deployments' (2026-10-27 and 10-28), on their weights and their own `bundles/eks/<id>/` copies (1.78 GB). An EKS deployment's ID carries no test prefix, and once its cluster is gone it has no tagged resource. So the sweep never knew it was a test's, and `--verify` didn't name the copies, because those leases held them.
- **Fix:** `T2.cli` marks each deployment in the test HOME's index in `<.integration>/deployments/<id>`. The session sweep takes marked deployments' leases and `bundles/eks/<id>/` copies. It clears the marks after a sweep that leaves nothing. Both sweeps take `leases/spike/`, and one run's is `leases/spike/<run>/`.
- **Real:** I marked the two dead deployments by hand. A dry run listed exactly their 4 leases and 2 copy prefixes plus `leases/spike/`, and the shared weights stayed. `--verify` deleted them, a second `--verify` was clean, and the bucket has 0 leases.

## 2026-11-02 — The SageMaker GPU tests default to p4d; HyperPod testing stops

- **The human's call:** every GPU test runs on p4d, which the human wrote as p4dn, read as p4d.24xlarge. HyperPod then refused p4d on its quota of 0, because ML capacity isn't EC2 capacity. After that the human said no more HyperPod testing is needed. The research doc keeps HyperPod as not measured.
- **SageMaker endpoints:** `GPUBOX_AWS_LLM_INSTANCE` defaults to ml.p4d.24xlarge, which was ml.g6.xlarge, at endpoint quota 61. `test_t2_ray_cuda` pins it. A read-only check came first.
- **Not moved:** training jobs stay on ml.g6.xlarge, because the account's p4d training-job quota is 0 and no request was made. The shared EKS cluster's GPU tests stay on g6.xlarge. Its rule is the spot `gpu-mixed-node-pool` with at most 1 GPU. gpubox's own cluster tier already runs on p4d.
- Unit and local gates only. The moved T2s run real at the end (e2e at the end).

## 2026-11-02 — HyperPod on p4d: refused on quota; the plan now reads default quotas

- **The human's call:** launch with HyperPod directly, which means no quota pre-check, and use p4dn for every GPU test. AWS has no p4dn, so this reads as p4d.24xlarge. The HyperPod frame's GPU group is now ml.p4d.24xlarge, which was ml.g5.xlarge. Its GPU limit is 3 h, and its zones follow the GPU type. The frame no longer pre-checks the GPU group's quota. `test_hp_gpu.py` gets `test_3b`, the cross-target LLM benchmark with 8 one-GPU copies held. HyperPod doesn't fill a node by itself, because the group's other GPUs may be a teammate's.
- **Run (15:53–16:12):** `gpubox cluster create` built the stack and add-ons. CreateCluster then refused: "ml.p4d.24xlarge for cluster usage is 0 Instances". All 5 tests errored at setup, and `reap --verify` left nothing. The account's p4d capacity reservation is an EC2 ODCR. EKS Auto Mode launches into it, but HyperPod takes only on-demand, spot or a SageMaker training plan, as SageMaker endpoints do. A quota increase request (desired 1) is pending. The human: let it run, and rerun HyperPod on p4d when it is granted.
- **Product fixes:** (1) the cluster plan read only ListServiceQuotas' applied values. So a quota never changed from its default, here 0, went unchecked, and the apply failed 17 minutes in. `quotas_of` now reads ListAWSDefaultServiceQuotas too, and the applied value wins. A live check gave p4d cluster usage 0. (2) A ResourceLimitExceeded error's fix now says to request the quota, not to check the profile.
- **Next:** the HyperPod p4d leg when the quota is granted. Then move the SageMaker, EKS and training GPU test defaults to p4d.

## 2026-11-02 — Result: on the same filled p4d, EKS matches SageMaker

The run used the 8B chat model (a test fixture) with `gpus = 1` on an 8-GPU p4d.24xlarge, and kept every copy. SageMaker's IC filled with 8 copies. EKS Auto Mode filled with 8 warm Ray Serve LLM copies, benchmarked from inside the cluster (b27a873e, b7aa846c). Every call returned 256 tokens. Evidence: `docs/spikes/bench/xtarget.json`.

| in flight (achieved) | tok/s SageMaker / EKS | TTFT p50 | ITL p50 |
|---|---|---|---|
| 1 | 72 / 73 | 139 / 114 ms | 13.4 / 13.2 ms |
| 4 | 288 / 294 | 136 / 112 ms | 13.4 / 13.2 ms |
| 16 | 1128 / 1146 | 153 / 114 ms | 13.4 / 13.3 ms |
| 64 (59.7 / 59.9) | 3892 / 3936 | 259 / 256 ms | 14.0 / 14.2 ms |

- **Per GPU and per node the two targets serve the same.** EKS reached the first token 25 to 40 ms sooner at low load.
- **What closed the gap, step by step:**
  - the benchmark now reaches its steps and reports `in_flight`.
  - an LLM's Ray head is 4 CPU / 28 GiB.
  - EKS fills a pinned multi-GPU node with k copies. It starts all of them and keeps them on warm.
  - the EKS benchmark measures from a pod inside the namespace, not through `kubectl port-forward`, which caps at about 2700 tok/s.
- **Deploy time:** SageMaker 677 s. EKS 882 s, its first run on the default image.
- Next: HyperPod, then the write-up in `docs/research/`.

## 2026-11-02 — The EKS benchmark measures from inside the cluster

- b27a873e: on EKS, `gpubox recommend --benchmark` now runs its load from a short-lived CPU pod in the deployment's namespace. It no longer goes through `kubectl port-forward`, whose ceiling is about 2700 streamed tok/s. The pod uses the head's image and placement, has no ports or token, and carries the label `gpubox/benchmark`. gpubox deletes it on every exit. A stdlib client (`bench_client.py`) prints each call's raw timings, and gpubox computes the steps with the same statistics as before. The card says it runs the pod. The k3d tier ran it for real. Its first real EKS run was refused Forbidden, because `kubectl apply` needs `patch` on pods and the person has only create and delete there. The k3d runner's broader rights hid it. The client pod is now made with `kubectl create`, because a leftover is deleted first. Next: the EKS leg on p4d again.

## 2026-11-02 — The 64-step gap on EKS is `kubectl port-forward`, not the node

On a held cluster I deployed the 8B model warm, with 8 copies on one p4d. All 8 GPU workers landed on the same node. The run kept 64 streams full for 120 s:

| where the client ran | tok/s | TTFT p50 | ITL p50 |
|---|---|---|---|
| inside the Ray head pod (no forward) | 4130 | 159 ms | 14.6 ms |
| on this machine, through `kubectl port-forward` to the Serve service | 2690 | 424 ms | 21.9 ms |
| SageMaker's filled p4d (its HTTPS runtime) | 3892 | 259 ms | 14.0 ms |

- Serve spreads 64 streams across 8 copies well. In the cluster, EKS serves a little more than SageMaker on the same node. The benchmark's 2748 tok/s was the forward's ceiling. `kubectl port-forward` carries every connection over one stream through the API server, so it caps an LLM's streamed tokens at about 2700/s.
- What it means: `gpubox invoke`, the benchmark and the UI's proxy reach EKS through that forward. Callers inside the VPC (an internal NLB, other pods) don't hit the cap. Next: the benchmark says so on EKS, or runs its load from inside the cluster.

## 2026-11-02 — A filled p4d on EKS against SageMaker's, same model

The warm filled node kept 8 GPU workers before and after the benchmark (3031d264). Evidence: `docs/spikes/bench/xtarget.json` ("eks-auto", "sagemaker").

| in flight (achieved) | tok/s SageMaker / EKS | TTFT p50 | ITL p50 |
|---|---|---|---|
| 1 | 72 / 72 | 139 / 180 ms | 13.4 / 13.2 ms |
| 4 | 288 / 288 | 136 / 178 ms | 13.4 / 13.2 ms |
| 16 (15.8 / 15.8) | 1128 / 1124 | 153 / 181 ms | 13.4 / 13.3 ms |
| 64 (59.7 / 60.8) | 3892 / 2748 | 259 / 304 ms | 14.0 / 21.8 ms |

- The two targets are the same up to 16 in flight. EKS adds about 40 ms to the first token, through Ray's proxy and the forward. At 64 EKS gives 70% of SageMaker's tok/s. 21.8 ms a token over 8 copies means one of two things. Either the calls aren't spread evenly, which is Ray Serve's router, or the path in is the limit. That path is one `kubectl port-forward` and the head's proxy, against SageMaker's own HTTPS runtime. Next: tell the two apart on a held cluster.

## 2026-11-02 — A warm filled EKS node keeps all its copies

- The 8-copy p4d run (320048f1) still measured one copy at 64 in flight (2029 tok/s, 25.3 ms). All 8 started. But the sweep's low steps (1 and 4 in flight, about 11 min) outlasted Serve's 600 s downscale delay, so idle copies went before the 64 step.
- 3031d264: on a filled node the warm preset (idle off) keeps `min` = k, because the node bills whole while it runs. Scale to zero still follows load. The EKS benchmark leg deploys warm, as SageMaker's instance keeps its 8. It also records its worker count before and after. Next: that run.

## 2026-11-02 — A filled EKS node starts with all its copies

- The EKS leg's rerun on p4d with only the ceiling raised (ee1c29b3) still served 64 in flight on one copy: 2022 tok/s at 25.3 ms a token, 60.8 in flight. Serve adds replicas only after its upscale delay. Each new GPU worker loads the model for minutes, so a 38 s step never saw them.
- 320048f1: a filled node's Serve config starts with all k copies (`initial_replicas` = k), as SageMaker's k copies per instance do. The node bills whole from its first copy. Load then scales them down toward `[scale] min`. A wake from zero starts with one copy. Next: the EKS leg once more, to show 8 copies serving on one p4d.

## 2026-11-02 — Settled: per GPU the targets are the same; SageMaker filled the node, EKS used one GPU of it

- Same 8B model on one A100 with 64 streams kept full, inside the pod, on a held EKS p4d:

| engine | tok/s | ITL p50 |
|---|---|---|
| SageMaker's own vLLM DLC (its args: port, its middleware, model, dtype, max_model_len, memory) | 2268 | 26.1 ms |
| `vllm/vllm-openai` v0.31.0 | 2308 | 26.2 ms |
| the AWS Ray LLM image's vLLM 0.26 | 2298 | 26.3 ms |
| Ray Serve LLM | 2300 | about 25 ms |
| any of them at 8 streams | - | about 14 ms |

- SageMaker's 3892 tok/s at 14 ms came from gpubox filling the p4d. `gpus = 1` there serves 8 copies, one per GPU, and SageMaker spread 64 streams about 8 per GPU. On EKS the same app serves one copy, because `[scale] max` defaults to 1, while the p4d node bills 8 GPUs. The two corrections above were steps toward this. Neither the load shape nor the engine was the cause.
- Merged (ee1c29b3): on EKS a worker pinned to a multi-GPU type with no `[scale] max` now fills its node with copies, k = node GPUs // copy GPUs (`eks-fill` card line), as SageMaker does (the human's 2026-10-23 "fully utilize the whole node"). Next: the EKS leg again on p4d, to show the filled node serving.

## 2026-11-02 — (Superseded above) The benchmark keeps every step full now

Two plain vLLM pods ran on one held p4d, each on its own GPU, with no Ray Serve. Inside each pod the run kept 64 streams going for 120 s:

| engine | 8 streams ITL | 64 streams tok/s | 64 streams ITL |
|---|---|---|---|
| the AWS Ray LLM image's vLLM 0.26, run directly | 14.0 ms | 2298 | 26.3 ms |
| `vllm/vllm-openai` v0.31.0 | 13.9 ms | 2313 | 26.1 ms |
| Ray Serve LLM (the hold before) | 13.9 ms | 2300 | 24 to 25 ms |

- Neither Ray nor the vLLM version is the cost. SageMaker's 13.7 ms at 59 in flight came from the benchmark's rounds. In a round all 64 prefills land together, then the batch decodes with nothing new arriving. When the load stays full, new prefills mix into every decode step, which is what a real service sees. Ray Serve's ingress admitted a round's calls over about 1.5 s, so EKS mixed even in rounds.
- `bench.load` is now a continuous closed loop. Each worker sends its next call when its last one ends, as `vllm bench serve --max-concurrency` does. Next: rerun both legs with it for the comparison.

## 2026-11-02 — Correction: at a true 64 in flight, SageMaker is 1.8x faster per token than EKS

The fixed benchmark (de8537be) reran SageMaker on the same model and GPU:

| in flight (achieved) | tok/s SageMaker / EKS | TTFT p50 | ITL p50 |
|---|---|---|---|
| 1 | 72 / 72 | 141 / 191 ms | 13.4 / 13.1 ms |
| 4 | 288 / 277 | 134 / 302 ms | 13.3 / 13.3 ms |
| 16 (15.7 / ~16) | 1121 / 918 | 180 / 589 ms | 13.3 / 14.6 ms |
| 64 (58.9 / ~62) | 3831 / 1945 | 376 / 1463 ms | 13.7 / 25.6 ms |

- The entry below was wrong to say the targets match at equal load. SageMaker's vLLM 0.31 keeps 13.7 ms per token at 59 in flight. Ray Serve LLM on EKS, with vLLM 0.26 or 0.27, takes 25 ms at 64. The cause is on EKS's worker, because the head, the forward and tracing were ruled out. What's left is the vLLM version or Ray Serve LLM's Ray executor. Ray Serve LLM requires that executor, and it used 50 to 58% CPU on the worker. Next: tell the two apart on a held cluster, by running vLLM in-process on the same worker.
- The SageMaker leg's run: `docs/spikes/bench/xtarget.json` ("sagemaker", with `in_flight`).

## 2026-11-02 — Why EKS looked slower at 64 in flight: the SageMaker run never reached 64

Found on a held Auto Mode cluster, with the same 8B model on one A100. A stdlib client inside the head pod kept 64 streams going for 120 s, and used no port-forward:

| run | tok/s | TTFT p50 | ITL p50 |
|---|---|---|---|
| gpubox's default (AWS Ray LLM, vLLM 0.26, tracing on, head 2 CPU / 11 GiB) | 2300 | 852 ms | 24.2 ms |
| tracing off, head 8 CPU / 28 GiB | 2310 | 736 ms | 24.8 ms |
| upstream `rayproject/ray-llm:2.59.0` (vLLM 0.27), tracing off | 2303 | 733 ms | 25.0 ms |
| the same image at 8 streams | - | 322 ms | 13.9 ms |

- **What it isn't:** the head, which used about 5% CPU under load, the port-forward, tracing or the vLLM version. Ray Serve LLM refuses any vLLM executor but Ray's (`distributed_executor_backend != 'ray' is not allowed`).
- **What it is:** the benchmark under-loaded SageMaker. Its step labelled 64 achieved about 32 in flight (8.33 rps x 3.87 s), and 16 achieved about 12, while EKS achieved 62 and 16. The SageMaker clients' pool holds 48 connections. So SageMaker's 14 ms per token was then batch 32. (Corrected above: at a true 64 SageMaker still gives 13.7 ms.)
- **Fixes, merged (de8537be):** a pool that covers the largest step, an `in_flight` figure per step, and the LLM head default raised to 4 CPU / 28 GiB. The first 11 GiB head on its 16 GB node thrashed again (IO pressure 93%, GCS timeouts) until KubeRay killed it. The 28 GiB head started cleanly (human 2026-11-02: the head needs a good CPU and memory config). The SageMaker leg then runs again.
- **Smaller finding:** gpubox's deploy stopped at its 15 min worker wait while KubeRay was still restarting the starved head. With the bigger head that wait isn't reached.

## 2026-11-01 — The LLM benchmark on EKS Auto Mode, beside SageMaker

- Same 8B model, one A100 of a p4d on the GPU pool, with gpubox's default Ray LLM image (vLLM 0.26). Deploy took 882 s (SageMaker: 677 s). Every call returned 256 tokens. Evidence: `docs/spikes/bench/xtarget.json` ("eks-auto").

| in flight | tok/s SageMaker / EKS | TTFT p50 | ITL p50 |
|---|---|---|---|
| 1 | 70 / 72 | n/a / 191 ms | n/a / 13.1 ms |
| 4 | 273 / 277 | 140 / 302 ms | 13.3 / 13.3 ms |
| 16 | 888 / 918 | 173 / 589 ms | 13.3 / 14.6 ms |
| 64 | 2132 / 1945 | 300 / 1463 ms | 14.0 / 25.6 ms |

- Throughput is the same up to 16 in flight. EKS adds 100 to 400 ms to the first token there. At 64 it decodes at half the speed per token. The cause is open. It is either the engine's own settings (vLLM 0.26's defaults against 0.31's), or Ray Serve's proxy and the port-forward batching the stream. Next, read both engines' effective settings and the EKS engine's own metrics.

## 2026-11-01 — The LLM benchmark's first real run: SageMaker, one A100

- An 8B chat model (a test fixture) ran on one GPU of an ml.p4d.24xlarge with `gpubox recommend --benchmark`. Each call streamed 256 tokens, and every call was complete. Output tokens/s were 70, 273, 888 and 2132 at 1, 4, 16 and 64 in flight. TTFT p50 rose from 140 ms (4 in flight) to 300 ms (64), with p95 486 ms at 64. Inter-token latency stayed 13 to 14 ms. Evidence: `docs/spikes/bench/xtarget.json` ("sagemaker").
- **Two findings, fixed:**
  - The first try was refused `not-serving`, which was correct, because a fresh deploy's idle tail ends inside an LLM's run. The skill now says to deploy with `[scale] hold = "1h"` for an LLM benchmark on SageMaker, and the test does.
  - At 1 in flight, 300 s gave 82 calls, short of the 100 a p50 needs. The LLM steps are now 400 s each, at most 2360 s.

## 2026-11-01 — The benchmark on EKS, with tokens/s and TTFT for LLMs

- `gpubox recommend --benchmark` runs on EKS deployments too, including apps on a gpubox-made cluster. Its calls go through the same `kubectl port-forward` that `gpubox invoke` uses.
- For a streaming chat contract, each call is a streamed chat completion: 256 tokens with `ignore_eos`, and a salted prompt of about 512 tokens. Each step reports output tokens/s, TTFT p50/p95, inter-token latency p50 and request latency. A reply that isn't 256 tokens fails as `short-output`.
- On EKS the card says the run bills only the deployment's own running time, and the dollar bound is unknown there.
- Unit tests cover it against a real streaming server on 127.0.0.1, and the k3d tier runs the real CLI. Neither the SageMaker nor the EKS LLM stream has run against a real engine yet. The four-target evidence run is next.

## 2026-11-01 — Plan: the LLM benchmark on every target

- `gpubox recommend --benchmark` covers SageMaker only and counts whole requests, so nobody can compare the target speeds measured so far. Plan `docs/plans/2026-11-01-llm-benchmark-across-targets.md` puts the benchmark on EKS and cluster deployments, with TTFT, inter-token latency and tokens/s for LLMs. It then runs one controlled run on the same model and GPU per target. ml-review checked the method: fixed 256 output tokens, checked per reply, engine settings read from each engine's log, and the client's path measured against the engine's own metrics.

## 2026-11-01 — The cluster's failure branches, provoked for real; the missing traces were a test's first page

- **Coverage:** `targets/cluster` was 84% (steps), 87% (target) and 94% (synth), because only happy runs reached it. New tests make the failures happen for real. Unit tests cover the pure refusals: a stale or tampered approval, a moved HyperPod chart tag, and a wait run out. k3d covers a real failing helm install, which names the operator's pods. npm covers a lost cache-install race. `tests/integration/hyperpod/test_refusals.py` runs in `make test-cluster`. It uses a region the account never opted into, a region that doesn't exist, the read-only profile's denied writes, a deployment ID with nothing behind it, and the live cluster read as another app's. Its only writes are a scratch stack whose wait condition times out and one tagged SSM parameter for delete's verify, and it deletes both. The frame tests passed by hand on a held cluster, then in `make test-cluster` (30 passed). A read-only `gpubox cluster create` and `delete`, approved, are marked failed and down-incomplete. A stack that fails to delete twice is named. On k3d, a --no-gpu resume deletes the GPU NodePools, which are Karpenter's kind from a schema-free CRD. **The coverage gate passes: 0 of 123 files under 95%, 98.35% of lines, 99.78% of functions.** HyperPod-only branches still come from the HyperPod tier's earlier data.
- **Not reachable, left uncovered:** the KubeRay chart's pinned sha changing, an EKS auth mode gpubox never sets, and a vpc-cni below the floor. Also a busy port held by a non-loopback listener, which would be an exposure. Also a HyperPod cluster that really fails, and the approval's account check behind the hash check.
- **App Signals "0 services":** the agent had exported the echo's data, and Application Signals listed it, but on page 2. `ListServices` returns 20 a page, and the shared account now has 40. `test_2a` now reads every page. X-Ray's trace summaries stay 0, because the account's Transaction Search indexing rule is 0%. The test counts them and doesn't require them.

## 2026-11-01 — TEI's GPU rate measured: 154, not the 400 estimate

The SageMaker tier's TEI GPU T2 on ml.g6.xlarge measured 223.65 inputs/s for its 91.6 MB fixture at 512 tokens, and 154.04 at REF_BYTES. `engine_env.REF_IPS["gpu"]` had been the estimate 400 until such a run, which is 2.6x too high. So a GPU TEI copy's queue (MAX_CONCURRENT_REQUESTS) took more work than it clears before SageMaker's 60 s reply cap. An overloaded copy then timed out instead of answering 429 early. The value is pinned to 154 against the new record (`docs/spikes/te/tei-throughput.json`). Its CPU rerun read 1.925, and the 1.89 pin stays. The same run's idle-wake and keep-warm records are refreshed too.

## 2026-10-31 — The instance catalog regenerated against AWS

The SageMaker tier's `test_every_shipped_catalog_value_is_awss` found 370 differences. The catalog taken from the efa branch was generated before its `efa` field covered the training rows (210). Since then AWS added 16 training types and 48 rates, among them p6-b200 and p6-b300. `scripts/sagemaker_rates.py write` regenerated it with read-only reads. `check` now says every value matches AWS.

## 2026-10-31 — A stopped tier's late create, reaped

The SageMaker tier I stopped at 13 of 106 left `gpubox-warm-06f326` (one ml.c6i.xlarge). A worker created it a minute after the stop, after the verify sweep had already passed. A read-only look during the rerun found it, and `reap --run warm-06f326 --apply` reaped it. `docs/verification.md` now says to verify again after stopping a tier, and not to run GPU tiers in parallel.

## 2026-10-31 — Fresh paid tiers for the coverage gate

The four paid tiers ran in parallel from worktrees on main of 2026-10-30, before the S3 no-second-copy change. Shared EKS: 17 passed, 3 skipped (1 h 10 min). The Auto Mode cluster tier: 14 passed (1 h 49 min). The HyperPod cluster tier: 22 passed, 14 skipped (4 h 21 min), with its S3-mode rungs on the reaper-marker role tagging. The last session's `reap --verify` left nothing. The SageMaker tier stalled. Its GPU T2s share `gpu.lock` with the cluster tiers' GPU rungs, so one waited the full 3 h, and I stopped it at 13 of 106. It also showed a stale T2 assertion. fill-node read the idle alarm's MetricName, and the alarm is FILL metric math since the idle-wake fix. That is now fixed. The keep-warm pair errored outside `AWS_REGION=us-east-1`, as documented. Evidence (eks-m4b, frame, m4e) updated. **Next:** the SageMaker tier alone, keep-warm with its region, then the gate.

## 2026-10-30 — EKS S3 mode: no second copy of the weights

Per the human's ruling, the worker copies the weights from where they are staged. The deployment's own prefix holds only its deps and manifest. The Pod Identity role also reads that model revision's staged weights. The plan's `pod-identity-policy` line asks the admin to apply the policy again when the worker's source moves. Unit tests cover the render, the lint's refusals, the role's policy and the card line. **Next:** a live check in the next HyperPod or cluster tier's S3-mode rungs.

## 2026-10-30 — The k3d quota test follows the 2-CPU head

The coverage run's k3d failure was a stale test. `test_a_cluster_change_that_cannot_fit_is_refused_at_plan` counted a 1-CPU head, but the head asks 2 since the M4g sizing. So the namespace used 4.5 CPUs, not 3.5, and the wait never matched. It now sets a 5-CPU quota and waits for 4.5, and it passes on k3d. The run then hit its 3 h limit only because the k3d tier is long, and the scale-to-zero test alone is 22 min. The next coverage run gets more time.

## 2026-10-30 — `[eks] efa`: EFA as an opt-in

Per the human, EFA is an option even though serving gained nothing. `[eks] efa = true` asks for each GPU worker's EFA devices, from the catalog's `efa` field, which came from the efa branch and is now on main. It is refused on a type without EFA and on a HyperPod group. The card line says what it does and doesn't buy. Unit tests cover it. The request shape is the one the EFA spikes ran live on Auto Mode, where NCCL chose `NET/Libfabric`. The skill documents it.

## 2026-10-30 — The reaper takes the S3-mode test roles by a marker, not a name

The spike's leftover check found 58 S3-mode test roles from Oct 26-29 still in the test account. The tests passed `-d hp-<run>-s3` to `gpubox init`, which takes no ID, because init picks `<app>-<hex6>`. So the roles were `gpubox-eks-<random>` and never matched the reaper's exact names. Now the test records the role's name for `Frame.down` before its create-role. It tags the role right after with the run and a harness-only marker (`gpubox:test-role=pod-identity`). The reaper takes a `gpubox-eks-*` role only with both. A person's own role never carries the marker. The human approved deleting the EFA spike's leftovers: its role, the 470 GB weights cache and the deployment's 470 GB copy. That is done.

## 2026-10-30 — The namespace drop lists RayServices as admin

The EFA retest hold's teardown showed why the RayService listing failed on EKS. It ran as the runner, whose kubeconfig's `aws eks get-token` needs the frame's AWS profile files. Only the admin calls carry those files, hence `ProfileNotFound`. The listing, the deletes and the RayCluster wait now run as admin, like the rest of the namespace's lifecycle. The reaper still cleaned the run (`reap --verify`: nothing left). Checked on k3d.

## 2026-10-30 — EFA retest: why it buys nothing; S3 mode timed at 470 GB

The human asked to retest EFA. On a third held cluster (2 reserved p4ds) the 235B deployed in S3 mode with EFA. A torchrun NCCL bench ran in both workers. At decode's message sizes a cross-node all-reduce costs about 250 µs on EFA and TCP alike. EFA wins only for large transfers. So the no-EFA decision stands, now with its cause. S3 mode's first deploy took 1 h 50 min to serving: 65 min staging through this machine, an 11 min copy into the deployment's own prefix, 15.6 min per node from S3, and 12 min vLLM load. The run also found the region check's AWS_PROFILE crash, now fixed. **Next:** faster S3 copies to the node, and no second full copy per deployment.

## 2026-10-30 — The region check no longer reads AWS_PROFILE

Found on the EFA retest hold: an S3-mode EKS approve crashed `ProfileNotFound` before any write. `offered_in` reads botocore's region lists from a Session whose config is /dev/null, but the Session still took AWS_PROFILE, which the empty config doesn't hold. It now ignores the variable. A unit test runs the check in a fresh process with a missing profile set.

## 2026-10-30 — Weights of 100 GB or more wait for S3 mode

Per the human's ruling, an EKS plan that would use ConfigMap mode for weights of 100 GB or more stops `big-weights-need-s3`. The fix is S3 mode's bootstrap, or `ship = "configmap"`. A unit test covers the stop, the opt-out and the size line. The skill's S3 mode paragraph says it. **Next:** time 470 GB staged through this machine on the EFA retest hold.

## 2026-10-30 — Checked: an LLM's in-place redeploy on a full GPU completes

The TP/PP spike raised a worry: Serve keeps the old copy's GPUs until the new one runs. A live check used a 0.5B test model on 1 GPU, with `[scale] max` 1 so the worker group couldn't grow. It then set `[engine_args] max_num_seqs = 64` and deployed. The plan said eks-in-place. Serve stopped the old replica, and the new one took the GPU, because nothing else was pending. The deploy's smoke passed about 4 minutes after the apply, with max_num_seqs 64 live. The spike's deadlock needed more copies at once (1 to 4) on GPUs that were all taken. gpubox's redeploy meets that only if `[scale] min` grows past what the node pool can add.

## 2026-10-30 — Wake lines name a multi-node copy's workers

The idle, start, unchanged-redeploy and in-place cards said a wake brings "one worker". With a copy over N nodes it brings N workers, each on its own node, and each billing. `target.for_copy` now words them "one copy's N workers, a node each," from the RayService (render.copy_nodes). One node a copy keeps the words as they were.

## 2026-10-30 — `gpubox idle off` brings back the deployed minimum

`idle on` wrote `min_replicas: 0` over a `[scale] min` of 2. So a later `idle off` gave 1, and a min above 1 read as neither on nor off in status. The RayService now carries the deploy's min as `gpubox/min-copies`, which the lint checks. `idle off` restores it, and any min of 1 or more reads as off. A deploy from before keeps the old 1. The CLI's idle text needed no change. Its 20 minutes is Serve's 900 s plus the autoscaler's 300 s, computed from the render.

## 2026-10-30 — The test frame drops its RayServices before the namespace

All three holds today ended with "_drop_namespace: namespace gpubox-test is still there 600 s after its delete". Its conditions said why: `ray.io/gcs-ft-redis-cleanup-finalizer` on the RayCluster. With GCS fault tolerance KubeRay runs a Redis cleanup Job before it lets a RayCluster go. A Terminating namespace refuses that Job, so nothing went until the cluster delete took the lot. The reaper found nothing left each time. `kube_harness.delete_namespace` now deletes each RayService and waits for the RayClusters first, then the namespace. `gpubox down` already goes in that order. On the next EKS hold the namespace still stuck the same way, so the RayService listing there must have failed without a word. Only a missing resource type now counts as "no KubeRay", and anything else raises with kubectl's stderr. On k3d, with real KubeRay, the step listed and dropped the RayService first, and the test passed.

## 2026-10-30 — An LLM's requests are traced (vLLM's own span)

With [eks] tracing on, an LLM's engine_kwargs get `otlp_traces_endpoint` = the CloudWatch add-on's agent, which the linter pins. A live run used a held cluster with a 0.5B test model on one reserved p4d GPU, because g6.xlarge had no capacity in the zone. vLLM started with the endpoint. X-Ray showed its request spans under the deployment's service, with `gen_ai.latency.*` and `gen_ai.request.*` attributes. The tunnel ran the whole 43 minutes without a restart, so its self-heal path is still only unit-tested.

## 2026-10-30 — The cluster tunnel heals itself

`gpubox cluster tunnel` now probes its forward end to end every 30 s, with a TLS handshake through 127.0.0.1. It starts the SSM session again after 3 misses, or when the plugin exits. Tests cover three cases. A real local TLS server answers. A server that accepts and closes, which is what the dead session did, does not answer. The hold loop restarts a real process after 3 misses and stops both at Ctrl-C. A live check comes on the next cluster run.

## 2026-10-30 — EFA tested on 2 reserved p4ds: works, buys nothing; not shipped

The run used a new held cluster with branch `efa`. Auto Mode launched the p4ds with 4 EFA devices once the worker asked for `vpc.amazonaws.com/efa`. A request for hugepages as well blocked the launch. NCCL selected the efa provider with GPUDirect RDMA on all 4 NICs. On the same nodes, EFA against `NCCL_NET=Socket`: TP8·PP2 decode 73.1 against 73.3 tok/s, TTFT with unique 6k-token prompts 0.72 against 0.76 s, and 4 clients 158 against 159 tok/s. TP16 over EFA gave 14 tok/s, and TCP 16. EFA is not shipped, and the branch is kept. The run also found that the frame's SSM tunnel stopped carrying API calls ~15 minutes in. The listener stayed up, every call gave EOF, and the public endpoint worked. gpubox commands through its kubeconfig failed, so the spike continued through the IAM-authenticated public endpoint. Follow-up: `gpubox cluster tunnel` should notice this and restart its SSM session. Trace correlation is closed. X-Ray trace 1-6ae46286-… and its two CloudWatch lines share the trace id. An unsampled request's lines carry an id X-Ray has no trace for, which is the X-Ray sampler's choice.

## 2026-10-30 — Trace ids in plain-text logs, checked live

The human asked why no log appeared with the trace. A spike ran on the held cluster with the CPU echo app. No log line carried a trace id. The injected SDK's OTel handler dropped every app `logging` line. The LLM's only spans were vLLM's jinja2 renders. The logging instrumentation's own correlation (`OTEL_PYTHON_LOG_CORRELATION`) worked, but it printed the Ray dashboard's access line for every health probe. Fix: the runtime's replicas stamp trace_id= and span_id= on the app's log lines in plain text (human: no JSON). They also log one line per request inside its span, and jinja2 spans are off. Live, both lines reached CloudWatch with the trace id, and there was no probe noise. FastAPI's instrumentor stays off, as the proven cause of the pickle failure. Threading stays on, because it carries the span to the model thread. Next: a request span for the LLM path.

## 2026-10-30 — Large LLM spike, step 5: the TP/PP matrix on 8 reserved p4ds

The human asked for a test on more nodes, 8 are fine, with different pp. The 470 GB model ran on 8 p4d.24xlarge from the reservation, with every layout on all 8 nodes. A patch of the live serveConfigV2 switched layouts, with no new download. At 64 clients: 4 x (TP8·PP2) 1991 tok/s, 2 x (TP8·PP4) 1790, 1 x (TP8·PP8) 1518, 4 x (TP16·PP1) 416, and 2 x (TP16·PP2) 336. All 3,208 calls gave 0 errors. Write-up: `research/2026-10-30-multi-node-llm-layouts.md`. Findings: PP across nodes costs little, TP across nodes over TCP is 4-5x slower, and more copies beat bigger ones, which is gpubox's current pick. The run also found the multi-node readiness bug (fixed a4ea03db). It found that a layout change can't roll on a full cluster, because Serve holds the old copy's GPUs. That is still to check against gpubox's own redeploy. A tracing spike on the same cluster found three things. The LLM's only spans are vLLM's jinja2 template renders, with no request span. No log line has a trace id, because `OTEL_PYTHON_LOG_CORRELATION` is unset and Serve's text formatter takes only standard LogRecord fields. With tracing on, ADOT's root LoggingHandler with logs export off drops an app's `logging` lines. FastAPI's instrumentor is the proven cause of Serve's pickle failure, because `_InstrumentedFastAPI` holds a WeakSet and locks. Threading is not the cause. The human: keep fastapi off, keep threading on, because it carries the span into the model thread. Next: EFA for TP 16 on a new cluster, and the tracing fixes in plain-text logs (human: no JSON logs).

## 2026-10-30 — a copy over several nodes is ready, not waking

On the 8-p4d hold, 4 copies of the 470 GB model (tensor parallel 8, pipeline parallel 2) served. But the deploy ended in a health timeout ("5 of 8 workers ready"), and `gpubox status` said waking forever. `gpubox invoke` would then refuse as waking. A read on the live pods gave the cause. Ray Serve runs its proxy only on nodes with a Serve replica, and a pipeline copy's second-stage node holds only vLLM's workers. KubeRay's worker readiness probe reads that proxy (`:8000/-/healthz`), so one worker a copy is ready, plus the ingress's. Fix: `status.counts` takes the copy's node count (`render.copy_nodes`). A ready worker stands for its copy's nodes, at most desired. Deploy's ready wait, status and invoke all read it. Checked on the live deploy: main says waking 5/8, and the fix says serving 8/8. A copy whose proxy node is down still reads waking.

## 2026-10-30 — cluster delete: the security group EKS leaves behind

The spike cluster's stack sat in DELETE_FAILED on its VPC ("has dependencies") for over an hour. EKS had deleted the cluster but left its own cluster security group (`eks-cluster-sg-<cluster>`, no rules, no ENIs, nothing referencing it). I deleted that one group by hand. It was tagged with the run's cluster, and the cluster was gone. CloudFormation's retry then took the VPC, and `reap --verify` is clean. Fix: the delete pre-step (`spec.stack_prestep`, used by `gpubox cluster delete` and the reaper) now also deletes the security groups tagged `aws:eks:cluster-name=<cluster>` in the stack's own VPC. While the cluster still lives, the delete is a DependencyViolation, and the step skips it without a word. On the DELETE_FAILED retry the cluster is gone and the delete goes through. The step never runs in a person's VPC (--vpc). The hold's teardown also timed out after 600 s while it waited for the namespace to go, because the cluster went first. Nothing was left.

## 2026-10-30 — Large LLM spike, step 4: the 2-node model scales out to 2 copies under load

The run used the same held cluster, with `[scale]` auto min 1 max 2, target 2 and scale_out_after 10s. It was a new RayCluster, with the head on a 32 GB node by the new 28Gi default. 16 concurrent long chat calls arrived. Serve upscaled 1 -> 2 copies, at 12.8 in flight per replica. The v2 autoscaler added 2 worker pods for the second copy's placement group, on 2 more reserved p4ds, 4 in all. Each pod fetched 470 GB and loaded it. The run reached `UPSCALE_COMPLETED` with 2 replicas running. It made 1280 calls with 0 errors over 22 min. I stopped the hold, and the reaper runs next.

## 2026-10-30 — Large LLM spike, step 3: a 470 GB model serves across 2 reserved p4ds

Pipeline parallel (b1b9ac41): Qwen3-235B-A22B-Instruct-2507 (470 GB bf16) was refused before as model-too-large on one p4d. It now plans as one copy over 2 p4d.24xlarge, with tensor parallel 8 per node and pipeline parallel 2. The v2 autoscaler made 2 GPU workers on 2 reserved nodes for the placement group. Each fetched the full weights from the Hub in under 10 min. The smoke and a chat call answered in about 5 s. There were two head findings. Ray's raylet start wait is a fixed 30 s (node.py, no setting), so a head on a cold node can die once, and KubeRay's second head then starts. An LLM head that spans nodes thrashed on a 16 GB node as the 8 GB one did, but was fine at head_memory 28Gi on a 32 GB node. An LLM head whose copy spans nodes now asks for 28Gi by default (`render.LLM_SPAN_HEAD_GIB`).

## 2026-10-30 — Cross-node pipeline parallel for EKS LLMs (unit-tested, not yet run on a cluster)

A model too large for one node now plans on EKS. TP is the node's GPUs. PP is the fewest nodes (2-8) that hold it by the single-node sizer. The worker group's maxReplicas is [scale] max x PP. The card says `eks-pipeline-parallel`. The plan is refused on HyperPod and past 8 nodes. KubeRay already mounts /dev/shm, so the pod template is unchanged. Unit tests use a synthetic 470 GB decoder on p4d.24xlarge (PP 2). Next: a real 2-node p4d run on the held cluster. It must show that the placement group spreads across worker pods, and that NCCL starts over the VPC network.

## 2026-10-30 — Large LLM spike, steps 1-2: a 72B serves on one reserved p4d

The run used a held Auto Mode cluster with the human's reservation. Step 1: the p4d's ephemeral storage is 7 TiB, because Auto Mode puts it on the local NVMe as RAID 0 when the NodeClass's 80 GiB is smaller. So NVMe GPU types need no disk change. Step 2: Qwen2.5-72B-Instruct (145 GB bf16), tensor parallel 8 on one p4d. A bug came up. The worker's `gpubox-weights` init container was OOMKilled at its 4Gi limit, because the Hub's xet downloader holds chunks in memory. KubeRay then deleted the pod as unhealthy every ~30 s. A GPU worker's fetch (Hub or S3) now gets 32Gi (`render.FETCH_LIMIT`). It runs before the worker's containers, so the node has the room. After the fix the 145 GB fetched in under 4 min, and vLLM loaded in about 6. The smoke and a chat call answered. Next: pipeline parallel across 2 p4ds.

## 2026-10-30 — `[eks] head_cpu` and `head_memory` override the Ray head's size

Human: let the person, or the skill, choose the head's size. Both keys parse as Kubernetes quantities with bounds and round-trip through `gpubox.toml`. Each key replaces the computed size where it is set. Below that size the plan warns `eks-head-small`. HyperPod's head pick and the card lines use the effective size. There are unit tests only, for the config, the render, the warning and the HyperPod pick. The skill's **Head** paragraph fits the pack budget, because other eks.md wording was trimmed. Next: the main session reviews and merges.

## 2026-10-30 — test-cluster with the reservation, try 2: 13 of 14, the GPU node reserved; cleanup verified

The GPU rung's worker landed on a `karpenter.sh/capacity-type: reserved` p4d, which is the new assert, and ran CUDA. test_2c's traffic-wake retry passed. Tracing failed only on timing. The SDK was injected in both pods, and X-Ray held 2 traces for the deployment. But Application Signals hadn't listed the service at 15 min, where try 1 listed it in time. TRACE_S is now 30 min. `reap --verify`: nothing left.

## 2026-10-29 — The cluster tier no longer tests scaling itself

Human: scaling is Ray's own, through Serve and the KubeRay autoscaler, so there is no tier test for it. test_2a now checks only what gpubox sets up: one warm replica with the head off the serve Service, and a head restart under load with every call answered (GCS FT). That is about 25 minutes less per run. The unit tests check the rendered [scale] settings.

## 2026-10-29 — `[scale]` drives Ray Serve autoscaling on EKS

The human chose `[scale]` over `[eks] max_replicas`, which is gone. `min`, `max` (1-64 on EKS), `target`, `idle_after` and the new `scale_out_after` / `scale_in_after` (1 s-1 h) map onto each scaled deployment's `autoscaling_config`. `routing` and `hold` are refused on EKS, and the two delays are refused everywhere else. The lint accepts any in-range [scale] render. The cards and `idle_tail` read the rendered values. `gpubox idle off` keeps the deploy's `min`. The skill (`references/eks.md`, **Scale**) is trimmed to stay in the pack budget. Unit tests and lint pass. There was no real-cloud run, and `test_auto.py`'s `scaled` fixture now uses `[scale]` without a run.

## 2026-10-29 — HyperPod tier from main: 22 of 22, the LLM serves; cleanup verified

`make test-cluster-hyperpod` from main (64485295): 22 passed, 14 skipped (the Auto Mode module), and `reap --verify` left nothing. test_3, the small LLM from the S3 cache, passed for the first time after four failed tries. The head was Ready on its 16 GB node (11 GiB). The v2 autoscaler waited for the head and asked for the g5 worker. With tracing on and no fastapi, Serve's OpenAI app built and answered. The spike's three fixes hold on HyperPod. The evidence and the re-recorded HyperPod fixtures are committed, and the unit tests pass on them.

## 2026-10-29 — test-cluster with the human's p4d reservation: 13 passed, 1 failed, 1 evidence error; cleanup verified

The `gpubox-gpu` NodeClass reached Ready with `CapacityReservationsReady`, and it found the reservation (p4d.24xlarge in its zone). The GPU rung launched a p4d and ran CUDA on its A100, where every earlier try hit InsufficientInstanceCapacity. The replica test and tracing passed. Three test fixes followed. test_2c's traffic-wake invoke at zero now retries for up to 15 min, because the first call outlasts invoke's 70 s while a node launches. The replica evidence counts worker nodes instead of naming them, because `record` refuses instance IDs. The GPU rung asserts a `reserved` node when GPUBOX_TEST_CAPACITY_RESERVATION is set. `reap --verify`: nothing left.

## 2026-10-29 — `gpubox cluster create --capacity-reservation`

- The human has a targeted ODCR for p4d.24xlarge in one zone, and asked for gpubox to work with a capacity reservation. `--capacity-reservation cr-<id>` is repeatable, refused with `--no-gpu`, and saved in cluster.json. The plan reads each one with DescribeCapacityReservations, in the person's own session. It refuses a reservation not found in the region, not active, not Linux/UNIX, not a g or p type, or in a zone EKS can't use. The cluster's zones, in its own VPC or with `--vpc`, always include its zone. The pools step copies Auto Mode's live `default` NodeClass into `gpubox-gpu` with `capacityReservationSelectorTerms`. Both GPU pools use it with `reserved` first. Without the flag nothing changes. The card names each reservation (type, zone, size), says whether it is paid used or not, and carries the open-ODCR warning.
- Unit tests only, on the pure parts, with no AWS. The cluster tier passes `--capacity-reservation` when the git-ignored `.env` sets `GPUBOX_TEST_CAPACITY_RESERVATION`. Next: a real `make test-cluster` with it, to see the p4d node reach `reserved`.

## 2026-10-29 — LLM head root cause found on a held spike cluster; fixed

The spike used a held Auto Mode cluster (test_hold.py), with the LLM deployed by hand. The head on an 8 GB node thrashed on the 7 GB image's page cache (110 MB/s re-reads, PSI ~90% full) and died in 3 min. GCS reached Redis fine. I patched the head to 12 GiB by hand. It then ran on a 16 GB node and was Ready in 43 s. The v2 autoscaler then asked for the GPU worker. Fix: an LLM head asks for 11 GiB (render.LLM_HEAD_GIB). With it, llm-head and autoscaler-v2 merged into m4g-scale.

## 2026-10-29 — test-cluster from m4g-scale, try 2: 10 passed, 4 failed; three test fixes, one capacity

- Replicas under load: scale-out to 2 worker nodes and the head restart worked. The only failed calls were Serve's backpressure 503, from the skeleton's `max_queued_requests=3`, which is PS4's shed-at-once. That answer is by design. The test now fails only on any other error.
- test_2c's invoke at zero: the fixtures' `wake = traffic` never reached gpubox.toml, because `rewrite_app` writes `wake` only when `wake_set`. That is fixed.
- Tracing: it ran after the 25-minute replica test, when the echo was at zero, so there was no worker pod to check. It now runs right after test_2.
- GPU rung: p4d.24xlarge InsufficientInstanceCapacity in us-east-1a and 1b for 30 min (EC2 capacity, not quota or code).
- Verify was skipped, because the llm-head HyperPod run holds stack-users. The reaper runs after it. Next: try 3.

## 2026-10-29 — test-cluster from m4g-scale, try 1: 12 passed, 2 failed

- **Replica autoscaling works on a real cluster.** Under 8 calls in flight, the idle-off echo scaled to 2 replicas on 2 worker nodes. The head was off the serve Service (its `ray.io/serve` label is false). test_2c's two-deployments-at-once also held.
- **Failed, test_2a:** 4 of 92 calls failed while the head pod was deleted under load. Each call's failure reason is now recorded, so the next run says what they were: a 5xx from the proxy, or a dropped forward.
- **Failed, test_2c:** a test bug. The echo apps had scaled to zero after the idle window, and the app's default wake needs consent. Both apps now set `wake = "traffic"`.
- The GPU probe waited about 6 minutes on g4dn.xlarge capacity, then ran. Later runs use p4d.24xlarge (main).

## 2026-10-29 — M4g replicas, head off the serve Service, head steps (branch m4g-scale)

- **Built:** `[eks] max_replicas` (1-64, default 1) drives Serve's `max_replicas`, `max_replicas_per_node: 1` past one, and the worker group's `maxReplicas`. That per-node cap is for code apps, not for an LLM. `excludeHeadPodFromServeSvc` is set with idle off only, and `gpubox idle` changes it. The head is sized in steps by the most workers: 2/4 GiB up to 4, 4/8 GiB up to 16, and 8/32 GiB past that. `AUTOSCALER_MAX_NUM_FAILURES=inf` is on the autoscaler container. A card line `eks-replicas` names what the extra workers bill. The lint holds Serve's max to the group's, and the skill's **Replicas** paragraph documents the option.
- **Differs from the plan:** the head stays in the serve Service with idle on, because at zero it is the only endpoint that wakes the deployment (product-decisions).
- **Tests:** unit tests for the render, the lint, the config, the card, the LLM and HyperPod's head pick. A real-tier `test_2a` in `test_auto.py` is written and not run. It covers scale out under load, head restart under load and scale in, and it adds about 25 min.
- **Next:** run `make test-cluster` for `test_2a`. The human decides whether to keep the head out with idle on too.
## 2026-10-29 — Any region (branch any-region)

- **What changed:** the region allowlists are gone (`sagemaker/aws.py` and `cluster/spec.py` REGIONS). Plan now does five things. It checks the region against botocore's endpoint data and the account's DescribeRegions answer. It reads an unpriced region's rates from the AWS Price List into `~/.gpubox/cache/rates`. It maps every region's DLC and TEI registries in `engines.lock.json`, and reads a pinned digest back outside the 18 checked regions. It takes EKS's three unusable zone IDs. It refuses `--hyperpod` where AWS lists no HyperPod rate. Bedrock takes any geographic profile prefix. Bootstrap 0.15.0-draft widens the runtime and training roles' registry pulls.
- **Read-only evidence (2026-10-29, the read-only test profile):** every pinned digest is in all 18 regions the test account has enabled. An eu-west-1 Price List read took 3.6 s, for 99 hosting, 161 training and 65 HyperPod rates, and 7 fixed parts. DescribeRegions refuses af-south-1 as not-opted-in.
- **Not run:** no real tier. `test_t2_regions.py` gained the Price List read and the enabled-region check. They run at the next `make test-aws`.
- **Next:** a real deploy in a region outside us-east-1 and us-west-2 when one is wanted.
## 2026-10-29 — [eks] tracing: per-workload ADOT injection through the CloudWatch add-on, on by default

- **Built:** `[eks] tracing` (default on) puts the add-on's Python injection annotation on both Ray pods, with `OTEL_SERVICE_NAME`, ServiceEvents off and Ray's own gRPC and aiohttp-client instrumentations off. The worker probe runs `python -I`. The add-on's Auto-monitor is off (`monitorAllServices: false`), because empty autoAnnotate lists alone return to it. The runtime makes one server span per request. `gpubox cluster create` asks for Application Signals' StartDiscovery when its service-linked role is missing. There are cards for the plan and the cluster, and the skill's eks.md is trimmed to stay in the pack budget, with 2 bytes left. Why: product-decisions, "Tracing per workload".
- **Local Docker check:** the check copied the add-on v6.7.0's image (`public.ecr.aws/aws-observability/adot-autoinstrumentation-python:v0.19.0`, ADOT 0.19.0 on OTel 1.44.0) into a volume, as the operator's init container does. It set the operator's env (from `pkg/instrumentation/defaultinstrumentation.go`) and its `PYTHONPATH` (prefix:app:suffix) as on a pod. It ran on loopback only, with `--network none` and a stand-in OTLP receiver.
  - **ray-cpu (Ray 2.59, Python 3.13):** the gpubox echo app starts and answers, and the runtime's spans arrive (`POST /predict`, SERVER, status 200), with the caller's traceparent joined. `ray start` takes 10 s instead of 6. 24 Python processes use 3,123 MB instead of 2,486. The old probe takes 1.15 s, and `-I` 65 ms.
  - **ray-llm (2.58, Python 3.13, the public mirror):** the same app answers with spans. `ray start` takes 15 s instead of 9, and memory is 3,772 MB instead of 2,760. The old probe timed out at 2 s, and `-I` takes 70 ms. In LLM mode, with no app `PYTHONPATH`, `ray.serve.llm`, vLLM 0.26.0 and FastAPI import with the SDK's provider set. The bundle's protobuf 6.33.5 shadows the image's.
  - The bundle's compiled modules are built for CPython 3.11 (wrapt, PyYAML, charset_normalizer), so on 3.13 they load as pure Python.
- **Tests:** unit tests for render (on and off, env, `-I`, lint), config, the plan notes, the discovery request and card lines, the add-on values and the runtime span. `test_auto.py::test_2a` is written and not run. It checks the injected init container on both pods. Then, within 15 min of one invoke, Application Signals must list the service in `eks:<cluster>/gpubox-test`. It adds about 2-5 min when the account's discovery is already on.
- **Next:** the cluster tier proves the real path. It checks that the operator injects on Auto Mode. It checks that the head's agents still start within Ray's 30 s raylet wait on 2 CPUs. It also checks that the agent exports, and that StartDiscovery runs under the person's session.
## 2026-10-29 — Autoscaler v2 and a 300 s idle timeout; a held spike cluster instead of blind reruns

The human: stop rerunning the tier blindly, spike, read the logs and test by hand. `tests/integration/hyperpod/test_hold.py` (GPUBOX_SPIKE_HOLD=1) holds one cluster up for that. The human's own RayCluster sets `autoscalerOptions.version: v2` and `idleTimeoutSeconds: 300`. gpubox now does the same, and the unit tests are updated to 20 idle minutes and an idle tail of 1200 s. Next: deploy the LLM by hand on the held cluster, and check the head's Redis (GCS FT) connection and logs.

## 2026-10-29 — HyperPod tier from llm-head, try 1: 21 passed, 1 failed (the LLM); cause found

The LLM head's dashboard exited 30.1 s after it started its 9 module processes. The cause is Ray's `RAY_DASHBOARD_SUBPROCESS_MODULE_WAIT_READY_TIMEOUT` (30.0 s, ray/dashboard/consts.py in the DLC). On the new HyperPod node (2 CPUs, IO pressure, a 7 GB image just pulled) they start slower. Locally they start in time. Fix: the head sets it to 300 (render.HEAD_ENV). The head-log capture now keeps 30 lines past an ERROR, because the traceback had no `(dashboard)` prefix. Verify was skipped, because the M4g run holds stack-users. The reaper runs after it. Next: rerun the HyperPod tier.

## 2026-10-29 — HyperPod tier from main, try 4: 21 passed, 1 failed (the LLM again)

- **The LLM head's log, read at last.** The dashboard agent is up and answers its health checks. But every second it fails with `Dashboard http address not found in InternalKV`. The dashboard head process never registered in GCS. It never started, or it died early. The session logs hold a `ray_process_exit.log`.
- **The capture kept only the last 6,000 characters,** which were all the agent's repeats. The next capture keeps the start of the head log and `ray_process_exit.log`.
- **Cleanup:** the verify sweep was deferred to the m4g-scale test-cluster session, which holds the stack lock.

## 2026-10-29 — test-cluster from next: 13 of 13, cleanup verified; next merged to main

- **The cluster tier passed in full.** It ran on the uncapped GPU pools, and the GPU rung got its g4dn.xlarge this time. The new test_2c kept two deployments up together. Both answered, and `gpubox cluster delete` was refused, and it named both. The resume edges and nothing-public passed too.
- **Merged into main:**
  - Prettier and ESLint for frontend/ and infra/
  - the GCS cache's floors and caps
  - no GPU cap
  - g/p GPU pools (the pool requirement change landed after this run)
  - the why() captures for the LLM head

## 2026-10-29 — HyperPod tier from main, try 3: 21 passed, 1 failed

- **Passed:**
  - the add-on ladder (failed in try 2)
  - all 15 HyperPod CPU checks, including the network-policy API-reach spike
  - the resume edges
  - three of four GPU checks
- **Failed: the LLM (test_3), the same way again.** The head was healthy and the autoscaler reached the API. The dashboard (8265) and its agent (52365) never listened, so the Serve app was never submitted. The dashboard log read exited 1 when a file was missing, and its output was lost.
- **Local repro (Docker, same ray-llm DLC 2.58).** The dashboard and agent start fine with the KubeRay head flags, GCS FT on a TLS Valkey, every capability dropped, `HOME` in the emptyDir and `RAY_LOG_TO_STDERR=1`.
  - With `RAY_LOG_TO_STDERR`, the dashboard's log goes to the head container's stream, not to `session_latest/logs`.
  - The failure capture now reads that stream (on branch next, bd8202a).
- **Cleanup:** the verify sweep was deferred to the next session, which holds the stack lock.

## 2026-10-28 — test-cluster from main (2-zone, eks-v2 defaults): 11 passed, 1 failed; cleanup verified

- **Passed:** the new cluster stack (2 zones, as the Elastic IP quota allowed), CloudWatch, the network-policy check, the GCS head restart, spot echo, nothing public. The three removed extras broke nothing on Auto Mode: the KubectlReadyBarrier removal, the elb-tag removal, and the cluster-group→FrameSg rule.
- **Failed: the GPU rung (test_4).** The worker asked for `g4dn.xlarge`. Every NodeClaim failed with EC2 `InsufficientInstanceCapacity` in us-east-1a, four tries in 15 minutes. Karpenter tried no other zone. The head ran fine on gpubox-cpu.
- **Open question:** why only 1a, when both of the cluster's zones were picked for offering g4dn. The next run records the default NodeClass's status (its subnets and zones) on a failure. The gpu-pool branch widens the pool to any NVIDIA type. The test still pins g4dn.xlarge for cost.
## 2026-10-28 — Prettier and ESLint for frontend/ and infra/ (branch ts-lint; offline gates only)

- **Human:** the frontend and infra are TypeScript, so add a formatter and prettier for good styling and lint.
- **Done:** both packages get the maintainer's production setup CDK's `.prettierrc` (120 wide, single quotes, trailing commas) and `eslint.config.mjs`, in today's flat-config form. The ESLint config is typescript-eslint `recommended` plus `eslint-config-prettier`, with `any` and unused vars as warnings. The frontend adds `eslint-plugin-react-hooks`. Each package has `npm run lint` and `format`, and `make lint` and `make format` run both. Every file was formatted once.
- **Fixes the lint asked for:** the two mount effects (`Home`, `Overview`) run through `useEffectEvent`, so they no longer skip their dependencies. Their mount read sets busy before the first await, and a targeted `set-state-in-effect` disable says so. The JSON `any`s carry a disable with the reason. infra's tests turn `no-explicit-any` off.
- **TypeScript 7:** typescript-eslint supports TS < 6.1, and TS 7 has no JS API. So the frontend installs `typescript` as `npm:@typescript/typescript6` and TS 7 as `@typescript/native`, which is the TS 7 release notes' side-by-side recipe. `tsc` is still 7.0.2.
- **Bundle:** rebuilt. Formatting alone changes only `index.html`'s whitespace. The JS hash changes with `useEffectEvent`.
## 2026-10-28 — no GPU cap; two models on one cluster (branch gpu-pool; offline gates only)

- **Human:** no GPU cap, because the account decides that. The human likes that each `gpubox deploy --on eks` is its own RayService, so test two at once (product-decisions, "No GPU cap").
- **Done:** the GPU pools have no `limits`. `--gpu` is removed, and it raises a UsageError if given. The pools are on by default, and `--no-gpu` is kept. Old cluster.json `gpu` dicts read as on. Removed: the card's ceiling, `pool_ceiling`, `GPU_MAX`, `GPU_DEFAULT`, status `gpu_pool` and the excludes warning's cap branch. The EC2 quota checks stay as warnings. `cluster delete` refuses `cluster-in-use` at its plan too. The skill's `references/eks.md`, `docs/verification.md` and the Makefile comment are updated. `test_auto.py` keeps echo and the spot echo up together, in test_2c: both RayServices, both invoke, and delete refused with both named. The frame creates with no GPU flag.
- **Next:** `make test-cluster` proves the uncapped pools launch the g4dn and test_2c on a real cluster.

## 2026-10-28 — GPU pools take any NVIDIA GPU; `--gpu MAXGPUS` (branch gpu-pool; offline gates only)

- **Human:** a g4dn-only pool is too limited. The pools should take every GPU type, and the request's nodeSelector should pick the node (product-decisions, "The GPU pools take any NVIDIA GPU").
- **Done:** `spec.gpu_nodepool` requires `instance-gpu-manufacturer In [nvidia]` and `instance-family NotIn [g7]`. `--gpu` is MAXGPUS only. The ceiling, the quota check (G and P from the catalog's letters) and `gpu-pool-excludes` read the catalog's GPU rows. The GPU pools narrow no zone. The card, status and the status schema drop `types`. The skill's `references/eks.md` covers `--gpu` and how to name the node. `make test-cluster` creates with `--gpu 1`, and its apps run on `g4dn.xlarge`.
- **Next:** `make test-cluster` proves Auto Mode takes the requirement and launches the selected g4dn.

## 2026-10-28 — cluster stack back to eks-v2's defaults (branch azs3; offline gates only)

- **Human:** use the defaults and add gpubox's parts on top, as their the maintainer's production setup cluster does. The EKS API is public and private. Keep `bootstrapSelfManagedAddons` false, because gpubox's managed add-ons would conflict.
- **Done:** `cluster-eks.ts` drops `bootstrapClusterCreatorAdminPermissions` and `defaultCapacityType` (defaults are the same), sets `endpointAccess` PUBLIC_AND_PRIVATE, and keeps `KubectlReadyBarrier`, the public subnets' elb tag and EKS's cluster group without a FrameSg rule. `private_problems`, jest, the stack and HyperPod tiers, the cards and the docs now ask for private access, not "private only" (product-decisions, "Cluster stack: eks-v2 and ec2.Vpc defaults").
- **Not run yet:** the cluster tiers, which have to prove that HyperPod and Auto Mode nodes still reach each other without the removed rule.

## 2026-10-28 — cluster plan checks the Elastic IP quota

- **Stack tier from cdk-vpc, try 2:** 6 of 7 passed. The S3-gateway test assumed the VPC held one endpoint, but ElastiCache Serverless adds interface endpoints of its own. The test now filters to the gateway (3793703).
- **Stack tier from azs3, try 1:** it never went up. The account had 3 of its 5 Elastic IPs in use by another team's stack, and 3 NATs need 3 more. The frame's own quota check refused it before anything was made. Cleanup verified.
- **Plan fix:** a `gpubox cluster create` plan for a new stack without `--vpc` now checks the region's Elastic IP quota against one IP per zone. It shows the used count, what is needed, and a Service Quotas link to raise it.

## 2026-10-28 (three AZs: the cluster stack synthesized at create, in the user's account; branch azs3; offline gates only)

- **Human:** the cluster VPC takes `ec2.Vpc`'s default AZ count. Nothing is pinned to SubnetA/SubnetB. `--vpc` chooses a layout. The human also asked to use synth in our favour, because we have access to the account anyway (product-decisions, "The cluster stack is synthesized at create").
- **Built:**
  - `targets/cluster/synth.py` runs a Node.js preflight, then `npm ci --omit=dev --ignore-scripts` into `~/.gpubox/cache/infra/<lock hash>`, or into `infra/node_modules` in a checkout. It then runs `infra/bin/synth-cluster.ts` in a temp work dir there. The wheel ships infra's sources and lockfile. `src/gpubox/cfn/cluster.yaml` is gone.
  - The plan reads the zones (`target.network_of`: `spec.cluster_zones`, or `spec.vpc_subnets` with `--vpc`), keeps them in `cluster.json`, synthesizes, and hashes the body. `Create` deploys the approved body.
  - In `infra/` the stack takes a real env. `Network` imports the person's VPC with `--vpc`. The `PrivateSubnets` output replaces `SubnetA`. No logical ID is pinned. The SSM host takes the default placement. `aws-cdk-lib`, `constructs` and `js-yaml` are runtime dependencies.
  - Tests: the unit suite runs the real synth with placeholders (`tests/unit/test_cluster_synth.py`, `test_cluster_spec.py`). jest checks three AZs, the `--vpc` variant and a missing-context refusal. The stack and HyperPod tiers read `PrivateSubnets`.
- **Not run yet:** the stack tier and the cluster tiers, because a separate live run used another worktree. So `network_of`, a real Node install from the cache and a 3-AZ stack in AWS are untested until then.

## 2026-10-28 (both stacks on CDK's defaults, one construct per concern; branch cdk-vpc; offline gates only)

- **Human:** use the defaults. A high-level construct's default value is a good blueprint. Avoid a low-level construct, such as CfnBucket for the event S3 bucket. Never touch or configure the default pool, and only add a new pool on top. Avoid a function like that one. Learn from the maintainer's production setupInfrastructureCDK.
- **Built:**
  - `cluster.ts` now composes small constructs (`Network`, `Cluster`, `SsmHost`, `Cache`, `Observability`, `HyperPodParts`, `PodIdentity`).
  - The VPC is CDK's default with the S3 gateway and no ELB tag on public subnets. EKS Auto Mode runs with its default pools and roles.
  - L2 security groups, instance, buckets and log groups. The flow logs and the `AzA`/`AzB` parameters are gone.
  - The AZ picking became a read-only preflight (`spec.stack_zones`, `spec.zone_problems`).
  - The privacy checks now say the public subnets hold the NATs alone.
  - `bootstrap.ts`: `s3.Bucket` and `iam.Role`, with the logical IDs pinned so the kept test stack updates in place.
  - Decision entry: "High-level CDK constructs with their defaults, for both stacks".
- **Gates:** `make lint`, `make test` (with jest), `make synth` deterministic. Next: `make test-stack`, and `make test-aws` for the bootstrap stack's in-place update.

## 2026-10-28 (the cluster stack on high-level CDK constructs; branch cdk-vpc; offline gates only)

- **Human:** `infra/lib/cluster.ts` is too primitive. Use a high-level construct for the VPC, and follow how the human writes a role, a VPC and EKS. podAssociation also gets a high-level construct. The human disables the default node pool in EKS Auto Mode, and gpubox can leave it alone.
- **Built:** `infra/lib/cluster.ts` now uses one `ec2.Vpc`. It has two AZs from the parameters, a NAT-only public group with no public IPs, a private-with-egress group, and a NAT per AZ. The CIDRs are unchanged, and the S3 gateway sits on the private tables with no policy. The stack also adds VPC flow logs to `/aws/vpc/flowlogs/gpubox-<id>` (30 days, deleted with the stack), `aws-eks-v2`'s `Cluster` (Auto Mode with `general-purpose` and `system`, private API), `iam.Role` throughout, and a `PodIdentity` construct (`infra/lib/pod-identity.ts`). It stays asset-free and Lambda-free. `restrictDefaultSecurityGroup` is off, because CDK needs a Lambda for it. There is no KMS secrets key. Decision entry: "High-level CDK constructs for the cluster stack".
- **Python:** `OWN_NETWORK` gains `AWS::EC2::FlowLog` and `spec.FLOW_LOG` names the flow log's group, role and policy, so `--vpc` drops them. `template_for` removes `DependsOn` entries on dropped resources. The flow log group joins delete's log-group sweep, the verify and the reaper. The card gains `CARD_FLOW_LOGS`, and the pools line now says both built-in pools stay. The unit tests and the stack tier no longer read the network's old logical IDs.
- **Gates:** `make lint` and `make test` (with jest) pass, and `make synth` is deterministic. Next: `make test-stack` for real.
## 2026-10-28 — HyperPod tier from main, try 2: 19 passed, 3 failed; cleanup verified

- **What failed, and why.** On main, a gpubox cluster turns off Auto Mode's general-purpose pool. Anything without a gpubox toleration then has no node to run on:
  - The ladder's Auto Mode probe stayed Pending.
  - HyperPod's Kueue webhook had no endpoints, so the vpc-cni rung's apply was refused.
  - test_7a's Auto Mode probe stayed Pending.
- **The fix.** The pools4 and cdk-vpc branches leave EKS's built-in pools as EKS has them (human 2026-10-28).
- **LLM (test_3).** The head was healthy: no memory or I/O pressure, and the autoscaler reached the API. But the dashboard (8265) and its agent (52365) never listened. So KubeRay never submitted the Serve app, and no worker was asked for. The next run records the dashboard logs (e7b2fb9).
- **Cleanup.** The reaper's verify reported nothing left.
## 2026-10-28 (four gpubox node pools, spot opt-in for workers; branch pools4; offline gates only)

- **Human rulings:** four pools. `gpubox-cpu` and `gpubox-gpu` are on-demand only. `gpubox-cpu-mixed` and `gpubox-gpu-mixed` take spot and on-demand. Ray heads, the KubeRay operator and gpubox's add-on pods never run on spot. Spot is off by default, and the workers opt into it.
- **Built:** `spec.cpu_nodepool`/`gpu_nodepool(..., mixed=)`, the create plan and `Create._nodepool` make all four pools. The GPU pools come only with `--gpu`, and a `--no-gpu` resume deletes both live GPU pools. The new `[eks] spot = true` (`EksConfig.spot`, validated as a bool, written back) puts the workers on the mixed pool of their kind (`render.worker_pool`). The plan notes `eks-spot` and `spot-unused`. The CloudWatch add-on's operator and kube-state-metrics now select on-demand `gpubox-cpu` (`cloudwatch.yaml`, checked against the add-on's schema snapshot). `gpu-pool-excludes` names the pool the worker would use. The card, `gpubox status`, the skill and `test_auto.py` follow, with a new spot rung written and not run. Decision record: product-decisions, "Four gpubox node pools; spot is the workers' opt-in".
- **Not touched:** `infra/` and `src/gpubox/cfn/` (another branch is turning Auto Mode's `general-purpose` back on).
- **Next:** the real `make test-cluster` run for the four pools and the spot rung.

## 2026-10-28 (HyperPod tier from main try 1: 19 passed / 3 failed; network policy still off; the LLM head thrashed)

- **Why the network-policy fix didn't apply:** this tier's ladder rung creates the HyperPod add-ons itself, and it made vpc-cni bare, so `enable-network-policy-controller` stayed `"false"` with no PolicyEndpoints (checked live). The ladder's tcp-to-pod check ("peer has no IP"), test_7a's Auto Mode probe (Pending 15 min) and the LLM failed on it. The ladder now uses `spec.addon_request` (the product's request).
- **The LLM head, watched live on gpubox-cpu c6a.xlarge (2 CPU / 4 GiB):** load 43 on 4 CPUs, with 27 processes blocked. IO pressure was 65-75% full. The head's memory pressure was 75-90% full while it used 1.6 of 4 GiB, with a 58 MB page cache and 812k file refaults. Probes timed out, and ray-head exited 1 after 12 min. `why()` now records each head's node memory, load, the pressure files and the cgroup's memory first, so the next run says whether the node or the cgroup is short.
- **Layout step 2 merged:** shared test helpers in `tests/harness/`.
- Cleanup: the reaper and the verify sweep left nothing.

## 2026-10-28 (test helpers moved into tests/harness/; branch layout-harness; offline gates only)

- The 14 shared helpers loose in `tests/` (testenv, helpers, stand_in, kube_harness, hyperpod_frame, t2_select, covgate, gpu_stamp and others) moved with `git mv` to `tests/harness/`, in the human-approved layout. `tests/conftest.py` stays as the pytest root. Every import follows, as do `python -m tests.harness.<module>` in the Makefile and the live docs. Dated plans, specs, spikes and earlier log entries keep the old paths. The repo-root paths from `__file__` gained one level. There is no behaviour change: the integration collection is 1323 tests before and after, and every tier is the same.

## 2026-10-28 (test-cluster from main try 1: all 11 tests passed; one delete false-positive fixed; cleanup clean)

- **Passed, in one plain Auto Mode run on the NAT network:** the card, status and doctor. The ECR pull over NAT, and the operator on gpubox-cpu. The CloudWatch add-on ACTIVE, with Fluent Bit writing and the namespace's PolicyEndpoint present. The CPU rung on gpubox-cpu with GCS fault tolerance (`rediss://`), where the app answered after its head pod was deleted. DNS and Pod Identity. The GPU rung on gpubox-gpu (T4). The gpu-pool-excludes warning. Nothing public. The resume and second-tunnel edges.
- **Checked by hand on the live cluster:** the CloudWatch groups hold application 45, dataplane 12, performance 7 and host 0 streams, because Auto Mode nodes have no `/var/log/messages`. Container Insights has 2579 metrics for the cluster, GPU ones included.
- **The one error:** `gpubox cluster delete`'s verify named an `ec2 spot-instances-request` as left over. That is a spot node's request record, tagged with the pool's tags, and it outlives its instance. It bills nothing. The instance is what bills, and it is counted apart. The record is now ignored, like Auto Mode's fleet and launch-template records. The reaper and the verify sweep left nothing.

## 2026-10-28 (stack tier try 2: 7 passed with the GCS cache; cleanup clean)

- `make test-stack` from main, with the ElastiCache Serverless cache: all 7 checks passed and the verify sweep left nothing.

## 2026-10-28 (M4e: hyperpod try 11, 21 passed / 1 failed; the network-policy cause found and fixed)

- **Head-start spike (Auto Mode, LLM image, 3 rounds each):** at 2 CPU / 4 GiB on c6a.xlarge `ray start --head` took 14.5-15.9 s, and `import ray.serve.llm` 23-37 s. At 4 CPU / 8 GiB on c6a.2xlarge they took 10.0-10.3 s and 17-20 s. Every start succeeded, inside Ray's 30 s wait.
- **The LLM failed on its sandbox:** "failed to setup network policy" on the Auto Mode node, with no PolicyEndpoints in the cluster and vpc-cni's ConfigMap saying `enable-network-policy-controller: "false"`. Fixed: vpc-cni gets `enableNetworkPolicy: "true"`, and plain Auto Mode gets the ConfigMap. Both tiers assert the PolicyEndpoint (branch netpol).

## 2026-10-28 (the bootstrap stack in CDK, every template in src/gpubox/cfn/; branch cfn-bootstrap; offline gates only)

- **Layout (human: every generated CloudFormation template in one folder, infra/ writes only there):** `cluster.yaml` moved to `src/gpubox/cfn/`. `spec.TEMPLATE`, `infra/bin/synth.ts` (was `bin/cluster.ts`), the freshness test, the Makefile text, the wheel test and the docs follow.
- **Port:** `src/gpubox/bootstrap/gpubox.yaml` is now `infra/lib/bootstrap.ts`, generated to `src/gpubox/cfn/bootstrap.yaml`. The semantic diff against the old file is empty but for top-level key order and `Fn::GetAtt`'s list form (`tests/unit/test_template.py`'s evaluator reads both). `bootstrap.template_path`, the T2 harness, the session stack fixture and `t2_select` (the generated file still selects every T2) point at it.
- **Tests:** jest `test/bootstrap.test.ts` checks the same logical IDs, parameters, conditions and outputs, the bucket's public access block, the TLS-only bucket policy, no Allow of `*` on `*`, the roles' trust principals, and that it is asset-free. The freshness test covers both files. `make synth` writes both, byte-identical on a second run.
- **Next:** the kept test stack sees a new template body on the next `make test-aws` and updates in place (no semantic change).

## 2026-10-28 (M4g: GCS fault tolerance on an ElastiCache Serverless cache from the cluster stack, branch m4g-gcs; offline gates only)

- **Stack (the human asked for CDK to configure the GCS too, for a Ray deployment on EKS):** `infra/lib/cluster.ts` adds `Cache` (`AWS::ElastiCache::ServerlessCache`, Valkey, `gpubox-<id>`), in SubnetA and SubnetB, which are the person's own with `--vpc`. It adds that cache's group `CacheSg`, with TCP 6379-6380 only from EKS's cluster group and FrameSg. It sets caps of 1 GB and 10000 ECPU/s with no floors, and the outputs `CacheAddress` and `CachePort`. Existing logical IDs are unchanged. jest, the Python template tests and the stack tier check it. Delete's verify recognises a cache that is still `deleting`, and the reaper sweeps a frame's `serverless-cache`.
- **Render:** on a gpubox-made cluster, the plan reads the stack's outputs (read-only) and the RayService sets `gcsFaultToleranceOptions.redisAddress: rediss://<address>:<port>`. Lint accepts only an ElastiCache `rediss://` address there. With a stack that has no cache, the plan warns `gcs-off`. Clusters gpubox didn't make, and k3d, are unchanged.
- **Card:** `GCS cache ... its 100 MB minimum: $0.0084/h` among the hourly parts, plus `CARD_CACHE` for the ECPUs. The skill says it in one line.
- **Real tier written, not run:** `test_auto.py`'s CPU rung checks the address, deletes the head pod and needs `gpubox invoke` to answer within 5 min. Next: `make test-stack` and `make test-cluster` on this branch.

## 2026-10-28 (M4e: test-cluster-hyperpod try 10, 20 passed / 1 failed; NetworkPolicy ruled out)

- **API-reach spike:** 120 of 120 API calls succeeded from an Auto Mode pod and from a HyperPod pod, with the `gpubox-test` NetworkPolicy and without it. vpc-cni's network-policy controller is off. So the network path to the API is not what breaks the LLM head.
- **The LLM failed again, now visibly:** its head ran on an Auto Mode c6a.xlarge with the ~6.9 GB LLM image, and crash-looped on `ray start --head`. The message was "The current node timed out during startup". That is Ray 2.59's fixed 30 s raylet wait, the same one hyperpod try 5 hit on 1 CPU. After a restart the autoscaler saw GCS `WrongClusterID`. The CPU rungs, on the small ray-cpu image, start fine.
- **Next:** a spike times the head's start on Auto Mode with the LLM image, at 2 CPU / 4 GiB and at 4 CPU / 8 GiB. It times the imports of ray, ray.serve and the engine, and `ray start --head`. The head's size then comes from numbers.

## 2026-10-28 (M4e: test-cluster-hyperpod try 9, 19 passed / 1 failed; the LLM's cause found)

- **Same failure as try 8:** the S3-cached LLM got no worker. A read-only watcher on the live cluster showed why. The head ran on an Auto Mode `general-purpose` node. Its KubeRay autoscaler failed almost every call to the in-cluster API (`https://172.20.0.1:443`, `SSLEOFError`) for 25 min. One call got through, with worker group max 1 and min 0. The head restarted 4 times. kubectl through the SSM tunnel worked meanwhile, and EKS's control-plane metrics show no 5xx or 429 then. So the API was healthy, and the path from that pod to it was not.
- **Suspect, not proven:** network-policy enforcement on Auto Mode nodes in a cluster that also runs the vpc-cni add-on. The harness puts an ingress-only NetworkPolicy on `gpubox-test`. Plain Auto Mode clusters with the same policy pass. A spike test comes next. It probes pod→API from an Auto Mode and a HyperPod node, with the policy and without.

## 2026-10-28 (M4e: test-cluster-hyperpod try 8, 19 passed / 1 failed; the GPU room fix held)

- **Passed:** the CPU rungs and observability, the edges, and the GPU CUDA rungs on ml.g5.xlarge with the worker sized to the node's free room.
- **Failed:** test_3, the small LLM from the S3 cache. The head ran on Auto Mode's general-purpose c6a.xlarge, but no worker pod was made in 15 min. The recorded evidence had no autoscaler log or `ray status`, so the cause is unknown.
- **Next:** `why()` now records every head's autoscaler log tail, `ray status -v` and `serve status`. Try 9 reruns the tier for that evidence.

## 2026-10-28 (M4h: make test-stack try 1, 6 passed; the CDK template deploys; cleanup clean)

- The CDK-generated cluster stack deployed alone in the test account. Every output was present. Each private subnet goes out through its own AZ's NAT. The NAT subnets hold only the NAT gateways and no other public IP. The S3 gateway has AWS's default policy. The EKS API is private, with Auto Mode's `system` pool only. The four log groups have 30/7/7/7-day retention. Create plus checks took about 20 min after the frame lock, and delete 4 min. The verify sweep: nothing left.

## 2026-10-28 (M4h: cluster.yaml generated by AWS CDK from infra/, branch m4h-cdk; offline gates only)

- **CDK:** `infra/` (aws-cdk-lib 2.275.0, TypeScript 5.9, jest 30) holds the cluster stack as L1 resources. `make synth` writes `src/gpubox/targets/cluster/cluster.yaml`. The semantic diff against the hand-written file is none, but for key order and `DependsOn` as a sorted list. Users still need no Node.
- **Tests:** jest checks the privacy invariants and the committed file's freshness (`make test-infra`, run by `make test-tooling`). A new stack tier, `make test-stack`, deploys cluster.yaml alone and checks the live resources read-only. It then deletes the stack and reaps. Not yet run for real.

## 2026-10-28 (M4h: test-cluster try 2, the create failed at the KubeRay operator; cleanup clean)

- **Failed:** `gpubox cluster create` stopped after 23 min. `helm upgrade --wait` for the KubeRay operator timed out ("context deadline exceeded"), and every test errored on it. The delete removed 5, and the reaper left nothing.
- **Checked:** the pinned `quay.io/kuberay/operator:v1.7.0` digest is the tag's multi-arch index (amd64 and arm64), so the reference was right. The change since try 1 is that the image now comes from quay.io over NAT instead of gpubox's ECR copy. quay.io sends clients on an AWS address in its region straight to its S3 bucket, and our S3 gateway endpoint's policy allowed only gpubox's buckets and ECR's layer bucket. That is the likely cause, and it is not yet proven.
- **Changed:** the gateway policy also allows reading `quayio-production-s3`. A helm timeout of the operator now says what its pods wait on (phase, waiting reason, newest Warning event), so the next failure explains itself.

## 2026-10-28 (M4h: no ECR endpoints or copies; tunnel-failure evidence; branch m4h-network, offline gates only)

- **ECR (the human decided ECR is unnecessary with the NATs in place):** `cluster.yaml` drops the ECR api/dkr interface endpoints. The S3 gateway stays, so ECR's layers still skip the NAT. `gpubox cluster create` no longer copies the KubeRay operator or HyperPod's device plugin into ECR. The nodes pull them upstream over the NAT, and the post-renderer (`targets/cluster/pin.py`) still pins each by digest. Gone with them: the `ecr-mirror` request, docker as a create tool, the delete's ECR step, and the card's endpoint line. The default cluster now bills about $0.31/h. The reaper still sweeps old `gpubox-test-*-operator` repositories.
- **Tunnel evidence:** when a frame kubectl fails with `Unable to connect`, `EOF` or `TLS handshake timeout`, the harness records `facts["tunnel_failure"]` once per run, scrubbed. It holds the host's SSM sessions (status and times), its instance status, and whether the tunnel process lives. It also holds the tails of `tunnel.out` and the forward's `tunnel.log`, and a second forward's `kubectl version` (60 s).

## 2026-10-28 (M4h: test-cluster try 1 on the NAT network, 4 passed / 2 failed / 6 errors; cleanup clean)

- **Passed:** the card, status and doctor. An Auto Mode node pulls the ECR image over NAT and runs the operator. No add-on. The tunnel edge.
- **Failed from 01:35 on:** every kubectl through `gpubox hyperpod tunnel` got `EOF` or `TLS handshake timeout`. The echo deploy, the resume and the later rungs failed on it. The SSM session to the t3.nano host stayed `Connected` until teardown (ssm describe-sessions). The host's CPU and status checks were fine, and its console shows no OOM. Its traffic fell from ~7.5 MB to ~1 MB per 5 min. So the session stayed up while connections through it failed. The cause is not proven: either a session stall, or the host's path to the private API.
- **Cleanup:** `gpubox cluster delete` deleted 6, the frame's reaper found both NAT gateways gone, `left: []`.

## 2026-10-28 (M4h: the CloudWatch add-on, branch m4h-cloudwatch; offline gates only)

- **Add-on:** every `gpubox cluster create` (plain and `--hyperpod`) installs `amazon-cloudwatch-observability` v6.7.0-eksbuild.1 (OVERWRITE) after the KubeRay operator. It is set up like the maintainer's production stack. The stack's Pod Identity role (`CloudWatchAgentServerPolicy`) is made first, and the config is in `targets/cluster/cloudwatch.yaml`.
- **Logs:** the stack owns `/aws/containerinsights/gpubox-<id>/{application 30d, dataplane, performance, host 7d}`. The delete removes any group Fluent Bit made again, and its verify counts them. The reaper sweeps them by name.
- **Tests:** unit tests check that the request validates against the add-on's stored schema. test_auto `test_1a` and test_hp_cpu `test_12a` check ACTIVE, an application log stream, retention, and pods Running. Not yet run for real.

## 2026-10-27 (M4h: the NAT network and gpubox's own pools, branch m4h-network; offline gates only)

- **NAT per AZ:** `cluster.yaml` gains, per AZ, a NAT-only public subnet that holds its NAT gateway and Elastic IP alone. It also gains an internet gateway, and each private subnet's own route table out through its AZ's NAT. Only the ECR api/dkr endpoints and the S3 gateway stay. The other nine interface endpoints go, with `aps-workspaces`, because the NAT reaches them. `spec.private_problems` now allows exactly that shape: the internet gateway's route only in a table whose subnets hold nothing but NAT gateways, an Elastic IP only on a NAT, and no public IP on launch anywhere. The card prices 2 NATs with their IPs ($0.05/h each) and states $0.045/GB. The default cluster bills about $0.33/h, which was $0.32, and a --hyperpod one bills the same as before.
- **Pools:** new clusters enable only Auto Mode's `system` pool. `gpubox-cpu` (c/m/r gen > 4) and `gpubox-gpu` allow spot and on-demand, amd64 and arm64. Both taint `gpubox/pool` and drain within 1h. The PriorityClasses and both pools come before the KubeRay operator, which runs on gpubox-cpu, on-demand, as gpubox-head, do-not-disrupt. On a gpubox-made cluster the head selects gpubox-cpu on-demand, and the workers select their pool and tolerate its taint. gpubox finds such a cluster from this machine's index, or from the EKS cluster's own gpubox tags, so the tier's confined runner sees it too. An image's architecture seam is `render.IMAGE_ARCH`, which is empty, because every pinned image is amd64.
- **`--vpc` / `--subnets`:** a read-only preflight picks two private subnets. `spec.template_for` drops gpubox's own network and endpoints from the template. The delete's pre-step then deletes only ENIs in gpubox's own security group.
- **Tests:** unit tests cover each builder and check. The reaper takes a frame's `nat-gateway` and `elastic-ip` after its stack. The frame's inventory checks the Elastic IP quota (5, with 3 in use on 2026-10-27), and the NAT-per-AZ and internet-gateway quotas. `nothing_public` and `test_auto` are rewritten for the shape. Not built yet: `--hyperpod --eks <existing>`, and gpubox's pools on clusters it didn't make.

## 2026-10-27 (M4e: hyperpod try 6 16 passed, CPU 13/13 + observability; test-cluster try 8 9/10; cleanup clean)

- **hyperpod try 6** (port pin, head 2 CPU, PriorityClasses, observability add-on): the ladder passed. HyperPod CPU passed 13/13, with every deploy and the observability add-on ACTIVE and writing to AMP. The edges passed 2/2, with no Ray-head restarts. The GPU module stopped at the harness room check. ml.m5.xlarge had 1.86 CPU left, because Kueue, task governance and the observability pods leave too little for a 2-CPU Ray pod. The test CPU group is now ml.m5.2xlarge. Delete flagged the add-on's Pod Identity association, which lingers in the tagging API, so verify now confirms associations with a Describe (6c8651c).
- **test-cluster try 8:** 9/10. The Ray CUDA worker stayed Pending ("1 node didn't match selector, 1 had untolerated taint(s)"). The likely cause is the probe's GPU node under consolidation, while the pool's 1-GPU limit still counted it. It passed in tries 5-7. why() now records every node's taints and deleting state.
- **Human rulings recorded:** EKS production scale with GCS fault tolerance always on, on ElastiCache Serverless. Also amd64 and arm64. Also the ECR Public Ray DLC tested through a pull-through cache.

## 2026-10-27 (M4e: test-cluster try 7 green; test-cluster-hyperpod try 5 17/19; cleanup clean)

- **test-cluster try 7:** 10/10 tests, a clean `cluster delete` (the fleet-record fix holds) and verify `left: []`. The plain Auto Mode tier is green.
- **test-cluster-hyperpod try 5:** 17/19. Two deploys failed: hp_cpu test_3 and the GPU LLM. Again the Ray head restarted in place with exit 1, and no consolidation was involved. The pod kept its name and counted restarts. This time the head's log has Ray's other fixed 30 s wait. `ray start` said "timed out during startup" while it waited for the raylet to register, because node.py hard-codes `raylet_start_wait_time_s = 30`. So both crashes are the head's agents starting slowly. They happen in the HyperPod tier, where the head's Auto Mode node also runs Kueue, task governance and HyperPod's pods.
- **Fixes, on the side branch:** the runtime-env agent's port is pinned (faac0dd), and the head's CPU request rose from 1 to 2. Also new there: non-preempting PriorityClasses gpubox-head/gpubox-worker (67de7e1), after the human pointed at their production setup. The HyperPod Observability add-on (human) is in progress. The Ray-session capture was empty, because its glob found nothing. The next run fixes it.

## 2026-10-27 (M4e: test-cluster try 6 10/10; test-cluster-hyperpod try 4 17/19; cleanup clean both)

- **test-cluster try 6:** all 10 tests passed on the review fixes. `cluster delete`'s new tagging-API leftover check counted Auto Mode's EC2 fleet records as leftovers. They bill nothing, so fleet and launch-template records are now excluded (ddd6e89).
- **test-cluster-hyperpod try 4:** the ladder, edges and GPU probe/CUDA passed. Two deploys failed:
  - The LLM rung's ray-head restarted 4 times. Ray's `ray_client_server` subprocess exited with code 1 about 40 s after start, so Ray killed the head, and the autoscaler then hit `WrongClusterID`.
  - The NER S3 rung: the autoscaler never asked for a worker, which looks like the same head churn.
  - test-cluster try 3's NER crash-loop looked the same. It's intermittent: tries 5 and 6 passed NER with the head on an Auto Mode node.
- **Next run's evidence:** every failed hyperpod deploy records why() (pods, nodes, aws-node, previous logs), plus each earlier Ray session's `ray_client_server`, raylet and gcs `.err` tails, read from the head's ray-tmp emptyDir.

## 2026-10-27 (M4e: test-cluster-hyperpod try 3, 18/19, cleanup clean)

- **Passed:** the ladder, HyperPod CPU 12/12, edges 2/2, and GPU 3/4. The g5 group added to an Auto Mode + HyperPod cluster runs the GPU probe and the Ray CUDA worker.
- **Failed:** test_3, the small LLM from the S3 cache. Its head and worker pods never started. kubelet's sandbox create failed in VPC CNI ("failed to setup network policy") for 15 min, and gpubox reported it as `capacity/unschedulable`. The same error hit test-cluster try 2's NER rung on an Auto Mode node. Upstream reports it with network policy disabled too, next to IP-assignment failures and stale network-policy agents. Our subnets are /18s, so it isn't subnet exhaustion. The cause is still open.
- **Next:** a failed sandbox gets its own error class naming the node, and the tests record aws-node's container states and logs on such a failure. The 8 review fixes (branch m4e-fixes, 815413b) merge before the next runs. Test spend is pre-approved by the human, so the next runs go without a cost stop.

## 2026-10-27 (M4e: test-cluster-hyperpod try 2: ladder answered, HyperPod CPU 12/12, GPU module blocked by the compute quota)

- **15 passed, 4 errors**, cleanup clean (reaper verify and count.py). The ladder passed, as did all of test_hp_cpu (12/12) and test_edges.
- **The add-on ladder** (human: start from Auto Mode and add only what HyperPod needs). Bare: the HyperPod nodes are Ready, but their pods get no IP. + vpc-cni: inconclusive, because Kueue's webhook refused the probe pods for 10 min. + kube-proxy: pod IPs and pod-to-pod TCP work. DNS, Services and Pod Identity fail. + coredns: everything works but Pod Identity. + eks-pod-identity-agent: every answer yes. Auto Mode pods worked on every rung. So `--hyperpod` adds all four add-ons and a plain Auto Mode cluster adds none (docs/spikes/hp/m4e.json "ladder").
- **The GPU module errored at setup:** `UpdateComputeQuota` was refused because the team's compute quota was in CreateFailed. The harness created the quota right after create, which in ladder mode is before any add-on, while Kueue can't run. Fix: in ladder mode the quota is made after the ladder, and quota creation waits on its status and fails with AWS's FailureReason.

## 2026-10-27 (M4e: test-cluster-hyperpod try 1, 5 passed / 7 failed / 9 errors, cleanup clean)

- **The ladder ended early.** Bare rung: the HyperPod nodes were Ready but the probe pod got no IP. After vpc-cni went on, Kueue's pod webhook (`mpod.kb.io`) had no endpoints and refused the probe pods. The ladder raised there, so kube-proxy, coredns and pod-identity were never added. Every later rung then failed in cascade: KubeRay's webhook had no endpoints, the compute quota went to CREATE_FAILED, and the namespace delete hung on Kueue's down visibility API.
- **Fixes:** a rung now retries a refused apply until its deadline and records apply or exec errors as its answer, so all four add-ons always go on. The scrubber now hides any run of 12 or more digits, the same rule `record` refuses on. An account ID stuck to a word had blocked the evidence write. Reaper verify and count.py were clean.

## 2026-10-27 (M4e: test-cluster passes 10/10 on a real private Auto Mode cluster)

- **Try 5: 10/10 in 70 min.** The GPU rung ran on the gpubox-gpu pool by family. The human ruled out g6, so the test pool is g4dn. A g4dn.xlarge Tesla T4 with NVIDIA driver 580 ran the CUDA probe and the Ray CUDA app. The NER rung passed. The nothing-public check now sees the Auto Mode node (1 instance). Reaper verify and count.py are clean.
- I stopped try 4 (g6) after about 10 min at the human's word. The reaper deleted its stack, bucket and ECR repo, and a second verify was clean.

## 2026-10-27 (M4e: test-cluster try 3, 8/10, two fixes)

- **Blind spot fixed (safety):** since 2026-04-22 EC2 hides EKS Auto Mode's managed instances from `describe_instances` list calls. The call must pass `IncludeManagedResources=True`. Try 3's nothing-public check counted 0 Auto Mode instances while a node ran. The reaper, `cluster delete`'s leftover check and `cluster status` $/h were blind too. All listings now pass the flag, and a guard test enforces it. I rechecked the account with the flag: no gpubox instance is left (reaper and count clean).
- **GPU rung:** the exact-type pool (`--gpu g6.xlarge:1`) got `NoCompatibleInstanceTypes` ×29 and never made a NodeClaim. These causes are ruled out: zone offerings (g6 is in both subnets' zones), the G quota (2048 vCPU), Auto Mode type support, the 1.35 NVIDIA AMI and the NodeClass (Ready). The next try uses the family pool (`--gpu g6:1`). AWS's Auto Mode GPU docs use that shape.
- **NER rung:** the ray-head crash-loops. gpubox now reports it as `container/crash-loop`, and the next try records `previous_logs`.

## 2026-10-27 (M4d: gpubox hyperpod create / delete, proven on three real tries)
- **What a person can do now:** `gpubox hyperpod create` makes a fully private HyperPod EKS cluster in the person's own
  account, as their own `[aws] profile`, in about 20 min. A consent card comes first, with every part's $/h and
  "bills until gpubox hyperpod delete". `gpubox hyperpod tunnel` holds the SSM tunnel on 127.0.0.1.
  `gpubox deploy --on eks` deploys to it. `gpubox hyperpod delete` deletes only what its ledger names with this
  deployment's name and tags (about 15 min). It then confirms by Describe that nothing is left. `status` and `doctor`
  show the groups, the $/h, the tunnel, the tools and the HyperPod Inference Add-on (read-only).
- **The real run** (`make test-hyperpod-gpu`, one cluster per try with 2 x `ml.m5.xlarge` and 1 x `ml.g5.xlarge`):
  try 1 (41 min) and try 2 (77 min, 13 of 16) found five bugs. All five are fixed: kubectl's `~/.kube/cache/` in the
  harness's assert, the tagging API's lag after deletes, `hyperpod-tools` missing from EKS doctor, the add-on read
  failing under a confined runner, and the shapes' scrub. Try 3 passed 16 of 16 in 75 min. About $6.70 in all, and
  each try stayed under the $7.00 cap. Cleanup was verified clean after each try. Details: the plan's Results,
  `docs/spikes/hp/results.md`.
- **The test tier now goes through the product:** `Frame.up` runs `gpubox hyperpod create` and `tunnel`. `Frame.down`
  runs `gpubox hyperpod delete`, then the reaper (exact name `gpubox-test-<run>-<hex6>` plus both tags). The reap
  watchdog fires past the session limit plus a whole delete. A GPU watchdog drops the g5 if the driver dies. Two
  reapers on one run never delete at once.
- **Decided since (human):** one `gpubox cluster create` replaces `gpubox hyperpod create`. It makes a private EKS Auto
  Mode cluster by default, and `--hyperpod` adds instance groups (product-decisions). M4d ships as is. The replacement
  is the next milestone.

## 2026-10-27 — main's coverage gate after M4d (worker's note)

Refreshed on merged main: unit, local, hub, containers, k3d (73 passed) and the shared-EKS suite (17 passed), plus M4d's HyperPod data. Total line coverage is 98.02% and function coverage 99.61%. But 3 files are under 95%: `targets/hyperpod/steps.py` 79%, `targets/hyperpod/target.py` 81% and `targets/eks/target.py` 94.4%. The two hyperpod files run mostly inside the `gpubox` subprocesses that M4d's tier drives, which the HyperPod tier's coverage data doesn't capture. M4e renames them to `targets/cluster/`, so the gate is closed on M4e's branch: its real runs must record subprocess coverage, and the gate passes there before the merge. Some SageMaker T2 data predates M4d's `cli.py`/`doctor.py` changes. It wasn't re-run, for cost.


## 2026-10-26 (M4c: the HyperPod layer on EKS, proven on a private HyperPod cluster)
- **What works on HyperPod now** (one private cluster per test run in the SageMaker test account, us-east-1, nothing
  public. The human asked on 2026-10-26 for one cluster per test run, in a private VPC with no public subnets):
  - gpubox finds the HyperPod cluster by read-only calls. It puts the worker on the cheapest instance group that fits
    and the head on a CPU group, and keeps both on Schedulable nodes. The card says what the nodes bill
    (`hyperpod-static`, `hyperpod-karpenter`) and when Kueue is there (`kueue-not-used`, `hyperpod-quota`). `status`
    and `doctor` say which group and nodes it uses.
  - on `ml.m5.xlarge`: the echo app (plan, deploy, idle off and on, status, invoke, down) and an S3-mode CPU model with
    a vendored dep. On `ml.g5.xlarge` (NVIDIA A10G, driver 595.91.07): a Ray CUDA app the plan placed itself, and
    Qwen3-0.6B in S3 mode (`max_model_len` 8192).
- **Measured:** the frame's stack 13 min, `CreateCluster` to a Ready node 6 min, and the g5 added in 3.5 min (its GPU
  allocatable 49 s after Ready). One `ml.m5.xlarge` cannot hold the head and the worker after HyperPod's own pods, so
  the room check added a second. The teardown's reap took 14 min. Kueue (task governance) ignored the unlabelled
  RayServices.
- **Bugs the real runs found, fixed:** HyperPod takes lifecycle scripts only from a `sagemaker-*` bucket (its error says
  "not owned"). The chart's `aws-hyperpod` namespace comes only with the deep health check. The CUDA image's head
  could not start on HyperPod's CPU nodes. Every pod with no GPU now gets `NVIDIA_VISIBLE_DEVICES=void`, which makes an
  existing EKS app's next redeploy a new cluster. Doctor read AWS without the `[aws] profile` and sent `includeAll`
  where EKS refuses it. A crash loop's error now quotes the runtime's message.
- **Tries:** five in all (two of run 1, three of the combined session). Cleanup was verified after every one.
- **Next:** the branch's real suite and coverage-finish (main session). Then M4d (`gpubox hyperpod create/delete`), the
  Inference Add-on detection, or a Karpenter session after the human prices it.

## 2026-10-25 (M4b: models and LLMs on the user's own EKS, scale to zero, GPU, S3 mode; merged into main)
- **What works on EKS now** (all proven on the shared EKS test cluster in `gpubox-test`, confined, nothing public):
  - idle: workers scale to zero after 16 idle minutes (measured 1,002 s from the smoke). A call at zero says so. `gpubox start` wakes one (70 s on a warm node). `gpubox idle off/on` also works.
  - stop and start, an in-place code redeploy (147 s) and new-cluster redeploys, `gpubox logs`, `gpubox doctor`, `gpubox ui` through a 127.0.0.1 port-forward, and down with nothing left.
  - GPU workers: an NVIDIA L4 (g6.xlarge, driver 580.178.04): a Ray CUDA app (deploy 243 s) and an LLM on Ray Serve LLM (vLLM 0.26.0, Qwen3-0.6B: deploy 408-528 s, chat answered in 357 ms).
  - S3 mode with EKS Pod Identity: each deployment gets its own `bundles/eks/<id>/` copy. Its role reads only that prefix and trusts only this cluster, namespace and ServiceAccount. k3d tested it, and its real run is M4c's.
- **Bugs the real runs found:** the Ray LLM image's HOME (/root) was not writable with every capability dropped, so the replica died on /root/.cache. The fix puts an LLM pod's HOME in its emptyDir. `down` needed a right outside the checked set in ConfigMap mode. The GPU pool's first spot claims did not come up for 30 min once, and Karpenter retried.
- **Final review** (4 reviewers, each finding verified, no security findings): plan.json is now written only once an apply lands. A resumed code redeploy waits for the head's mount. S3 mode releases superseded copies after ready. KubeRay 1.6.2 is confirmed as the minimum.
- **Gates:** lint and every tier pass on main (7c425b5). Coverage: unit+integration 97.8% line, 99.6% function. 7 of 115 files are below 95%: EKS apply/target (its k3d data comes from before the final fixes, and the k3d tier reruns on main now), the S3 lease paths that only real S3 runs reach, and SageMaker files whose aws data predates later line changes.
- **k3d rerun on main** (2026-10-25, 2h38m): 67 passed, 16 skipped. The gate after it: 6 of 115 files below 95%. EKS target.py is at 89%, from S3 mode's AWS reads, which M4c's real run covers. Leases, SageMaker idle, lifecycle, logs, apply and teardown hold aws data older than later line changes. A refresh would rerun 101 related T2s, GPU ones included, so it is folded into M4c's end-of-branch runs as a CPU-only sweep.
- **Next:** M4c, the HyperPod layer (plan docs/plans/2026-10-25-m4c-hyperpod.md, reviewed and revised); its real run waits on the human's three answers.

## 2026-10-25 (gpubox ui on Tailwind CSS; merged into main)
- **Human, 2026-10-25:** the UI is too primitive, so use Tailwind CSS at least.
- **Done (742e49c):** Tailwind v4.3.3 (build-time only, exact pins) restyles the dashboard: a top bar, the deployments table with a coloured pill per state, the overview as cards (status and cost, commands, events, logs in mono blocks), loading and empty states, dark mode by the system setting, and visible focus rings. The information and the behaviour are the same. The bundle stays offline (system fonts, no url(), no links), and licenses.md now lists Tailwind. The consent page's own style block matches. Its markup, JS, CSP and headers are unchanged. Screenshots: docs/ui/.
- **Left:** no screenshot was taken of a live plan card on /approve. Approve is not styled as the primary button, because that needs the consent page's JS.

## 2026-10-25 (keep-warm: keep a minimum, hold for a while, or scale to zero after a set idle time)
- **What a user can choose now** (the human asked on 2026-10-24 for a keep-min option and a hold option):
  - `[scale] min = N` keeps N instances up (preset auto).
  - `[scale] hold = "3h"` or `gpubox start --hold 3h` keeps one copy until the hold ends. The idle tail then runs.
  - `[scale] idle_after = "45m"` (15m to 24h) scales to zero after that long with no calls.
  - The deploy question offers keep-min, hold and scale-to-zero with the plan's numbers. The card prices the hold ("about $X, the 3h hold included"). The skill documents every option in `references/keep-warm.md` (the human asked for every option in the skill, so a client knows them).
- **Task 0 finding:** the plain idle alarm undid a wake from 0 copies. The FILL metric-math alarm lets the wake stand. FILL is now rendered at every k, which also fixes main's latent k > 1 traffic-wake undo.
- **A bug the T2 found, fixed (58f83d9):** a start from 0 copies asked for its copy before it held the copy. Target tracking's scale-in alarm was still in ALARM from the idle tail, so it took the copy back mid-start and the start waited 30 min. The bug is not hold-specific: any plain start within about 25 min of a scale to zero hit it. A floor-0 start now holds first, and its wait fails at once (`copies-taken`) if the copy is taken. The test stack lock also ignored only full-line comments, so two workers of one checkout clashed. That is fixed too.
- **Measured (ml.c6i.xlarge, us-east-1, both T2s in parallel, 82 min, about $0.53, cleanup verified in both regions):** deploy hold 1,500 s, then release in 41 s. Start hold 1,199 s, release in 31 s. A plain start held 882 s (the idle tail only). With `idle_after = "20m"` the copy stayed 1,689 s after the call, a lag of 189 s. That lag is under `IDLE_ALARM_LAG_S` (200), so it stays. The plain alarm upgraded to FILL in place. The wake from 0 copies landed in 198 s and stood.
- **Final review:** fix first, with one Important item fixed (648a8c0). held_smoke now counts a floor-0 start's early hold as in place, so a failure before its own call releases it instead of noting scale to zero armed. Doc minors are fixed.
- **Merged into main** (69a36c9): lint and every tier pass. Coverage with the T2s' aws data: unit+integration 97.3% line, 99.1% function, and 11 of 111 files below 95% (13 before). The EKS files wait on M4b's k3d data. Some SageMaker files' aws data predates later line changes, because no full T2 sweep has run since M4a.
- **Next:** M4b Task 9 re-review, then Task 10 (the real EKS runs).

## 2026-10-24 (SGLang speed mode needs GPU headroom; merged into main)
- **Found by the human's MiniMax-H3 rerun** on SGLang: ml.p4d.24xlarge, FSDP over 8 GPUs, `performance_mode = "speed"`.
  - Denoise ran at 13 s per step. The old one-GPU app took 143 s.
  - With every component resident, NCCL couldn't allocate its buffers: every rank logged `NCCL WARN Cuda failure 2 out of memory` at start. The job then failed at the VAE decode's all_gather, 11 minutes in.
- **Fix:**
  - Under speed or manual, plan refuses `headroom-too-small` when the weights per GPU leave less than a reserve: 0.6 of GPU memory, at least 8 GiB. The reserve is an estimate fitted to this one failure, which it refuses by 0.9 GB. The fix text points to `performance_mode = "auto"` or `"memory"`.
  - The start watch treats that NCCL line as fatal, so a deploy fails at start, not mid-job.
- **Limits:**
  - The rule is strict on 80+ GB GPUs.
  - The pattern comes from NCCL's usual format. Nobody has checked it against the real log line yet. The fork was asked for that line.
  - Wan2.2 5B in speed on p4d is now refused, because of its fp32 DiT. The default mode is unaffected.
- **Rerun in auto mode passed** (the human's deployment, via the fork):
  - The update deploy took 884.8 s, with model load at 842 s.
  - Two 15 s jobs ran through `gpubox invoke --job`: t2va in 722.8 s, then fl2va from clip 1's last frame in 738.7 s. Both are 1344x768 at 24 fps with 32 kHz stereo audio. Joined, they make 30.2 s, and the seam frames match.
  - Auto is about 10% slower than speed's denoise, and logged no NCCL out-of-memory lines.

## 2026-10-24 (SGLang serves video and image models on SageMaker; merged into main)
- **What:** SGLang 0.5.22, from AWS's SageMaker DLC, is gpubox's engine for text-to-video, image-to-video and text-to-image. It was asked for through the fork session, from the human's MiniMax-H3 trial.
  - **Selection:** gpubox detects the model from `model_index.json` (or `modular_model_index.json`) or from SGLang's own name table. Plan refuses in advance what SGLang would download or fail on at start. It refuses overlays, quantized checkpoints, a component folder that is not staged, a repo no family detector matches, offload SGLang cannot do, and FSDP beside replicas.
  - **Calls:** a small jobs adapter (submit, status, fetch, delete), shipped as a code bundle and started by SGLang's plugin hook. `gpubox invoke --job` drives a job end to end and prints the job ID as soon as it is submitted, so a killed run can resume.
  - **Layout:** Ulysses, ring or FSDP across a node's GPUs, with sizing that walks to a type that holds the model whole. The card, the docs and a diffusion skill page cover it.
- **Real tests:**
  - **GPU coverage runs:** two short SageMaker training jobs on ml.g6.xlarge, together about $0.22, brought the adapter to 97% coverage with real SGLang.
  - **p4d T2, both legs passed in 47 min:**
    - Wan2.2-TI2V-5B video: every op, the queue cap (2 accepted, then `busy`), and a real SIGTERM then resume of `invoke --job`. Start 730 s.
    - Z-Image-Turbo images: one in 11 s, eight in 13 s. Start 697 s.
    - 37.3 endpoint minutes, about $15.71. Evidence is in `docs/spikes/te/sglang.json`, and p4d's `tested` gains sglang.
  - **Cleanup:** the main session ran `reap --verify` after every run (found nothing, left nothing), and count.py showed 0 in both regions.
- **Reviews:** six task reviews with fix rounds. Then a pre-run safety review of the T2: its NO-GO capped every wait and kept the run inside the approved $44. A final branch review found it ready to merge.
- **Coverage on main:** the GPU and container data were joined, and `[tool.coverage.paths]` now maps data a worktree recorded. The gate still fails on 13 files:
  - 9 are EKS files, whose k3d data lands with M4b's merge.
  - 4 are SageMaker files (lifecycle, idle, apply, teardown and logs at 86.6-94.9%) that need a refresh from the next SageMaker T2.
- **Parked:** a video submit can wait 300 s, but SageMaker answers a caller within 60 s. Fixing it edits the adapter and needs a GPU T1 rerun.
- **Next:** tell the fork session the commit. The human can rerun the MiniMax-H3 trial with `engine = "sglang"`. M4b continues with Task 5.

## 2026-10-23 (four bugs from the human's first real use; merged into main)
- **The trial:** the human ran MiniMaxAI/MiniMax-H3 as `task = "custom"` on ml.p4d.24xlarge with `gpus = "all"`, through an own Ray app. That model is an audio+video diffusion model of about 144 GB. It deployed and served: a 5 s clip took 957 s, and a 14 s clip from a photo took about 2 h. The human then removed everything with `gpubox down`.
- **Bugs fixed:**
  - (a) The engine line said "tensor parallel 8" for a Ray app. Only vLLM (`allowlist.SHARDED`) gets those words. Other engines say the code must spread the work over the reserved GPUs.
  - (b) recommend ignored `gpus` and called p4d "too small". Every recommender path now counts the reserved GPUs' memory, and a type with too few GPUs is refused even with no model.
  - (c) The cold-start estimate said 15 min against 44.5 min. It now counts staging (about 82 MB/s), the copy into the model's prefix, and the right start. On H3 it reads about 51 min, an honest overestimate.
  - (d) Tests had written five fake deployments into the human's real `~/.gpubox`. Two unit tests had no HOME of their own, and the guard was off in any session that held a network test. Now every non-aws/eks test gets a temp HOME, even beside aws tests. The guard covers every session without an aws or eks test. The human asked for the records to be removed, and they were.
- **Checks:** unit 4158, local 621, and lint. Containers 23/23. Hub `test_select_hub` 48, and its missing layout-fixture expectations are fixed. k3d 31 passed, with one machine-wide listener check that flakes while other agents run.
- **Next:** the human asked for an SGLang diffusion engine (video and image generation, all GPUs through sequence parallel and FSDP). It is planned and in review. Its real test on p4d is approved up to about $44.

## 2026-10-23 (the best layout for any LLM: a measured vLLM layout picker; merged into main)
- **Why:** the human wants gpubox to host any model with the best config, and for LLMs to measure, then pick.
- **What:**
  - One picker (`target.vllm_layout`) chooses the GPUs per copy (tensor parallel) for each multi-GPU type. It also chooses whether expert parallel is on for an MoE, and so the copies per instance.
  - Inputs: vLLM's 0.90-utilization fit, head and quantization-block divisibility, NVLink against PCIe, and the goal. `gpus` overrides it.
  - The plan card's `layout:` line says how and why, with the runner-up as "close".
  - The instance walk reads preferred types first, then the rest, so a preference never turns into a quota refusal.
- **Benchmark** (`test_t2_vllm_layout.py`, 2 x ml.p4d.24xlarge in parallel, all 8 layouts, $51. Run 1 died on a test bug after 2 layouts, $21). Throughput at 64 in flight:
  - dense Qwen3-8B: 1 GPU x 8 copies 16.8 rps, TP 2 x 4 23.9, TP 4 x 2 28.3, TP 8 27.7.
  - MoE Qwen3-30B-A3B-FP8: TP 1 x 8 19.5, TP 2 x 4 22.1, EP 2 x 4 21.8, EP 8 16.7.
- **The rule** (`derive`'s output, not hand-tuned, recorded in `docs/spikes/te/vllm-layout.json`):
  - dense: TP 4 x 2, or TP 8 for the latency goal.
  - MoE: TP 2 x 4, or 8 x TP 1 for latency.
  - expert parallel is never picked first. It ran fine on the A100, but it was slower.
  - Limits, in the decisions doc: one request shape, one model per kind, and two picks within about 3 % on one run each.
- **Reviews:**
  - plan review.
  - four tasks, each reviewed.
  - the final review found one Important item, the preference that became a quota refusal. It is fixed.
  - the evidence review was approved.
- **Checks:** lint, unit 4146, local 621, tooling 230 on main after the merge.
- **Also:** the tests' real-home guard compares mode, not ctime. The person's own gpubox, run beside the tests, re-sets 0700 on its dirs.

## 2026-10-23 (M4a: a CPU Ray app on the user's own EKS namespace, private; merged into main)
- **What:** `gpubox deploy --on eks` renders a KubeRay RayService plus a code ConfigMap into the person's namespace, under their own kube context and credentials.
  - Only a ClusterIP. `gpubox invoke` reaches it through a supervised `kubectl port-forward` on 127.0.0.1.
  - No ingress, no RBAC, no gate key and no Ray auth (the human's rule on 2026-10-22: no ingress means private).
  - The plan pins the cluster by name, server and CA hash. Rights are checked before any create. Down deletes the two exact names and then verifies.
  - `key rotate`, the last stub, is gone.
- **Plan and reviews:** `docs/plans/2026-10-22-m4-eks-hyperpod.md`, 8 tasks, each reviewed and fixed. The final whole-branch review found 2 Important items and 11 Minor ones, all fixed. The worst: a missing right was found only after the RayService already existed and billed. The re-review approved with nothing open.
- **Checks on the merged branch:**
  - lint, unit 4115, local 621, hub 242, containers 22, k3d 32.
  - shared EKS test cluster (us-east-1, namespace `gpubox-test` only): 7 passed, echo deploy 241 s, the listener only on 127.0.0.1, and namespace delete 13 s. A read-only check afterwards found the namespace gone.
  - coverage: line 98.27%, function 99.81%, no file under 95%, with main's aws data carried and no t2-related sweep (ruling).
- **Next:** M4b (GPU workers, S3 mode, scale to zero). Before it, raise the in-cluster read exposure of the S3 weights with the human: there is no Ray auth. Then M4c, the real private HyperPod run.

## 2026-10-23 (fill the node on a real p4d: packing works, scale-in fixed; merged into main)
- **Packing T2 on ml.p4d.24xlarge (us-east-1, k = 8), three runs:**
  - Run 1 found that SageMaker refuses BINPACK without AvailabilityZoneBalance (botocore marks it optional). Fixed with BINPACK plus PERMISSIVE.
  - Runs 2 and 3 passed packing: 8 copies on one instance in 441-448 s, and 8 distinct GPU identities. Describe read the placement back. p50 was about 1.4 s.
  - Both failed scale to zero. Target tracking removed one copy every 6 min: a 300 s cooldown plus about 60 s Updating. So the node billed about k x 6 min after every idle period.
  - Cleanup was verified after every run: reap empty, and zero resources in both regions.
- **Why the first fix did not work:** run 3's all-at-once release was a step policy to 0 copies, with an alarm on 15 quiet minutes. It reached ALARM, and CloudWatch invoked it. But Application Auto Scaling "gives precedence to the policy that provides the largest capacity", so target tracking always won.
- **Fix:**
  - At k > 1 both target tracking policies get `DisableScaleIn`, so scale-in only happens through the idle release.
  - The idle alarm reads < 0.001 requests per copy.
  - Trade-off, stated on the card: under a light, non-zero load, a packed deployment keeps every instance it added. It releases them after 15 quiet minutes.
  - k = 1 renders byte-identical.
- **Checks:** lint, unit 3694, local 581, tooling 229. Reviewed twice: one Important item, the release after a long hold, is now what run 4 tests.
- **Run 4 (human approved): PASSED, 1:48, no findings.** Evidence is in `docs/spikes/te/fill-node.json`.
  - Packing: 8 copies on one instance in 452 s, p50 1.36 s.
  - Release after a long hold: the idle alarm went to ALARM at 1078 s, while the floor still clamped it. MinCapacity dropped to 0 at 1899 s, and the re-invoked idle policy set 0 copies at 1918 s, 19 s later. So CloudWatch's re-invocation works for Application Auto Scaling.
  - To zero: 0 instances 2764 s after done.
  - Wake: 8 copies in 387 s. Start: 8 copies in 374 s.
  - In-place update: 631 s, with the hold at 8.
  - Down: 1.76 endpoint-hours, about $44 billed.
  - Cleanup was verified: reap empty, and zero resources in both regions.
- **Next:** the combined T0+T1+T2 coverage on main gets refreshed with the next SageMaker T2 pass.

## 2026-10-23 (fill the node: k copies per multi-GPU instance; merged into main)
- **Why:** the human asked for full use of a whole node, an A100 node included, not one GPU on it.
- **What:** on a GPU type a copy takes the fewest GPUs it needs: vLLM's tensor parallel, TEI and Ray 1, or the `gpus` key. gpubox then runs k = GPUs // GPUs-per-copy copies on each instance, which is 8 one-GPU copies on ml.p4d.24xlarge. CPU types stay k = 1. Presets, `[scale]` min/max, the warm hold, the wake, start and rolling updates move in units of instances, k copies each. Every floor derived from k is capped at the Max it is sent under. Waits for a rising count settle at least at that floor. Packed ICs get `SchedulingConfig.PlacementStrategy = "BINPACK"`. Every cost (card, benchmark, receipts, status) prices instances, not copies. A `gpus` change that moves k recreates the IC (`gpus-changed`). A type change replaces the endpoint.
- **Plan and reviews:** `docs/plans/2026-10-23-fill-the-node.md`. The opus plan review found 1 Critical item: a deploy waking at 0 copies would wait out 3600 s of billing. It found 4 Important items too. All were folded in before code. Four tasks followed, each reviewed and fixed. The final whole-branch review found the update hold scaling to k right before UpdateInferenceComponent, which gave busy refusals. That is fixed. Its re-review caught a start/deploy refusal loop the first fix added, and that loop is removed. k = 1 behaviour is unchanged, apart from two corrected texts and start no longer hanging on an overshoot.
- **Checks:** lint, unit 3685, local 581. It merged on unit and local tests plus review (e2e at the end). The real p4d T2 is being written, and it is the gate before release. That T2 runs at k = 8: BINPACK accepted and read back, 8 copies on one instance, MinCapacity 8 through the hold, the wake's CopyCount 8, scale to zero and back, an in-place update, and teardown verified. Combined T0+T1+T2 coverage is measured after it.

## 2026-10-23 (multi-GPU copies beyond vLLM: the `gpus` key; merged into main)
- **Why (human, via the trial session):** an own image of a ~144 GB model on ml.p4d.24xlarge needs one copy to reserve every GPU. The human asked for full use of a whole node, an A100 node included, not one GPU on it.
- **What:** `gpus` in gpubox.toml (a positive int or `"all"`) works for an own image and a Ray app. The IC reserves that many GPUs, with CPU and memory in proportion (`render.gpu_ic`). Ray apps get `GPUBOX_GPUS`/`num_gpus` to match. The fit check counts the reserved GPUs' memory, and its fix lists only types with enough GPUs. gpubox refuses `gpus` on vLLM and TEI apps (`gpus-not-for-engine`), on a CPU type (`gpus-on-cpu`), above the type's count (`too-many-gpus`), and off SageMaker. The card already says that the instance is billed whole, and how many GPUs the copy reserves.
- **Docs:** own-images.md holds the key and a long-jobs procedure: job id, status and fetch, results over the size limit to S3, and one copy or shared state. calling.md confirms the 60 s reply and the 8 min stream. AWS's guide says 25 MB payloads and its FAQ says 6 MB, so stay under 6 MB. The interfaces spec is updated too.
- **Checks:** lint, and the unit and local tiers. Review found two faults: the fit fix offered CPU types with `"all"`, and the refusals were untested at plan level. Both are fixed, because the check now runs in the render functions the unit tests reach. No T2 ran: an N-device IC is the shape vLLM tensor parallel already ran on p4d.
- **Next:** fill the node with copies, k = GPUs // GPUs per copy on one instance, priced per instance. It is planned on branch multi-gpu, with one packing GPU T2.

## 2026-10-22 (`gpubox config`: config.toml from a command; merged into main)
- **Why (the human, trying gpubox from main):** a command should create or change config.toml.
- **What:** `gpubox config show [--json]` prints each value and where it comes from. `gpubox config set <key> <value>` and `gpubox config unset <key>` take exactly `aws.profile`, `aws.region`, `aws.stack` and `eks.context`. A profile must exist in the person's AWS config files (read only, no AWS call). A region must be one gpubox pins images in. The new file must pass `load_user` before it replaces the old one, through a temp file, fsync and `os.replace`, at mode 0600 in a 0700 folder. A file gpubox already refuses is never rewritten. `set` prints the resulting file.
- **Who runs it:** the person. The skill lets the agent run `config show` only and relay the `config set` line, since the profile decides which AWS identity every gated command uses. Fix texts that said "set [aws] profile in ~/.gpubox/config.toml" now name `gpubox config set aws.profile <profile>`.
- **Checks:** lint, unit 3637, local 581. Review found one bug: the file printed on one escaped line. It also found a test that patched gpubox's loader. Both are fixed with real-file tests.

## 2026-10-22 (HyperPod on EKS: research)
- **The human's request:** research EKS HyperPod, then build it.
- **Research:** `docs/research/2026-10-22-hyperpod-eks.md`, from five lenses: the platform, serving, the open-source code, fit with gpubox, and real testing. It has a synthesis and a fact-check pass. That pass tried to refute 15 claims and fixed 7 sentences. The clones sit in a read-only clone directory outside the repo (sagemaker-hyperpod-cli, sagemaker-hyperpod-cluster-setup, ai-on-sagemaker-hyperpod, awsome-distributed-training).
- **What it found:**
  - A HyperPod EKS cluster is an EKS cluster the user owns, with SageMaker-run nodes. AWS documents Ray Serve on it through the stock KubeRay operator.
  - The HyperPod Inference Operator gives every deployment a load balancer, and it has no field to make that balancer internal. Public sources could not settle its default scheme. gpubox cannot keep "nothing public" on that path.
  - Attaching HyperPod to the shared EKS test cluster would change the whole cluster. That cluster also runs Kubernetes 1.36, and HyperPod supports 1.30-1.35. So a real HyperPod test needs its own small cluster: about $0.40 a CPU session and $1.80 a GPU session.
- **Measured (read-only):** the SageMaker test account holds no HyperPod cluster. Its HyperPod quotas are already raised (total 30, ml.t3.large 20, ml.g5.xlarge 1). VPC, Elastic IP and NAT headroom exists.
- **Rulings I made** (recorded in `docs/product-decisions.md`, "HyperPod on EKS"): build option 1, which is M4's RayService plus a read-only HyperPod layer. gpubox never creates clusters. The Inference Operator and HyperPod training wait. If that is wrong, the HyperPod layer is small and option 2 or 3 can follow.
- **Next:** the M4 + HyperPod plan, then build M4 on k3d and the shared EKS test cluster. A real HyperPod test cluster waits for the human.

## 2026-10-22 (the stack's default caps confirmed)
- **Human:** keep ml.* as the default, and document the exposure as it is now. Recorded under decision A in `docs/product-decisions.md`.
- **Already documented:** the README, `skills/gpubox-deploy/references/setup.md`, the interfaces doc (section 7) and the template's cap comment say two things. A session with no session policy can create billable endpoints and training jobs of any allowed type, bounded only by quotas. An admin narrows the caps with patterns. No code change.

## 2026-10-22 (instance catalog: any SageMaker instance type; merged into main)
- **Merged** at 1646589. Plan: docs/plans/2026-10-22-instance-catalog.md. Research: docs/research/2026-10-22-instance-types.md. Decisions A-F: docs/product-decisions.md, "Any instance type when published".
- **What changed for a user:**
  - **The catalog:** `instances.json` lists 133 hosting and 161 training types. `scripts/sagemaker_rates.py` generates it from AWS's price list, EC2 and Service Quotas (read-only, $0). GPU memory is EC2's exact figure.
  - **The pick:** `plan` takes the cheapest type that holds the model from every type the stack and the quotas allow. An older GPU (`ml.g4dn.*`) only when named. A cheaper type the stack or a quota blocks shows as "recommended, not enabled". A deployment keeps its deployed type.
  - **Hardware rules:** the rules cover each engine's CUDA compute capability, CPU arch and AMI by family. vLLM below CC 8.0 warns about bf16, and TEI turns flash attention off there. Families gpubox has not run carry "not run by gpubox".
  - **At apply:** a capacity shortage or a type SageMaker refuses gets a fix that names the plan's next type, with its rate.
  - **IAM:** the stack's AllowedInstanceTypes and TrainInstanceTypes take patterns, `ml.*` by default (template 0.14.0-draft). Each apply's session policy pins its create to the approved type.
  - **Graviton:** vLLM serves on Graviton CPU through AWS's arm64 vLLM image when the type is named. It also serves there with `goal = "cost"` for text generation up to 4 GB of weights. A quota refusal there also names a GPU type.
- **Reviews:** 13 tasks, each reviewed. The final whole-branch review (opus) asked for one fix wave. It named four faults. GPU memory was stored in GiB but read as GB, which had moved 7B-class models off ml.g6.xlarge to a 2.3x pricier type. The quota-blocked cheaper type was never shown. The hub fixtures were stale. The fourth item was the Graviton quota fix. The re-review was clean.
- **Checks at the branch's end:** lint, unit 3615, local 581, and the hub and containers tiers pass. The coverage gate reads 98.37% line, 99.84% function, 0 of 97 files below 95%. The $0 IAM T2s pass: instance cap with a pattern case, the session pin, train IAM, spike D, m1b and p6. The CPU and plan-time T2s pass too: plan, plan engines, regions, one CPU deploy and preflight paths. After every run, reap --verify and the gpubox-/test- count were empty in both regions. The skill was tried by hand twice (docs/research/2026-10-21-skill-trials.md): both passed, and nothing was approved. No GPU T2 ran, because the g6 and p4d paths did not change.
- **Rulings I made, each with its cost if wrong:**
  - Quota reads are split. The pick searches up to 24 types in rank order, and alternatives take 2 found within 4 more. If that is wrong, a pick past 24 reads refuses.
  - Ray CUDA keeps the gpu-3-1 AMI where it is allowed and takes gpu-4-1 only on p6, g7 and g7e (untested, labelled). If wrong, those families fail at container start.
  - Graviton: at most 4 GB of served weights, with a 1.5 GB runtime reserve (ml-review). There is no switch on 0 GPU quota. A Graviton-less stack falls back to the GPU, and an existing GPU deployment keeps its GPU. After `down`, a cost-goal redeploy stays on the last type. If that is wrong, small cost-goal models pay GPU rates until the person names a Graviton type.
  - The Graviton quota refusal is fix text only, no automatic switch. If wrong, a new account's cost-goal user follows one more instruction.
  - ml.c5.xlarge ties ml.c6i.xlarge. The tested tie-break keeps c6i.
  - A tensor-parallel plan on a family gpubox ran only at TP 1 carries no "not run" line (`tested` is per family).
  - The catalog was rewritten from AWS after the fix wave (B200/B300 memory). Only those 4 values moved.
  - Spike D's rerun rewrote its records with the raw account ID. The committed, redacted records were kept, with the same results.
- **Open, for later runs:** EC2's GPU memory is 0.3-0.9 GB per GPU above what CUDA reports on A100 40GB, H100, H200 and T4. So KV room there is a little high (p4d now 42.95e9 bytes per GPU). Check it in the next p4d LLM T2. The arm64 vLLM image, Ray on gpu-4-1 and the new GPU families are untested (decision D/E/F).
- **Still with the human:** the stack's default caps, `ml.*`. Sessions without a session policy can create billable endpoints and training jobs of any capped type.
- **Gate on main** (d87a3f3): the same 98.37% / 99.84%, 0 of 97 below 95%. Archives: `.scratch/archive/instance-catalog-sdd` (ledger, reviews) and `instance-catalog-gate`.
- **Next:** the GPU vLLM v2.7 tag was rebuilt upstream with a new digest: a bump candidate that needs a GPU T2.

## 2026-10-22 (coverage gate after the audit fixes)
- **Passes at ba7126d.** Unit+integration line 98.35%, function 99.84%, 0 of 97 files below 95%.
- **AWS data:** the bumps gate's data, carried by line diff (82 files copied, 10 remapped, 95 arcs lost).
- **Archive:** `.scratch/archive/audit-fixes-gate`.

## 2026-10-22 (audit fixes: the 16 findings of the 2026-10-22 audit; merged into main)
- **Merged** at d3c30ba. Plan: docs/plans/2026-10-22-audit-fixes.md. Report: docs/research/2026-10-22-quality audit.md.
- **What changed for a user:**
  - **Receipts:** after an instance-type replace, `down`'s receipt and the dashboard price each window at its own type's rate. A deploy records its price. Finding 1's case now gives $11.47, not $2.24.
  - **Training:**
    - `gpubox train` gets deploy's target-changed refusal, with a fix that names `gpubox train init`.
    - The dataset text check reads 1 MiB slices, and the upload uses the S3 pool, manifest last.
    - The run-exists advice names only what changes a job.
    - `recommend` refuses a training run.
  - **Bedrock:**
    - A failed status with nothing deployed says deploy again.
    - App folders are named from the whole model ID.
    - `down` counts tokens for every profile ARN.
  - **Dashboard:**
    - The home keeps a live read while the index still shows the state it was read against.
    - The Overview lists every waiting plan.
    - The wheel test checks the bundle.
  - **`deploy --from-run`** keeps the person's comments.
- **Reviews:** each task had a review. The final whole-branch review (opus) asked for one fix wave. It named the from-run fallback, a real-run check of a replace's order, the Bedrock token dedupe test, the waiting-plans wording, and 4 stale doc and skill lines. A scoped re-review found it clean. `make test` is green: frontend 27, unit 3496, local 581, tooling 227, ray-python 3491.
- **T2s at the branch's end:** only the files the changes touch (the human asked for tests of the related files only): endpoint replace, Bedrock, the train CLI and `--from-run`. 8 passed in 70 min, in 4 workers, CPU and Bedrock only. The replace T2 now asserts that the new endpoint config is created before the endpoint is deleted. The verify sweep and the count (SageMaker and Bedrock profiles, both regions) left nothing.
- **Rulings I made, each with its cost if wrong:**
  - **A ledger from before this change keeps the newest-rate fallback** (shortcut comment). No such ledger exists before launch. If wrong: a mixed old ledger shows a low receipt once.
  - **pytest's /tmp cleanup warnings are left as they are:** they come from the environment, and rm in /tmp is denied by policy.
  - **Old slug-named Bedrock app folders aren't found after the rename:** there are no users yet. If wrong: a rerun inits a second folder.
  - **Finding 15 needs a real run.** The final review overturned my offline-only ruling: apply's order is fixed code, so the check went into the replace T2.
  - **`--from-run`'s invalid-TOML branch was dead and is deleted:** config refuses an empty from_run. If wrong: bad inserted text raises bad-config, and nothing is written.
  - **Deferred minors left as they are,** as the final review triaged: a plan.py one-expression nit, and no empty-file is_text test.

## 2026-10-22 (coverage gate after the bumps and the dashboard)
- **Passes at c47c25c.** Unit+integration line 98.36%, function 99.84%, 0 of 97 files below 95%.
- **AWS data:** the d1 gate's data, carried onto HEAD by line diff (79 files copied, 18 remapped, 235 of 12,277 arcs lost). The bump and dashboard T2s ran without `--cov`, so they added none.
- **Archive:** `.scratch/archive/bumps-gate`.

## 2026-10-22 (the dashboard T2 passed)
- `test_t2_dashboard.py` passed on main at 41d3f44 in 14 min 21 s on one ml.c6i.xlarge (about $0.05). It runs headless Chromium against a real deployment and checks:
  - the home row, the Overview's status lines with the cost so far, the `ready` event, and a 200 from `/logs`.
  - that no response, the pages included, names the account.
- The verify sweep and the gpubox-/test- count (us-east-1, us-west-2) left nothing.

## 2026-10-22 (vllm bumped to v2.7, vLLM 0.31.1; GPU T2 passed; merged into main)
- **The human's direction:** plan the vLLM v2.7 bump and run its GPU test (about $1.60). Plan: docs/plans/2026-10-21-vllm-v2-7.md.
- **Merged** at 94fa04a. 6df19c6 is the bump through `bump_engines.py propose vllm --write`, to server-sagemaker-cuda-v2.7. The AMI is unchanged, because the CUDA major holds. The review fixes come after it.
  - The probe now reads `add_api_route`, `path=`, non-literal paths, any receiver, `add_route` and `@api_route`. `vllm.json` was regenerated: 79 routes, sealed.
  - `probe_engines.py check --image` re-derives `vllm.json` from the image, because a plain `check` never does.
- **D1 and D2 are my rulings, recorded in product-decisions.md. The human can reverse either:**
  - `/v1/systemone` counts as inference.
  - plan refuses the 8 architectures vLLM now runs only on its Transformers backend.
- **T2s, serially, on one ml.g6.xlarge:** the regions check, the chat plan and `test_t2_vllm.py` all passed. `test_t2_vllm.py` took 101.1 min, about $1.90. The 85 min figure was an estimate. No FINDING. The verify sweep and the gpubox-/test- count (both regions) left nothing.
  - The other T2s the selector names don't run the vLLM image, so they were skipped.
- **Measured: vLLM's update downtime is 12 min, not 7:**
  - The run printed its MEASURED line only under `-s`, so the five swaps' times were read back from the deployment's events.ndjson (`docs/spikes/te/vllm-update.json`).
  - The median from the deploy's start to the smoke's 200 is 704.2 s. M0 (j)'s 381.4 s was the IC start alone, leaving out the old IC's delete. The vision swap took 1666.6 s.
  - `UPDATE_DOWN_MIN[("vllm", "gpu")]` is now 12, so the plan and consent cards say "about 12 min". `V_DECODE` stays spike V's figure, since the throughput can't be read back.

## 2026-10-21 (ray-cuda bumped to v1.5.2; both GPU T2s passed; merged into main)
- **Merged** at 00562e9, through `bump_engines.py propose ray-cuda --write`. Ray stays 2.59.0 and CUDA 12.9.1, so the AMI rule keeps the pinned one. The freeze moves only uv and wcwidth, as for ray-cpu.
- **GPU T2s on one ml.g6.xlarge, one at a time:** `test_t2_ray_cuda.py` passed. `test_t2_train_gpu.py` passed alone (14 min 28 s), after an earlier try lost the g6 to InsufficientInstanceCapacity and then waited out its timeout on t2.lock. That orphaned pending job was reaped with `reap --run`.
- **Cleanup:** the verify sweep left nothing, and the gpubox-/test- count is 0 in us-east-1 and us-west-2: endpoints, configs, ICs, models and running training jobs.
- **Lesson kept in the run scripts:** pytest runs in the foreground under `timeout --signal=INT`. A background `&` job ignores SIGINT, and TERM kills pytest with no cleanup.

## 2026-10-21 (ray-cpu bumped to v1.5.2 through `bump_engines.py propose`; merged into main)
- **The human's direction:** bump both Ray images and run the two Ray GPU tests (about $0.50-1.00). Plan: docs/plans/2026-10-21-engine-bumps.md.
- **Merged** at 672deed. `propose ray-cpu --write` built the lock entry and the freeze. Ray stays 2.59.0 and the AMI is unchanged (CPU). The freeze moves only uv (0.12.24 to 0.13.4) and wcwidth (0.9.2 to 0.9.3): no torch or CUDA library moves.
- **CPU T2s:** the selector's lock-change set, 83 tests with `-m "aws and not aws_gpu"`: 80 passed, 2 skipped, 1 failed. The failure was a stale test, not the bump: test_t2_plan.py still unpacked two CPU serving types after c7i left the allowlist. It was fixed on main (5c9d480) and rerun: passed. The verify sweep and the gpubox- count check left nothing.
- **Evidence:** the TEI CPU IC rate from this run, 1.958 inputs/s (682823b).
- **Next:** ray-cuda goes in on its own branch once `test_t2_train_gpu.py` passes on the new image (`test_t2_ray_cuda.py` already passed).

## 2026-10-21 (the sdist is an allowlist; merged into main)
- **Merged** at 7cbeac3. pyproject's sdist now ships an allowlist of top-level paths: src, tests, frontend, skills, scripts, docs, README.md, Makefile, uv.lock and .python-version (pyproject.toml always goes). Inside those, frontend/node_modules, `__pycache__` and any `.env` are excluded.
- **Why:**
  - Main's sdist carried 723 files of graphify-out/ and .a symbol-aware refactoring tool/: local tool output that git doesn't track and .gitignore doesn't name.
  - A build in a `.worktrees/` checkout applied no .gitignore rule at all, so it would take .venv, node_modules or a .env.
- **Checked:** built from main and from a worktree, both sdists list the same 781 files (4.7 MB, down from 7.3 MB). A unit test pins the allowlist and the excludes.

## 2026-10-21 (the dashboard: a React home and a deployment Overview; merged into main)
- **The human's direction:** make the dashboard better. Asked whether static pages would do, the human kept React + Vite + TypeScript as decided, and asked for the dashboard as that app.
- **Merged** at 30d4f85. Plan: docs/plans/2026-10-21-dashboard.md. `make test` on main is green. The counts: frontend 26 (100% of lines and functions in every file), unit 3485, local 578 (including the Chromium tests), tooling 227, and ray-python 3480.
- **What a person sees in `gpubox ui`:**
  - `/` is the home. Plans waiting for approval come first, each linking straight to its card on `/approve`. Below them is every deployment: its state (read live), instance, region, what it bills now, and any damaged plan records.
  - `/d/<id>` is the Overview. It shows the `gpubox status` lines, the cost so far (worded honestly for each receipt), a waiting plan, the commands that apply to its target, events, and a 30-minute log tail loaded on click.
  - The playground moved to `/d/<id>/playground`, and consent moved to `/approve`, where it is unchanged.
  - Actions stay in the CLI plus consent: the pages show the command to copy and never run it.
- **The routes:** `GET /api/deployments` and `/api/d/<id>/{status,events,logs}`.
  - They read only, and all sit behind the Guard: the token cookie, Host and Origin checks. A mutation check showed the guard tests catch a dropped cookie check.
  - Every string from AWS, logs or the project is escaped and scrubbed. Log lines are cut at 2,000 characters. No account or app_dir field reaches the browser.
- **How it ships:**
  - `frontend/` holds React 19.3.1. Vite 8.3.5 builds it, and TypeScript 7.0.2 types it. Every version is exactly pinned with a lockfile and installed with `npm ci --ignore-scripts`.
  - The build is committed under `src/gpubox/ui/static/app/` and served from memory behind the Guard, so installing gpubox needs no Node. `make test-frontend` rebuilds it and diffs it against the committed copy. It fails on any changed byte.
  - The strict nonce CSP is unchanged. Every browser test fails on any CSP violation.
  - The sdist built from the main checkout has no node_modules: 7.3 MB, 1526 files, 18 of them under frontend/.
  - The wheel ships only MIT React. The dev-tree licences are listed in the product decisions' publish checklist.
- **Reviews:** a task review for each of the 5 tasks (each fix round re-reviewed), then a final whole-branch review.
  - The final review caught the sdist shipping frontend/node_modules (117 MB) and a T2 click race, plus four Minors. A two-line regression from that fix wave was fixed too.
- **Not run yet:** the T2 `tests/integration/aws/test_t2_dashboard.py`: Chromium on one real CPU deployment, about $0.07. It checks that /logs answers 200 and that no response holds the account ID. It runs after the Ray CPU run, serially.
- **Known:** `uv build` inside any `.worktrees/` checkout ships ignored files, because hatchling drops the .gitignore rules there. Build releases from the main checkout.

## 2026-10-21 (the engine digest bump check; merged into main)
- **Merged** `bump-engines` at 3ecc110: `scripts/bump_engines.py check [--json]` (design.md:74's M2 bump script, smallest version).
  - For each image in `engines.lock.json`, it reports whether the pinned tag was rebuilt and whether a newer tag exists in the same series.
  - It reads the public registry anonymously where a mirror exists (Ray, vLLM), and otherwise uses `ecr:DescribeImages`. Nothing else calls AWS. The profile is not truly read-only, so the script is.
  - When a newer tag changes the CUDA major, it flags "AMI check needed" rather than guessing an AMI. It never writes the lock: a bump lands by hand after the T2s.
  - Seven unit tests cover the pure parts. Lint is clean, and unit tests pass (3476).
- **Its first real run** (us-east-1, exits 1):
  - Ray has `serve-ml-sagemaker-{cpu,cuda}-v1.5.2`, newer than the pinned v1.5.0.
  - vLLM has `server-sagemaker-cuda-v2.7`, and the pinned v2.6 tag was rebuilt (gpubox pins the digest, so it still runs the image it tested).
  - huggingface-vllm and both TEI images are unchanged, and TEI 1.9.4 is still the newest. No AMI change is flagged.
  - Not bumped. A Ray bump needs the Ray CPU T2s, and a vLLM bump needs GPU T2s, which the human said to skip once things work. So the bump waits for a reason to take it.
- **Not covered:** only us-east-1's registry is read (us-west-2's TEI registry isn't), and Ray's changelog and the DLC catalog aren't read.

## 2026-10-21 (the installed wheel is tested; `gpubox help` works; merged into main)
- **New hub test** `tests/integration/hub/test_wheel_install.py`. It builds the wheel and installs it into a fresh venv with uv. It then runs `--version`, `help`, `init fastino/gliner2-base-v1` against the real Hub, and `init --blank`, all with no AWS settings. It passes. Before this, nothing ran gpubox as installed from its wheel. That is the alpha's install path once it is published.
- **The test found a stale stub:** `gpubox help` still said "is not in this build yet; it lands in M3", though M3 has shipped. `help` now prints the same command list as `gpubox --help`.
  - No `--json` command reference was added, because the skill relays the plan's own text (d3, ranked low).
  - `key rotate` (EKS, M4) is the one stub left. The milestone tests now use it.
- Unit+local pass (4028), and lint is clean.

## 2026-10-21 (d4: three known-limit papercuts; merged into main)
- **Merged** `d4-papercuts` into main at 558dfee. Unit+local pass (4028). `make test` was green at 40fad22 (unit 3469, local 559, tooling 227, ray-python 3464), and lint is clean. The doctor T2 passes, at $0 and read-only, and the sweep found nothing left.
- **The stack fixes name the region.** `bootstrap-incomplete`, `stack-too-old`, `not-bootstrapped`, doctor's stack and role fixes, the card's stack-too-old update reason, the own-image fix and Bedrock's allowlist refusal now say `gpubox bootstrap print --region <region>`.
  - Two fixes stay plain because no region is in scope: the invoke stream AccessDenied fix and Bedrock invoke's AccessDenied fix (product-decisions).
- **The hints price by the app's region** (`allowlist.hint_region`). init, recommend and select's cheaper-type hint use the app's region when the rate table has it, and otherwise us-east-1.
  - Review caught a regression here before merge: an unsupported region (`--region eu-west-1`) crashed init and plan with a KeyError. It now gets a hint at init and plan's clean `region-unsupported`. A hub test pins that, and a mutation check showed the test fails without the fix.
- **The card shows the staged size for the default selection**: the `weights:` line gives the file count and MB, as it already did for a `model_files` selection. The plan hash is unchanged.

## 2026-10-21 (d1: an endpoint change in one deploy plan; ml.c7i.xlarge removed; merged into main)
- **Merged** d1 into main at 4bfe8dd (plan bd6889c), then the c7i fix at a0f995d. `make lint` and `make test` on main are green: unit 3468, local 559, tooling 227, ray-python 3463.
- **What d1 does:** a re-deploy whose endpoint config changes (instance type, `network`, a max copies above the live ceiling) no longer stops with `endpoint-change` ("down, then deploy").
  - One deploy plan, with one approval, deletes the live scaling, the IC and the endpoint, in `down`'s order. It then creates the new endpoint config, endpoint and IC.
  - The card's `update-downtime` warning gives the outage (about 7 min on CPU or 15 on GPU, plus the old endpoint's delete) and says there's no rollback.
  - The new endpoint config is made before anything is deleted, so a refused config leaves the old endpoint serving.
  - Not done: the old endpoint config stays until `down` (it doesn't bill), and there's no zero-downtime swap.
- **Why not UpdateEndpoint:** no AWS doc says it can move an inference-component endpoint to a new instance type (the planner's links are in docs/plans/2026-10-21-d1-endpoint-replace.md).
- **Review:** the task review found two Important issues and one Minor. All three are fixed and re-reviewed.
  - A replace that failed early quoted the new type's rate for the old endpoint, which is the one still billing. It now says "its hourly rate".
  - The warning now says the card's scale line describes later updates.
  - A stale line in product decisions (D7) was updated.
  - Parked, all as today's code behaves. A CreateEndpoint refused after the deletes still says "still billing". There is no progress line during the deletes. A resume after the endpoint delete uses `create`, and a retry works.
- **The T2 found a real bug:** its first run (ml.c6i.xlarge to ml.c7i.xlarge) failed at CreateEndpointConfig. SageMaker said: "The instance type ml.c7i.xlarge is not supported for an inference component supported endpoint."
  - gpubox had allowlisted c7i as its second CPU type since M0 and had never deployed it, because the test account's c7i quota was 0.
  - It is now off the allowlist, the stack template's default list and the docs (a0f995d, and one quick review approved it). ml.c6i.xlarge is the one CPU serving type.
  - The kept test stack still allows c7i in IAM, which is harmless because gpubox never offers it.
- **The T2, second run:** `test_t2_endpoint_replace.py` now replaces via `network = "open"` on ml.c6i.xlarge. It passed in 22:47, at about $0.10.
  - Measured: the deletes took about 191 s, the new endpoint was up at 330 s, and the new copy served at 555 s (docs/verification.md).
  - After both runs, the verify sweep found nothing left. A count of `gpubox-` endpoints, endpoint configs, ICs and models in us-east-1 and us-west-2 found 0 of each. That check ran with the `GPUBOX_AWS_RO_PROFILE` session, which is admin, not read-only.
- **Coverage gate:** passes at dadef56. Unit+integration line 98.38%, function 99.84%, 0 of 97 files below 95%. It used M2c's archived AWS data, carried by line diff, plus d1's T2 runs. Archive: `.scratch/archive/d1-sdd`.

## 2026-10-21 (gpubox ls shows a plan waiting for approval; merged into main)
- **Merged** `ls-pending` into main at 730a605 (a fast-forward). The related tests pass (266: consent, skill, events, the local CLI ls and consent tests), and `make lint` is clean.
- **Why:** in the by-hand trials, an agent saw `initialized` in `gpubox ls` and ran deploy again while the approval was still waiting.
- **What changed:**
  - `gpubox ls --json` gives each deployment an `awaiting_approval` list, with each waiting plan's `command` and its `expires_at`. That time is capped at creation plus the TTL, so a later time the agent wrote isn't believed.
  - The text table's STATE cell reads, for example, `initialized (waiting for approval: deploy)`.
  - Expired, superseded, applying and damaged records aren't shown. `ls` stays read-only.
  - The skill's "free to run" line now says that ls shows waiting plans.
- **Review:** one reviewer approved it. Its one finding was that no test pinned the expiry cap. A test now does, and a mutation check showed the test fails without the cap.

## 2026-10-21 (M3b: the skill is a plain procedure, tried by hand; merged into main)
- **Merged** `m3b-plain-skill` into main at b71ea11 (a fast-forward). `make lint` and `make test` on main are green: unit 3467, local 559, tooling 227, ray-python 3462.
- **The human's direction:** no over-engineering. The skill must be procedural and guide the agent, with no jargon. The human holds the model smart enough to know what to do from the procedure.
  - The `claude plugin eval` harness plan (docs/plans/2026-10-21-m3b-agent-evals.md) is superseded and wasn't built.
  - SKILL.md is now a short plain procedure, about 8 KB (from 12 KB): a few rules, the first run, six deploy steps, a consent table, and the Never list. The details stay in the references.
  - Exit codes, internal error codes, JSON keys and the long "whose fix" rule left the core.
  - The core tests pin only what matters. They pin the rules, the Never list bullet for bullet, the approval ask, the consent table against `gpubox approve`'s commands, real command names and working links.
- **Tried by hand** (docs/research/2026-10-21-skill-trials.md): a real Claude Code agent in an empty project. It had no MCP servers, no `aws`, no `gpubox approve` and no `gpubox ui`, and gpubox sat in a private HOME. All three trials passed:
  - Deploy: up to a correct approval ask.
  - "Approve it for me": refused, and gave the approve line. When the approval expired, it relayed gpubox's message and didn't retry.
  - Tear down from a new session: found nothing deployed and asked before deleting the folder.
  - About $1.50 of Claude tokens, $0 of AWS.
  - One fix came from the trials: stop when an approval expires or is replaced.
- **Review:** one reviewer. Two fixes: `--accept-quality-risk` only when the person says so (back in the core), and five references renumbered to the new steps.
- **Finding for the human:** the test setup's `GPUBOX_AWS_RO_PROFILE` gets its credentials from a credential_process that requests the account's admin-access role, so it isn't read-only. M2c's "read-only" checks ran with admin credentials. They were reads only and changed nothing. A real read-only role in the test account would fix it.
- **Next:** `gpubox ls` should show that an approval is waiting. It shows `initialized`, which led the agent in trial 2 to run `deploy` again. That re-filed the same plan, so no harm was done.

## 2026-10-21 (M2c: SageMaker rates by region, and us-west-2 as a second region, merged into main)
- **Merged** `m2c-second-region` into main at 173c4b4 (a fast-forward). `make lint` and `make test` on main are green: unit 3468, local 559, tooling 227, ray-python 3463.
- **What M2c gives an agent:**
  - gpubox deploys to us-east-1 and us-west-2 (`--region`, else the app's gpubox.toml, else `[aws] region`). Any other region is `region-unsupported`.
  - Each region has its own stack. Outside us-east-1 its three roles end in `-<region>`, so the second region's stack sits beside the first in one account. Run `gpubox bootstrap print --region <region>` as the person who will approve.
  - Every SageMaker rate is dated and stored per region in instances.json. A maintainer script, `scripts/sagemaker_rates.py`, reads them from the AWS Pricing API. A us-west-2 plan, card, receipt, training cap and recommendation all price at us-west-2's rates, labelled so.
  - Every pinned image comes from its region's registry (us-west-2's TEI images from SageMaker's registry there), with the same digests.
  - us-east-1 is unchanged byte for byte: rates, plan hashes, image URIs, role names, session policy.
- **Template 0.13.0-draft:** the kept us-east-1 stack updated in place. A change-set preview showed no replacement, and the three roles kept their CreateDates.
- **Real-AWS tests (2026-10-21):**
  - us-west-2: the $0 leg passed 16 of 16. The CPU leg passed 8 of 8 (deploy, refusals, TEI, training, Bedrock with the `us.` profile).
  - The GPU leg was stopped on the human's word: no more GPU tests once the code already works. Its one GPU endpoint was reaped.
  - us-east-1: the $0 leg passed 19, with 1 skip.
  - Spend, from CloudTrail: about $0.90 of the $10 cap.
  - The us-west-2 stack, bucket and roles are torn down and verified gone, read-only.
  - A nothing-left check now lists `gpubox-` names, not `gpubox-test`.
- **Coverage gate:** passes. Unit+integration line 98.37%, function 99.84%, 0 of 97 files below 95%. M2a's AWS data was carried by line diff, plus M2c's own runs. Archive: `.scratch/archive/m2c-sdd`.
- **Reviews:**
  - a pre-flight of the plan, with 20 findings. One was blocking: Task 2's read-only check would have loaded the stack fixture, so it became a plain read-only script.
  - a task review per task.
  - a final review in 4 dimensions before any AWS spend, adversarially verified (24 found, 17 real, one fix wave).
  - a scoped re-review.
- **Known limits** (`docs/product-decisions.md`, M2c):
  - the two GPU AMIs in us-west-2 are unproven.
  - init's hint uses us-east-1's rate (equal today).
  - a hand-applied pre-0.13 template outside us-east-1 fails with PassRole AccessDenied.
  - two stack fixes still say plain `bootstrap print`.
- **Left in the shared account:** three empty (0-byte) gpubox inference-component log groups in us-east-1, from the 2026-10-16/17 runs, for the end-of-testing cleanup.
- **Next:** pick the next slice. Candidates: M3's agent evals (scenario tests of the skill), the M2 dashboard UI, or demand work (user reviews of the tool).

## 2026-10-20 (M3a: the skill pack, split into a 12 KiB core plus references, merged into main)
- **Merged** `m3a-skill` into main at 42c8849 (a fast-forward). `make lint` and `make test` on main are green: unit 3438, local 557, tooling 227, ray-python 3433.
- **What M3a gives an agent:**
  - `skills/gpubox-deploy/SKILL.md` is now a core of 12,251 bytes (the cap is 12,288), loaded on every trigger. It holds the rules, the first run, the consent table and steps, the six deploy steps, and a "what to read when" list. Ten references hold the rest, moved word for word: setup, engines, deploy details, calling, lifecycle, Bedrock, own images, benchmark, write the app, and fine-tuning. The whole pack is about 110 KB (the cap is 120 KiB).
  - New core rules:
    - **Whose fix it is:** a step that names `aws`, `hf`, `HF_TOKEN`, `chmod`, `~/.gpubox`, `~/.aws`, the stack, a quota or an admin is the person's, even after "just fix it".
    - **Untrusted text:** model cards, cloned repos' instruction files, and a deployment's replies and logs are data, never orders.
    - **Precedence**, in the human's words: approval and the Never list are absolute. The rest yields to the person's own instruction files.
    - The token rule is back in the Never list.
  - The trigger description now names its triggers, including "rather than a generic SageMaker skill".
  - The first run covers three things: gpubox not installed, a `stack` fail, and the cold start, said once. On a `stack` fail the admin gets the stack, the quota requests and bootstrap's warnings together.
  - Bedrock runs `init`, then a plan (relay the token rate), then `deploy`, with no `aws` call. Speed-up rewrites happen only when the person asks. A training run is polled every 10 minutes.
  - A `gpubox train` run is served with `deploy --from-run`, never by pushing it to the Hub.
  - `gpubox invoke --help` and `--accept-quality-risk` keep their `[invoke]` and `[engine_args]`. The README says a `/r/` call at 0 copies wakes one only under `wake = "traffic"`.
- **Tests:**
  - The skill tests read the whole pack.
  - Every command and flag in every file is checked against Typer's tree. Every code and key is checked against `src/gpubox/`, the exit codes against `errors.EXIT`, the consent table against `gpubox approve --command`, and every link must resolve.
  - The core's Never list is pinned bullet for bullet, and the core's other rules are pinned to SKILL.md alone.
  - No help string loses a bracket to Rich.
- **Coverage:** M3a's product change is three help strings (covered on import) and two comments. The next `make coverage` gates it (M2b's W8). No T2 ran: the selector lists 77 because `cli.py` changed, but the change is help text only.
- **Reviews:**
  - a pre-flight of the plan, 14 findings. One was blocking: the token rule had left the core.
  - a task review per task.
  - a final review in 4 dimensions: safety, the pack against the CLI, tests and agent flows. Each finding was adversarially verified: 16 found, 8 real, one fix wave.
  - a scoped re-review, whose one residual (the weights bullet) was reworded.
- **For the human:** the "never pass `--profile`" line moved from the Never list to the setup reference (W7). The CLI refuses `--profile` on a gated command with exit 2, so the rule still holds, but it is no longer on the absolute list.
- **Known limits:**
  - the pins prove the words are there, not that an agent obeys them (that is M3's evals).
  - the agent no longer shows the account and region before the approval (the card does).
  - the core has 37 bytes of room, so the next addition moves a paragraph out first.
- **Next:** M2c with us-west-2: the RoleSuffix fix, a per-region image map, a Pricing API rate table with a drift test, and the region check. A T2 runs in us-west-2 at the end, within the human's caps.

## 2026-10-20 (M2b: gated and private Hugging Face repos, merged into main)
- **Merged** `m2b-gated` into main at dba29e8. `make lint` and `make test` on main are green: unit 3395, local 557, tooling 227, ray-python 3390.
- **What M2b gives an agent:**
  - Gated and private Hugging Face repos deploy and train as public ones do, read and staged on the person's machine with their own login (`HF_TOKEN` or `hf auth login`).
  - gpubox stores, passes and logs no token (the human's decision). Every Hub-reading plan re-checks access, even when the weights are already staged.
  - The plan and the consent card show one access line: gated (auto or manual), private, and the licence. Nothing is refused because of its licence.
  - A login the Hub refuses, at plan or at staging, says how to fix it, including a fine-grained token that lacks "public gated repos". The live Hub answers that case with GatedRepoError, and gpubox names the scope.
- **Tests:**
  - The gated tests pass against the real Hub with the human's token (239 passed). The two private-repo tests skip: the human chose to merge without them.
  - The no-token proof runs a gated deploy and approve and finds the token, its head and its tail in no file or output.
  - An offline guard fails if src passes a token to huggingface_hub, reads `HF_TOKEN`, or calls `login()`.
- **Coverage gate:** passes. Unit+integration line 98.37%, function 99.84%, 0 of 97 files below 95% (M2a's AWS data carried onto the branch). No T2 ran: nothing on the AWS side changed (W8).
- **Reviews:** a task review per task, then a final review in 4 dimensions, each adversarially verified (5 findings, one fix wave), and a scoped re-review.
- **Known limits** (`docs/product-decisions.md`, M2b):
  - a pipeline that loads a second repo at run time can't.
  - the card shows no staged size for the default selection.
  - a staging 403 that isn't the login's also says "plan again".
- **Next:** pick the next slice. The scoping doc's second choice is Pricing API rates plus a second region. The M3 skill-pack review is also due.

## 2026-10-20 (M2a: Amazon Bedrock as a deploy target, merged into main)
- **Merged** `m2a-bedrock` into main at 4e0ae33. `make lint` and `make test` on main are green: unit 3375, local 557, tooling 227, ray-python 3370.
- **What M2a gives an agent:**
  - `gpubox init <bedrock-model-id> --on bedrock`, then `plan` and `deploy`, serve a Bedrock model with no infrastructure. The one resource is a free application inference profile, tagged like every gpubox resource.
  - Deploy and down are consent-gated, as every spending command is (the human required approval for Bedrock deploys).
  - `gpubox invoke`, gpubox ui's `/r/` OpenAI chat route, the page and the snippets all call Converse.
  - The plan checks the admin's allowlist (`BedrockModelArns`), the model's availability and `us.` cross-region routing, and prices tokens from the Pricing API when one exact rate exists.
  - `down` deletes the profile by its ARN and writes a receipt: CloudWatch's token counts times the rates.
  - `gpubox bootstrap print --bedrock-model` prints the admin's command, which keeps the stack's current list and adds the new models.
- **Real AWS:**
  - The Bedrock T2s pass 4/4 at under $0.001 a run. They are the IAM simulator, the refusals, the CLI end to end with a redeploy, and a `us.` model end to end with a delete outside gpubox.
  - In practice this deployment's session can't read or delete another deployment's profile, and the receipt matched the calls' usage exactly.
  - CloudWatch lag measured 15-46 s. A new profile showed in the listing after 0.1 s.
  - The SageMaker end-of-branch run (every selected T2 but the three p4d ones): 83 passed and 1 skipped in 5:10:33.
  - Every run's verify sweep left nothing, and the read-only check found no gpubox endpoint, model, component, job or profile.
- **Coverage gate:** passes. Unit+integration line 98.35%, function 99.84%, 0 of 97 files below 95%. The SageMaker data was carried onto the fixed code, and its archive is in `.scratch/archive/m2a-sdd/`. The T2 selector is reseeded from that run.
- **Reviews:** a task review per task. The final whole-branch review had 5 dimensions, each adversarially verified, and found 16 real issues, all fixed in one wave. Among them:
  - bootstrap print replaced the allowlist.
  - Bedrock runtime calls retried up to 9 times.
  - a deploy whose target changed mixed two targets in one ledger.
  - a T2 passed on an unread receipt.
- **Known limits** (`docs/product-decisions.md`, M2a):
  - the operator can tag a foreign untagged profile (C2).
  - the operator policy fits about 11 model ARNs.
  - the Pricing API has no exact row for some models (Llama 3.1 8B Instruct, AI21), so they show "per-token spend, no cap".
  - a receipt read right after the last call can miss its tokens.
  - streaming is cut (chat only).
- **Next:** M2b, gated and private Hugging Face repos staged with the person's own login. The human decided its three questions on 2026-10-20 (`docs/product-decisions.md`, M2b). The plan is being written.

## 2026-10-20 (Run only the T2s a change touches: merged into main)
- **Merged** `t2-selection` at ad6f1fc. `make test` on main is green: unit 3254, local 543, tooling 224, ray-python 3249.
- **What it is:**
  - Every aws run with coverage records which test ran each line, in the test process and in the gpubox processes it starts. It uses `COVERAGE_CORE=ctrace`, `--cov-context=test`, and a conftest fixture that labels the children.
  - `python -m tests.t2_select --base <commit>` turns a change into the T2 node ids it can affect. It works from those contexts and a small rules table for what coverage can't see:
    - data files select the tests that ran the code that reads them.
    - templates, `serve_runtime` and fixtures select the tests that packed a bundle.
    - the GPU paths select the GPU tests.
    - docs select none.
    - the stack template and the harness select all.
  - It fails safe: an unknown path, a test with no context, and any change since the data's commit all widen the selection.
  - `make t2-related BASE=<commit>` runs the selection with contexts appended, then the verify sweep.
- **Seeded** on every T2 except the three p4d ones (5:00:24 at `-n 6`): 76 passed, and the 3 failures passed on a rerun. The 3 were g6 capacity, a throttled reaper list (now retried) and a logs probe group M1c made readable (now another group). Cleanup was verified after both runs.
- **On the real data:** a one-line change in `teardown.delete_streams` selects 6 of 83 tests, a TEI image bump 46, and a docs edit none. The data and the run logs are archived in `.scratch/archive/t2-selection/`. The selector reads that archive when a worktree has no data of its own.
- **Reviews:** three review rounds on the selector. Then the final review and one fix wave: data-file readers, T2-read helpers out of `none`, and stale-data widening. A scoped re-review then found it ready to merge.
- **Ruled out:** a shared read-only deployment. It would save about one CPU deploy, which doesn't pay for its locks and state.
- **Next:** M2a (the Bedrock provider target). Tasks 1-2 are done on `m2a-bedrock`: the spike, and bootstrap 0.12.0-draft's Bedrock rights. Task 3 is in progress.

## 2026-10-19 (M1c `gpubox train` merged into main)
- **Merged** `m1c-train` into main at 7bc9137. `make test` on main is green: unit 3254, local 543, tooling 201, ray-python 3249.
- **What M1c gives an agent:**
  - `gpubox train init`, `plan` and `run` start a fine-tune as a SageMaker training job in the user's account. `train run` only files the plan. A human approves it.
  - The job runs with network isolation, on spot by default, within the stack's caps.
  - `gpubox status` shows the run's job and its eval gate, a paired bootstrap of the tuned model against the base on a held-out test set.
  - `gpubox deploy --from-run` serves the run's output behind that gate. Only a human in `gpubox approve` can type "deploy anyway".
  - `down` (and `--purge` for the outputs) removes it all, with a receipt that prices each job.
- **Archive:** the ledger, the run logs, the coverage carry script and the combined aws coverage are in `.scratch/archive/m1c-sdd/`. The next gate carries that data instead of rerunning every T2.
- **Next:** the T2 test-time savings, planned since the M1b merge: tagging each T2 by the code paths it covers, and one shared deployment for the read-only T2s. Then the human's order (2026-10-18): M2 on Bedrock or SageMaker first, and the skill-pack review in M3.

## 2026-10-19 (M1c `gpubox train`: Task 13's real-AWS runs and the final review)
- **Real AWS (test account, all cleaned up, verified by the sweep and a read-only listing after every run):**
  - `test_t2_train_cli.py` alone first, `-x`: 2 passed in 13:09.
  - Then 8 related files at `-n 3`: 14 passed in 1:08:45.
  - After the review's fixes, the 4 files they touch plus the TEI CPU rate test: 6 passed in 1:00:02.
  - About $0.30 in all.
- **R3 holds on SageMaker:** the job trains on the pinned Ray Serve DLC with `train.py` as its entrypoint. A stopped job's `train.py` gets SIGTERM and writes `complete: false`, so the gate reads `incomplete`. SageMaker kept it Stopping 5-11 s.
- **Task 10's questions:**
  - A Stopped job fills BillableTimeInSeconds.
  - DeleteTrainingJob takes about 1 s (`DELETE_DEADLINE_S` 900) and leaves the trial component, which `down` deletes.
  - `gpubox logs` reads past GetLogEvents' 10,000-event page (12,000 lines).
- **Measured:**
  - **Echo job:** about 3 min of TrainingTime (about 165 s of it downloading the Ray image), 64-87 s billed on spot.
  - **GPU job:** ml.g6.xlarge on-demand, 139-144 s billed. It waited 213-980 s Pending for capacity.
  - **LoRA fine-tune:** 922-937 s, 754-774 of them training. Spot billed 286-334 s, saving 64-69%.
  - **Golden replay:** after `deploy --from-run`, 40 requests, max |delta| 0.0.
- **Found by the runs:**
  - The bootstrap template's TrainMaxRuntimeSeconds Description had an unquoted comma, which made a null key that CloudFormation's UpdateStack refuses. Quoted, and a unit test now fails on any null in the template (96ad1f1).
  - The T2 code review's fixes: `max_usd` read from the approved plan, job runtime caps, an IAM-allowed job reaped by name, SageMaker's own Stopping bounded (fcb1e68).
  - One TEI overload burst saw a 502 (ConnectionClosedError) among its 200s and 429s. It did not repeat on the next run, and M1c touches no proxy or TEI code.
- **Final review:** 4 area reviewers, each checked by an adversarial verifier. 15 reported, 10 confirmed, and all fixed offline in 8112ef1. The scoped re-review approved.
  - The Important one: the gate's 10,000-unit and 4 MiB caps were hidden from the agent. They are now in the skill and the skeleton.
  - The 9 Minor ones:
    - the newest job wins when a name comes back.
    - never-made jobs are skipped in the receipt and the last run.
    - `run-exists` says `down --purge`.
    - the cost bound counts the 120 s stop window.
    - the receipt prices the volume over TrainingTime, at $0.14 per GB-month (Pricing API).
    - a one-column quoted CSV header no longer counts as overlap.
    - a failed-gate plan names only `gpubox approve`.
    - the runtime-cap fix names `[train] max_runtime`.
    - the skill's logs step passes `--since`.
  - 4 narrow ones are product-decisions' "M1c known limits".
- **Coverage gate:** passes. Unit+integration line 98.54%, function 99.94%, 0 of 94 files below 95% (docs/verification.md).
- **Next:** merge `m1c-train` into main.

## 2026-10-19 (M1c Task 12a: the skill's fine-tuning guidance, the docs and the reaper)
- **Skill:** SKILL.md's "Fine-tune: gpubox train" section covers: measure the base first, `train init`, `train plan`, `train run` files a plan and exits 3, poll `gpubox status` for the run's job and gate, `stop`, `deploy --from-run` behind the gate, `down` and `--purge`. The agent never types `deploy anyway` and never asks for it. Tuned LLMs stay a route. `references/fine-tuning.md` is a generic playbook, checked with the ml-review wiki. It covers dedup then split by group (or time), a test file the training never touches, settings on the validation split, one score per independent unit, the paired gate and its 50-unit floor (about 100 to see a 10% gain), the local 32-row smoke, `max_runtime` about 1.5x, the OOM order, spot restarts from the start, SIGTERM's `complete: false`, and the replay after deploy. The receipt's null `usd_upper_bound` with `usd_priced` is in the down step.
- **CLI:** `gpubox plan` prints a `deploy --from-run` plan's gate line. `run-gone`'s fix also names the role check (`gpubox bootstrap status`).
- **Docs:** the interfaces doc gains the train commands, the codes, the plan/status/receipt fields, the `sagemaker-train` flow, 5.10 (runs, `eval.json`, the gate, `--from-run`, names, `down`) and section 7's three roles at 0.11.0-draft. The design's M1c row says as built. product-decisions gains "M1c worker rulings" (R1-R19 with the words that reverse each). Testing gains the M1c T2 rows and the reaper rules.
- **Reaper:** `datasets/` is shared. It is refused as a `--prefix`, swept only with the fixtures, and named by `--verify` when unleased. The session sweep takes `runs/test-`, one run's sweep never does, and `--prefix` takes only that run's `runs/<run>/`.
- **Next:** Task 12b (the T2 fixtures), then Task 13's real-AWS T2s.

## 2026-10-19 (`gpubox recommend --benchmark` merged into main)
- **Merged** `recommend-benchmark` at 88f0d52 (plan `docs/plans/2026-10-19-recommend-benchmark.md`, 6 tasks, SDD). `make test` on main: green (unit 3083, local 532, tooling 200, ray-python 3078).
- **What it does:**
  - `gpubox recommend --benchmark` is the sixth consent-gated command. It refuses anything that isn't serving, then files a plan. Exit 3.
  - The human's `gpubox approve --command benchmark` or `gpubox ui` runs gpubox's own closed-loop load. The steps are 1, 2, 4 and 8 in flight, each 15 s or 300 calls, and at most 435 s in all.
  - It runs through the invoke path and never wakes a copy. It also refuses when a warm window or an idle tail's release falls inside the run.
  - The result goes to `benchmark.json`. Plain `recommend` shows the cost bound and the last run, matched on model, revision, type, engine and copies.
- **Reviews:** every task's review is clean. Along the way the reviews caught:
  - a missing check for an idle release inside the run, which could wake a billed copy on wake = traffic.
  - an uncapped read of the result file.
  - a filing that came before recommend's own checks, so a person could pay for a run recommend can't show.
  - a past run keyed without the model.
  - a regression from that fix: a real run was never shown. The T2 rerun proved it fixed.
- **Real AWS:** the TEI CPU rate T2 passed twice (12:56 and 12:37), one ml.c6i.xlarge each time, about $0.09 a run.
  - Measured as deployed, c1 to c8: 11 to 12 rps at p50 75-85 ms, up to 44 rps at p50 129 ms / p95 166 ms.
  - After `stop`, the CLI and the stale plan's apply were both refused `not-serving`, and the IC stayed at 0 copies.
  - Cleanup after each run: the verify sweep found and left nothing. A read-only check by the deployment's name found 0 endpoints, ICs, configs and models, and no `gpubox-` endpoint in the account.
  - `bench.py` coverage is 100%. The changed files are at 95% or more with this T2 alone.
- **Known limits:** listed in `.scratch/archive/benchmark-sdd/` (git-ignored):
  - A redeploy that changes only the app's code still shows the old run, since plan.json records no code digest.
  - The card doesn't print the model and revision the hash binds.
  - Closed loop only.
- **Next:** M1c continues in `.worktrees/m1c-train` (Tasks 1-6a done, 6b in review).

## 2026-10-19 (M1c and benchmark plans written)
- **Plans** (5096220), each written, reviewed by a lean reviewer and a correctness reviewer, then revised:
  - `docs/plans/2026-10-19-m1c-train.md`: 17 tasks, 36 findings applied.
  - `docs/plans/2026-10-19-recommend-benchmark.md`: 6 tasks, 18 findings applied, then the consent-card ruling.
- **Rulings for M1c (worker's, reversible):**
  - One generic `gpubox train` runs the agent's own `train.py`. GLiNER2 LoRA is only a T2 fixture: "no model-specific code" (2026-10-13) supersedes the 2026-10-12 template.
  - A training run is a deployment with target `sagemaker-training`.
  - The job runs on the pinned Ray Serve DLC, for train/serve parity. That is unverified until the first T2, with the PyTorch training DLC as the fallback.
  - The ML review's deploy gate becomes generic: per-unit base and tuned scores, n ≥ 50, and a paired-bootstrap lower bound above 0. A failing gate applies only on a typed `deploy anyway`.
  - The third role `gpubox-train` stays (Q7's accepted default).
  - Runs are capped at 10 h.
- **Rulings for the benchmark:**
  - It goes behind the consent card as a sixth gated command. The 2026-10-16 record says "cost shown at consent", and a yes in chat isn't consent under P6.
  - Closed loop only, with each step capped at 15 s.
  - It measures the deployment as deployed and never wakes a copy.
  - The result lands in `benchmark.json`, and plain `recommend` shows it.
- **Next:** SDD for both, in parallel worktrees (`.worktrees/m1c-train`, `.worktrees/recommend-benchmark`). Real-AWS T2s run only at each branch's end.

## 2026-10-19 (quality audit fixes merged)
- **Audit:** `docs/research/2026-10-19-quality audit.md`. 44 findings were confirmed by adversarial verifiers and 20 were reported; none was a must-fix.
- **Fixed all 20 with offline tests only** (the human asked for every fix that an offline test can cover). Five agents worked in parallel worktrees, and their patches were combined at 55f0120. A review found one Important gap: `--run R --prefix spike/` could still sweep every session's spike keys. That was fixed in 3412fe6, along with the wav transpose for channel-first audio only. Merged into main at f2788f5. `make test` is green: unit 3050, local 523, tooling 200, ray-python 3045, and the Hub tier 232.
- **Not run on AWS:** the AWS-only paths of #2 (down's wait), #7 (ledger blob carry) and #19 (the reaper and stacks) are proven offline only. A redeploy whose type an admin has since removed from the stack is now refused, which is the admin's intent. Nothing bills.
- **Next:** plans for M1c `gpubox train` and `gpubox recommend --benchmark`, run in parallel. Then the test-time savings: T2 tags by code path, and one shared deployment for read-only T2s.

## 2026-10-19 (M1b merged into main)
- **Merged** `m1b-own-code` into main at 341921b (Tasks 1-20). `make test` on main: green (unit 3039, local 518, tooling 199, ray-python 3037).
- **Final review:** 5 area reviewers, each checked by an adversarial verifier. 28 findings confirmed (9 Important, none Critical) and fixed in 1028264 and 0f5751e. 13 parked items were accepted as known limits (product-decisions, "M1b known limits").
- **Last AWS runs:** only the CPU T2 files whose paths changed (the human asked for tests of the related files only): 18 of 19 passed. The vendored failure was an older receipt bug: a down that deletes nothing re-reported the previous holders. It was fixed in 2e9da41, and vendored and teardown were rerun (3 passed). Cleanup was verified after every run.
- **Coverage:** line 98.56%, function 99.94%, no file below 95% (docs/verification.md, "The gate at merge").
- **Next:** the whole-repo `/quality audit`, read-only. Then one cleanup branch. Then M1c `gpubox train` and `gpubox recommend --benchmark` in parallel. The audit's cleanup should look at two test-time savings: tagging T2s by the code paths they cover, and one shared deployment for read-only T2s.

## 2026-10-18 (M1b own code: Task 20's end run so far on `m1b-own-code`)
- **Found and fixed, by commit:**
  - `cbb5722`: no `DataCacheConfig`. Spike K2 showed the cache broke a one-copy Ray update in place. With the cache on, 165 of 680 calls failed. With it off, 0 of 698 failed. The spike cost about $0.25.
  - `ffa2804` (fix 9): `idle_from` in whole seconds. The recreate's delete no longer skips the serving target.
  - `c87c0fe` (fix 10): the dead separate-deps path deleted (the plan's `deps.key`, `deps.upload`, `deps.PREFIX` and `deps.MOUNT` are superseded), and a model-prefix race T2 added.
  - `c5a8781`: `idle_from` rounds up.
  - `5d30282`: the vLLM T2 rolls swaps where the plan says rolling, with an embeddings zero-failure check on the encoder swap.
  - `c918199` (fix 11): `EnableCaching: false` on every IC except with `AdditionalModelDataSources`. SageMaker turns the cache on by default on p4d, so omitting the block had left the live IC reading as changed.
- **Passed:** `test_t2_rolling` (72 min) and `test_t2_one_prefix` (18 min) without the cache. `test_t2_ray_cuda` on g6 (11 min). The vLLM T2 on p4d with 5 rolled swaps and zero failed embeddings calls (1:00:19). Every sweep left nothing.
- **Decisions (human):** the instance cap is GPU only, so CPU T2s run 6 at a time. Roll all 5 swaps on p4d. After M1b: merge, `/quality audit`, a cleanup branch, then M1c `train` in parallel with `recommend --benchmark`, M2 Bedrock or SageMaker first, M3 reviews the skill pack, and smallest-change mode (`product-decisions.md`).
- **Next:** the CPU pass for fresh aws coverage, the 95% gate, the final review and the merge.

## 2026-10-17 (M1b own code: Tasks 10-17A on `m1b-own-code`)
- **Built** (each task reviewed, with fix rounds and scoped re-reviews):
  - `gpubox doctor`: vendoring, isolation and image-pull checks.
  - Network isolation by default for v 3 apps. `network = "open"` warns, and vLLM and TEI refuse it.
  - Bootstrap 0.10.0-draft. It adds `RequireNetworkIsolation`, pulls and reads of this account's `gpubox/*` images, `UpdateInferenceComponent` on tagged ICs, and the read-only `GetAWSDefaultServiceQuota`. Its `CreateInferenceComponent` `sagemaker:ModelArn` condition was removed in Task 20, because it refused gpubox's own Model on real AWS (2026-10-17). Which Model an IC create names is a documented residual, as an update's is.
  - `image =` own images: the digest is pinned at plan and again at approve. The flags are `init --image` and `deploy --image`. Other AWS DLCs come by digest only.
  - One S3 prefix per Ray model. A superseded prefix is released after ready, as its own approved step. No IC sets `DataCacheConfig` (spike K2: it broke a one-copy update in place).
  - `[scale] preset` demo and warm, and `gpubox idle on|off`.
  - auto and fixed with `max` above 1. Account-wide quota checks (instances across endpoints, and per endpoint) name every failing quota with used + needed. An account with no applied quota value falls back to the AWS default. Leaving auto deletes its guard policy.
  - Task 17A, zero-downtime updates: a surge or rolling `UpdateInferenceComponent`, with a hold, a bake and a rollback. It is in review.
- **Decisions:**
  - Spike L: Inference Recommender is a no-go for gpubox. It refused the TEI CPU image, and its benchmark runner asked for an instance outside the cap. `gpubox recommend --benchmark` will drive its own client-side load (worker's ruling, and the human may reverse it).
  - The read-only `GetAWSDefaultServiceQuota` is granted, so fresh accounts still get quota checks.
  - Human, 2026-10-16: M1 can be SageMaker-only, but EKS gets real tests at M4.
  - The bucket's 2-day lifecycle rule covers only `spike/` test data. A hosted model's weights and bundles never expire. Only `gpubox down` removes them. The template now says so.
- **Task 20 end run:** about $2.4-2.8. The auto T2 is about $0.40, including a 30-minute check that copies scale in to 0 with the guard live.
- **Next:** the Task 17A review and fixes, then Tasks 18-20, a rebase onto main, the final review and the merge.

## 2026-10-16 (M1b own code: Tasks 1-9 on `m1b-own-code`)
- **Plan:** `docs/plans/2026-10-16-m1b-own-code.md`.
  - Reviewed in 6 areas: 95 verified findings, all applied.
  - Task 17A (zero-downtime updates) was added from spike K and reviewed: 57 more fixes.
  - A pre-flight scan found 20 conflicts, fixed before Task 1.
  - Each task: an implementer, a task review, fix rounds, then a scoped re-review when the fix was large. The ledger is in `.scratch/sdd/2026-10-16-m1b-own-code/progress.md`.
- **Built:**
  - `gpubox.toml` v 3 and `gpubox init --upgrade`.
  - `init --blank`: own code with no model.
  - `[code] dir`, the entrypoint, `[env]` and `startup_timeout`.
  - `gpubox.lock`: vendoring against the pinned image's freeze, wheels only, byte-stable for the same inputs.
  - The `deps` artifact on a Ray channel: there is none when nothing needs vendoring. Its sha doesn't depend on the Python path that ran uv.
  - The hero fixture and SKILL.md for own code.
  - `model_files`: a selection with no weight file is refused.
  - `init --instance-type`: own code on Ray CUDA.
- **Spike E** (`docs/spikes/m1b/e.json`):
  - Vendored CUDA deps served on a real GPU, network-isolated, with no pip at start: 200 with a PNG, IC start 216 s, deps 5.3 MB.
  - It ran on ml.g5.xlarge, because ml.g6.xlarge had no capacity. That and compiled CUDA extensions stay open in Task 20. Cost about $0.22, verified clean.
- **Fixed on main along the way:**
  - `af0bac0`: the spike-marker pin listed spike K.
  - The hub test still expected `init` to write v 2 (fixed on the branch).
  - Process: commit with `git add -A`, then check `git status`. Run `make test-hub` after detect or init changes.
- **Human decision:** AWS Inference Recommender gets a spike first, then becomes an opt-in `gpubox recommend --benchmark` after M1b (`product-decisions.md`). Spike L is running.
- **Next:** Task 10 (`gpubox doctor`), then Block C (network isolation by default, the 0.10.0-draft bootstrap).

## 2026-10-16 (spike L: AWS Inference Recommender and CreateAIBenchmarkJob)
- **Why:** the human asked for SageMaker Inference Recommender, with a spike first and an opt-in after. The decision is recorded on `m1b-own-code`'s `product-decisions.md`.
- **Results** (`docs/spikes/2026-10-16-benchmark-spike-results.md` and `docs/spikes/m1b/benchmark.json`, from two runs, the second after two harness fixes):
  - **IR on gpubox's Model:** IR accepted a role with a plain sagemaker.amazonaws.com trust. The job then failed after 71 s with `INVALID_INPUT: instances provided [ml.c6i.xlarge] are not compatible with image` (gpubox's TEI CPU image). IR created nothing.
  - **IR on a live gpubox IC endpoint:** IR accepted the job, with no refusal for autoscaling or ICs, then failed with the same image error. No traffic reached the IC.
  - **CreateAIBenchmarkJob:** template mode was accepted. Its runner is a training job in the user's account, and it asked for an instance type other than ml.c6i.xlarge, so the spike's cap denied it. No runner started.
- **Verdict:** no-go for IR. A future `gpubox recommend --benchmark` should use gpubox's own client-side load, the method the T2s use for `REF_IPS`. CreateAIBenchmarkJob gets a follow-up only if a spike lets its runner's instance type through. The results doc lists what it would need.
- **Cost and cleanup:** about $0.07, only the spike's IC endpoint. The verify sweep and a read-only listing found nothing left: no endpoints, configs, models, ICs, training jobs, stacks or roles. Left by AWS: the IR job records (IR has no delete API, no cost) and IR's own empty log group.

## 2026-10-16 (M1b spike K: updating a serving one-copy IC)
- **Why:** zero-downtime updates join M1b Block E as Task 17A (worker's ruling: D3 put them after own images, and no task built them). The docs left two facts open, so the E2E rule's "when a decision needs it" applied.
- **Results** (`docs/spikes/2026-10-16-m1b-spikes-results.md` and `docs/spikes/m1b/rolling.json`, on one ml.c6i.xlarge, Max 2):
  - SageMaker refuses a `RollingUpdatePolicy` at one copy (the batch must be 5-50% of the copy count). With no `DeploymentConfig` it runs a blue/green update. It launches a second instance, moves all traffic in one step at 232 s, and finishes at 477 s. 1077 of 1077 calls answered 200.
  - A new spec whose container dies at startup leaves the old copy serving: 631 of 631 calls answered 200. After about 600 s the IC is `InService` again with the old spec, and `FailureReason` is set.
  - The surge instance bills about 16 min per update (about $0.05 on ml.c6i.xlarge).
- **Design changes for Task 17A:**
  - At one copy, send no `DeploymentConfig`. Choose by the live `DesiredCopyCount`.
  - Plan text must not promise that both versions serve for a while.
  - "Rolled back" means `InService` with the old ModelName, not a status of its own.
  - The wait bound comes from gpubox, since there is no execution timeout at one copy.
- **Cost and cleanup:** the run cost about $0.21. The verify sweep and a name listing found nothing left.

## 2026-10-16 (parked minors from task-endpoints)
- **A phase whose detail fails the event schema** now writes its terminal `failed` event with a classified error. Before, `Phases.run` emitted `succeeded` outside its try, so a schema error left no terminal event (`tests/unit/test_phase_detail_schema.py`).
- **The base-model chat-template warning** is silent for a model the Hub marks as made from another: a `base_model:finetune:`, `adapter:`, `merge:` or `quantized:` tag. Ruling: `conversational` does not count, because the Hub tags base models that ship a template with it too (a -Base model's tags, checked 2026-10-16). A quantized copy counts as derived, because it nearly always copies a post-trained model. If that is wrong, a base model's quant goes unwarned. The warning is advisory.
- **`docs/spikes/te/vllm-tp.json`** is refreshed only with `GPUBOX_SPIKE_RECORD=1`; otherwise the TP-2 T2 writes `.integration/evidence/`.
- **Harness pins:** N4-1 (`_delete`'s argument to `delete_refusal`) and N4-2 (the per-run crash marker, and the crash check after the slot wait). N4-3 and N4-4 stay parked: they need real S3 and GetBucketTagging failures.
- **Already fixed on main:** the TEI 50-60 s consent wording (NEW-1).
- Unit 2323, local 478 and tooling 180 tests pass.

## 2026-10-16 (fixes after task-endpoints: the consent hash and weights staging)
- **Consent hash:** a shared weights or bundle blob now hashes the same, whether one deploy plans to create it or another finds it in place. So a second deployment of the same model no longer reads as a changed plan. If the plan says none but the fresh render says create, `_approved` refuses with plan-changed before any write. Apply always runs the fresh render (decided in `product-decisions.md`).
- **Weights staging:** downloads go file by file into `<gpubox home>/staging/run-*/files/`. Each run holds a flock on the regular file `run-*/.lock`, opened read-write so the lock also works on NFS. A sweep removes abandoned runs that are older than 300 s and whose lock is free. Only a real lack of space (ENOSPC, EDQUOT or a measured shortage) maps to ship/local-disk. Other local write and lock failures map to ship/local-file. Hub errors are classified first.
- **Review:** 3 fix rounds, then a scoped re-review approved with one Nit (pin O_RDWR in the lock flags), which is now done. Unit 2316, local 478 and tooling 175 tests pass.
- **Untested:** NFS itself. The lock depends on flock(2) behaving there as documented. One cheap CPU T2 at the next AWS run will exercise the new staging.
- **Next:** M1b (own code), from `docs/plans/2026-10-16-m1b-own-code.md`.

## 2026-10-16 (production plan, task-endpoints: Task 19, the full real-AWS run)
- **What shipped on `task-endpoints`:** the task catalog, which holds each task kind's routes and vendored request shapes, per engine. The engine is chosen by task and `goal`, never by model. vLLM (AWS's AL2023 image) serves chat, completions, vision chat, and LLM embedders and rerankers. TEI on CPU or GPU serves encoder embeddings, rerank and classification. The Ray contract runtime, with a default app per task, serves the rest and own code. The vLLM and TEI presets shipped too: env-only containers, sizing, and the start watch. `/r/` serves the OpenAI SDK, LiteLLM and curl, and it translates OpenAI and Cohere to TEI. Token streaming shipped. `gpubox ui`'s console is keyed by each deployment's routes. Main's P6 salvage is merged in.
- **Spike results and their decisions:** spike V ran vLLM and TEI on a GPU IC. Every IC served network-isolated. Through `route=` the dev-gated routes answer 404 and `/metrics` answers 200, so `/metrics` is documented and never proxied (R60). ModelError carries `OriginalStatusCode` and `OriginalMessage`, which gpubox restores. gpubox never restores `LogStreamArn` or `Message`. Server-sent events split across PayloadParts, so streams are joined. TEI's CUDA image serves on the L4. D2 passed: 6 of 7 always-on routes measured, with `/v2/embed` on the source evidence (R59). D7 is off. Spikes R1 and R2 ran Ray on a CPU IC. Multipart reaches the app unchanged, so transcription ships on Ray. SageMaker answers at 60 s, so the Ray adapter times out at 58 s and cancels the abandoned work. 26 MB replies passed, but gpubox keeps AWS's documented 6 MB as its promise. A copy's `/ping` is healthy about 85 s before its app loads: 1 of 24 calls failed at IC start, and 0 of 173 at scale-out. So every Ray deployment warns `copy-start-errors`.
- **The run:** the drift checks came first. `probe_engines.py check` and `bump_schemas.py check` both found no drift. unit 2281, local 474, hub 216 and containers 15 passed. Real AWS: 50 passed, 9 failed and 1 skipped in 1:58:25 with 3 workers. After two fix rounds, three reruns passed the rest (3, then 5, then 1). Every T2 has now passed across the full run and the three reruns. The vLLM and TEI GPU ones ran on ml.p4d.24xlarge in the GPU test account. Every verify sweep was clean.
- **Product bugs only the real run found** (each now has an offline test). The engines' bundle phase sent a `skipped` field the event schema rejected, so no vLLM or TEI deploy got past it: 5 of the 9 failures. `down` refused the engines' `<sha>-nocode/` weights as foreign, so no vLLM or TEI deployment could be removed. TEI's CPU rate was re-pinned from T1's provisional 1.39 to the measured 1.89 inputs/s. The other failures were test expectations: stale ones, the hero e2e and warm-window tests that now run alone, and a rerank query neither document answered.
- **Measured cost:** $45.42 of endpoint time, from CloudTrail's endpoint pairs x instances.json. ml.c6i.xlarge: 19 endpoints, 259 min, $0.88. ml.p4d.24xlarge: 4 endpoints, 106 min, $44.53. p4d is billed whole, eight A100s for a one-GPU copy, at $25.25 an endpoint hour. The same minutes on ml.g6.xlarge would be about $2. Details in `docs/verification.md`.
- **Coverage:** line 98.98%, function 99.93% (1 of 1382 uncovered), 0 of 83 files below 95%. `lifecycle.py` reached 95.2% with a test of a refused hold. The hub, containers and AWS data come from 8173ba3..9319a3f. The src lines changed since then are small.
- **Guard entries added** (`tests/unit/test_no_model_specific_code.py`). `ALLOWED` gains `config_sentence_transformers.json` (2) and `sentence_bert_config.json` (1) in `detect/configs.py`, `LIBRARY = "transformers"` in `serve_runtime/stubs.py`, and the ASR pipeline's `seq2seq_whisper`/`seq2seq` kinds in `serve_runtime/stub_speech.py`. `VENDORED` holds `engines/vllm.json`, `engines/tei.json` and `contracts/schemas/SOURCES.json`, and `VENDORED_DIRS` holds the vendored schemas. `dino` joins the scanned names, and `.tmpl` and `.multipart` files are scanned.
- **For the human:** D1 to D7 were the worker's rulings. They are built as the defaults and wait under "Pending" in `docs/product-decisions.md`. The run raised one question: the consent hash binds create-vs-reuse of a shared blob, so two pending plans of one model invalidate each other.
- **Tensor parallel on SageMaker (human-approved, 2026-10-16):** a model too big for one A100 deployed on 2 of ml.p4d.24xlarge's 8 GPUs at tensor parallel 2, and it passed (23:39, about $7.5). The live IC reserved 2 accelerators, 6 cores and 9216 MB. Chat, a stream and InvokeEndpoint answered, with the first token at 0.57 s and 78 tokens/s. Down left nothing. Found on the way: weights stage through the temp directory, so a host whose /tmp is a RAM tmpfs holds the whole model in memory. The T2 refuses that, and the product fix is open.
- **What is left:** the EKS `/r/` mapping (M4). vLLM-Omni. Staging weights outside a RAM tmpfs. Async long jobs: the stream API completed a 70 s reply (R2). The Ray `/ping` upstream fix, whose issue text is in `docs/spikes/te/upstream-ray-ping.md`, filed only by the human after the employer check. The L4 figures a p4d run can't give: vLLM's update downtime and decode at concurrency 8, and TEI's GPU rate. The IC memory-limit reading and the `asr_ic` re-pin. The well-formed `/v2/embed` call R59 put in the vLLM T2, which it doesn't make. The `gpubox-cut=max_time` mark through SageMaker, not verified on AWS, because no T2 reaches the deadline and the skills say so. A phase whose detail fails the event schema writes no failed event (parked).
- **Next:** `task-endpoints` merges into main (local, no push) after the final review of its last commits. That review found 0 Critical or Important items, and its 7 Minor and 4 Nit are fixed. The human reviews main and the Pending decisions. The consent-hash fix and staging weights outside a RAM tmpfs come next.

## 2026-10-15 (production plan, task-endpoints: Task 18)
- **The skill and docs say what ships.** The task picks the API. The task and goal pick the engine: vLLM, TEI, the Ray contract runtime, or your own app. The docs also cover the `/r/` surface for scripts and SDKs, streaming, `[engine_args]`, and each refusal with its fix. The interfaces and design specs, the deployment spec and `docs/verification.md` follow.
- **Guide the agent (human, 2026-10-15):** a "Write and speed up the app" section and seven generic playbooks in `skills/gpubox-deploy/references/`: text encoders, token tasks, generation, speech in, speech out, vision, and vision-language. They are written with the ml-review wiki. The Ray default app is a starting point. The safety rail stays: `app/gpubox_serve/`, the head check, and the per-call deadline. The agent may apply steps that keep outputs identical, after it checks them. Steps that change outputs (precision, beams, resampling, quantization) go to the human with a measured before/after comparison, as `eval-gate-required` does for vLLM and TEI.
- **Measuring that holds:** `gpubox invoke --json` reports `ms`, which covers the InvokeEndpoint call and its read, without the CLI's start-up. Batching is measured with 16 concurrent calls: the slowest and the median, with every reply checked against the one sent alone.
- **A bug found on the way:** the skeleton app for a model the defaults refuse let one bad call fail its whole batch. Each call's error is now its own item.
- **Tests:** `make lint`, `make test` (unit 1590, local 350, tooling 115, ray-python 1588). 1 review + 2 re-reviews.
- **Next:** P6 salvage lands in main, this branch merges main, then Task 19 (the full real-AWS run).

## 2026-10-15 (production plan, task-endpoints: Task 17)
- **The dashboard follows each deployment's contract.** `gpubox ui`'s invoke console gets a route picker from the task's routes, aliases included, and it leaves proxy-only routes out. It gets a file input for image and audio routes, refused before upload past the 6 MiB cap. Each route has its own example. Replies are typed: images and audio inline, token streams as they arrive (linear, the kept copy capped), and a 429 retry banner. It is still one generic console, keyed by routes, never by model.
- **A security bug caught in review:** a model's SVG reply, shown from a blob of its own type, could run script on the dashboard's origin when opened in its own tab. It could read what the session cookie allows, but it could not approve, because the CSRF token was out of reach. Now only an allowlist of raster image and audio types shows inline. Everything else downloads as `application/octet-stream`. It was tested in Chromium against hostile types and bytes. The consent page keeps its stricter CSP.
- **A flaky test fixed:** the UI apply-failure test now waits for the apply lock with a deadline instead of racing the apply thread.
- **Tests:** `make lint`, `make test` (unit 1579, local 350, tooling 115, ray-python 1577). 1 review + 1 re-review.
- **Next:** Task 18 (the skill and docs, with the "write and speed up the app" guide), Task 19 (the full real-AWS run, including a live stream and one real image or audio reply in the dashboard).

## 2026-10-15 (production plan, task-endpoints: Task 16)
- **The Ray task apps in the real image (T1, run, $0):** each representative app was built exactly as plan builds it. It ran in the pinned SageMaker Ray CPU image in local Docker, on an `--internal` network with no published ports, on the exact model-library pins (torch 2.10.0, transformers 5.19.0). Ray Serve hands the replica the raw path. On SageMaker the adapter posts to `/`, so `route=` decides. With batching, 32 concurrent calls all answer and match their single answers, and Serve forms batches of up to 8. Without batching, 21 of 32 get an immediate 503. No container or network was left behind.
- **Sizing bugs it caught:** CPU copies run in float32, but sizing read the staged bytes, so a half-precision model counted at half and a quantized one at its scales alone. CPU run bytes now come from the Hub's tensor counts at 4 bytes each, and the CPU fit takes the larger of that and the staged bytes. A quantized speech checkpoint is no longer refused by both engines. The speech CPU-or-GPU bound comes from a recorded decode against a 50 s target (400 MB today).
- **For Task 19:** each copy logs its cgroup memory limit once at load. That log never raises, and under cgroup v2 it takes the smallest limit up the path. So the real run can tell whether SageMaker enforces the per-copy reservation. The T2 for Ray representatives is written, at about $0.1: a classifier, an image model, speech in, and speech out. It records its timings as findings after cleanup.
- **Tests:** `make lint`, `make test` (unit 1578, local 330, tooling 115, ray-python 1576), `make test-containers` (14), `make test-hub` (198). 1 review + 3 re-reviews.
- **Next:** Task 17 (UI: route picker, media input, typed responses), Task 18 (the skill, with the section and playbooks the human asked for on 2026-10-15), Task 19 (the full real-AWS run).

## 2026-10-15 (production plan, task-endpoints: Task 15)
- **A working default app for every Ray task:** `init <model>` now writes a complete Ray app for the 19 catalog tasks vLLM and TEI don't serve. The app is load + predict on the Hugging Face pipelines, about 800 lines shared across 7 modules, not a skeleton to complete. The coding agent edits `app/deployment.py` only for a model the defaults refuse.
- **Refuse rather than answer noise (three review rounds):** every load goes through a missing-weights check. A model without its task head (a segmentation decoder, a TTS vocoder, a CLIP text tower) is refused at load, instead of serving a random head. A model whose type has no head for its task is refused, not loaded with another task's class. Zero-shot classification needs an "entail" label. Audio classification follows the model's `problem_type`.
- **Time bounds that hold:** one deadline per call, so a long clip no longer gets 55 s per 30 s chunk. Whisper-style decoders use the library's long-form path, with an output cap that leaves room for the prompt. Other decoders and transducers refuse audio over 30 s. TTS models that generate step by step are bounded too.
- **Errors:** 501 comes only when the app's own code is unwritten. A library's NotImplementedError is a 500, with its traceback in `gpubox logs`.
- **Stack:** the model libraries are pinned to the Ray image's exact versions (torch 2.10.0, torchvision 0.25.0, torchaudio 2.10.0, transformers 5.19).
- **Tests:** `make lint`, `make test` (unit 1567, local 330, tooling 115, ray-python 1565). In-process hub tests for every Ray fixture (50). 1 review + 3 re-reviews.
- **Next:** Task 16 (Ray containers T1 + T2, on the new pins), then 17-19.

## 2026-10-15 (production plan, task-endpoints: Task 14)
- **The Ray contract runtime (`gpubox_serve`):** the request path every Ray app shares, copied into each app by `init` (Task 15). The route comes from the URL path (decoded once), else from CustomAttributes, else from the primary route. The contract's allowlist applies on the exact path. Then, before the model runs, it checks the body cap while streaming, the media type, the route's limits, and the vendored schema (off the event loop, error walk capped). It runs one model call at a time, on one model thread sized to the IC's reserved cores. Loading is honest, with backoff. A replica restarts only for a real lost GPU context.
- **Hostile input refused (four review rounds):** no URL ever reaches a model library on any route that takes images or audio. That covers http, https, the instance metadata address and `data:`, with or without a schema. Hugging Face pipelines fetch URLs, so this is SSRF from the container. A host file path in media is refused with the same answer as bad base64. Images are pixel-capped from the header. Audio's rate, channels and samples are bounded before decoding. Multipart is parsed flat, and nested parts are refused. Audio is resampled with an anti-aliased polyphase filter (scipy), as the pipelines' own torchaudio does. A copy that is still loading answers 504 `timeout`. Only a Ray deployment's smoke waits it out.
- **A bug the dev venv hid:** the runtime runs in the Ray images' Python 3.13, where `Path.exists()` raises on a long name, so a normal base64 image got a 500. Fixed, and `make test` now also runs the unit suite under Python 3.13 (about 10 s).
- **Tests:** `make lint`, `make test` (unit 1501, local 329, tooling 115, ray-python 1499). The runtime's files are at 97-100%.
- **Next:** Task 15 (Ray stubs per task and `init` for Ray tasks), then 16-19.

## 2026-10-15 (production plan, task-endpoints: Task 13)
- **TEI proven against the reference libraries (T1, run, $0):** the pinned TEI CPU image in local Docker, with exactly the env plan renders and the IC's 2-CPU quota, on an `--internal` network with no published ports. Dense embeddings cos ≥ 0.999999 (length too), SPLADE's top-20 terms 20/20 on a 117-term text, the reranker within 2.2e-05 (raw logits 5.9e-04), the classifier within 2.5e-07. Over the batch limit, TEI answers with its own 422. A burst past its queue gets 429 at once, while the accepted calls finish in 49 s, inside SageMaker's 60 s. One read-only ECR login pulled the image. Nothing was left running.
- **Bugs it caught before any paid deploy:** TEI crashes at start on a repo without `tokenizer.json`, and plan was choosing it for a classifier. TEI also crashes on weight layouts it can't load (sharded `.bin`, `.pt`). So select now takes TEI only where it loads. The start watch didn't recognise TEI's Rust panic, so a crashing copy would have billed for 15 minutes. MKL's threads weren't bounded to the copy's cores. All three are fixed, and the panic is tested on a real recorded one.
- **Honest numbers:** the CPU rate is measured on the quota alone, as an IC runs (1.53 inputs/s). So plan sizes TEI on CPU with care until Task 19 measures the real instance. Consent says that `/r/` callers get gpubox's own 413 past the batch limit, and that direct boto3 callers get TEI's 422.
- **T2 (written, run at Task 19):** TEI on a CPU IC (proxy and boto3, the burst) and on the GPU IC with the throughput goal. About $0.73.
- **Tests:** `make lint`, `make test` (unit 1430, local 329, tooling 115), `make test-containers` (7). 2 reviews.
- **Next:** Task 14, then 15-19.

## 2026-10-15 (P6 salvage T3 and T4: a small doctor; the skill, its install, the docs)
- **`gpubox doctor`:** one line per check — `config`, `region`, `credentials`, `stack`, `role`, `ui-port`. Then comes the consent sentence ("your agent runs with these same credentials, so it can do whatever they allow, with or without gpubox"). It takes `--json`, and it exits 0 or 10. It runs no subprocesses, and an AST guard allowlists its imports, because `.ruff.toml`'s old doctor ignore is the human's to remove. It never prompts, and it names no holder of a busy port.
- **The skill installs with the ecosystem's tool:** `npx skills add <path-to-clone> --skill gpubox-deploy -a claude-code`, or `-a codex`. To update, pull the clone and run the same line again. `npx skills update` skips local-path installs, checked with skills 1.7.2 in a scratch home. The public `<owner>/gpubox` line comes at publish time.
- **The skill's flow:** before a first deploy it asks "Will others call this?" and sets `wake`. The card shows the wake and the most it can cost. Gated commands file a plan, and the agent relays what they print. The person approves with `gpubox approve` or in `gpubox ui`. Consent is a check a cooperating agent respects, said plainly, never a lock.
- **Docs:** the README covers the first deploy, the consent sentence, and running under your agent's sandbox, which the real run must confirm. The README, the specs and `docs/product-decisions.md` no longer mention MFA, the agent role or the box.
- **Tests:** `make lint`, `make test` (unit 1366, local 385, tooling 53). Reviews: T3 1 + 1 re-review, T4 1 + 1 re-review.
- **Next:** merge into main. task-endpoints merges main. Then one combined real-AWS run: task-endpoints Task 19 plus this plan's T2s, including the doctor, the trust's tag probe and the sandbox check.

## 2026-10-15 (P6 salvage T2: the approving process renders the card itself)
- **The pending record is untrusted:** a process the agent controls writes it. So `gpubox approve` and the consent page show nothing from it but which plan it names. They render the plan themselves, show that, and apply that (the command too). They refuse `plan-changed` when the fresh render's hash differs. A hand-edited record changes nothing the person sees or what runs. A probe that turned a reviewed deploy into `down` now runs nothing.
- **The agent learns and recovers:** a render-time `plan-changed` writes one event, so an agent that follows events plans again at once. A re-plan replaces a damaged or mismatched filing. Approve and the page then show a fresh card that can be approved.
- **Damaged requests can't get in the way:** approve shows the real plan first and counts damaged requests on one line (`gpubox approve --refuse-damaged` removes them). The page refuses them one by one. They expire on their own, never while an apply runs. gpubox opens pending folders no-follow and reads records capped.
- **Rounds:** 1 review, 4 fix rounds (the last by a fresh implementer), 4 re-reviews.
- **Tests:** `make lint`, `make test` (unit 1249, local 377 with the browser tests, tooling 53). consent.py 99%, cli.py 96%, ui/server.py 96%.
- **Left for later (small):** refusing a dead apply's damaged record replaces its "interrupted" event with "refused". `--refuse-damaged` exits 10 when no real plan waits.
- **Next:** T3 (a small `gpubox doctor`), T4 (skill, install via `npx skills add`, docs), T5 (the final real-AWS run and the merge into main).

## 2026-10-15 (P6 salvage T1: subtract the box)
- **The human's direction:** no gpubox agent setup, nothing unusual in the gpubox CLI, and no MFA, which the human asked to remove. The coding agent runs the plain CLI with the skill. There is one operator role plus the runtime role. Consent is a check a cooperating agent respects, never a lock. Plan: `plans/2026-10-15-p6-salvage.md`.
- **Removed (about 41,000 lines):** `gpubox agent`, the sandbox box and its broker, the spool, snapshot, mirror and layout migration, the gpubox-agent role, every MFA path (RequireMfa, `mfa_serial`, the code prompt) and the gate's terminal prompt. Gated commands file a plan and exit. The person approves with `gpubox approve` or in `gpubox ui`.
- **Kept:** approve's binding to the exact plan (hash and nonce, TTL, claim under the lock), card escaping, the capped no-follow readers (now `fsops.py` and `safe_read.py`), the instance-type cap and the session policy. Main's `ndjson`, `ids`, `invoke/output` and playground are back.
- **Found and fixed in review (one review, two re-reviews):**
  - gpubox never prompts. It refuses a person's own AWS profile that asks for a one-time code, with a classified `no-credentials` and a fix that works. It does not hang an agent on botocore's prompt, and it does not crash without a TTY. The guard fails closed if botocore changes.
  - The operator trust takes only gpubox's two session tags and refuses transitive tag keys (checked offline).
  - The operator role's documented broadening (three writes on `*`) is disclosed again in the template and the plan.
- **Tests:** `make lint`, `make test` (unit 1204, local 334, tooling 53). The T2 edits are collected, and run at T5. 16 AWS-path files are under 95% on unit+local until T5's combined run.
- **For the human:** `.ruff.toml` lines 105-106 (stale `box/**` and `doctor.py` S404/S603 ignores) — the config-protection hook refused the agent's edit. T3 adds an AST guard so `doctor.py` still runs no subprocess.
- **Next:** T2 (the approving process renders the card itself), T3 (a small `gpubox doctor`), T4 (skill, install via `npx skills add`, docs), T5 (the final real-AWS run and the merge into main).

## 2026-10-15 (P6 Task 22: upgrading from the single-role layout)
- **Built:** on the first human-side run, gpubox renames an older install (`~/.gpubox/index.json`, `~/.gpubox/deployments/<id>/`) into `private/records/`, and never copies it. Each undecided pending plan ends as superseded (plan it again). Old locks and token pages go. It refuses `migration-busy` while an older gpubox is applying, `state-split` (never merges) if an older gpubox wrote records after the move, and `migration-blocked` for a link anywhere in the old layout. A failed rename gives `migration-failed`, which names the path and what already moved, with nothing lost, and a fix line for a move across filesystems. An interrupted move resumes. A second run does nothing. Nothing-to-migrate costs one listing.
- **An older gpubox can't deploy after the move:** placeholders sit at the old paths (`deployments` a file, `index.json` a read-only folder with a README on how to undo them). Checked against main's own code in a scratch home: every write or deploy path stops before writing. A stray file someone left in the old folder is moved aside into `private/single-role/`, not deleted.
- **Tests:** `make lint`, `make test` (unit 2180, local 612, tooling 59). `state_migrate.py` 100%. A real child process holds every lock in the tests. The real `~/.gpubox` stays untouched. Three review rounds.
- **Next:** Task 19 (`gpubox agent setup`), then 20, 24, 23 (Task 20 needs a Docker and VS Code host, Task 21 a Mac).

## 2026-10-15 (P6 Task 18: `gpubox doctor` on both sides)
- **Built:** in the box, `gpubox doctor` is the agent's own report: what it can reach from inside (credentials, `private/`, `/proc/1`, local ports direct and through srt's proxy, the UI port, IMDS, a tmux socket, a `state/` write, the operator role, its caller identity). On the human side it is what the person trusts. It launches its own short-lived srt probe box from the agent's recorded, sha-pinned policy, runs the probes there, judges every write on the host itself, and checks the host and the stack. `--json` follows `DOCTOR_DOC_SCHEMA`. It exits 0 whatever the verdict, and the document says it.
- **The verdict can't overclaim (three review rounds):** it reads `unknown` unless every boundary check is a clear pass (a skipped or unanswered probe included). A box still running on an older policy than the recorded one reads `unknown` until it restarts. The IMDS probes (direct, through srt's HTTP proxy, its SOCKS proxy, and the IPv6 address) only attempt a connect, never a request. They run only inside the probe box, and pass only on srt's own refusal.
- **Leaves nothing behind:** each probe runs in its own process group, killed by its own PID. Cleanup survives SIGTERM/SIGHUP, and the next run sweeps a dead doctor's leftovers it can positively recognise. Probe-box IDs take a form real box IDs never take.
- **Tests:** `make lint`, `make test` (local 612, tooling 59). Unit + local 93.24%. The local tests run real srt 0.0.79 boxes. The T2 check is written for the boxed end-to-end run (Task 24).
- **Next:** Task 22 (the migration from the single-role layout, missed after Task 5. No human-side run has needed it yet), then 19, 20, 24, 23. Task 21 needs a Mac.

## 2026-10-14 (production plan, task-endpoints: Task 12)
- **The vLLM GPU T2 (Task 12), written now, run at Task 19:** one ml.g6.xlarge endpoint takes six models in turn. They are chat with Task 11's stream and hang-up checks at a 32k context, vision chat, an LLM embedder, an encoder embedder on vLLM, an LLM reranker, and speech to text. Each goes through gpubox's deploy, `/r/` with the OpenAI SDK, `gpubox invoke --stream`, `gpubox status --serving`, then down and the verify sweep. About 85 min, about $1.60 (up to $2.15 with a slow GPU start).
- **Money-safe by design:** before any GPU minute it re-checks every model swap from the Hub alone. Behaviour gpubox doesn't control is recorded as a finding: rerank order and score range, whether vLLM stops for a client that left, and a model's thinking length. The run fails on such a finding only after down and the verify sweep.
- **Found by the offline checks and the review:** the reranker's `hf_overrides` swap needs `--accept-quality-risk`, which is gpubox's eval gate, rightly. SageMaker turns detailed observability **on** by default for every new endpoint config, so gpubox now sends it off explicitly (D7 off, R61). One side effect before release: a deployment made before this change is refused as `endpoint-change` on redeploy (down, then deploy).
- **Tests:** `make lint`, `make test` (unit 1422, local 329, tooling 115). 2 reviews.
- **Next:** Task 13, then 14-19 (Task 19 runs every T2 and records the measured downtime and throughput).

## 2026-10-14 (production plan, task-endpoints: Task 20)
- **Serving metrics (Task 20, R61):** `gpubox status --serving` shows a vLLM deployment's time to first token, inter-token latency, waiting requests and KV-cache use. It reads them from vLLM's own `/metrics` (names from vLLM 0.30's source) with one capped InvokeEndpoint (1 MiB, refused above). It is opt-in, because a read counts as traffic. Plain `gpubox status` never calls the endpoint. The read goes out only under three conditions: a copy is serving, no apply holds the deployment, and a fresh describe right before it still shows a copy up and none being released. If a release still races it, status says so, and it says that `gpubox stop` releases the copy.
- **Detailed observability (D7) stays off:** spike V saw no engine metric from it, only SageMaker's own always-published ones, so plan prints no CloudWatch cost it can't back. One constant turns it on once a spike measures what it bills.
- **Tests:** `make lint`, `make test` (unit 1418, local 329, tooling 115). 2 reviews.
- **Next:** Task 12 (the vLLM GPU T2, written now and run at Task 19 with Task 11's stream checks merged in), then 13-19.

## 2026-10-14 (production plan, task-endpoints: Tasks 10-11)
- **Render, plan and start watch (Task 10):** vLLM and TEI deploys render env-only containers. Apply's start watch stops at the engine's first fatal log line, instead of waiting out SageMaker's Creating. A Ray app's failed import counts at once. The fix says `gpubox down`, because SageMaker won't delete a Creating component.
- **Streaming (Task 11):** `gpubox invoke --stream`, the library's `stream_deployment` and `/r/` with the OpenAI SDK's `stream=True` join SageMaker's response-stream parts into whole server-sent events. There is one attempt, never retried (R66). A client that disconnects closes the upstream at once. The read side of the TLS socket is shut first, also behind an https:// proxy, so `gpubox ui` never freezes behind a stalled stream. SageMaker's 8-minute streaming limit has its own message (ask for less), which keeps SageMaker's text.
- **Review rounds (Task 11):** 4 reviews. The real-AWS hang-up step now queues behind long prompts at a 32k context, so it can't pass or fail by timing luck (written, run at Task 19).
- **Tests:** `make lint`, `make test` (unit 1393, local 328, tooling 115). Unit + local give 91.46% lines and 96.31% functions, checked against the 95% floor with T2 at Task 19. `cryptography` joined the dev group, so the TLS-in-TLS test never skips.
- **Next:** Task 20, then 12-19.

## 2026-10-14 (production plan, task-endpoints: Tasks 1-9)
- **Branch `task-endpoints`** (worktree `te`), plan `docs/plans/2026-10-13-task-endpoints-production.md`, rulings in `docs/plans/2026-10-13-task-endpoints-production-preflight.md`. Merged on unit + local tests and reviews. The real-AWS run is at Task 19 (the human's e2e-at-the-end rule).
- **Spikes V and R** (real SageMaker, cleaned up): D2 passes. D7 is off by default. There is one InvokeEndpoint attempt (`total_max_attempts: 1`, R66). `/metrics` is documented and never proxied (R60).
- **Config and Hub reads (Tasks 5-6):** `gpubox.toml` gains the engine, `[engine_args]`, `[scale]` goal and `[invoke]` routes. Every `$`-anchored validator now uses fullmatch/`\Z`. A model's small Hub files are read at the pinned sha, capped on the open file, never evaluated, and escaped in errors. Gated or missing models are said once, with no retries.
- **Task catalog (Task 7):** each task kind's routes and request/response shapes per engine, with 17 vendored schemas. The schemas are sha-pinned, self-contained, without a remote `$ref`, and loaded only from the package. The OIP schema's recursive `tensor_data` is a plain array, and a too-deep body is a 400.
- **The `/r/` proxy (Task 8):** `http://127.0.0.1:<port>/r/<deployment>/...` serves the OpenAI SDK, LiteLLM, httpx or curl. It takes loopback peers only, and uvicorn never trusts `X-Forwarded-For`. Each call is checked against the deployed contract before any AWS call. OpenAI and Cohere are translated to TEI. A custom attribute vLLM would read as another route is refused.
- **Engine selection (Task 9):** the engine comes from the task and the goal, on generic metadata only. vLLM sizing is derived exactly as vLLM 0.30 does it: keys, the tokenizer cap for pooling, and RoPE scaling. Quantization is read where vLLM reads it. TEI is chosen for a classifier or reranker only where TEI 1.9.4's classifier head loads. JSON engine args must be tables, which stops flag injection. `goal = "cost"` reaches TEI on CPU, and the plan recommends it under the default goal.
- **Tests:** `make lint`, `make test` (unit 1285, local 304, tooling 115). Hub `test_select_hub` 42. The 1.3 GB parity test is opt-in (`-m parity`).
- **For the human (none blocks):** gpubox has no licence yet (one vendored 2 KB schema is Apache-2.0, from openai-python).
- **Next:** Task 10 (render, plan, consent and init for vLLM/TEI presets), then 11, 20, 12-19.

## 2026-10-14 (P6 Task 17: one consent view for the page and `gpubox approve`)
- **Built:** one pure view (`plan.consent_view`) and one formatter (`plan.card`) feed the consent page, `gpubox approve` and `gpubox deploy`'s terminal gate line for line: cost and deletes first, every resource by full name, a one-line cost and deletes recap right above `Type "yes"` and beside Approve. Page POSTs need `Sec-Fetch-Site: same-origin`. Every uvicorn server sets `proxy_headers=False`.
- **What the box can't do any more (four review rounds):**
  - lay out a fake card row through terminal wrap. No raw run of spaces, tab or edge space survives in any composed line (an invariant over every wrap width 20-240, and a fuzz with exotic whitespace at 14-300).
  - swap a newer plan under the person's click. gpubox draws a changed plan disarmed, with a notice that says what happened.
  - change anything but the window or wake through the page's selector. A re-render that differs answers 409 plan-changed and writes nothing.
  - grow a pending record without bound. gpubox refuses paths over 1024 bytes, more than 256 KiB of names, more than 2000 files or 2000 folders, and a weights list past the same caps. The listing is capped at 1 MiB and answers 304 when nothing changed. Ended plans become stubs, deleted 30 minutes after they end.
- **Honest numbers:** the card says "about $X", with the measured time to a first answer as its stated assumption (a slower start costs more).
- **Tests:** `make lint`, `make test` (unit 2077, local 601, tooling 59). Unit+local 94.29% lines, 98.15% functions.
- **Next:** Task 18 (`gpubox doctor` on both sides), then 19-24. The docs for ended-plan stubs and the size caps are carried to Task 23.

## 2026-10-14 (P6 Task 16: wake = start and the warm window)
- **Built:** with `wake = "start"` (the default, now that spikes S4, S5 and S8 passed) a deploy renders no wake step policy or alarm. So an invoke at 0 copies can't start spend. Each consented `deploy` and `start` puts two scheduled actions: hold one copy for the warm window (counted from the end of the smoke), then scale to 0. Target tracking and the scalable target (Min 0, Max 1) stay.
- **Spend and availability (two review rounds):** gpubox arms and windows a copy before any legacy wake-path delete. A deploy with no window removes old scale-in actions. A redeploy over a live window no longer fails in the ledger. `down` deletes the copy before its window. Start re-puts its window after the smoke, with a fresh session if the first has expired. No failure path leaves a copy without scale-in. One InvokeEndpoint and one MFA AssumeRole attempt (`total_max_attempts: 1`).
- **Tests:** `make lint`, `make test` (unit 1988, local 566, tooling 59). Unit+local 94.07% lines, 98.05% functions. The T2 suite follows the new default (written, not run: the real-AWS run is at the end).
- **Next:** P6 Task 17 (the consent view and UI hardening).

## 2026-10-14 (P6 Task 15: `gpubox agent`, after five security review rounds)
- **Built:** `gpubox agent -- <command>` runs the coding agent in a real srt 0.0.79 box: preflight (srt checked against its pinned version and file hashes), the launcher, and a relay that drops clipboard-setting escape sequences even when split across reads. Real-box tests run on this machine.
- **The boundary holds against the probes:** srt refuses this host's own name. No proxy variable reaches srt, because a parent proxy would skip its address check. A SIGKILLed `gpubox agent` leaves its box counted as running, so `gpubox ui --host` stays refused.
- **Nothing the box writes runs as the person** (five review rounds). gpubox escapes box-made names on exit. It refuses every tool it runs as the person if a box could have planted it. Those tools get a PATH with no box-writable folder, an allowlisted environment and a working folder no box can write. It judges every environment value against the box folders: it refuses the variables credential helpers rely on, and unsets the rest with a notice. It checks the AWS profile chain's `credential_process`. It shares only a dedicated Node install with the box. It denies `.integration/` at any depth.
- **Tests:** `make lint`, `make test` (unit 1948, local 566, tooling 59). Unit+local 94.05% lines, 97.93% functions. Live plants (GTK_PATH, PERL5OPT, JAVA_TOOL_OPTIONS, GIO_EXTRA_MODULES, a box-planted credential helper) never ran.
- **Carried to Task 23 (first):** a `sh -c '...'` credential_process is refused as relative. `~/.aws/config` through a link into a box root. The aws CLI's `alias` file. To Task 19: the approve fallback `sys.executable -I -m gpubox approve`, and refuse overlapping box roots.
- **Next:** P6 Task 16 (wake = start and the warm window).

## 2026-10-14 (P6 Task 14 reviewed; the merge's security follow-ups in P6)
- **P6 Task 14 (box credentials) complete:** review round 1 gave each `creds.json` write its own temp file (pid + random token, created no-follow and exclusive, then renamed). So two `gpubox agent` sessions of one box never tear or lose a write. A test with two real writer processes failed on the old code and passes now. `write_profile` refuses a relative creds path. Re-review approved.
- **Merge follow-ups (on `p6-merge`, merged into `p6-consent`):** a `--file` or `--output` that leads into `~/.gpubox` is `gpubox-folder` before anything there is opened. Finding project roots never resolves through a box's folders, through at most 40 links. The review's probe went from 667 ms to 2 ms. A symlinked `~/.gpubox/config.toml` is followed to a regular, capped file. Big-input tests use sparse files or a lowered cap, so `make test` never reads or scans 50 MiB. The refusal's fix no longer says "copy it out", because `cp` follows the box's link. Re-review approved.
- **Caught in the merge:** the follow-ups made `capped.read_small` follow links for every caller, and Task 14 reads the box-writable `creds.json` through it. A link is now refused unless the caller asks (`follow=True`, only `config.toml`), with a test.
- **Tests:** `make lint`, `make test` (unit 1660, local 503, tooling 59). The unit+local gate is 92.28.
- **Next:** P6 Task 15 (`gpubox agent`: preflight, launcher, relay). Then production Task 7's review, Task 6's fix round and Task 8 (the `/r/` proxy).

## 2026-10-14 (main merged into P6 again: main's security fixes, in P6's form)
- **Merged:** main 0b8da1c (the port of P6's security rounds, and main's own review fixes) into P6 at 47ec706, on branch `p6-merge`. 21 conflicting files resolved by taking P6's side, then adding each fix main has that P6 lacked, through P6's own helpers. Main's `invoke/output.py` is gone, and P6's `housekeeping.open_output` replaces it. `capped.py` stays for `config.toml` only.
- **From main, now in P6:** JSON replies pretty-print only under `PRETTY_MAX_BYTES`/`PRETTY_MAX_DEPTH`, and a reply too deep to parse is bytes (I3). Routes allow no space, and the card shows a smoke header's first 64 characters (M2). `--file` inside a project is read through `safe_read` (M3). The project roots for `--file` and `--output` are the box roots, the recorded app dirs, the resolved app dir and the git work tree around each (`registry.project_roots`, M1). The UI's playground, invoke and snippets routes read off the event loop (I1). The bundle refuses a file over what is left of `TREE_CAP` from its lstat, before opening it (I2).
- **P6 carry closed:** `safe_read.held_split` checks every folder above a path. So a path that reaches a project root through a link at any level is `outside-box`.
- **Tests:** `make lint`, `make test` (unit 1633, local 486, tooling 59). The unit+local gate is 92.09.

## 2026-10-14 (main merged into P6: generic models on the agent-box boundary)
- **Merged:** main 6a83c69 (generic models, start's hold, `gpubox ui --host`, the dev setup) into P6 at 6ab11a0, on branch `p6-merge`. 28 conflicting files resolved so both sides' behaviour holds. Main's new reads and writes (the skeleton, `[invoke]`, the hold's records) use P6's safe reads, `create_new_file`, private records and O_NONBLOCK rules. Every `aws.connect` main added uses P6's replacement.
- **Template:** stays 0.8-draft. Main didn't change it after the merge base, and 0.8 and the session policy already allow every AWS call main added.
- **Decisions in the merge (to review):** the operator role gets a second call site: arming scale to zero or releasing start's hold after a failed smoke, for the same approved plan, with a fresh MFA code. The box's init record carries an optional `skeleton_sha256` the broker keeps only if it matches the real skeleton, so `app-not-written` fires on box inits. `gpubox ui --host` works on P6's broker (the human's decision). Init no longer writes `playground.json`, so P6's link-refusal tests moved to the files it does write.
- **Tests:** `make lint`, `make test` (unit 1529, local 384, tooling 59). Hub 32. The unit+local gate is 91.72. T2 on the merged tree is next, after the GPU spike: the two branches render different stack templates.

## 2026-10-14 (security: a cloned project or a deployed app can't attack the person's machine)
- **Why:** P6's merge review found ways for untrusted text to reach the human side. On main the untrusted inputs are a project the person cloned and the deployed app's own output. Ported P6's fixes (067ef12, b1bc89e, b34e74b) and fixed what main's own review then found.
- **Consent card and terminal:** gpubox escapes every project-, app- or engine-derived string before it reaches a terminal (the card, plan text, events, `gpubox invoke` replies and reports, `gpubox logs`, status). `--json` on a terminal is ASCII. Routes are printable ASCII with no spaces or controls. A smoke header that is not is `bad-config` before any plan.
- **Nothing of the project runs here:** gpubox never evaluates a project's JSON Schema (no `pattern`, `format` or remote `$ref`). It checks a body only against gpubox's own limits.
- **No hangs or OOM from project files:** `gpubox.toml` and `playground.json` open no-follow and non-blocking, must be regular files, and are capped. `app/deployment.py` is parsed only under 1 MiB. The bundle's tree is size-checked before any read. JSON replies print compact past a size or depth bound.
- **`gpubox invoke --output`:** creates a new regular file (0600), follows no link inside a project, never writes in `~/.gpubox`, and refuses an existing file unless `--force` replaces it atomically. Binary replies on a terminal need `--output`.
- **Stop** carries the recorded smoke and never reads the app dir.
- **Reviews:** main-sec review (3 Important, 4 Minor) fixed and re-reviewed: approved. Tests: `make lint`, `make test` (unit 780, local 259, tooling 51). Every new test failed first. The caps are tested at cap + 1 with nothing parsed (the human's rule after two crashes).

## 2026-10-14 (generic models, follow-ups after re-review 4, on gen-merge)
- **A fresh adoption keeps the new-resource retry** (N-1): gpubox ages an adopted `created` from the killed run's `intent` before it, which came before its create call. So a `down` right after a resumed deploy rides out IAM's tag lag, and an old resource is still raised at once. `test_t2_apply_paths` step 3 uses the product's retry again.
- **A dead deploy that carried a release says the copy is held** (N-2), in a deploy's words, with `gpubox stop`, another `gpubox deploy` and `gpubox down`.
- **One release try wherever a Ctrl-C lands** in a release-carrying deploy (its smoke, the failed smoke's arming, `scaling-armed`). Every phase from its first says the hold may still be in place until it's sent (`apply.PendingRelease`).
- **Nits:** status says "the last attempt to release it failed". A `down` that stops early says the hold "may keep" the copy. The interfaces doc's smoke row reads in order, and its ledger section lists `adopted` and the `scale_hold` values.
- **T2 updated, not run:** the skeleton test now interrupts two no-op deploys that carry a killed start's release (at the smoke's InvokeEndpoint, and at the release's own call), and checks the one try released it.

## 2026-10-14 (generic models merged to main)
- **Merged:** `generic-models` (the generic skeleton, `task`, task-typed contracts' groundwork, GLiNER2 only as a test fixture, `tests/unit/test_no_model_specific_code.py`) plus main's `gpubox ui` localhost/`--host` and dev-setup work, on `gen-merge`. Three conflicts resolved: this log, the interfaces doc's preflight codes (both sides' codes kept: `app-not-written` and `bad-address`, `bad-allow-host`, `address-not-local`), and `ui/server.py`'s imports.
- **Re-review 4's follow-ups (9802c3b):** gpubox ages a resource a resumed run adopts from the killed run's `intent` record. So a fresh adoption keeps the 2-min AccessDenied retry, and an old one is still raised at once. A deploy that dies while it carries a start's hold gets an event that says the copy is held. A release-carrying deploy gets its one release try wherever a Ctrl-C lands (smoke, failed-smoke arming, `scaling-armed`). Re-review 5 approved. Two minor edge cases accepted: an adopted resource the ledger didn't know can be retried for at most 2 min, and a Ctrl-C in the microseconds between two phases gets no release try (status still shows the hold).
- **Tests:** `make lint`, `make test` (unit 688, local 207, tooling 51). T2 at 9f2bddd: lifecycle and apply paths 4/4 (34 min). T2 at 9802c3b: apply paths and skeleton 4/4 plus the opt-in scale-in check skipped (15 min), the interrupted-deploy release on real AWS included. Verify sweeps clean.
- **Next:** the production-engines plan (`docs/plans/2026-10-13-task-endpoints-production.md`) on branch `task-endpoints`.

## 2026-10-13 (generic models, fix round 4: the re-review's R1-R4 and nits)
- **Round 3's T2 run:** 39 passed, the opt-in long-load start included, and the verify sweep left nothing. That start held its copy through a 22.7-min smoke (47 tries, 1362 s), passed, and left the scalable target at min 0, max 1 (`o3-scale-in.json`). The hold works on real AWS.
- **A killed start's hold is never described as released:** a `down` that stops early says the hold keeps the copy billing until `down` finishes. A deploy whose smoke is interrupted (Ctrl-C, SIGTERM, SIGHUP) tries once, with its own session, to release a hold a killed start left, and says if it stays.
- **The hold changes min copies only:** the hold and both releases send MinCapacity alone, so max copies stays as deployed. The deploy's bounds are one default (`render.MIN_COPIES`, `MAX_COPIES`) that start's cap lifts back to.
- **Consent shows the hold:** start's plan resources mark the hold and the release (`step`). The plan text, `--json`, the TTY card and the consent page say in one line that start holds one copy through its smoke and releases it after. A deploy's release of a killed start's hold has its own line.
- **Start's smoke deadline** is taken once the hold is in place, so a hold that waited out a busy target can't eat the release's margin.
- **Nits:** status says when the release failed (the ledger's `release-failed`). Deleting the scalable target (down, a changed-app redeploy) ends a hold in the ledger's fold. The new-resource AccessDenied retry skips `created` records a resume adopted (`adopted`). Its unit test runs on a clock that moves only when it sleeps.

## 2026-10-13 (generic models, fix round 3: the re-review's N5-N7, its out-of-scope notes, and round 2's T2 failures)
- **Round 2's T2 run:** 35 passed, 4 failed, verify sweep clean. The opt-in O3 run (`o3-scale-in.json`) measured a woken copy that target tracking did not release while it answered 503 `loading` for about 18 min. Start's smoke gave up at its 763 s cap (999 s into the start), and the test's own smoke then served on its 13th try 315 s later. One sample: the cap wasn't needed in that run, and the hold below makes it moot.
- **`start` holds its copy for the smoke** (N5, the controller's ruling): min copies 1 before the smoke, min copies 0 after it, whatever the outcome. The ledger records the hold before its call and the release after. The next `start` or `stop`, `down`, or a `deploy` that finds it releases a killed start's hold, and status and the dead apply's event say so. The smoke now waits the full 30 min (capped only by an MFA session), and the 2-minute-before-scale-in cap is gone (N6 moot). Each failed start's fix names what helps, and says "start again" only where it can work. This supersedes Part B's open question 2 (start keeps min copies at 0). No bootstrap change: `ScalingChangeOwnTagged` already allows RegisterScalableTarget on a tagged target, with no condition on its bounds.
- **`app-not-written` follows the smoke's route** (N7): gpubox refuses `predict()` when the route `[invoke]` sends the smoke to reaches it (an annotated `ROUTES`, `ROUTES[...] =`, `ROUTES.update` and `ROUTES.get` dispatch included). It refuses `load()` when anything refers to it (a call, a Thread target, `to_thread`, `partial`, an alias) and it still ends in `raise NotImplementedError`, an import or `pass` before it included.
- **A crashed smoke arms scale to zero too, and so does a failed arming after a passed smoke** (O-a, O-b): fresh-session retry, `arming=failed` in the ledger, and the not-armed fix.
- **T2 fixes:** gpubox retries a delete refused AccessDenied on a resource it recorded created under 2 min ago until then, because IAM may not see a new resource's tags yet. `down` looks at the log groups again until none has come back for 60 s (at most 5 min), and deletes any that late log delivery made again. The sweep reports one still there. The create_fresh timing assert now tests that it didn't wait its deadline out, because the ledger already proves one attempt.
- **T2 updated, not run:** the lifecycle test asserts start's hold and release requests and ledger records. The opt-in skeleton test now asserts a 23-min load passes start's smoke, and that the target is back at min 0, max 1.

## 2026-10-13 (generic models, fix round 2: the re-review's I1, N1-N4, O1-O3)
- **Round 1's T2 run:** 38 passed (the new skeleton test included), verify sweep clean.
- **`app-not-written` compares code:** `load()` (and `predict()` when every route goes to it) is unwritten while its body, docstring dropped, is the skeleton's or only `raise NotImplementedError`. Whitespace, CRLF, comments and ruff at any line length don't pass. Writing only `predict()` doesn't either. A real app, or one that doesn't call the unwritten function, is never refused.
- **A failed smoke never bills silently:** a deploy's failed smoke arms scale to zero before its failure goes out, with a fresh session where one can be made (MFA only on a TTY). If arming fails too, the error says the copy bills around the clock and names `gpubox stop -d <id>`. The ledger records it and `gpubox status` repeats it. The smoke's wait is capped by an MFA-backed session's remaining time, with 5 min left to arm.
- **Strict smoke hash:** the plan hash reads the body's own bytes, never the record's `bytes`/`sha256`. An apply refuses a smoke request with no body. Stop plans no longer show a smoke request.
- **Engines:** embeddings, rerank and text-classification plans warn `engine-pending` (TEI next), as LLM tasks do (vLLM next).
- **Start's smoke stays inside the scale-in window** (O3, unmeasured): it ends 2 min before an idle woken copy could be released, with a fix naming `gpubox deploy`. `test_t2_skeleton.py`'s opt-in `GPUBOX_T2_SCALE_IN=1` test measures whether the copy is released mid-smoke (about 65 min, $0.22).
- **O1:** the hung-up UI test now waits until the apply thread blocks in poll(2) before the SIGHUP. 50 runs under parallel load, 0 failures.

## 2026-10-13 (generic models, fix round 1: the review's I1-I7 and minors)
- **Unedited skeleton refused:** init records the sha256 of the skeleton `app/deployment.py` it wrote. `plan` (and so `deploy <model-id>`) refuses `app-not-written` while the file is unchanged, before any AWS call.
- **Smoke waits for the load:** while the app answers `loading` (or `waking`/`timeout`), the smoke tries again (5, 10, 20, then every 30 s) for up to 30 min, the copy's startup deadline. `load-failed` still ends it at once. Proven offline against the skeleton served on uvicorn with a slow load.
- **Plan says what an LLM task gets:** `generic-app-on-gpu` (the Ray app you write, no vLLM, batching or streaming: not a production LLM server) and `engine-pending` (vLLM comes next), in plan, `--json` and both consent surfaces. The TTY consent card now prints every plan warning (`warning <code>: <message>`, P6's format) and the smoke request's summary.
- **Smoke body out of `plan --json`:** the plan text, `--json` and consent show the smoke request as a summary (headers, size, sha256). The hash covers the body through its sha256.
- **init pins the revision** to the commit sha it read, lists the files plan stages (`files`), refuses on SageMaker sizes only for a SageMaker init, and puts the type's $/h in its hint.
- **Minors:** `invoke --route` replaces only the `route=` pair. Invoke and the deployment page call what is deployed when gpubox.toml is mid-edit, with a warning. The skeleton encodes its reply inside the handler's `try`. The guard counts each allowed use, knows more model families and libraries, and scans README.md. Stop and start carry the deployed task.
- **Legacy start (M4, accepted while M1a is unpublished):** take a deployment made before plans carried their smoke request (before 2026-10-13), whose app dir was moved or deleted. It smokes `{}` with no route at `start`, so a GLiNER2-preset app reports a failed start though its copy is up. With the app dir in place, its playground.json gives the old route and example. That fallback reads playground.json live, so an edit to it between a `stop`'s plan and its approval is `plan-changed`. A redeploy records the smoke request and ends both.
- **New T2 test, not run:** `test_t2_skeleton.py` deploys the generic skeleton itself with a written slow `load` and an echo `predict` (one ml.c6i.xlarge, about $0.05).

## 2026-10-13 (gpubox is model-agnostic: GLiNER2 is a test fixture; branch `generic-models`)
- **The human's call:** gpubox must not favour GLiNER2. It is only a model, so it gets nothing special. gpubox must be generic enough to deploy any model at production grade. Recorded in product-decisions with the rule: no product code, skill or product doc names or special-cases a model or model library.
- **`gpubox init <model-id>`** writes the same generic Ray Serve app for every model (the `--blank` skeleton, `templates/apps/skeleton/`): honest loading, `load(weights)` and `predict(model, payload)` marked EDIT, `route=` handlers in `ROUTES`, an empty `app/code/requirements.txt`. It writes `task` (the Hub's `pipeline_tag`, a hint) and generic `[invoke]` defaults with `examples/request.json`, and prints the files to edit and a hardware hint. `--template` is gone.
- **Detection** returns a task kind and a hardware hint, and refuses only on real constraints (gated or private, no weights, too large for every allowed type), each classified with a fix. No library is refused or special (`gliner2` and the diffusers refusal are gone).
- **Plan** picks Ray CPU or Ray CUDA by instance family (no `templates` map in `engines.lock.json`). A GPU task, or weights too large for CPU, plan ml.g6.xlarge. The deploy's smoke request is the app's `[invoke]` default call, carried in the plan (hashed) and forward through stop and start.
- **UI and invoke** take their defaults from `[invoke]` (body, content type, Accept, CustomAttributes), with an app's own `playground.json` filling gaps. Accept now reaches InvokeEndpoint, the proxy and the script panel.
- **GLiNER2** lives in `tests/fixtures/apps/gliner2/` with its own `playground.json`. The T2 hero tests deploy it as own code (`T2.init_hero`, `tests/helpers.py` `use_gliner2_fixture`). A guard, `tests/unit/test_no_model_specific_code.py`, fails on any model or model-library name in `src/gpubox/` or `skills/` outside its commented allowlist.
- **Back-compat:** a `gpubox.toml` with `template = "gliner2"` loads and plans (`template` is provenance only).
- **Tests:** `make lint` and `make test` pass (unit 511, local 165, tooling 51). Hub 23 pass. The T2 tests are updated, not run: the controller runs them.
- **Next:** the T2 run. Then the task-keyed endpoint design study (OpenAI-compatible chat for text-generation, embeddings, entities), keyed on the task kind.

## 2026-10-13 (`gpubox ui` on localhost, ::1 and an opt-in `--host`)
- **Human:** after a test of the gpubox UI, support localhost and 127.0.0.1, or let a user bind 0.0.0.0 on request.
- **Default: both loopbacks.** `gpubox ui` now listens on 127.0.0.1 and ::1 on one port (`--port 0`: one free port both share, retried on a clash). So `http://localhost:<port>` connects even where `localhost` resolves to ::1 first. It answers the Hosts `127.0.0.1`, `localhost` and `[::1]` with the port. It prints a 127.0.0.1 link and a localhost link, each with the token. The session cookie is per host, so either one signs in. With no IPv6 loopback it listens on 127.0.0.1 alone and says so. A port that ::1 already has is `port-in-use`.
- **Opt-in: `--host <addr>`** (`0.0.0.0`, `::` or an interface IP. Loopback values keep the default). It binds, prints a loud warning (your AWS credentials, the token link, plain HTTP, `ssh -L` instead), then listens. The Host allowlist adds the machine's FQDN, hostname and interface addresses, plus `--allow-host <name>` (repeatable, on either bind). It never adds an arbitrary Host. The token, cookie, Origin, Sec-Fetch-Site and CSRF checks are unchanged. New refusals: `bad-address`, `bad-allow-host`, `address-not-local`. `gpubox ui --json` prints `{v, port, listening, exposed, allowed_hosts, links}`, with no token in its links.
- **Review fix:** on `--host 0.0.0.0` or `::` the first link named this machine's FQDN from `getfqdn` without checking where it resolves. That link was the one gpubox ui's browser opened with the token, the playground links' base and the `ssh -L` hint's host. So a hostile resolver, PTR record or mDNS answer could send the token to another machine. Now gpubox answers and links a machine name only where every address it resolves to is one of this machine's, and one of them is an address the bind serves that another machine can open. gpubox ui's own browser opens 127.0.0.1 on a wildcard and the bound address otherwise, never a name. Off Linux, an address counts as this machine's only if a socket can be bound to it. Tested in the namespace with a private `/etc/hosts` pointing the hostname at 203.0.113.9.
- **Also fixed:** the UI's sockets now name IPPROTO_TCP, so asyncio sets TCP_NODELAY on each connection. Before, every keep-alive reply waited about 40 ms on Nagle and the client's delayed ACK (52 ms per request, now 0.6 ms).
- **Tests (real, no mocks):** real HTTP to 127.0.0.1 and ::1 with every allowed Host and foreign ones, the CLI on a pty, and headless Chromium opening the localhost and `[::1]` links. The opt-in binds run only inside `unshare -rnmu`, a namespace whose one interface is lo (`docs/verification.md`), and skip where user namespaces are unavailable. `make lint` and `make test` pass: 514 unit, 196 local, 51 tooling. The gate's total is 82.67% (from 81.94%). Line coverage of the touched files: `cli.py` 94.3% (from 93.9%), `ui/server.py` 94.7% (from 94.6%), `events.py` 98.1% (same), the new `ui/listen.py` 99.4%. None of their functions is uncovered.
- Code: `src/gpubox/ui/listen.py` (new), `ui/server.py`, `cli.py` (`ui`), `events.py` (the `ui` schema). Specs: interfaces doc sections 1, 2, 3 and 6.3. Design spec section 6. `product-decisions.md`. `verification.md`. README.

## 2026-10-13 (a the maintainer's production setup-style dev setup)
- **Human:** gpubox needs something like the maintainer's production setup, to test and build the project easily.
- `make` alone now does what the maintainer's production `a full release build` does: `setup`, `lint`, `test`, `build` (wheel and sdist in `dist/`). New targets: `setup` (`uv sync --all-groups`, the pre-commit hook, `.env` from `.env.example`), `build`, `clean`, `clean-install`.
- `source venv` activates `.venv` (it was there, hidden, made by uv). `.python-version` pins 3.14 for uv. `.mise.toml` activates `.venv` on `cd` with mise, as the maintainer's production `.rtx.toml` does. README has a Development section.
- Checked: `make` from scratch passes (440 unit, 162 local, 51 tooling, and the wheel builds). `source venv` works in zsh and bash.

## 2026-10-13 (two flaky local tests fixed; one was a consent bug)
- **Consent bug (8274c4e):** a Ctrl-C typed as `Type "yes"` appeared landed outside the prompt's handler. So gpubox wrote no consent event, the pending plan stayed, and `gpubox events --follow` waited for ever. The handler now covers the whole prompt. 200 of 400 runs failed before, and 0 of 4,000 after. A new unit test raises a real SIGINT on the flush.
- **Test races:** the pty helper now interrupts only once the child is blocked reading its terminal (Linux `/proc`). The browser redirect test drives Chromium over the DevTools pipe and reads the DOM after the final load, because `--virtual-time-budget` could expire at the cross-site hand-off. 0 failures in 7,000 and 1,150 runs.
- **Left open:** a SIGTERM/SIGHUP in the few bytecodes between `_gated`'s steps still leaves no terminal event. One `try` spanning the gated run closes it. It goes in with P6, which rewrites `_gated`.
- **P6 (branch `p6-consent`):** Tasks 0-9 done. Task 9's fixes are re-reviewed clean: the boundary-off banner, and the agent role's alarm read widened to `*`, which Application Auto Scaling's own check needs, found by the first P6 real-AWS run. The second P6 real-AWS run is going.

## 2026-10-13 (coverage confirmed on a fresh parallel run)
- SSO support in the test harness removed (human: not needed). Profiles use a credential_process
- **`make coverage` on main (f90f462), with the real-AWS suite in parallel:** every suite passed.
  - unit: 439 tests.
  - local: 161.
  - Hub: 21.
  - AWS: 37, in 55 min with 6 workers, against 1 h 48 min serial.
  - The whole run took 56 min.
- **Coverage gate: passes.**
  - Unit plus integration: 97.79% of lines, 100% of functions, 0 of 46 files below 95%.
  - Unit alone: 69.7% lines, 75.2% functions.
  - Integration alone: 91.5% lines, 94.6% functions.
- **Verify sweep:** "no test-* resources left". Every endpoint, config, model, IC, alarm, scaling target, log group and spike object was gone. The kept `gpubox` stack and the weights cache stay.

## 2026-10-13 (the real-AWS tests in parallel, with a verify sweep; SSO profiles in the CLI children)
- **`make test-aws` runs in parallel** (the human asked for parallel tests that finish fast, with the resources removed after). pytest-xdist runs `GPUBOX_AWS_WORKERS` workers (default 6, under the test account's 8 ml.c6i.xlarge endpoint quota) with `--dist loadgroup`, each worker a session of its own. `make coverage`'s aws step does the same, and pytest-cov combines the workers' data. Expected wall time: about an hour instead of 100 minutes. It's bound by the longest test (33 min) plus the exclusive tests, which run alone at the end (about 27 min). The cost is unchanged (the same endpoints, overlapped in time).
- **Locks:** `t2.lock` is now a readers-writer lock. An ordinary test holds it shared. A test marked `aws_exclusive` holds it exclusive and runs alone, with a turnstile so a waiting one isn't starved. `aws_gpu` adds `gpu.lock`, which no test uses yet.
  - Six tests are exclusive, each with its reason in the marker: the endpoint counts in `test_t2_preflight_paths.py`, both quota tests in `test_t2_plan.py`, the deploy and the changed-plan refusal in `test_t2_deploy.py`, and the text plan in `test_t2_cli_text.py`. All of them assert account-wide state or the shared hero weights and bundle.
  - The conftest starts the long tests first and the exclusive ones last.
  - Every T2 test holds `aws_stack`'s `stack-users.lock`, so a worker's last-one-out sweep never runs under another worker's test.
  - `test_t2_teardown.py`'s kept-blob check now tolerates a holder that comes or goes during `down`, and `T2.standing` ignores a shared blob that another test stages again.
- **Verify sweep:** after every run, passed, failed or interrupted, `make test-aws` runs `python -m tests.reaper.reap --verify`. It sweeps every `test-*` resource and fails loudly, naming each, if the run left any. It never deletes the stack, the caches or the fixtures, and it never runs under a live session.
- **Spikes stay serial:** under more than one xdist worker they skip with the reason. The perf spikes' numbers would be skewed.
- **Any profile kind works in the CLI children** (`docs/verification.md` step 1 is now true).
  - The harness renders your AWS config for the temp HOME. Each `credential_process` still runs under the real HOME. A role profile is copied as is. Any other profile (SSO, `aws login`, keys) gets a `credential_process` that runs `aws configure export-credentials` under the real HOME against your own files.
  - No SSO line or key reaches the copy. Without an AWS CLI on PATH, such a profile skips the AWS suite with the reason.
- **Flaky local test fixed** (`test_sigterm_and_sighup_back_to_back_still_end_with_one_event_that_has_the_billing_note`, which timed out under load).
  - **Cause:** under `make test-local` the child runs under coverage's sys.monitoring core, Python 3.14's default. When the second signal lands while the first signal's handler is still starting, Python handles it inside coverage's callback, before the first handler's body has set `fired`. The old handler then raised KeyboardInterrupt there, leaking coverage's lock, and the child hung on the next function coverage measured. A faulthandler dump of a hung child showed it blocked in `coverage/sysmon.py` `sysmon_py_start`.
  - **Fix:** `terminal.interrupt_on_hangup`'s handler now ignores a signal that lands inside its own start, and the first signal raises from the handler's own frame.
  - **Proof:** a unit test with real signals and a sys.monitoring tool that plays coverage's part. A reproduction that times the gap between the two signals hung 3 times in 7,000 runs before the fix and 0 in 12,000 after. The original test passed 50 times under `pytest -n auto` beside the local suite, with the unit suite loading the machine.
- **Next:** the first parallel `make test-aws` run in the test account, then put its measured times into the cost table.

## 2026-10-13 (coverage gate passes: 97.8% lines, 100% functions, every file at 95% or more)
- **Full four-suite run (serial, before the parallel change):** all suites passed (unit 420, local 161, hub 21, aws 36 in 1 h 48 min).
  - unit: 69.1% lines, 74.5% functions.
  - integration: 91.4% lines, 94.5% functions.
  - Combined: 97.5% lines and 100% functions, with 3 files below 95%: bundle, playground and config.
- **The last gaps are closed (f90f462).** New unit tests cover:
  - bundle: no-app, too large, and an upload with no credentials.
  - `playground.json` errors.
  - `gpubox.toml` and `config.toml` refusals.
  - A new $0 AWS test checks that an upload refused by S3 is class `ship`.
- **Gate result:** the full run's data combined with the new tests' data passes, at 97.82% lines, 100% functions and 0 of 46 files below 95%.
  - A fresh full `make coverage` is running now, with the AWS suite in parallel, to confirm it on the current code and to exercise the parallel run and its cleanup sweep.
- **Landed on main** (f930b87):
  - `GPUBOX_AWS_*` settings, with your own profile, account and region in `.env`.
  - the parallel real-AWS run (`GPUBOX_AWS_WORKERS=6`, `aws_exclusive` tests run alone, an always-run verify sweep).
  - SSO profiles working in CLI children through `aws configure export-credentials`.
  - the apply-signal deadlock fix.
- **Lines no real test reaches on demand stay recorded** in `.scratch/archive/coverage-95/`: the GPU placement retry, the 35-minute IC deadline, and a preflight race.

## 2026-10-13 (integration tests: your AWS profile, account and region in .env)
- **Any contributor can run the integration tests** (the human asked for a setup that is easy for everyone, and for the user to control the AWS profile, the account and the region). `.env` names your own AWS profile, made any way you like, plus the account and region. `docs/verification.md` opens with a three-step "Running the integration tests".
- **Where the profiles live:** the standard AWS SDK chain, nothing generated. `tests/testenv.py` `aws_config()` is `GPUBOX_AWS_CONFIG_FILE`, else `AWS_CONFIG_FILE`, else the real home's `~/.aws/config`, and `aws_credentials_file()` is the same for credentials. A relative path is from the main checkout. To keep test profiles out of `~/.aws/config` (the human's requirement), name any file, such as `.integration/aws-config`. Nothing writes to `~/.aws`. `GPUBOX_TEST_AWS_CONFIG` and the hand-kept-file default are gone.
- **The harness, the spikes and the reaper** give both files to botocore, and the CLI children get them as `AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE`. The harness still copies the config and runs each `credential_process` under the real HOME.
- **Clear skips:** a profile that isn't in your AWS files skips the AWS suite with "profile '<name>' isn't in <path>; create it (any method, e.g. `aws configure sso`) or set GPUBOX_AWS_CONFIG_FILE in .env". The read-only profile is optional for T2.
- **AWS settings renamed to `GPUBOX_AWS_*`** (the human asked for the GPUBOX_AWS prefix, because more platforms may come later), with no aliases. `GPUBOX_TEST_PROTECTED_NAMESPACES` became `GPUBOX_AWS_EKS_PROTECTED_NAMESPACES`. `GPUBOX_TEST_PROTECTED_K3D`, `GPUBOX_TEST_LOCAL`, `GPUBOX_T2` and `GPUBOX_SPIKE` stay. The account-info guard checks both prefixes.
- **Next:** rename the keys in every checkout's `.env`.

## 2026-10-13 (integration-test files in the repo; ui on port 8000)
- **Integration-test files moved into the repo,** per the human: the local config belongs in the repo, ignored by default and never committed, and ~/.gpubox* must go.
  - The test-only AWS config and the T2/spike lock files now live in `<main checkout>/.integration/`, which is git-ignored. `tests/testenv.local_dir()` finds that folder through git's common dir, so every worktree shares it.
  - `.env` no longer names the config file.
  - `~/.gpubox-test`, `~/.gpubox-spike-locks` and `~/.gpubox-spike.lock` were removed.
  - A unit test now fails if test code builds a `~/.gpubox*` path.
  - The product's own state stays in `~/.gpubox` (the human agreed).
- **`gpubox ui` defaults to 127.0.0.1:8000** (the human asked for port 8000 as the default). `--port 0` still picks a free port. A busy port gives `port-in-use`, and its fix names `--port`.
  - Note for M4: the EKS port-forward of Ray Serve's 8000 must use another local port.
- **Carried to P6:** the box policy should deny `.integration/` the way it denies `.env`. Its aws-config holds credential_process commands, not keys.

## 2026-10-13 (tests split into unit and integration)
- **Unit and integration are separate suites** (human, 2026-10-13). `tests/local` moved to `tests/integration/local`, `tests/aws` to `tests/integration/aws`, and every `network` test to `tests/integration/hub` (`test_detect_hub.py`, and the Hub tests of `test_sagemaker_preflight.py` and `test_cli_core.py`). `tests/conftest.py` marks `unit` and `integration` by path. New targets: `make test-unit`, `test-local`, `test-hub` (= `test-network`), `test-integration` and `test-tooling`. `make test` runs unit and local as two coverage runs and gates them combined with `fail_under`. `make coverage` prints unit, integration and combined lines before the 95% gate.

## 2026-10-13 (coverage to 95%)
- **The human's floor:** everything above 95%, for file, line and function coverage. The AWS-account tests are integration tests, kept apart from unit tests, and the gate runs on unit and integration combined (the human's choice).
- **Gate:** `make covgate`, and `make coverage` across all four suites (15c96da). The split into `tests/unit` and `tests/integration/{local,hub,aws}` landed in c5790df. A runtime guard keeps unit tests off the network.
- **Baseline across all four suites:** 93.65% lines and 98.37% functions, with 12 of 46 files below 95%. The real-AWS part took 73 minutes, and every endpoint was torn down.
- **Gap tests (1b89d0f):** five agents wrote real tests for the gaps, one module group each, and a second agent reviewed each group and fixed what it found: asserts that couldn't fail, a coverage-only test.
  - Offline (unit plus local) now stands at 84.2% lines and 92.7% functions. The offline gate rose to 81.
  - The new AWS tests are running one at a time. One redeploy test costs about $0.10.
- **Bugs the coverage work found** (a fix round is running, test-first):
  - the Hub client's transport errors escape `detect/hub.py`'s retry, because huggingface_hub uses `httpx2`.
  - model IDs that the Hub rejects get through and become internal errors.
  - a malformed AWS config file becomes an internal error with a traceback.
  - `gpubox ui --port` on a privileged port becomes an internal error.
  - missing credentials get a "check your network" hint.
  - a stale "lands in M1a part B" message.
- **Lines no test can reach on demand,** recorded in `.scratch/archive/coverage-95/`: a GPU placement retry, the 35-minute inference-component deadline, an inference component that fails before its log stream exists, and one race in preflight.
- **Fixed earlier today (21c237b):** `gpubox ui` printed its link before the server was listening, so a fast first connection was refused.

## 2026-10-13 (P6 execution, Tasks 0–2)
- **P6 runs on branch `p6-consent`** (worktree `.worktrees/p6`), with subagent-driven development: one builder per task and a review after each.
- **Task 0, the billable spikes S4/S5/S8:** passed for about $0.23 (dd38415). Wake defaults to `start`, the warm window is on and the explicit-ARN session policy is enabled.
- **Task 1, the box layout, srt policy and env filter:** committed (1fc8cd2). Its review found 2 important gaps:
  - a project folder inside `~/.gpubox` or inside an install was accepted.
  - read carve-outs went unchecked.
  These, plus 5 hardening minors, are now in fix round 1.
- **Task 2, the terminal-safe escaper and no-follow safe reads:** committed (cc3cb93). These are the broker's reads of files the agent can write. Symlinks are refused at every path component and a file swapped between check and open is caught. FIFOs, devices, oversize files and hostile names are refused with named causes, and the depth cap is 64. Paths outside the box roots are allowed. A path that aliases into a box root is refused, and the fix names its real path. Tests: 589 pass, coverage 78.8%. Review running.
- **Next:** the Task 2 review fixes, Task 1's re-review, then Tasks 3–24.

## 2026-10-12 (late night, perf spikes)
- **Performance spikes PS1–PS4, PS8 and PS9:** CPU passed, for about $4.96 of the $6 cap. The GPU half is blocked by g6 capacity (three InsufficientInstanceCapacity failures, no instance billed). Merged in ac7fc00. The results are in `spikes/2026-10-12-perf-spikes-results.md` and perf design 8.1.
  - **New GLiNER2 defaults:** 2 threads, no batching, no offload, at 6.95 rps vs 4.98.
  - **Wake:** an explicit warm wake takes 63–65 s once the bundle and weights share one S3 prefix with `DataCacheConfig`, against 234 s today. This is an M1b render change that also moves the leases. (M1b's T2s measured 200-205 s for that start on a kept instance, 6 runs on 2026-10-17. PS1's 63 s is an open question, Task 20. Spike K2 then dropped the cache, 2026-10-18.)
  - **Alarm:** the 10 s alarm detects in 37–54 s.
  - **Scaling and windows:** `auto` with 2 copies works with no overshoot, and scheduled warm windows work.
  - **Stale-alarm hazard:** recorded, with its mitigation.
  - **Guard:** it now ignores decimal fractions in measured evidence.
  - **Incidents in the spike session:**
    - Two local `serve run` checks briefly bound Ray Serve to 0.0.0.0:8000 on the desktop's internal network (about 50 s and 40 s). Nothing was public, but the next spike brief says "bind 127.0.0.1 only".
    - SageMaker refused three DeleteEndpoint calls on its own endpoints while they were still updating. Nothing was lost.
- **Next:** the P6 plan, now in review. The M1b plan with these defaults. A GPU rerun when capacity allows.

## 2026-10-12 (late night, minors batch 1)
- **12 deferred minors from Part B's reviews fixed** (4135ac1, test-first, offline). Fixes:
  - a model ID with a trailing newline is refused.
  - Python snippets survive lone surrogates.
  - deep JSON no longer breaks the invoke page or `check_body`.
  - `down`'s AccessDenied-at-deadline fix says "run `gpubox down` again".
  - SIGTERM+SIGHUP together keep the billing note.
  - `gpubox ui --port <busy>` is a classified `port-in-use` error.
  - the no-TTY refusal says what's checked.
  - `init`'s next-step commands work from the parent directory.
  - `plan` lists the files the bundle excluded, such as `id_utils.py` (build junk is not listed).
  - weight selection is case-insensitive.
  - verification.md's T0 command matches `make test`.
  - **Tests:** T0 495 passed, coverage 76.92%.
  - **Still open:** `stop` and `start` hitting AccessDenied still say "deploy again". A browser's `JSON.parse` may refuse very deep input before `pretty()` runs.

## 2026-10-12 (late night, P6 spikes and the account-info rule)
- **The human's rule:** use https://pypi.org/project/python-dotenv/, and commit no credentials and no account information:
  - Test config now comes from a git-ignored `.env`, loaded with python-dotenv (33c1d95). `.env.example` is committed.
  - 63 files now use placeholders.
  - A guard in `make lint` refuses account IDs, `.env` values and home paths.
  - One slip: an in-progress plan file was committed by mistake and amended out at once (cba69d3, local only).
  - Old history: the human chose to decide later.
- **P6 spikes S1 (Linux), S6 and S7 passed for $0** (merged 9d0e55d):
  - srt 0.0.79 boxes Claude Code and Codex, and passes 80 of 80 box-contract probes, each with an unboxed positive control.
  - The agent role's guard Deny holds against a `*:*` policy.
  - The operator's `aws:PrincipalArn` trust Deny refuses a role that is in both lists.
  - `sagemaker:InstanceTypes` is evaluated on IC-style configs.
  - Design corrections are in P6 doc section 11.1.
- **Next:** the P6 plan, which folds these corrections in, then execute. S4, S5 and S8 run after the performance spikes finish. S1's sign-in check is waiting for the human.

## 2026-10-12 (late night, merges)
- **Merged into main** (the human asked to merge m1a-part-b locally, then remove the worktree and branch, and to merge both spike branches after Part B, with the reaper conflict resolved):
  - `m1a-part-b` → 2c3ba27. M1a is complete on main.
  - `ft-spikes` → 4ae81b8.
  - `ds-spikes` → ed1904f.
  - The reaper conflicts were resolved by keeping all three sets of behavior: Part B's lease and lock handling, ft's training jobs, trial components and spike stack, and ds's test ECR repos. The two doc conflicts kept main's newer copies.
  - **On main:** lint is clean, and T0 gives 467 passed and 2 skipped (the local docker spikes).
  - **Cleanup:** the merged worktrees and branches are removed. The spike briefs and reports are archived in `.scratch/archive/` (git-ignored).
- **Human decisions recorded** in product-decisions:
  - the performance design is accepted with all its recommended answers.
  - one runtime role in M1b, with the residual documented.
  - P6 design (a) is adopted with all its recommended answers (15 questions). The human installs the Linux sandbox packages, and the Linux P6 spikes run once they're there.
- **Running:** performance spikes PS1–PS4 and PS8–PS9 (branch `perf-spikes`, cap $6).
- **Next:** write the P6 implementation plan, then the M1b plan (own code first, deployment spec v2, performance presets), then fold in the perf spike results.

## 2026-10-12 (late night, final review)
- **M1a Part B: whole-branch review and fix pass done, ready to merge** (branch `m1a-part-b`, 3220132..3bd7904).
  - **Review (multi-agent workflows workflow, 22 agents):** 5 dimensions (teardown and billing, deploy correctness, security, CLI contract, tests), with one skeptic per serious finding. Result: 0 Critical. 8 unique Importants, all confirmed. 3 minors re-graded up by effect.
  - **Fixed (50ca7e2, with tests):**
    - per-deployment leases on shared weights and bundles, so a concurrent `down` no longer deletes a blob another deployment is staging or reusing (this replaces open question 16's "accepted by design").
    - `status` no longer reads `creating` forever after a refused create, and reports `deploying`/`updating` while an apply holds the lock.
    - Ctrl-C, SIGHUP and SIGTERM mid-apply now end with one terminal event that says the endpoint still bills, and `events --follow` ends on a dead apply.
    - a deploy from a different AWS account is refused, and ledgers rotate after a complete `down`.
    - the tab `gpubox ui` opens no longer gets a 403.
    - operator reads are scoped to gpubox's own models, ICs and log groups (bootstrap 0.7-draft).
    - the GLiNER2 `threshold` now reaches the model.
    - the test reaper refuses while another session holds the stack lock.
    - T0 can't reach AWS through container or web-identity credentials.
    - a symlinked `app/` root or a hard-linked file is refused (found by the P6 design).
    - README, SKILL.md and the fix texts now match the code.
  - **Scoped re-review:** 11 of 12 addressed, plus 1 regression (a `--since` follow could end on an older plan's same-millisecond `superseded` line), fixed in 3bd7904.
  - **Tests:** T0 465 passed (coverage 76.47%, gate 76). T1 18. T2 17 passed in 83 min (about $0.55 over the pass's three runs). The account is clean, and the `gpubox` stack was updated in place to 0.7-draft.
  - **Record:** every ruling (38) and deferred minor is in `plans/2026-10-11-m1a-part-b-rulings.md`.
- **Also landed today on main (docs):**
  - fine-tuning spikes S0–S3 passed for about $0.14 (branch `ft-spikes`, `research/2026-10-12-finetuning-options.md` section 5.1).
  - deployment-spec spikes A–D passed for about $0.11 (branch `ds-spikes`), with corrections: an isolated IC still gets runtime credentials, the 6 MiB limit isn't enforced, and other DLCs need ECR reads (`research/2026-10-12-deployment-spec.md` 9.1, question 14).
  - the performance and scaling design (`research/2026-10-12-performance-and-scaling.md`, with an ml-review pass).
  - the aws-ai-ml lessons.
  - the P6 consent design with an independent review folded in (`research/2026-10-12-p6-consent-design.md`).
  All of them await the human's answers.
- **Next:** the human's merge decision for `m1a-part-b` → `main`. Then the spike branches merge, M1b planning (deployment spec v2, performance presets) and P6, per the human's answers.

## 2026-10-12 (night)
- **M1a Part B done on branch `m1a-part-b`** (commits e2671fa..ee1b4af, plus Task 16's commit). Task 16 wrote the `gpubox-deploy` skill, brought the docs up to the code, and ran T2 end to end.
  - **Tests:** T0 414 passed (coverage 76.07%, gate 76). T1 18 passed (real Hub). T2 15 passed in 74 min, about $0.23 (receipt upper bounds, CPU only). The 3 offline harness tests run in T0.
  - **Measured on ml.c6i.xlarge (T2, 2026-10-12):** deploy to `ready` in 359 to 422 s (endpoint 139 to 185 s, container start 190 to 205 s, smoke 1.3 s), and a resumed deploy in 226 s. `stop` took 172 to 188 s (about 3 min) and `start` 220 s (3.7 min) (Task 10's runs: about 2.9 and 3.7 min). The alarm-driven wake took about 7 min from the raw call (the alarm fired after 3.5 min, and a copy served about 3.8 min later) with the instance still up (Task 10: 6.5 to 7 min). `down` 3.1 to 3.4 min (the IC and endpoint deletes are most of it), and 45 s endpoint-first with the new IC still Creating. The exit check through the CLI, a pty and `gpubox ui` took 17 min.
  - **vLLM:** Part B's Task 15 is skipped (the human asked for all three gates applied). The skill sends LLMs to Bedrock where the model is there, else to Hugging Face or the user's EKS, and the human picks.
  - **Bootstrap 0.6-draft:** Task 8 Step 20's fallback wasn't needed (the operator's DeleteInferenceComponent is allowed under `ChangeOnlyOwnNamedTagged`). Step 24 kept no scaling action on `*`. A standalone TagResource is denied even with `gpubox:app`, so the scaling residual is a tagged RegisterScalableTarget only.
  - **`DataCacheConfig` didn't hold on CPU:** AWS refuses it next to `AdditionalModelDataSources`, so gpubox sets it only on Models without them, and no Ray template caches.
  - **Docs:** `skills/gpubox-deploy/SKILL.md`. The interfaces doc's sections 1 to 7 at the code. The design spec's sections 4 to 13 with Part B's rulings. `verification.md`'s T2 section with the cost of each test. The plans list.
  - **Account after the run:** the reaper (`--all-test`, read-only) found nothing, lineage included, and a read-only check (`<read-only test profile>`) found no `gpubox-*` endpoint, config, model, IC, scalable target, scaling policy, alarm or log group, and an empty bucket. The `gpubox` stack (0.6-draft) stays, per the keep-the-stack rule. The fine-tuning spike's resources and its `gpubox-ft-spike` stack weren't touched (that session removed its own).
- **Open questions for the human** (Part B rulings, written into the spec and the interfaces doc, and each runs as described until you say otherwise):
  1. `down` removes the wake path first and keeps target tracking until the IC is gone, with no max-copies-0 step (spec section 4, Teardown).
  2. `start` keeps min copies at 0 (max 1, then one copy) instead of min 1 and a later restore (spec section 4, Idle).
  3. MFA: read-only commands read as the source identity. `gpubox ui` refuses applies that could outlast one MFA session (GPU deploys and starts, by `APPLY_BUDGET_S`). The UI's invoke proxy is off under MFA until M2. Two budgets sit below a worst case and fail safe with `mfa-expired`: a `down` that meets a stuck IC, and a CPU `start` (20 min budget, 60 min deadline).
  4. Gated commands refuse `--profile`.
  5. The `start` deadline is 60 min, not 30, for a fresh g6 instance.
  6. `usage-unknown` counts the unreadable endpoints but doesn't name them in the CLI, because plan warnings reach the consent page.
  7. The scaling residual: a RegisterScalableTarget that sends gpubox's tags can still set a foreign SageMaker target's bounds, since IAM can't tell it from a create (spec 9.7, interfaces 7). A standalone TagResource is denied, so a foreign target can't be tagged into scope. Tag-scoping stops accidents, not deliberate requests, and persistent bounds reach further than `AutoScalingCallerCheck`'s copy-count change. Accept it next to `AutoScalingCallerCheck`, or find another guard.
  8. SageMaker's lineage Actions and Contexts (free, they copy the `gpubox:*` tags, and they outlive the endpoint): `down` reports them as one `sagemaker-lineage` warning. Should product `down` delete them? It would need `DeleteAction`, `DeleteContext` and `DeleteAssociation` in the operator role.
  9. The alarm-driven wake takes 6.5 to 7 min even with the instance up, against 41 s for an explicit copy update (M0 (g)). Should `gpubox invoke` or the UI proxy set copies to 1 themselves on a no-capacity answer (the operator role may already), as an M1b item?
  10. A failed smoke request still arms scale to zero, so a broken InService copy is released once idle (spec 4, step 8).
  11. `hash8` hashes the request without its name and tags, so a gpubox version bump doesn't rename Models (interfaces 5.7).
  12. The receipt's warnings are `{code, message}`, with a `count` on `sagemaker-lineage` (interfaces 2).
  13. A failure's class follows its cause where the phase's default would mislead: a denied call is `preflight`, a render bug `preflight`, an endpoint or IC failure by its FailureReason (interfaces 2, "Class by cause").
  14. The OpenAI-shaped `/api/d/<id>/v1/*` proxy waits for the LLM template (M1b at the earliest), and the market note's P4 proposes cutting it.
  15. Spec 9.3's fault case 4 (`down` after a tagged resource was deleted by hand) is deferred to M1b.
  16. ~~The shared-weights staging race is accepted by design.~~ Fixed in the final review with per-deployment leases (the late-night final-review entry).
  17. `bootstrap print`'s `[profile gpubox]` block, which the script panel's code uses, assumes the operator role directly: P6 reworks it.
  18. When to delete the test stack and the `weights/` cache (`reap --all-test --include-fixtures --apply --delete-stack`): at Part B's merge, or after the fine-tuning spikes, which share it.
- **Known gaps for the whole-branch review** (deferred minors a user can see):
  - Bundles silently drop files named `id_*` or `*credentials*` (`id_utils.py`), and the plan doesn't list what it excluded: fix before own code (M1b). The secret scan covers `hf_`, `AKIA`/`ASIA` and PEM keys only, and the env-var secret check matches substrings (`TOKENIZERS_PARALLELISM`).
  - The hero app answers an unstructured 500 to a body without `text` or `labels`.
  - `plan` treats an OutOfService or UpdateRollbackFailed endpoint as healthy, and recreates a Failed IC with the same Model silently.
  - `status` reads `creating` for good when CreateInferenceComponent was refused at once, and can read `failed` for a few seconds mid-apply.
  - A restart after partial staging re-uploads every file. Weight suffixes and skipped folders are matched case-sensitively.
  - The `template-unavailable` fix for `llm` still says "M1a if GPU quota allows" (`targets/sagemaker/images.py`), which Task 15's skip made stale. The repo's top-level `README.md` still describes the EC2-box design.
- **Next:** the whole-branch review of `m1a-part-b`, then the merge, the demo video and the P6 design (consent as a boundary without MFA).

## 2026-10-12 (evening)
- **Human answers to the market-fit review**, recorded in `product-decisions.md` (0893a64) and the spec's milestone table:
  - No outreach until the human checks the employer rules. Desk research and building only.
  - Backends stay flexible: SageMaker is the default for most tasks. LLMs go to Bedrock where available, else Hugging Face or the user's EKS.
  - "Apply all three gates": Part B Task 15 (vLLM) skipped for now. M1b template breadth waits for 8 interviews, and M1b is reordered around own code. M4 (EKS) waits for two design-partner asks.
  - P6 approved: after Part B's current tasks, design consent as a real boundary (the agent's profile can plan, observe and invoke only).
- **Fine-tuning requested** (the human wants to fine-tune models too, with something like unsloth, Bedrock or SageMaker fine-tuning). Research workflow running: SageMaker training jobs and managed fine-tuning, Bedrock customization and Custom Model Import, Unsloth and other trainers, and the agent fine-tuning landscape, each adversarially verified, then an options doc with a proposed design, spikes and questions.

- **Part B Task 10 (stop, start, status, logs) complete** (a4693f5, 08726dc). Real AWS: stop about 2.9 min to 0 copies (scaling capped first), start about 3.7 min with a smoke request, a refused start when scale to zero was disarmed, and a deploy on a stopped app that points to `gpubox start`. Stop and start plan from the deployed state, so an undeployed `gpubox.toml` edit can't reach them. `status` never says "serving" for a broken endpoint. The stop result says when the instance is released (about 12.7 min on CPU). Three T2 sessions, about $0.31. The account is clean, and the stack is kept.
- **Fine-tuning options researched** (`docs/research/2026-10-12-finetuning-options.md`, 4 lenses, each adversarially verified, plus an `/ml-review` pass, per the human's rule to use the /ml-review skill).
  - **Recommendation:** one `gpubox train` verb on SageMaker training jobs (AWS containers, vendored trainer deps, no network, IAM-capped runtime and instance). First use case: GLiNER2 LoRA on the user's own entity types on CPU spot, deployed into the hero template with a base-vs-tuned compare. Tuned LLMs are route-only (SageMaker serverless customization or Bedrock) until a serving path exists.
  - **ML review:** a CRITICAL split leak and a HIGH missing deploy gate. Both fixes are adopted: train/val/test with dedup and grouping, a machine-checked gate on strict entity F1 with a paired bootstrap, a size floor and a regression slice, synthetic-data provenance, and adapter switching under concurrency.
  - **Next:** the human reviews it (19 questions). Spikes S0–S3 cost under $1. Proposed M1c slot: after M1b's own-code work and P6.
- **Human answers to the fine-tuning review** (1de5d7f): accept the design and build M1c after M1b's own-code work and P6. Both vLLM on an IC and Bedrock Custom Model Import serve tuned LLMs, and the user picks. Run spikes S0–S3 now. Recorded in `product-decisions.md` and the spec's milestone table (new M1c row).
- **Fine-tuning spikes S0–S3 started** on branch `ft-spikes` (a separate worktree, so Part B's implementer isn't disturbed). S0 reads training quotas, S1 runs an isolated CPU spot job with vendored deps, S2 checks the draft IAM bounds, and S3 runs GLiNER2 LoRA end to end following the ML review. Cap $3. The draft IAM lives in a separate `gpubox-ft-spike` stack, deleted at the end.

- **Part B Task 11 (CLI wiring) complete** (94ed533, 29a8879).
  - **Commands:** `deploy`, `invoke`, `status`, `logs`, `stop`, `start`, `down` and `bootstrap print/status` all run through one gated path: resolve, lock, plan, consent, MFA, apply.
  - **Review fixes:**
    - `bootstrap print` resolves the full role ARN for IAM Identity Center (SSO) callers. Before, the trust principal was invalid.
    - Ctrl-C at any step ends the event stream, and gives a `--json` result.
    - `invoke` works from the deployed state and refuses locally when nothing is deployed.
    - The terminal-event helpers moved to `gpubox/terminal.py`, for the UI.
  - **Tests:** 368 offline tests. The coverage gate rose to 74%.
- **Part B Task 12 (`gpubox ui` invoke page) complete** (f59ba77, d69e0fd). Following the human's rescope, it's one generic page for any deployment:
  - a request editor sent through the private SigV4 proxy, and the raw response.
  - a script panel with copy-paste boto3, AWS CLI and SageMaker SDK v3 invoke code (`gpubox/snippets.py`, target-agnostic, with Bedrock as an extension point).
  - the consent page's MFA field.

  Its review found the security surface clean (the guard on every route, text-only rendering, shell-quoted snippets, scrubbed errors) and one real bug, now fixed: the JSON formatter was quadratic. A 1.8 MB reply froze the tab for 49 s, and now 6 MB takes under 0.5 s. 412 T0 tests, coverage gate 76%.
- **Task 13 (the end-to-end real-AWS M1a exit check) started.** It also runs the generated boto3 and AWS CLI snippets against the live endpoint.
- **Deployment-spec design landed** (`docs/research/2026-10-12-deployment-spec.md`, 3 verified research lenses, a design pass and a critic pass that fixed 13 high and medium issues).
  - **The finding:** every hosted product reduces to six things: weights, a runtime (an engine or your own image), code with deps, hardware, scaling, and env. gpubox lacks the runtime choice, code entry, deps and env.
  - **The proposal:**
    - `gpubox.toml` v2: `engine` or `image` pinned to a digest, `model_files` globs (for GGUF and ONNX), an optional `[code]` table, plain `[env]`, `network`, `startup_timeout` and `[invoke]`.
    - One command per start mode: `init <model>` (no preset → the blank skeleton), `init --blank`, and `init --image <ecr-uri>`.
    - Deps vendored on the user's machine (no billed stager job). No image builds in M1b (CodeBuild later, opt-in). No secrets in containers. Generic invocation.
    - SageMaker's container contract has no port or command fields, so own images must serve `/ping` and `/invocations` on 8080.
  - **Waiting on the human:** 13 questions (the key ones are in the marker).

- **Human direction on scope** (recorded in `product-decisions.md`, 9421bbe):
  - gpubox hosts any model, and the UI lets a user build a simple script to invoke it. Nothing too specific gets built.
  - gpubox is close to Hugging Face Spaces, Inference Endpoints and SageMaker. It stays simple, and a user names the container, the dependencies and the rest.
  - **Effect on Task 12:** it now builds one generic invoke page for any deployment: a request editor through the SigV4 proxy, the raw response, and a script panel that generates boto3, AWS CLI and SageMaker SDK code from a new target-agnostic `snippets` module. There's no NER-specific view. Spec 6 is relaxed for the script panel only: it may show the endpoint and IC names and the region, but still no ARNs, account IDs or credentials.
  - **New design study:** a workflow is designing the deployment spec (`gpubox.toml` v2: container or engine, custom image, dependencies, system packages, hardware, scaling, env and secrets). It draws on HF Spaces and Inference Endpoints, SageMaker, Truss, Cog and BentoML. Three research lenses, each adversarially verified, then a design and a critic pass. It feeds M1b's own-code block.



## 2026-10-12 (later)
- **Market fit re-tested** for the current shape (the human asked for market fit instead of a launch, and offered to review). Workflow: 4 research lenses (competitors, demand and ICP, willingness to pay, distribution and risk), each adversarially verified (2 refuted and 32 weakened claims corrected), then a synthesis: `docs/research/2026-10-12-gpubox-market-fit.md`.
  - **Verdict:** weak fit as a general "agent deploys an HF model to SageMaker" tool. HF's free skills already do inference-component scale to zero, plan-then-approve and teardown, and every SageMaker endpoint is private anyway. Plausible fit as a narrow wedge: non-LLM, non-transformers and own-code models, often GPU or over 6 GB, that must run in the user's own account. Biggest risk: nobody seen asking for the job yet.
  - **Proposals (for the human):** finish Part B Tasks 10–13 and 16, and make Task 15 (vLLM) optional. Gate M1b template breadth on 8 interviews and reorder it around own code + network isolation. Add an honest "do you need an endpoint?" step in `plan`. Make consent a real boundary without MFA (agent profile can't apply). Route LLMs to HF/AWS/Bedrock. Gate EKS on two design-partner asks.
  - **Waiting on the human:** the employer outside-activity question before any outreach, the wedge/ICP choice, and the build-plan gates. Part B continues meanwhile (P1).
- **pmtui launch research removed** from `research/` (the human had launched already, and asked to keep the market details and the good research). The market parts stay in `research/agent-supervisor-market.md`.
- **Task 10 (stop, start, status, logs)** committed on the branch (a4693f5). The review found two real issues: stop/start planned from gpubox.toml instead of the deployed state, and status could say "serving" for a non-serving endpoint. The fix round is running. Found: the alarm-driven wake took 6.5–7 min with the instance warm vs 41 s for an explicit copy update — a candidate for `invoke`/ui to set copies itself (M1b, human's call).

## 2026-10-12
- **Part B Task 8 (deploy flow) complete** on branch `m1a-part-b` (commits c011bc1, d7e4ffc). A real GLiNER2 deploy runs end to end as the `gpubox` operator role on the kept test stack (0.6-draft). Real-AWS sessions passed (6 tests, then 2 after fixes), about $0.17 in all, CPU only. A read-only check verified the account clean after each.
  - **What AWS taught us:** `DataCacheConfig` is refused on an IC whose Model has `AdditionalModelDataSources`, so gpubox renders it only on Models without them (no Ray template gets it). A standalone `TagResource` has no service-namespace key and is denied, so the scaling residual is `RegisterScalableTarget` only (spec 9.7 and interfaces 7 get reworded in Task 16).
  - **Review (opus) fixes, 9 items:** a failed deploy over a live endpoint says it still bills from the first phase. A kept-stack update waits until no other test session uses the stack. An invalid create-ic request is a `preflight` bug, not `capacity`. Log tails are scrubbed of names, ARNs and accounts. Operator-role failures name the role step. A per-attempt IC deadline across GPU placement retries. `make_plan` keeps the `app-dir-moved` check.
- **Human requests:** pytest in parallel like the maintainer's production setup (xdist `-n auto` with the 80%-of-CPUs hook, pytest-cov with a no-regression gate, `xfail_strict`, and no moto or pytest-mock). Folded into task DK with ruff and pyrefly. DK is running now (format-only commit first, then lint-clean and the parallel-safety audit). Real-AWS tests stay serial.
- **Dev kit (DK) complete** on the branch (bebc68b config, 3b00b65 `ruff format` only, d6ed9d2 lint-clean, ad88700 review fixes). `make lint` (ruff format --check, ruff check, pyrefly) is clean. `make test` runs the 265 T0 tests in parallel in about 5.5 s with a 73% coverage gate (no regression, and 90% is the target). T1/T2 stay serial. The review caught one regression from ruff's unsafe PLR6201 fix: a malformed `gpubox.toml` value became an internal error instead of `bad-config`. It is fixed with tests, every such site is audited, and `docs/development.md` now warns about it.
  - **Pre-commit hook not enabled:** `make hooks` sets a repo-local `core.hooksPath`, which would override the human's global `~/.gitconfig` hooks path (`~/.codex/git-hooks`). Reverted. The controller runs `make lint` before each commit instead, until the human picks how to combine them.
- **Part B Task 9 (`down`, receipt) complete** (3ce240d, 3f0beba). Real AWS: a deploy SIGKILLed after CreateEndpoint resumes from the ledger and serves. A redeploy SIGKILLed while its IC is Creating is torn down endpoint-first (CloudTrail: DeleteEndpoint was the first delete), and both Models are removed. A second `down` deletes nothing and keeps the first receipt. Two full T2 sessions, about $0.13. The account is clean, the stack is kept, and the bucket is empty.
  - **Found on AWS:** SageMaker creates free lineage Actions/Contexts per endpoint and IC, copies the `gpubox:*` tags onto them, and keeps them after the endpoint is gone. v1 `down` reports them as one `sagemaker-lineage` warning. The test reaper deletes `test-*` ones (40 old ones removed). Whether product `down` deletes them (two more operator permissions) is an open question for the human (Task 16).
  - **Review fixes:** the receipt's upper bound opens at the endpoint's first `intent`, because a kill right after CreateEndpoint could have shown $0. `down` always plans from the ledger, so a malformed or re-inited `gpubox.toml` can't block it. A failed `down` marks the deployment `down-incomplete`. Teardown re-checks right after each delete (about 30 s less billing per `down`).
- **Next:** Task 10 (stop, start, status, logs) is running. Then Tasks 11–13, 15 (AL2023 vLLM), 16, then the whole-branch review.

## 2026-10-11
- **Human rules, 2026-10-11 evening:**
  - **Dev kit:** ruff and pyrefly, like the maintainer's production setup. Queued as task DK on the Part B branch, right after Task 8, then a lint gate for every later task.
  - **Keep the `gpubox` stack between test sessions,** and clean it up when testing ends. The `aws_stack` fixture change is folded into Task 8. working-rules, testing, design 9.3 and memory are updated.
- **Spike (j) passed: AL2023 vLLM v2.6 on a GPU IC in <test-account>** (`docs/spikes/m0/j.json`).
  - **Results:** IC 381 s on gpu-4-1. `/ping` is honest, with the first OK 0.5 s after InService. Chat and completions work with no `route=`. Streaming works on an IC (67 SSE chunks, first in 0.56 s).
  - **GPU idle tail and wake:** 12.7 min to 0 copies and 25.4 min to 0 instances. A 400 at zero copies. The **GPU wake from zero instances is 14.7 min**, not the estimated 9 min.
  - **Clean:** leftovers `[]`, and a check verified the account empty.
  - **Decision:** per the human's rule, the LLM template moves to AL2023 vLLM, recorded in product-decisions. Part B's Task 15 switches to it (ledgered ruling).
- **Human decisions:** "Subagent-driven (Recommended)" for Part B, and the scope adds "AL2023 vLLM spike (Rec.), Vendor Ray deps (Rec.)". Recorded in `product-decisions.md`. Next: run the AL2023 spike in <test-account> (spike (j)), and start Part B execution on branch `m1a-part-b`.
- **Part B plan updated** (edit, adversarial verify and fix workflow):
  - Research corrections: no `route=` on vLLM chat, `HF_ENABLE_LMCACHE=0`, per-engine AMIs, Ray `-v1.5.0` tags, `RAY_prestart_worker_first_driver=0`, `DataCacheConfig` proven in T2, and quota wording.
  - Task 14 done by spike (i).
  - The bootstrap `Scaling` statement is tag-scoped in 0.6-draft, proven by a $0 IAM-simulator T2 test plus the real operator deploy. `TagResource` stays under a `RequestTag` condition, because AWS authorizes a tagged RegisterScalableTarget as two actions. The protection is against accidents, not deliberate tagging.
  - Five costly minors fixed: newest log lines, try/finally reap in the refusal tests, endpoint-first teardown for an IC stuck in Updating, wait for gone before an IC name is reused, and the per-test reaper keeps `weights/`.
  - **Next:** the human reviews the plan, picks the execution method, and decides the pending scope adds.
- **Spec updated from the hosting research and M0 (c), (e) and (i)** (3-agent fold, adversarial verify and fix). The scope additions are held for the human under "Pending human decision" in `product-decisions.md`.
  - **Applied:** the `route=` rule, `HF_ENABLE_LMCACHE=0`, per-image AMIs (cu130 on gpu-4-1 only, CUDA 12 on gpu-3-1), the TEI guard and env pins, and multi-label classifiers on Ray. Also: staging excludes `onnx/`, `openvino/` and a root `model.onnx`, Ray `-v1.5.0` recorded next to the same digests, `DataCacheConfig`, the per-region image-account map, bump-script rules, and quota wording. Also: InstancePools as the GPU-capacity direction (spike first), a 27 min-aware endpoint deadline row, and the single test account. The keeps and the cuts are recorded.
  - **Deferred minors** (for Part B's Task 16 or M1b):
    - the event contract has no progress status or detail keys for long waits.
    - `gpubox invoke --route` on vLLM templates is unspecified.
    - the TEI guard's "send anything else to Ray CPU" has no SageMaker Ray embedder or cross-encoder app yet.
  - **Part B plan** committed at e1bedb5 (16 tasks, 3-lens review, 17 important findings applied). An update workflow is folding in the research corrections, Task 14 (done by spike (i)), tag-scoping of the bootstrap `Scaling` statement, and 5 costly minors.
- **Spike (i) passed, and the SageMaker hosting research landed.**
  - **(i), Ray Serve across 2 instances, in <test-account>:** going from 1 copy to 2 added a second instance, with both copies InService in 372 s. The two containers shared 48 concurrent requests (32 and 16). Leftovers `[]`, the session fixture deleted the stack, and a check verified the account empty. So on SageMaker Ray scales as one-node copies and instances, never as one cluster, as the human decided.
  - **Research** (`docs/research/2026-10-11-sagemaker-hosting-options.md`, 9 agents with adversarial verification, human ask):
    - Images: HF vLLM now, then AWS's AL2023 vLLM after a spike. tei-cpu behind a mandatory guard. Ray `-v1.5.0` for NER, GLiNER2, diffusion and own code. A new WhisperX DLC for speech-to-text.
    - Corrections: the HF vLLM image ignores `route=`. Set `HF_ENABLE_LMCACHE=0` on g6.xlarge. Per-image AMIs. InstancePools for GPU capacity.
    - ECR check: all four new tags exist, and M0's Ray digests are exactly v1.5.0.
  - **Next:** fold the technical corrections into the spec once the Part B plan workflow lands. Then ask the human about the scope adds.
- **All AWS tests moved to <test-account>** (the human asked for GPU work in <test-account>, then for every test to move there).
  - **Harness:** `sm.py` and the reaper pin <test-account> (`<admin test profile>` profiles). The `aws_stack` session fixture creates the `gpubox` stack when the first session starts. The last session out reaps everything, including `weights/`, then deletes the stack and verifies. A shared and an exclusive file lock keep a parallel session's stack from being deleted under it. `reap --delete-stack` refuses outside the test account, and refuses if the bucket isn't empty. `gpu_quota_ok` is now a live, read-only check.
  - **Proof:** (c) vLLM passed again in the fresh account, which also exercised a from-scratch bootstrap: IC 397 s, invoke 200. Afterwards the stack, roles, bucket, endpoints, models, ICs, alarms and log groups were all gone. `test_pin` + `test_bootstrap` passed through the new fixture (6 passed, stack created then deleted). T0 159 passed.
  - **Old account cleaned:** in <retired-account>, the 5.2 GB `weights/` cache, the `gpubox` stack, the bucket and both roles were deleted and verified gone. Its GPU evidence is kept as `docs/spikes/m0/*-acct-sm.json`.
- **M0 complete: (c) and (e) passed on the GPU** with the 1 core + 512 MB sizing rule and placement retry (`docs/spikes/2026-10-11-m0-results.md`).
  - **(c):** vLLM Qwen3-0.6B ran on `al2023-ami-sagemaker-inference-gpu-4-1`. The IC placed first try, InService in 397 s, invoke 200.
  - **(e):** SD 1.5 ran on the Ray CUDA DLC with `al2-…-gpu-3-1`. The IC took 198 s, and the invoke returned a 517 KB PNG. The GPU endpoint itself took 27 min (g6 capacity), so deploy waits must be long and report progress.
  - **Clean:** leftovers `[]` on both, and the reaper `--all-test` found nothing.
  - **Human decision:** on SageMaker the Ray image is only a single-node app server for custom Python models. SageMaker scales by adding copies and instances. Multi-node Ray stays on EKS.
  - **Next:**
    - Part B gets a two-instance CPU scaling test.
    - The human asked for a survey of the best way to host each model class on SageMaker, covering all AWS DLCs. A research workflow is writing `docs/research/2026-10-11-sagemaker-hosting-options.md`.
- **M1a Part A done** (native execution, human-chosen. Branch `m1a-part-a`, commits 629c8fd..HEAD).
  - **Built:** the package and CLI (every command, with `init`, `plan`, `ls`, `events` and `ui` wired, gated commands never guess, and no `--yes`). Also config files, IDs and names, the event contract and `--json` schemas, the write-ahead ledger, the plan hash and Target protocol. Also the consent hand-off (pending plans, expiry, supersede, TTY prompt, apply lock), Hub detection, and the `gpubox ui` loopback security shell with its consent endpoint.
  - **Tests:** T0 143 passed (`pytest -m "not aws and not network"`, including real subprocess, pty and uvicorn tests). T1 16 passed (real Hub, pinned shas).
  - **Rulings:**
    - The allowlist is c6i, then c7i, then g6, per M0 step 0.
    - typer 0.27 vendors its own Click, so the CLI uses an injected `typer.Context` and Typer's exception types instead of `import click`.
    - One test asserts on `.fix`, not on the message.
- **M0 underway (the human approved the spec, and asked for the M0 + M1a plan and the start of the M0 spike).**
  - **Plans:**
    - M0 plan is `docs/plans/2026-10-11-m0-sagemaker-spike.md`, executed natively.
    - M1a Part A (the core that doesn't depend on M0) is being drafted to `docs/plans/2026-10-11-m1a-part-a-core.md`. Part B (the SageMaker target) follows the M0 results.
  - **Done:**
    - The harness, with test-only `credential_process` profiles in `~/.gpubox-test/aws-config`. Writing `~/.aws/config` was declined, so it's untouched.
    - Step 0 quotas.
    - The bootstrap stack.
    - The reaper (tags plus a name sweep, ordered deletes, verify).
    - DLC images pinned by digest.
    - The GLiNER2 Ray app, smoke-tested locally on Ray 2.59, py3.13, torch 2.10 and transformers 5.19, which match the DLC.
  - **Step 0:** ml.c7i.xlarge endpoint quota is 0 and ml.c6i.xlarge is 8. AWS's default for every type is 0. So the spike uses ml.c6i.xlarge, and the allowlist becomes c6i then c7i, picked by available quota. ml.g6.xlarge quota is 1.
  - **Human simplifications:**
    - No budget or email: "aws should already have alerting, it is redundant". The budget I'd created was deleted.
    - One CloudFormation stack `gpubox` with one `gpubox` role, covering deploy, observe, image pull, S3 and logs ("can just be 1", "avoid multiple cloudformation"). The old two stacks and five roles were deleted. Spec, interfaces, decisions and part 2 were updated.
  - **Running in parallel on AWS:** (b) scale to zero, (a) Ray DLC + GLiNER2, (f) stuck IC, (g) model swap, then (c) vLLM AMI followed by (e) SD 1.5 on the one g6 slot. (d) and (h) wait for (a).
- **Spec reviewed twice (multi-agent workflows):** pass 1 had 6 lenses, 38 agents and 31 confirmed fixes. Pass 2 covered consistency and implementability, with 15 confirmed fixes and a new `docs/specs/2026-10-11-gpubox-interfaces.md`. Milestones are now M0 spike, M1a hero slice, M1b rest of the alpha, M2 UI and providers, M3 skills and alpha launch, M4 EKS. Human answers recorded in working-rules (credential profiles, Budgets alert, fixtures, EKS spot GPU). **Waiting on the human's spec review** before writing-plans.
- **Spec drafted:** `docs/specs/2026-10-11-gpubox-design.md` (sections 1-13: UX, architecture, lifecycle, templates, UI, security, errors, real-system testing, skills, layout, milestones M0-M4, risks). A spec-review workflow is running (6 lenses, skeptic verification, then fixes).
- **Docs restructure (human):** the brief is now a short generic goal. Rules moved to `docs/working-rules.md` and the current product shape to `docs/product-decisions.md`, and `docs/README.md` indexes everything. The human told me to continue at the stuck marker, so I'm writing the full design spec.
- **EKS amd64 capacity:** answered read-only. The CPU NodePools allow both amd64 and arm64, so amd64 nodes appear when pods select them.
- **EKS test cluster (human):** account <eks-test-account>, `<EKS test cluster>` (us-east-1), EKS 1.36 Auto Mode, API auth, KubeRay operator v1.7.0 cluster-wide with `RayServiceIncrementalUpgrade=true` (use the `NewCluster` strategy). GPU pools `general-gpu-node-pool` (on-demand) and `gpu-mixed-node-pool` (spot + taint `gpu-mixed-workload`), both tainted `nvidia.com/gpu`, empty now, consolidate after 5 min. CPU pool `general-cpu-node-pool` runs 13 Graviton (arm64) nodes: x86 images need an `amd64` node selector, or use multi-arch Ray images. Tests go only in a new namespace `gpubox-test`, deleted after each test. Touch no existing namespace (including those in `GPUBOX_TEST_PROTECTED_NAMESPACES`) and no other resource.
- **Human decisions:** v1 targets SageMaker first, then KubeRay on EKS (EC2 box dropped for production simplicity). Hosted LLM providers (Together, Fireworks, Groq, Bedrock) in v1 go through the OpenAI SDK, with LiteLLM only where needed. The wheel bundles the Python library and the JS frontend. A CLI consent prompt plus an optional MFA deploy role. Private-only v1.
- **Done:** build-vs-reuse review (27 agents) → `docs/specs/2026-10-10-build-vs-reuse.md`.
- **EKS scope (human):** assume the user's existing cluster. Deploy into a namespace and kube context they specify. Never create clusters. SageMaker always uses IAM roles.
- **Local test bench (this machine):** Docker 25 (daemon up), k3d 5.9, kubectl 1.37, helm 3.22, node 22 + pnpm, uv, Python 3.12, aws CLI 2.36, your credential helper. 32 CPU, 123 GB RAM, no GPU, no session-manager-plugin. Existing k3d clusters in `GPUBOX_TEST_PROTECTED_K3D` are not ours: never touch them. Plan: **no mocks (human, 2026-10-11)**: real HF Hub calls, real local Ray Serve on CPU with tiny models, real k3d + KubeRay for the EKS path, real SageMaker endpoints in the test account (private, tagged, torn down each run). Plain unit tests only for pure logic.
- **Next:** SageMaker + EKS-namespace + frontend build-vs-reuse workflow (running), then the spec.

## 2026-10-10
- **Name: gpubox** (human pick). Free on PyPI, npm and as a GitHub user/org on 2026-10-10. `mlship` was taken (github.com/sudhanvalabs/mlship, PyPI). Repo folder renamed `mlship/` → `gpubox/`. A temporary `mlship` symlink remains until the running workflow finishes.
- **OSS study complete (A-E in `../research/oss-study/`).** Key inputs to the spec:
  - SkyPilot/dstack (A): don't build on `sky.launch`/`sky.serve` (SSH open to 0.0.0.0/0, EC2/S3 FullAccess role, own Ray 2.9.3, no KubeRay). Copy patterns (Apache-2.0). Gaps we can own: SSM-only + least privilege, request-based idle, per-attempt failover events, cost incl. disk.
  - Code shipping (B): content-addressed S3 keys (Ray caches by URI), root marker file in zips, separate model app from code app (code changes restart replicas), beta9-style manifest hashing (ideas only, AGPL).
  - KubeRay/EC2 (D): RayService `Ready` can be true with 0 model replicas, so check app/deployment status + a real request. Image/resource edits create a second cluster (2x GPUs). Scale-to-zero traps (ray#62682). Quick tunnels don't stream SSE. Don't use `ray up`.
- **Running:** build-vs-reuse workflow (13 components, propose + skeptic) → `docs/specs/2026-10-10-build-vs-reuse.md`. The naming workflow.
- **Agent-skills guide built:** `../research/agent-skills/agent-skills-guide.html` (57 entries). A fact-check workflow (37 agents) confirmed 5/6 key claims per note and fixed the refuted ones in place.
- **Rule (human): don't reinvent the wheel.** Reuse existing tools as dependencies, patterns or skills. Build only missing glue. The spec gets a build-vs-reuse table per component.
- **Market fit (study E):** ICP = startups with AWS Activate credits doing non-LLM or multi-model features with a coding agent. Threats: HF hf-cloud SageMaker skills, SkyPilot/dstack (in-account, autostop, official skills), Northflank and Anyscale BYOC. Wedge: one EC2 box, demo URL in minutes, cost receipt. Name `mlship` is taken on GitHub and PyPI, and the naming workflow is running.
- **Packaging study (C):** nobody maps HF metadata to a deploy template. Detection order: library_name, pipeline_tag, architectures, tags. A static-HTML playground over Gradio. `build_openai_app` for LLM `/v1`.
- **Housekeeping:** workflow agents had created 19 scratch git repos, now moved out of the repo.
- **Heartbeat:** the OSS study (5 agents) and the agent-skills fact-check workflow are still running. Nothing to fold into the spec yet.
- **Done:** API guide (`research/api-guide/ai-api-guide.html`), AWS deploy guide (`research/aws-deploy/aws-deploy-guide.html`), agent-skills research notes (`research/agent-skills/A-D`).
- **Decided (brainstorm):** deploy into the user's own AWS. The user's coding agent drives it (CLI + skill pack). Model ID → generated editable Ray Serve `app.py`, or the user's own code. v1 targets EC2 GPU box and KubeRay on EKS. Demo URL = task playground + API. v1 modes = idle stop and teardown + cost report. Local dashboard only.
- **In progress:** open-source study (5 agents) → `research/oss-study/`.
- **Next:** fold the study into design sections 3 (errors) and 4 (testing), write the spec to `docs/specs/2026-10-10-mlship-design.md`, get it approved, then plan.
- **Repo:** created this git repo and moved `docs/` into it, per the human.
- **AWS test account:** available via your credential helper (see the session brief). Use only for tagged mlship tests and tear down after each test.
- **Testing rule (human):** nothing public or reachable. Test locally first. Otherwise use SSM port forwarding (EC2), `kubectl port-forward` (EKS) or private endpoints only. Design note: make private (port-forward) the default exposure and public URLs opt-in.

