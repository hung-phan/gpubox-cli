# Testing

Real systems only: no mocks, no moto, no botocore Stubber (working-rules).

## Running the integration tests
1. Have an AWS account you may test in, and an AWS profile for it.
   - The profile gets its credentials through a `credential_process` (any credential helper), or it assumes a role from such a profile.
   - The CLI tests do not support profiles that sign in with SSO. The gpubox CLI children run under a temp HOME, where botocore finds no SSO token cache.
   - To keep the profile out of `~/.aws/config`, put it in any file and set `GPUBOX_AWS_CONFIG_FILE` in `.env`, for example `.integration/aws-config`. Git ignores `.integration/`.
2. Run `cp .env.example .env`. Then set the profile (`GPUBOX_AWS_PROFILE`), the account (`GPUBOX_AWS_ACCOUNT`), the region (`GPUBOX_AWS_REGION`) and the role that profile assumes (`GPUBOX_AWS_ADMIN_ROLE`).
3. Run `make test-network` (free), then `make test-aws` (real AWS, costs money).
   - The tests tag every resource and tear it down, and a verify sweep afterwards proves it.
   - The run takes 3 tests at a time. `make test-aws GPUBOX_AWS_WORKERS=2` runs fewer, and `GPUBOX_AWS_WORKERS=0` runs one at a time (Parallel runs, below).
   - The session refuses to start with more workers than `GPUBOX_AWS_MAX_INSTANCES` (default 3).
   - **Stopping a tier early:** a worker can still be inside a create call when the Makefile's verify sweep runs. That sweep may then pass while the resource is still appearing.
     - A resource created after the stop bills until the reaper takes it.
     - After a stop, wait a few minutes and run `python -m tests.reaper.reap --verify` again. Use `--run <run> --apply` for the one run while another session holds the lock.
     - Never run paid tiers whose GPU tests share `gpu.lock` in parallel (SageMaker GPU T2s, the cluster tiers' GPU rungs): they serialize, and one waits up to 3 h.

**Before the combined run:** run the session-policy T2 alone once with the record switch: `GPUBOX_T2=1 GPUBOX_SPIKE_RECORD=1 uv run --group dev --group spike pytest -m aws tests/integration/aws/test_t2_p6_session_policy.py` ($0: simulator calls and probes that leave nothing). `docs/spikes/p6/s8-rerun.json` then takes the `sagemaker:InvokeEndpointWithResponseStream` keys of WRITES. Until the record is refreshed, that test fails its record check. Review the refreshed record and keep it.

Refresh it the same way whenever the session policy's length changes, because the record's `longest_chars` moves. Without the session pin it is 1,510. Each plan's `instance_type` pin of ml.p4d.24xlarge, `PINNED`, adds 3 characters over ml.g6.xlarge. The record also carries `longest_packed_percent` (STS's `PackedPolicySize` for the longest from-run policy).

A missing value, or a profile your AWS config doesn't have, makes the AWS tests skip with the reason and the fix. Nothing writes to `~/.aws`.

## Suites
Two suites, unit and integration. `tests/conftest.py` marks every test by where it lives: `unit` under `tests/unit`, `integration` under `tests/integration`. The older tier names map onto them. T0 is unit plus integration/local. T1 is integration/hub and integration/containers (the engine containers). T2 is integration/aws.

- **Unit** (`tests/unit`, marked `unit`): in-process and offline. Run with `make test-unit`, which is `COVERAGE_FILE=build/unit.coverage uv run --group dev pytest -n auto tests/unit --cov --cov-fail-under=0 --cov-report=term-missing`.
  - It holds renderers, hashing, schemas, the ledger and state, and the test's own short-lived child processes (lock writers, `python -m gpubox --version`).
  - It never touches the network. An autouse guard (`unit_stays_offline`) refuses every connect and name lookup off loopback.
  - `tests/unit/test_unit_purity.py` fails if a file under `tests/unit` is marked `aws` or `network`.
- **Integration** (`tests/integration`, marked `integration`) has three parts:
  - **Integration, local** (`tests/integration/local`): real local processes, offline. Run with `make test-local`, which is `COVERAGE_FILE=build/local.coverage uv run --group dev pytest -n auto -m "not aws and not network" tests/integration/local --cov --cov-fail-under=0 --cov-report=term-missing`.
    - It runs CLI subprocesses, the UI server on 127.0.0.1, a browser, gpubox approve on a pty and signalled children.
  - **Integration, hub** (`tests/integration/hub`, marked `network`): the real Hugging Face Hub, free. Run with `make test-network` (alias `make test-hub`, which is `uv run --group dev --group models pytest -m "network and not parity" tests/integration/hub`).
    - Each file keeps the name of the file it came from, like `test_detect_hub.py`.
    - `test_cli_core.py` and `test_sagemaker_preflight.py` hold the Hub tests split out of their offline namesakes. They import the helpers `run`, `GLINER2_FILES` and `HERO_FILES` from them instead of copying.
    - `test_engine_capabilities.py` checks the vendored engine data against its pinned sources (`scripts/probe_engines.py check`: TEI's source on GitHub and the vLLM image's label on public ECR, both anonymous).
      - It also reads the Hub library's model types, so this suite syncs the `models` group too.
    - `test_vendored_schemas.py` does the same for the vendored request schemas (`scripts/bump_schemas.py check`: small spec files on GitHub at the commits `SOURCES.json` records).
    - `test_detect_tasks.py` detects every model in `tests/fixtures/models.json` at its pinned sha from its small files, never its weights.
    - `test_pipeline_tasks.py` checks the catalog's pipeline and Auto-class names against the pinned library, and loads no model.
    - `test_vllm_prompt_parity.py` is the one exception. It computes spike V's reference vectors on the CPU, so on its first run it downloads two embedding models' weights (about 1.3 GB) into the Hub cache and loads them in-process.
      - It is marked `parity` and is opt-in: `make test-network` deselects it.
      - Run it only at the end run, serially and alone, after you accept the download: `uv run --group dev --group models pytest -m parity -p no:cacheprovider tests/integration/hub/test_vllm_prompt_parity.py`.
    - `test_wheel_install.py`: the test installs the built wheel into a fresh venv with uv, as a user installs it. It then runs `--version`, `help`, `init` of a Hub model, and `init --blank` with no AWS settings.
      - So a wheel that drops package data fails here, not on a user's first run.
    - The gated and private repo tests (`test_gated_hub.py`, `test_gated_deploy_hub.py`) run each Hub read in a child with exactly the login the test gives it (`tests/integration/hub/login.py` `hub_env`): the token as `HF_TOKEN`, or none, and an `HF_HOME` of its own.
      - Never run them with `--showlocals` (`-l`) or `-vv`: a failure would print the token.
    - **One-time setup**, or those tests skip:
      1. Open `https://huggingface.co/pyannote/segmentation-3.0` while logged in, and accept its terms. Approval is automatic. (This shares your username and email with the repo's authors.)
      2. Make a private model repo of your own, `<user>/<name>`, holding a copy of six small files of `hf-internal-testing/tiny-random-bert` at `f171d7baecaf37b5da5a3616d8833b9969753535` (about 0.5 MB): `config.json`, `model.safetensors`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json` and `vocab.txt`. On the website: New model, Private, then Files, Add file, Upload files. Or from a shell, with a login of yours that can write: `hf download` the six files into a scratch folder, `hf repos create <user>/<name> --private`, `hf upload <user>/<name> <folder> .`, then delete the folder.
      3. Make a read token (Settings, Access Tokens): a classic Read token, or a fine-grained one with "Read access to contents of all public gated repos you can access" and read access to the private repo. The test token needs the "public gated repos" scope.
      4. In the git-ignored `.env` of the main checkout: `GPUBOX_TEST_HF_TOKEN=<the token>` and `GPUBOX_TEST_HF_PRIVATE_REPO=<user>/<name>`.
  - **Integration, containers** (`tests/integration/containers`, marked `container` from the path, and `network`): T1 engine containers, $0. Run with `make test-containers`, which is `COVERAGE_FILE=build/containers.coverage uv run --group dev --group models pytest -m container tests/integration/containers --cov --cov-fail-under=0 --cov-report=term-missing` (Docker needed: without it the tests skip).
    - The tests are serial, since each test owns the host's cores while it measures.
    - Its own coverage file, which `make coverage` combines, counts the in-process `select`, `engine_render` and `tei_env` calls.
    - It runs the pinned engine image in local Docker with three inputs:
      - the env plan renders (`target.engine_render`)
      - the files plan stages (`ship.weights.select`, `code=False`)
      - the IC's CPU reservation (`--cpus`, from `render.CPU_IC`)
    - **The CPU reservation.** The env sets every compute pool of TEI's CPU image to the reservation (`RAYON_NUM_THREADS`, `MKL_NUM_THREADS`, `OMP_NUM_THREADS`).
      - MKL sizes its thread team to the CPUs it sees, never the quota. Without them the batches take about 12 times longer.
      - The container gets the quota only, with no `--cpuset-cpus`: an IC reserves CPU by quota, not cpuset, so this is what a real copy runs.
      - A pinned run measures more. On a 32-CPU host the quota alone gives 1.562 inputs/s. Pinned to 2 cores with the same env it gives 1.845 (15% more), and pinned without the MKL/OpenMP bounds 1.986 (21% more).
      - The quota-only rate is the safe side: an overestimated rate queues requests past SageMaker's 60 s reply cap, and an underestimate only sizes the batch and in-flight cap conservatively.
      - The recorded quota-only rate is 1.532. T2 measures the IC itself.
    - **Nothing listens.** The containers run on an `--internal` network with no published ports, so nothing outside the machine can reach them (`tests/harness/engines_local.py`).
    - **Names and cleanup.** Every container and network is named `gpubox-t1-*` and labelled `gpubox.t1.owner=<pid>` with its test process's pid.
      - The harness removes each one by that name when its test ends, passed or failed.
      - The session sweep in `tests/integration/containers/conftest.py` removes, and fails naming, only labelled leftovers: at the start those whose owner has ended, and at the end this run's own. So it never touches another T1 session on the same daemon.
    - **Credentials and caches.** The image comes from AWS's DLC registry with one read-only `ecr:GetAuthorizationToken` (the RO profile, `GPUBOX_AWS_RO_PROFILE`, its account pinned by the token's own registry) into a private `DOCKER_CONFIG`.
      - The harness logs out after the pull, and takes no token once Docker has the image.
      - The models' staged files come from the Hub at their pinned shas, into a git-ignored cache kept between runs (`.integration/t1-weights/<org>--<name>/<sha>/` in the main checkout, beside the locks, about 1.1 GB).
    - The reference libraries of the `models` group check the engine's outputs in the test process (parity).
    - The generation case (`test_generation_waits_inside_the_replica_where_its_deadline_counts_the_wait`) scales the 55 s deadline to 6 s and the adapter's to 7 s. It checks that a generation app's calls wait in the replica, where the deadline counts their wait.
    - **`test_t1_tei_container.py`** runs TEI's CPU image. About 3 minutes once the image (689 MB) and the weights cache are there.
      - It checks dense and sparse embeddings, reranking and classification against the reference libraries, and TEI's own 422 over its batch limit and 429 past its in-flight cap.
      - It also measures a first rate, which it prints. It writes that rate to `docs/spikes/te/tei-throughput.json` (`cpu_local`) only with `GPUBOX_RECORD_RATES=1`, so a run on another machine never moves the evidence `REF_IPS` is pinned to.
    - **`test_t1_ray_containers.py`** is the Ray half. It runs the pinned Ray CPU image (8.89 GB) with what plan builds for a Ray task app on the CPU IC, its AWS reads aside. About 7 minutes once the image and the weights cache are there.
      - That is plan's own selection, init's app for the task, the contract, the bundle with its `contract.json` from `target.ray_bundle`, and the Model's env as `render.deploy_requests` writes it.
      - The network is isolated, so `HF_HUB_OFFLINE=1`.
      - The test extracts the bundle at `/opt/ml/model`, as SageMaker extracts a Gzip model data source, and puts the model's staged files at the additional data source's mount (`render.WEIGHTS_MOUNT`). The image's own `serve` starts it.
      - Representatives only, because the default apps are a starting point the coding agent rewrites: a regression scorer, an image classifier, speech to text and text to speech through the image's adapter (`route=` in the custom attributes), OpenAI's multipart transcription, the oip-v2 fixture, and 32 requests at once.
        - With batching, all 32 answer, each as it does alone. Without batching, Serve answers the excess 503 at once.
        - With the 32 requests at once it also checks that Serve formed batches of more than one call, from the runtime's own stderr line for each new largest batch (`Runtime.run_batch`).
      - The test also checks that Serve hands the replica the path as sent (the ASGI `raw_path`), on Serve's own port 8000 past the adapter, which posts every `/invocations` to `/`.
      - **The whisper-tiny timing.** It times whisper-tiny on two cores in a dense case: a 60 s clip of the catalog's tone, which the decoder doesn't stop on.
        - So each of its two 30 s windows decodes to the token cap, 220 of Whisper's 448 positions. The test counts the reply's tokens with the model's own tokenizer and fails short of the cap.
        - A clip whose segments end early can take more windows, and the 55 s generation deadline is the guarantee.
        - The time is the slowest of five runs, since one run's noise moves the bound by its 100 MB step.
        - That time, with the float32 bytes the CPU copy runs (`sizing.cpu_bytes`), is the evidence `select.ASR_GPU_BYTES` is pinned to (`tests/unit/test_select_ray.py`).
        - That test reads the slowest record against a 50 s target: 5 s of headroom inside the 55 s deadline, since separate container starts vary by more than one 100 MB step of the bound.
        - It lives in `docs/spikes/te/ray-cpu.json` `asr`, written only with `GPUBOX_RECORD_RATES=1`, as TEI's rate is. The Ray T2 times the same clip on the IC (`asr_ic`).
  - **Integration, aws** (`tests/integration/aws`, marked `aws`): the real AWS test account, which costs money. Run with `make test-aws`, which is `GPUBOX_T2=1 TMPDIR=$(CURDIR)/.integration/tmp uv run --group dev --group spike --group models pytest -n $(GPUBOX_AWS_WORKERS) --dist loadgroup --no-loadscope-reorder --max-worker-restart 0 --durations=0 -m aws tests/integration/aws` (3 workers by default, at most `GPUBOX_AWS_MAX_INSTANCES`). It then runs the verify sweep `uv run --group dev --group spike python -m tests.reaper.reap --verify` whatever pytest did.
    - The test configuration is in `.env` (below). Without `GPUBOX_T2=1` every `aws` test skips.
    - It syncs the `models` group: the TEI GPU T2 computes its reference vectors in the test process.
  - `make test-integration` runs local, hub, containers and aws in turn.
- **`make test` is the commit gate, offline only.** It runs `make test-frontend`, then `make test-unit` and `make test-local` (two pytest runs, two coverage reports), then `make test-tooling` and `make test-ray-python`, then gates the combined number (Coverage, below).
  - **The dashboard app** (`frontend/`: React, Vite, TypeScript) needs Node 22.12 or later and `frontend/node_modules`, which `make setup` installs (`npm ci --ignore-scripts`, online once).
    - `make test-frontend` builds the app into the git-ignored `build/frontend-app`. It runs `tsc --noEmit`, then the Vitest tests with their gate of 95% lines and functions per file over `frontend/src`, then `vite build`.
    - Those tests use no fetch or module mocks: the components get a stand-in `get` answering the interfaces doc's shapes, and `api.ts` gets a real `node:http` server on 127.0.0.1.
    - The target then fails unless the committed bundle, `src/gpubox/ui/static/app`, is that build byte for byte (builds are reproducible). So a stale or hand-edited bundle can't pass.
    - After a change under `frontend/`, run `make frontend`, which writes the bundle, and commit it with the change.
    - Installing gpubox, and `uv build`, need no Node.
  - **The Ray Python run**: the Ray contract runtime (`src/gpubox/serve_runtime`) runs in the pinned Ray images' Python, 3.13, not the dev venv's. Run with `make test-ray-python`, which is `UV_PROJECT_ENVIRONMENT=.venv-ray uv run --locked --python 3.13 --group dev pytest -n auto -p no:cacheprovider tests/unit`, part of `make test`.
    - The images pin that Python (`docs/spikes/ds/a.json`, `images/ray-cpu` and `ray-cuda`: 3.13.12).
    - The standard library differs between them: before 3.14 `pathlib.Path.exists()` raises for a name past NAME_MAX.
    - So the unit suite, which holds the runtime's tests, runs again under 3.13, in its own git-ignored venv (`.venv-ray`, so `.venv` is never rebuilt) with the `dev` group only.
    - There is no torch there, so the two lost-GPU checks skip (the dev venv runs them), and there is no coverage (the unit run counts these lines). About 9 s once the venv exists.
    - On a host with no Python 3.13, the first run needs the network once: uv downloads a 3.13 build. So "offline only" holds from the second run on.
- **Neither suite:**
  - **Spikes** (`tests/spike`, marked `aws`, gated by `GPUBOX_SPIKE=1`) are on-demand experiments in the real account. You run one by hand (`GPUBOX_SPIKE=1 uv run --group spike pytest tests/spike/<file> -v`). No make target runs them. They run serially (Parallel runs, below).
  - **The tooling self-tests** are the offline checks of the T2 harness (`tests/integration/aws/test_t2_harness.py`), the reaper and the spike helpers. They measure the test tools, not gpubox, so they run without coverage: `make test-tooling`, which is `uv run --group dev pytest -n auto -m "not aws and not network" tests/integration/aws tests/spike`, part of `make test`.
  - **The engine pins' bumps:** `scripts/bump_engines.py check` (read-only, $0) reports tag rebuilds and newer tags of each `engines.lock.json` entry.
    - It also reports whether each proposed digest is in every region of the lock's `regions`, and its AMI by the CUDA-major rule.
    - `propose <entry>... [--write]` builds the bump: the new lock entry, and for Ray the freeze, python, platform and thirdparty from spike A's probe of the image (local docker, `--network none`), printed as diffs.
    - `--write` writes them to the working tree only, then prints the files still naming the old pins, the T2s `tests.harness.t2_select` picks and, for vllm and vllm-cpu, `probe_engines.py write`.
    - A bump lands after its T2s pass.
    - After a change to `scripts/probe_engines.py`, run `probe_engines.py check --image`.
      - Plain `check` holds each vLLM contract file (`vllm.json`, and `vllm-cpu.json` for the arm64 Graviton image) to its own seal, its lock entry's image and that image's version label. It can't see what a reader change makes `write` produce.
      - The arm64 image can't run on an x86 host: the probe pulls and creates it with `--platform linux/arm64`, and runs no process of it.
- **Markers:** `unit` and `integration` come from the path, and so do the tiers inside integration (tests/conftest.py's `TIERS`): `container` (the engine containers), `k3d` (the k3d tier, below), `hyperpod` (the cluster tiers, below) and `stack`.
  - The test author sets `aws` and `network` by hand, and they decide what may reach an account or the Hub.
  - `aws_exclusive` and `aws_gpu` decide which T2 tests may run side by side (Parallel runs, below).
  - The offline guard (`offline_tier`) covers every test marked neither `aws` nor `network`: all of unit and integration/local, plus the tooling self-tests (`tests/integration/local/test_offline_tier.py` checks that a local test's child process finds no credentials).
- **The real `~/.gpubox` is never a test's:** a session with no `aws` or `eks` test (unit, integration/local, the tooling self-tests, and the containers, k3d and hub tiers) runs under a temp HOME from before its first test.
  - At its end it fails and names anything that changed under the real `~/.gpubox` (`tests/conftest.py` `session_home`, `pytest_sessionfinish`, `tests/unit/test_home_guard.py`, `tests/integration/containers/test_t1_home.py`).
  - The containers and k3d tiers' read-only ECR token runs its credential helper under the real HOME (`t2.write_config`'s copy of the AWS config). So, as in T2, those tiers do not support a read-only profile that signs in with SSO.
  - The check sees your own writes too. If you use gpubox for real during a long containers, k3d or hub run, that run fails at its end. Run it again.
  - A session that mixes in an `aws` or `eks` test keeps the real HOME for those, and gives every other test a temp HOME of its own (`offline_home`).

## k3d tier
The local Kubernetes tier for the EKS target: `tests/integration/k3d`, marked `k3d` from the path and `network` by each module (so the offline guard leaves its AWS files and switches alone). $0 apart from one read-only ECR token. Run with `make test-k3d`, which is `COVERAGE_FILE=build/k3d.coverage uv run --group dev --group spike pytest -n 0 -m k3d tests/integration/k3d --cov --cov-fail-under=0 --cov-report=term-missing`. `make test` runs neither this tier nor the cluster tiers.

### Tools
- **Tools:** Docker, k3d (v5.9), kubectl and helm on PATH, and the read-only profile (`GPUBOX_AWS_RO_PROFILE`, `GPUBOX_AWS_ACCOUNT`). Without one of them the tier skips, naming what's missing.

### The cluster, the token and the namespace
- **One cluster per session** (`tests/integration/k3d/conftest.py`, `k3d_cluster`): `tests/harness/kube_harness.py` `k3d_up` creates the k3d cluster `gpubox-test` with the pinned k3s image (`K3S_IMAGE`, Kubernetes 1.36, the test cluster's minor), its API on a free `127.0.0.1` port, no load balancer, and traefik and servicelb off.
  - The k3d node publishes only on `127.0.0.1`. `k3d_up` checks that with `docker port`, and deletes the cluster if it does not hold.
  - `install_kuberay` installs KubeRay 1.7.0 from its public Helm chart into `kuberay-system` (`GPUBOX_TEST_K3D_KUBERAY=<version>` picks another). The 1.7.0 chart's defaults already turn `RayServiceIncrementalUpgrade` on.
  - The session's end runs `k3d_down`, passed or failed.
  - A cluster `gpubox-test` that exists already (another session's, or a killed run's) stays as it is, and the session fails. Delete it with `k3d cluster delete gpubox-test` once no session runs.
- **The ECR token:** k3s pulls the pinned DLC images by digest from ECR through its `registries.yaml`.
  - The harness writes that file 0600 into pytest's session tmp dir with one `ecr:GetAuthorizationToken` of the read-only profile (`tests/harness/engines_local.py` `ecr_token`, the T1 identity pin).
  - k3d copies it into the node container, where it stays until the cluster is deleted. The harness removes the host copy right after the create.
  - The token never goes in argv, logs or the repo. The pull of `ray-cpu` takes about 2.5 minutes per session (`docs/spikes/m4/k3d.json` `S2`).
- **One namespace per test** (`k3d_ns`): `create_namespace` creates `gpubox-test` with `gpubox.test/owner=harness` and `gpubox.test/run=<run>` in one create (never apply). It leaves one that exists already alone.
  - Without the owner label that namespace is foreign, and the harness refuses it for a person to look at.
  - With another run's label it is a leftover, and the refusal names `python -m tests.harness.kube_harness --reap-leftover <run>`, which deletes the namespace only when both labels name that run.
  - `delete_namespace` deletes it only when both labels match and its UID is the one created (a DeleteOptions UID precondition, so the API server checks the UID too).
  - It then waits until the namespace is gone. Past 10 minutes the test fails, and names the namespace's finalizers and conditions.

### Safety guards
- **The guards** (every harness call, `tests/unit/test_kube_harness.py`): k3d touches only the cluster `gpubox-test`, never one named in `GPUBOX_TEST_PROTECTED_K3D`.
  - kubectl names its kubeconfig, context and namespace itself, and the namespace is `gpubox-test`, or `kuberay-system` on a cluster the harness owns only.
  - Its words must fit an allow-list grammar (`kube_harness.GRAMMAR`). The harness refuses a call that does not fit before it runs, and names the rule. The grammar is:
    - the verbs the tiers use (get, describe, wait, delete, patch, logs, exec, top, port-forward, apply, create, diff, explain, `auth can-i`, `config view`)
    - each verb's own flags, only as `--flag=value` and each at most once (no short flags, so nothing like `-A`, `-n` or `-wA`, and no `--prune`, `-R` or `--all`)
    - exactly the positionals each verb takes: one `kind` or `kind/name` plus at most one name, the kind a namespaced one (`NAMESPACED` for writes, and reads may also name services, events, endpoint slices, ingresses, Gateways and HTTPRoutes)
    - manifests only on stdin (`--filename=-`, JSON), every item a namespaced kind in `gpubox-test`
    - `--raw=<path>` only for get and delete, a plain path (no `%`, `..`, `//`, `?` or trailing slash) under `/api/v1/namespaces/gpubox-test/`
    - `--` only before exec's command, and port-forward only with `--address=127.0.0.1`.

  On a cluster that isn't the harness's own, this generic kubectl runs only with the namespace-confined kubeconfig (`Cluster.confined`, written by `confine`, Confinement below), so the API server enforces the namespace too. Until that kubeconfig exists, the harness refuses every call.

  Admin credentials serve only the namespace's own lifecycle (`namespace_doc`, `create_namespace`, `delete_namespace`), the confinement setup (`confine`, `confined_kubeconfig`) and reads (`whoami`, `admin_names`), each with an argv the function builds itself.

  No child reads or writes `~/.kube/config` or its caches: `KUBECONFIG` points at nothing and kubectl's and helm's caches live in the session tmp dir.
- **Nothing listens beyond 127.0.0.1:** the k3d API, and `kubectl port-forward --address 127.0.0.1` of the Serve port only. Services are ClusterIP only.

### What the k3d tests check
- **Every run** (`test_k3d_harness.py`): the harness refuses a foreign `gpubox-test` and leaves it as it is.
  - A delete held by a finalizer times out and names it, then finishes without a second DELETE.
  - `confine` holds on real RBAC: the runner's kubeconfig pins like the admin's, holds every right gpubox's plan checks in `gpubox-test`, can't create a Role, and reads nothing outside the namespace.
- **The deploy** (`test_k3d_deploy.py`): `EksTarget.apply` of an approved plan (the `approve_plan` fixture) deploys a blank echo app and `dslim/distilbert-NER` (the init container in the pod fetches it), and smokes each through a port-forward on 127.0.0.1.
  - The namespace then holds only ClusterIP Services, no Ingress, Gateway or HTTPRoute, and no RBAC object of gpubox's.
  - It also pins the refusals: a context moved to another cluster entry (`identity-mismatch` at consent, nothing created), a foreign `gpubox-<id>-code` (`foreign-object`, left as it was), a deny-all-egress NetworkPolicy (`weights-fetch-failed` within 5 minutes of `image-pull`), a deploy SIGKILLed after the RayService's `created` (`apply_child.py`, and the next deploy adopts it), and an unchanged redeploy (a no-op that ends `ready`) against a changed one (planned in place).
  - The first deploy of a session takes about 3.5 minutes, most of it the image pull.
- **The down** (`test_k3d_down.py`): `EksTarget.teardown` of an approved down plan after a deploy leaves no labelled object, pod or RayCluster, writes `receipt.json`, ends the index `deleted` and the ledger generation finished, and a second `down` says `already-down`.
  - Also: a deploy SIGKILLed once the RayService's `intent` is in the ledger, a code ConfigMap deleted by hand (and a labelled stranger ConfigMap, reported as a leftover and left alone), and a stuck finalizer.
  - For that last one the harness scales our own k3d cluster's KubeRay operator to 0 (the one admin use of `kuberay-system`, `operator=True`). `down` with a 60 s deadline then says `finalizer-stuck` and names `ray.io/rayservice-finalizer`.
  - A `finally` scales the operator back, so a second `down` finishes and the namespace delete finds nothing to wait for.
  - `down --plan` offline: `tests/integration/local/test_cli_eks.py`.
- **The namespace** (`test_k3d_namespace.py`): a plan on a gpubox-made cluster lists `create namespace` and checks the right to make one. Any other cluster refuses `namespace-missing` with the context spelled out.
  - The apply's `namespace.make` creates the namespace once, labelled `app.kubernetes.io/managed-by=gpubox`.
  - The test uses a throwaway namespace of its own name (not the harness's `gpubox-test`, which exists for the other tests), checks that label and deletes it.
- **Idle** (`test_k3d_idle.py`): the echo app's worker starts through KubeRay's in-tree autoscaler. It scales to zero within Serve's 900 s, the autoscaler's 60 s and 120 s of the smoke (status and the index say `scaled-to-zero`).
  - `gpubox invoke` at zero fails `zero-copies` with no new listener. An approved `gpubox idle off` brings a worker back on the same RayCluster.
  - The only RBAC objects are KubeRay's own for the autoscaler, and its kube token is mounted in the autoscaler container only.
  - About 25 minutes. The measured seconds go into `docs/spikes/m4/k3d-m4b.json` under `idle`.
- **Forced applies** (`test_k3d_force.py`): a forced re-apply of the unchanged RayService keeps its generation. An idle flip applies in place, with the ledger's generation following. The next `gpubox idle` refuses an edit made with kubectl as `foreign-edit`, and writes nothing.
- **Redeploys** (`test_k3d_redeploy.py`): about 50 minutes.
  - A deploy refused at apply-check leaves plan.json at the last applied plan, which the next idle plans from.
  - A code edit redeploys in place (`eks-code-redeploy`: the ConfigMap, `MOUNT_SYNC_S`, the RayService) on the same RayCluster, and serves the new code. `gpubox status`, polled every 5 s, shows no `failed`. That redeploy's approval-to-`ready` seconds go into `docs/spikes/m4/k3d-m4b.json` under `redeploy`.
  - A new file and a tolerations change are NewCluster upgrades the deploy follows to the switch, with the old RayCluster gone within 600 s.
  - A deploy takes a serveConfigV2 edit made with kubectl back in place, and its card names the edit. The next `idle` then plans.
  - A namespace quota with no room for a second cluster is `quota-too-small`. A deployment whose `plan.json` bundle record has no `gpubox_serve/stamp.py` (an older gpubox's) is `eks-runtime-stale`. Both come at plan.
  - An in-place redeploy that times out with the KubeRay operator scaled to 0 has its generation on record, so the next `idle` and deploy plan with no `foreign-edit`.
  - An unchanged deploy 16 minutes after a deploy, at zero workers, reaches `ready` with no pod wait.
- **The rights** (`test_k3d_rights.py`): plan, deploy, status, invoke and down of a blank echo app, all as a ServiceAccount in `gpubox-test` whose one Role is `kube_harness.rules_of(preflight.RIGHTS)`.
  - So the rights the plan checks, the skill and the docs list cover every kubectl call gpubox makes. A call added without its right fails here first.
- **MIG** (`test_k3d_mig.py`): the harness's `node_capacity` puts a fake `nvidia.com/mig-1g.5gb` in the k3d node's status for the module.
  - The echo app with `[eks] partition` plans, deploys and serves on it, and a profile no node offers is `partition-not-offered`.
  - The real slice: `tests/integration/hyperpod/test_mig.py`, its own session (its docstring).

### The spike and other KubeRay versions
- **The k3d spike** (`test_spike_m4.py`, `GPUBOX_SPIKE=1 make test-k3d`): hand-written manifests answer S1-S9 into `docs/spikes/m4/k3d.json`, read in `docs/spikes/m4/k3d-results.md`. About 7 minutes.
- **KubeRay 1.6**: `GPUBOX_TEST_K3D_KUBERAY=1.6.2 make test-k3d`, once per milestone. The result is in `docs/spikes/m4/k3d-results.md`.

## Confinement
EKS tests run only on a gpubox-made private cluster in the test account (`GPUBOX_AWS_ACCOUNT`): the cluster tiers below. Never on a shared cluster. The shared-cluster tier (`tests/integration/eks`, `make test-eks`, `make test-eks-gpu`) and its `GPUBOX_AWS_EKS_*` settings are retired. On the cluster tiers' clusters the harness confines gpubox like this:
- **The namespace lifecycle:** `create_namespace` creates `gpubox-test` with both labels in one create, and refuses one that exists.
  - A foreign one stays for a person. An earlier run's one goes with `python -m tests.harness.kube_harness --reap-leftover <run>` on k3d.
  - `delete_namespace` deletes the namespace on every exit path (both labels and the UID checked, a UID-precondition delete), and the module errors while it's still there.
  - Each module's last test deletes it itself and checks it gone.
- **The confinement** (`kube_harness.confine`): as admin, inside `gpubox-test` only and run-labelled, the harness creates three things.
  - The first is the ServiceAccount `gpubox-test-runner`.
  - The second is a Role of the same name, with its RoleBinding (`kube_harness.RUNNER_RULES`):
    - write (get, list, watch, create, patch, delete) on `configmaps` and `ray.io` `rayservices`
    - get, list, watch, create and delete on `pods` (the egress probe)
    - get and create on `pods/portforward` (a websocket upgrade is a GET)
    - reads only on `pods/log`, `services`, `serviceaccounts`, `events`, `resourcequotas` and `ray.io` `rayclusters`
  - So the runner can't touch the quota, the NetworkPolicy or RBAC, and can't create a Service.
  - The third is the private-only ResourceQuota `private-only` (`services.loadbalancers` and `services.nodeports` at 0, and `requests.nvidia.com/gpu` at `confine`'s `gpus`: 0, or 1 in the GPU session).
  - `confined_kubeconfig` then writes a 0600 kubeconfig with one context, `gpubox-test`, on the admin context's own cluster entry (its name, server and CA, so gpubox's pin matches), and a one-hour TokenRequest token for the runner. It writes a fresh token before each test.
  - gpubox's children run with `KUBECONFIG` at that kubeconfig, `AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE` at `/dev/null`, and no `AWS_*` variable: the token needs none, and gpubox never runs as admin. The generic harness kubectl uses the same kubeconfig.
  - The self-check runs before any test: as the runner, `kubectl get rayservices -n default` is Forbidden (a read, never a write outside `gpubox-test`).
  - The admin's own calls are only the namespace's create and delete, these objects, and reads: the operator's namespace, `auth whoami`, Ingresses, Gateways, HTTPRoutes, Roles and RoleBindings, which the runner's Role can't read, and one Node by name, `kube_harness.node`, its name checked first.
- **The NetworkPolicy** `gpubox-test-ingress`: it admits ingress to the namespace's pods only from `gpubox-test` and from the KubeRay operator's namespace, found by a read (the namespace of the Deployment labelled `app.kubernetes.io/name=kuberay-operator`).
  - It is test-harness safety, not a product feature. Nothing checks whether the cluster enforces it.
  - Under the VPC CNI's policies, the cluster still allows traffic from the pod's own node (kubelet's probes).

## Cluster tier
The real runs on a private EKS Auto Mode cluster made by the product itself (plans
`docs/plans/2026-10-25-m4c-hyperpod.md` and `docs/plans/2026-10-27-m4e-cluster-create.md`):
`tests/integration/hyperpod`, marked `hyperpod` from the path and
`network` by each module, in the SageMaker test account (`GPUBOX_AWS_ACCOUNT`, STS-pinned before any call), us-east-1
only. It costs money. Only the main session runs it, at the end of a branch, once the cost is approved.

### How to run it
- **Commands:**
  - `make test-cluster` (`GPUBOX_TEST_CLUSTER=auto`): `test_auto.py` on a plain Auto Mode cluster, `gpubox cluster
    create --name test-<run>` (GPU pools on, no cap, no HyperPod group, no EKS add-on). Its GPU apps name
    `p4d.24xlarge` in `[eks] node_selector`, so the any-NVIDIA pool launches only a p4d.
  - `make test-cluster-hyperpod` (`GPUBOX_TEST_CLUSTER=hyperpod`): `test_ladder.py`, then `test_hp_cpu.py`, then
    `test_hp_gpu.py`, on `gpubox cluster create --name test-<run> --no-gpu --hyperpod ml.m5.xlarge:2 --task-governance`, made
    with no EKS add-on through the hidden test-only switch
    `GPUBOX_TEST_HYPERPOD_ADDONS=none` (the product default is all four).
  - `test_pod_identity.py`: S3 mode's Pod Identity read against real answers.
    - Its cluster-free tests (a missing profile, another account, a region with no stack, a denied stack or
      association read, a cluster that isn't there, a refused connection) run in any hyperpod session, $0.
    - Its last test needs the Auto Mode frame (no association, another role's, a denied describe).
    - Where AWS must refuse, it asks as its own role `gpubox-test-<run>-pi` under an inline session policy. The test
      deletes the role at the end, and otherwise the reaper does.
  - Both set `GPUBOX_TEST_HYPERPOD=1`, `GPUBOX_TEST_HYPERPOD_GPU=1` and `GPUBOX_AWS_REGION=AWS_REGION=us-east-1`, write
    coverage to `build/hyperpod.coverage` (combined by `coverage-finish`), and end with the verify sweep whatever
    happened. Without the switch, a tool (`session-manager-plugin`, aws, helm, git, kubectl) or the T2 `.env`
    values, the tier skips before any call.
  - Before a session, run `python -m tests.harness.hyperpod_frame --inventory --gpu [--auto]`: read-only counts and
    quotas. `--auto` checks EC2's `Running On-Demand G and VT instances` for the g6 instead of the HyperPod quotas.
    Exit 1 names what is short or left over.

### The cluster
- **One cluster per test run**, made by the product: `Frame.up` runs `gpubox cluster create` from
  a test HOME whose `[aws] profile` is the admin test profile, approved on a pty as a person approves it.
  - It then holds `gpubox cluster tunnel` open for the session, and copies the entry of that HOME's
    `~/.gpubox/kubeconfig` into a 0600 file in the session's tmp dir. Nothing touches `~/.kube/config`.
  - The deployment is `test-<run>-<hex6>`. The stack, the EKS cluster and the HyperPod cluster are all
    `gpubox-test-<run>-<hex6>`.
  - The session takes `gpu.lock` exclusive before the create, until the cluster is gone.
  - With HyperPod groups, test-only steps follow: the team `gpubox-test`'s compute allocation and the room check
    (after the ladder, whose nodes are NotReady until it adds the CNI).
- **The private cluster** (`infra/lib/cluster.ts`, synthesized by the unit suite with placeholders and checked by
  `private_problems` in tests/harness/private_template.py):
  - CDK's default VPC (the first three of the zones the plan passes), with three private subnets, each routed out
    through its own AZ's NAT gateway.
  - The internet gateway, the NATs and their Elastic IPs are alone in the public subnets, which map public IPs on
    launch but hold nothing else.
  - There is no peering, transit or VPN gateway, and no subnet tagged for internet-facing load balancers.
  - Then the S3 gateway, and security groups whose only ingress is from the stack's own groups and EKS's cluster
    security group (the Auto Mode nodes').
  - Then a private EKS Auto Mode API (1.35, API auth, its default pools, both `general-purpose` and
    `system`), an SSM `t3.nano` (IMDSv2), and the lifecycle bucket `sagemaker-gpubox-<deployment>`. You reach the API
    only through the SSM forward on 127.0.0.1.
  - The PriorityClasses and gpubox's tainted NodePools `gpubox-cpu` and `gpubox-gpu` (spot or on-demand, amd64 or
    arm64), then KubeRay 1.7.0 (its image copied by digest into the cluster's ECR) on an on-demand `gpubox-cpu` node.
  - With `--hyperpod`: the four add-ons, the HyperPod chart, `CreateCluster` with the groups (FrameSg and the cluster
    security group), and the task governance add-on.

### What the cluster tests check
- **The checks:** gpubox runs as a namespace-confined runner in `gpubox-test` only (the confinement above, plus
  get on `localqueues`, exec, and S3 mode's ServiceAccount rights), every gated command filed and approved on a pty.
  - `test_auto.py` checks the card, status (`auto` pools, no `hyperpod`) and doctor. It checks that there is no EKS
    add-on but GuardDuty's own.
    - It runs the echo app on `gpubox-cpu` (the head on-demand).
    - It runs an S3-mode CPU model whose head resolves `kubernetes.default` and its own Service and holds a Pod
      Identity token, and whose worker reads the bucket through Pod Identity.
    - It runs the GPU rung on `gpubox-gpu`: the driver probe on an L4, driver 580 or later, the Ray CUDA app, and the
      GPU node's time to go after the down, recorded.
    - It checks the plan's `gpu-pool-excludes` for a `g5.xlarge` selector.
    - It checks that nothing outside can reach the cluster (`nothing_public`: one internet gateway, one NAT per AZ
      alone in its NAT-only subnet, no other public IP or open ingress, a private EKS API).
    - It checks that each Auto Mode instance is in one of the stack's private subnets with no public IP.
    - After the delete, no NAT gateway or Elastic IP of the run is left (`Frame._nat_gone`, then the reaper's
      `nat-gateway` and `elastic-ip`).
  - `test_local_weights_eks.py` (plain Auto Mode frame, CPU, about 55 min): a model folder, then an S3
    prefix in a bucket the test makes and deletes. It deploys each one in S3 mode, embeds it, plans it again (same
    digest, all `none`) and takes it down with no weights or bundle prefix left.
  - `test_ladder.py`: two probe pods, one pinned to a HyperPod node and one on
    Auto Mode, record what works. They record it bare, then after vpc-cni, kube-proxy, coredns and
    eks-pod-identity-agent in that order, each step 10 min at most.
    - They record whether the HyperPod nodes are Ready (and their NotReady reason), whether the pinned pod gets an IP,
      DNS for `kubernetes.default` and a Service, TCP both ways, and Pod Identity credentials (role
      `gpubox-test-<run>-ladder`).
    - With all four, every answer must be yes.
  - `test_hp_cpu.py` runs doctor and the echo app:
    - plan reads only, `hyperpod-static`, `kueue-not-used` then `hyperpod-quota`
    - the head on Auto Mode and the worker on `ml.m5.xlarge` with the health affinity, no Kueue label
    - then deploy with the pin, idle off and on, status's HyperPod line, invoke on loopback, and down
    - It also runs an S3-mode CPU model with one vendored dep and the head's token check, the nothing-public reads,
      the re-recorded API shapes and the reaper's unknowns.
  - `test_hp_gpu.py`: the driver probe, a Ray CUDA app the plan places itself (worker on the g5 group, head
    on Auto Mode), and Qwen3-0.6B in S3 mode when the driver is 580 or later.

### Cost and limits
- **Limits and caps:** `HP_SESSION_S` (4 h) interrupts the session, which then tears down.
  - With HyperPod groups the g5 group joins only for the GPU module (`Frame.add_gpu`, UpdateCluster, after the ladder
    and the CPU rung). The harness deletes it `HP_GPU_S` (2 h) after that call, since the g5 bills from its launch.
  - A detached GPU watchdog deletes it 15 min after that if the driver is gone.
  - The g6 of the plain cluster bills only while a worker runs.
  - A detached reap watchdog runs `reap --run <run> --apply` past the 4 h limit plus a whole delete (90 min) plus 30
    min. `Frame.down` stops that watchdog once the reaper has taken everything.
  - Caps, teardown included: `make test-cluster` $6.00 a try, at most 3 tries, and `make test-cluster-hyperpod` $9.50
    a try, at most 2 tries.

### Cleanup and evidence
- **Teardown:** `Frame.down` deletes the namespace and the test roles by exact name (the S3 apps' and the ladder's),
  and stops the tunnel.
  - It then runs `gpubox cluster delete -d <id>` approved on a pty, then the reaper for the run, always.
    - The delete takes what the ledger recorded, each only by name plus both tags, then the tagging API's check, and
      each hit confirmed by its own Describe.
    - It takes the Auto Mode instances by EKS's `eks:eks-cluster-name` tag. Its receipt is in
      `<session tmp>/delete.out`.
  - **On any abnormal exit**, run `python -m tests.reaper.reap --run <run> --apply` first, then `--verify`.
- **Evidence:** `docs/spikes/hp/frame.json` (in git) holds the session's times and facts (`auto`, `run1` or `run1+2`)
  and each module's checks (`auto_checks`, `run1_checks`, `run2_checks`).
  - The ladder is in `docs/spikes/hp/m4e.json` (`ladder`).
  - Both go through `conftest.record`, which refuses an account ID, an ARN, the profile or an AWS resource ID.
## Stack tier
`tests/integration/stack` (`make test-stack`, `GPUBOX_TEST_STACK=1`, marked `stack` from the path and `network` by the
module) tests the cluster stack alone, in the SageMaker test account, us-east-1 only.

- **Run it:** `make test-stack`. It costs money, so only the main session runs it. About 25 minutes of a NAT
  network, an empty Auto Mode cluster and a t3.nano.
- **Deploy:** the tier synthesizes the stack for the test account (zones from the plan's `network_of`). It deploys it
  with plain CloudFormation, as `gpubox cluster create` files it, with Observability `true`, so every resource and
  output.
- **Checks on the live resources, read-only:**
  - every output
  - each private route table's 0.0.0.0/0 through its own AZ's NAT, and no internet gateway route
  - the NAT-only subnets holding only the NAT gateways' interfaces, and no public IP in the VPC but the three NAT
    Elastic IPs
  - the S3 gateway with AWS's default policy
  - the EKS API public and private (EKS's default), with Auto Mode's `system` pool alone
  - the four log groups with their retention
- **Cleanup:** it deletes the stack, checks the NAT parts gone, reaps the run (`reap --run <run> --apply`), and the
  Makefile's verify sweep runs. A detached watchdog reaps the run after 3 h.
- **Locks:** `hyperpod.lock` exclusive (one NAT frame at a time: the Elastic IP quota), and `stack-users.lock`
  shared.
- **The offline checks of the same template:** infra/'s jest tests (`make test-infra`, in `make test-tooling`) and
  `tests/unit/test_cluster_spec.py`.

## Foreign EKS cluster
A private EKS cluster that gpubox did not make, in the test account (`GPUBOX_AWS_ACCOUNT`, us-east-1), set up as a
person's own admin would. It is for trials by hand, and stays up until you delete it. So it bills about $0.40/h while
it stands (EKS $0.10, one NAT with its IP $0.05, the t3.nano SSM host, the Auto Mode node KubeRay runs on).
`tests/harness/foreign_eks.py` runs it, one cluster at a time.

- **Commands:**
  - `make foreign-eks-create` (about 20 min), `make foreign-eks-status`, `make foreign-eks-tunnel` (holds the API
    forward until Ctrl-C) and `make foreign-eks-delete` (then the verify sweep).
  - Each takes `.integration/locks/foreign-eks.lock` without waiting: create and delete exclusive, the tunnel
    shared.
  - So the lock refuses a delete while a tunnel holds the API. End the tunnel first.
- **The stack** (`infra/test-foreign/`, a CDK app beside infra's own, not shipped in the wheel, with jest checks in
  `infra/test/foreign.test.ts`):
  - The harness synthesizes it with infra's CDK CLI, then creates it with plain CloudFormation as the admin profile,
    with no service role.
  - It does not use `cdk deploy`. In an account with a CDK bootstrap stack (the shared test account has someone's),
    `cdk deploy` hands CloudFormation that stack's `cfn-exec-role`. That role then becomes the EKS cluster's creator
    admin, and the admin's kubeconfig gets 401.
  - The stack holds ec2.Vpc's defaults in 2 AZs with one NAT. The public subnets hold the NAT alone and carry no load
    balancer tag.
  - The Elastic IPs are shared with the cluster tiers, so create refuses when none is left.
  - It holds EKS Auto Mode (`1.36`, standard support, both built-in pools, Pod Identity built in, so no agent
    add-on).
  - The API endpoint is private only. You reach it through an SSM port-forward on 127.0.0.1 via a t3.nano with no
    public IP (infra/lib's `SsmHost`, gpubox's own tunnel code), with ingress only from the API's own security group.
  - The stack and the cluster are `foreign-eks-<run>`, tagged `test:harness=foreign-eks` and `test:run=<run>` and
    nothing `gpubox:*`. So gpubox's made-by-gpubox checks (`spec.made_by_gpubox`, `cluster_of_context`) never match
    it.
  - The cluster's creator (the admin role) is its admin.
- **The team member:** the role `foreign-eks-<run>-team`.
  - The admin role alone may assume it. It reads the EKS cluster, its Pod Identity associations and the `gpubox`
    stack, nothing else.
  - It has an access entry with no access policy, mapped to the Kubernetes group `ml-team`.
  - That group is bound to ONE Role in `gpubox-test`, exactly the rights
    `skills/gpubox-deploy/references/eks.md` lists (`preflight.RIGHTS` plus S3 mode's ServiceAccounts), and no
    cluster right.
  - Create adds the profile `foreign-eks-team` (`role_arn` + `source_profile` = your admin profile) to your AWS
    config (`GPUBOX_AWS_CONFIG_FILE`) between two marker lines. Delete removes them.
- **As the admin, after the stack:**
  - KubeRay 1.7.0 (`kube_harness.KUBERAY_VERSION`, its public chart) in `kuberay-system`.
  - The namespace `gpubox-test` with the private-only ResourceQuota (0 LoadBalancer, 0 NodePort), the Role and
    RoleBinding.
  - Then a self-check that the team may create RayServices in `gpubox-test` and nothing in `default`.
- **Files** (`.integration/foreign-eks/` in the main checkout, 0600):
  - `state.json`.
  - `admin.kubeconfig` and `team.kubeconfig`. Each context is named the cluster's ARN, as
    `aws eks update-kubeconfig` names it, with server `https://127.0.0.1:<port>`, the forward.
  - `aws-config`, the copy of your AWS config the kubeconfigs' `aws eks get-token` reads. Its `credential_process`
    runs under the real HOME, so it works from a scratch HOME too.
- **gpubox on it, as the team member:**
  - `make foreign-eks-tunnel` in one terminal.
  - Then, with AWS_PROFILE unset, `KUBECONFIG=.integration/foreign-eks/team.kubeconfig
    AWS_CONFIG_FILE=.integration/foreign-eks/aws-config HOME=<scratch>/home` (or your own HOME and
    `.integration/aws-config`).
  - `gpubox config set aws.profile foreign-eks-team`, `gpubox config set aws.region us-east-1`, then
    `gpubox doctor --context <arn> -n gpubox-test --json` (the context is `make foreign-eks-status`'s).
  - Doctor is ok with four warnings, all reads the team lacks on purpose: `kubernetes-version` skipped
    (eks:DescribeClusterVersions), `hyperpod` and `autoscaling` (sagemaker:ListClusters), `inference-addon` (a
    cluster-scoped CRD read) and `private-quota` (eks.md's rights have no ResourceQuota read).
  - A blank app plans in ConfigMap mode up to `app-not-written`. With `load`/`predict` written and one package in
    `requirements.txt` (S3 mode), the plan stops `pod-identity-missing`, the admin's step below.
- **Reaper:** `reap.foreign_eks_stacks` takes such a stack (name and both tags agreeing) as a frame stack (the
  pre-step, the 45-minute wait, its Auto Mode nodes by exact name).
  - The session sweep and `--verify` keep the run in `state.json`, and print `kept foreign-eks-<run>`.
  - `--run <run> --apply` takes it.
- **Delete:** DeleteStack (waited on), the reaper for the run, then read-only checks that no NAT, Elastic IP, VPC,
  instance (by `test:run` and by `eks:eks-cluster-name`), EKS cluster or team role of the run is left.
  - Then the files and the profile block go, `state.json` last.
  - It also deletes the `gpubox-eks-<id>` roles an admin made from `gpubox bootstrap print --eks` for this cluster.
    Those roles are outside the stack, and their trust naming the cluster's ARN proves them. Their associations go
    with the cluster.
- **A failed create** tears itself down and reaps its run.
  - `python -m tests.harness.foreign_eks create --keep` keeps it to debug by hand instead.
  - `create` again resumes it (a standing stack is kept), or you delete it. While you keep it, the sweeps keep it
    too, and it bills.
- **The admin's Pod Identity step** (S3 mode, `pod-identity-missing` at plan): `gpubox bootstrap print --eks -d <id>`
  in the app dir prints three `aws` lines. Run them as the admin: `AWS_CONFIG_FILE=.integration/aws-config aws
  --profile <admin test profile> ...` (or `AWS_PROFILE=<admin test profile>`).

## Coverage
- **The floor is 95%.** It applies to every file's line coverage, the total line coverage and the total function
  coverage.
  - The gate measures it on unit and integration combined, and shows each suite's own numbers next to it.
  - A function counts as covered when any of its lines runs (`tests/harness/covgate.py`, on `coverage json` output).
- **One data file per suite:** `build/unit.coverage`, `build/local.coverage`, `build/hub.coverage`,
  `build/containers.coverage`, `build/aws.coverage`, `build/k3d.coverage`, `build/eks.coverage` and
  `build/hyperpod.coverage`.
  - The containers tier also writes `build/containers-sglang.coverage` (the SGLang adapter inside its DLC) and
    `build/containers-train.coverage`, which `coverage-finish` joins.
  - The train file comes from `test_t1_train_driver.py`: the EKS training driver and the SageMaker launcher inside
    the Ray CPU image, with their lines recorded in the image's own Python.
  - With `GPUBOX_T2=1` one run also syncs `GPUBOX_OUT` to the kept bucket's own `runs/test-<run>/` prefix from
    Docker's default bridge, as the operator role under a put-only session policy, and deletes the keys.
  - `make coverage-offline` runs the k3d tier too.
  - `make coverage-finish` combines the aws, k3d, eks and hyperpod files only when they're there. So a branch end
    that ran no T2, or no EKS or HyperPod run, still combines.
  - Each run picks its file with `COVERAGE_FILE`, which overrides `[tool.coverage.run] data_file`. pytest-cov 7.1
    reads the data file through coverage 7.16's config, and `patch = ["subprocess"]` hands the same file to every
    measured child.
  - The files are named outside `build/.coverage.*` on purpose. Coverage's `combine`, `report` and `json` commands
    all combine every `<data file>.*` they find as a parallel fragment, then delete it.
  - `build/.coverage` (pyproject's `data_file`) holds the combined data, built with `coverage combine --keep` from
    explicit paths.
- **Summary lines:** `python -m tests.harness.covgate <coverage json> --summary <label>` prints one line per suite
  (line, function and file numbers against the floor, plus coverage's own total of lines and branches) and gates
  nothing.
- **`make test`** combines unit and local into `build/.coverage` and prints the summary line for unit,
  integration/local and the two combined.
  - It then gates the combined total with `fail_under` in `pyproject.toml`. That ratchet goes up as the offline tests
    grow and never goes down.
  - Each pytest run passes `--cov-fail-under=0`, so no suite is gated alone.
- **`make coverage`** runs every suite, each into its own file.
  - It prints the summary line for unit, for integration (local, hub, containers and aws, combined into
    `build/integration.coverage`) and for all of them combined into `build/.coverage`. Then it runs `make covgate`.
  - The hub, containers and aws suites sync the `models` group (the reference libraries). The containers suite needs
    Docker, and without it its tests skip.
  - The aws suite is real AWS and costs money. Integration/aws in practice, below, gives the costs.
  - Its aws step runs as `make test-aws` does: in parallel (pytest-cov combines the workers' data and their measured
    children's into `build/aws.coverage`), then the verify sweep.
- **After a failed T2:**
  - Run `make coverage-offline` first when `src/` changed. The old aws data is stale, so start `build/aws.coverage`
    fresh.
  - `make coverage-rerun T=tests/integration/aws/<file>` appends the one file's data.
  - `make coverage-finish` combines and gates once the aws data is complete.
- **`make covgate`** runs the 95% gate on `build/.coverage` as it stands: unit and local after `make test`, every
  suite (unit, local, hub, containers and aws) after `make coverage`.
- **Subprocesses are measured.** `[tool.coverage.run] patch = ["subprocess"]` covers the CLI children that the local
  and aws tests start.
- **AWS-calling code is covered by real integration/aws runs, never by stubs.**

## Which T2s a change needs
`make t2-related BASE=<commit>` runs only the T2s a change can affect, as `make coverage-rerun` runs one file: with
contexts, appended to `build/aws.coverage`, then the verify sweep. It runs
`python -m tests.harness.t2_select --base <commit>`, which prints the node ids, one per line, and why each on stderr.
If none is related, it prints "no T2 is related" and runs nothing. The full suite is about 13 hours of test time and
about $55 a run, most of it the GPU chain on p4d.

### How the selector reads a change

- **Contexts.** Each aws run with coverage (`make coverage`'s aws step, `coverage-rerun`, `t2-related`) records which
  test ran each line.
  - `--cov-context=test` labels the test process (`<node id>|setup`, `|run`, `|teardown`).
  - The aws conftest's `coverage_context` fixture sets `[run] context` to the node id in the config that coverage
    hands each child (`COVERAGE_PROCESS_CONFIG`, which `t2.env` passes on). So `t2.cli`, `t2.pty`, `on_pty` and
    `deploy_child.py` record under the test too.
  - The runs use `COVERAGE_CORE=ctrace`: on Python 3.14, coverage's default core (sysmon) records a line again only
    for the first test that runs it.
  - pyproject leaves `dynamic_context` unset, since pytest-cov raises `DistCovError` with it under xdist.
  - Every aws run also passes `--durations=0`, so each test's time is in the log.
  - `tests/integration/aws/test_t2_select.py` checks the contexts on a real pytest run, serially and under xdist.
- **What a changed path selects.**
  - The paths are those `git diff --name-only BASE...HEAD` lists, plus the working tree's changes and untracked
    files, plus every source and T2 file changed since the data's commit.
  - With stale data, a call added since the seed widens the selection until a reseed, which is fail safe.
  - A path's lines are the old side of `git diff -U0` from the data's commit to the working tree, so they're in the
    data's numbering.
  - A pure insertion whose non-blank lines are all indented counts as a line of the innermost function that holds
    the line before it and whose `def` is indented less than the insertion's least indent. So an insertion at a
    function's end selects its callers. Any other insertion counts the lines either side.
  - **A measured source file** (`src/gpubox/**` in the data), read at the data's commit (`git show`, then `ast`):
    - A function body line that ran: the tests whose contexts ran it.
    - A body line with no data (an `else:`, a closing bracket, a blank line), or a header line (`def`, a decorator):
      the tests that ran any line of that function's body.
      - The data alone misses these. A `def` line or a module constant records the import (outside every test, and a
        lazy import only under its first importer per process), not the callers, and `else:` records nothing.
      - A nested function's header also counts as a line of its parent's body.
    - A module-level or class-level line: the tests that ran any line of the file. So does an unindented insertion
      past a function's end, such as a new top-level function.
    - A new, deleted or binary file, or one unchanged since the data's commit, counts whole, as the tests that ran
      any line of it.
    - A changed line or file that ran only outside every test (at import, in a test process) selects every test.
  - **A rule** (`RULES` in `tests/harness/t2_select.py`), for what coverage can't see. A path takes every rule it
    matches, plus its measured tests:

    | Rule | Selects | Paths |
    |---|---|---|
    | `all` | every aws test | `src/gpubox/cfn/bootstrap.yaml` (a change updates the shared stack), `tests/integration/aws/t2.py` and `conftest.py`, `tests/reaper/**`, `tests/spike/conftest.py`, `tests/harness/ui_client.py` (the UI client of `t2.page` and the end-to-end T2), `pyproject.toml`, `uv.lock`, `Makefile` |
    | `deploys` | every test whose contexts ran a line of `build`'s body in `src/gpubox/ship/bundle.py`, which packs every app it deploys (not its module lines: every child that imports it runs those), and every `aws_gpu` test with no context. Every test if the data or the source has no `build` | what only a bundle carries: `src/gpubox/serve_runtime/**`, `src/gpubox/templates/**`, `tests/fixtures/**` |
    | `gpu` | every `aws_gpu` test | what only the GPU chain runs: `src/gpubox/engines/**`, `src/gpubox/engines.lock.json`, `src/gpubox/contracts/engine_args.py`, `src/gpubox/targets/sagemaker/engine_env.py`, `src/gpubox/invoke/sse.py` |
    | `none` | nothing | `docs/**`, `skills/**`, `tests/unit/**`, `tests/integration/{local,hub,containers}/**`, `scripts/**`, `README.md`, `.ruff.toml`, `.gitignore`. `test_t2_select.py` checks that no module under `tests/integration/aws` imports from those test directories, apart from two offline tests in `test_t2_p6_session_policy.py`. |
  - **A file a module or a T2 reads** (`READERS`), which coverage can't see: what a change to all of the reader would
    select.
    - For a source reader, that's every test that ran any line of it, plus every `aws_gpu` test with no context.
    - For a T2, its own tests.
    - Every test if the data doesn't measure a source reader.
    - A path's readers add to its rules (`docs/spikes/p6/**` is also `none`).
    - `src/gpubox/engines.lock.json`: `engines/images.py`, and `test_t2_regions.py`.
    - `src/gpubox/engines/*.json`: `engines/__init__.py`.
    - `src/gpubox/engines/freeze/*`: `ship/vendor.py`.
    - `src/gpubox/instances.json`: `instances.py`, `test_t2_p6_instance_cap.py`, which checks the test stack's
      `AllowedInstanceTypes` (`aws_stack` sets those from `tests/harness/testenv.py`'s `TEST_TYPES`, and
      `TrainInstanceTypes` from `TEST_TRAIN_TYPES`), and `test_t2_regions.py`.
    - `scripts/sagemaker_rates.py`: `test_t2_regions.py`, which checks the catalog (rates, hardware and quota codes)
      against AWS.
      - The script is the catalog's maintainer step. `write` generates `instances.json` from read-only AWS reads
        (bulk GetProducts per region and kind, DescribeInstanceTypes and ListAWSDefaultServiceQuotas per region).
        `check` exits 1 naming any drift. No test runs `write`.
      - The unit tests check the committed file's invariants (`tests/unit/test_sagemaker_rates.py`) and that today's
        fixtures still get ml.g6.xlarge and ml.c6i.xlarge (`tests/unit/test_instance_walk.py`).
    - `docs/spikes/p6/**`: `test_t2_p6_session_policy.py`, which asserts its record equals `s8-rerun.json`.
    - On the seed's data, `engines.lock.json` selects 46 of the 83 tests and `instances.json` 57, the TEI CPU,
      own-image and plan-only T2s among them. Under the `deploys` rule alone, `engines.lock.json` would select 43
      and miss those.
  - **A T2 test file** (`tests/integration/aws/test_t2_*.py`): its own tests.
  - **Any other path:** every test.

### When the selector can't tell

- **Fail safe.** A path in neither the data nor the rules selects every test.
  - The selector picks a test with no context in the data (new, or never run with contexts) wherever contexts
    decide: a measured file, `deploys`, or a source reader.
  - An `aws_gpu` test with no context is the exception. The `gpu` and `deploys` rules and the source readers decide
    it, since a full GPU run is expensive and its paths are few and known.
  - Every GPU test runs on `ml.p4d.24xlarge` at $25.2513/h, not `ml.g6.xlarge`. So the cost table's own rows add to
    about $167 for the chain (`test_t2_fill_node` about $76 on its own, the layout benchmark about $56.40, the vLLM
    T2 about $27). The rows without a figure are on top of that.
  - If you deselect the layout benchmark, a run that only needs to prove the images costs about $56 less.
  - Until a GPU run's contexts are in the data, a line in a shared module (sizing, select, target) that only the GPU
    chain runs selects no GPU test. So the GPU chain still runs at the end of a plan.
  - Without the data or its commit file, the selector stops (exit 2) and runs nothing.

### The selection data

- **The data:** `build/aws-contexts.coverage`, with the commit it ran at in `build/aws-contexts.commit`. `--data`
  names another file, and its commit file is beside it, `.commit` for `.coverage`.
  - With no `--data` and no file in `build/`, the selector reads the main checkout's
    `.scratch/archive/t2-selection/aws-contexts.coverage` and its `.commit`, so a fresh worktree needs no copy
    (`test_t2_select.py` checks this in a real worktree).
  - That archive path is the canonical data: each reseed replaces it, and nothing else does.
  - **Reseed** after a full `make coverage`: copy `build/aws.coverage` to the main checkout's
    `.scratch/archive/t2-selection/aws-contexts.coverage`, and the commit that run was at (`git rev-parse HEAD`) to
    its `aws-contexts.commit`.
  - **Read a long run while it goes.** The worker that ran a phase appends every non-passing phase to
    `.integration/outcomes.ndjson` (`testenv.outcomes_path`, the aws conftest's `pytest_runtest_logreport`), one JSON
    line of node id, phase, outcome and the tail of the error.
    - pytest-xdist hands a worker's output to the controller only at the end. Without this file, a suite that takes
      most of a day keeps every error to itself until it finishes.
    - `tail -f` it, or `jq -r '.nodeid + " " + .when + " " + .outcome' .integration/outcomes.ndjson`.
  - **Never launch a paid aws run by hand without the contexts.** A bare `pytest -m aws` records none. The run then
    proves its change and leaves nothing for the next one. Only a full aws run can reseed, so the suite gets paid for
    twice.
    - The instrumented form is `make coverage`'s, and `coverage-rerun` and `t2-related` carry it too:
      `COVERAGE_FILE=build/aws.coverage COVERAGE_CORE=ctrace GPUBOX_T2=1 uv run --group dev --group spike --group
      models pytest -n 3 --dist loadgroup --no-loadscope-reorder --max-worker-restart 0 -m aws tests/integration/aws
      --cov --cov-fail-under=0 --cov-context=test --cov-report=`.
    - The C tracer is not optional: Python 3.14's default core records a line again only for the first test that runs
      it.
    - **Add `TMPDIR=$(CURDIR)/.integration/tmp`**, as `make test-aws` and `make coverage` do. Without it a big stage
      fails: `test_t2_sglang`'s video leg refuses to stage 5.2 GB on a tmpfs `/tmp`. That refusal is the harness
      working, before any AWS call.
  - Copy `build/aws.coverage` only if no `coverage-rerun` or `t2-related` appended to it at another commit. Line
    numbers from two commits don't mix.
  - Known limit: the stale-data widening counts `src/` and T2 files changed since the data's commit, but not the
    harness or helper files (`t2.py`, `tests/harness/helpers.py`).
    - So if one of those added a call after the seed into a src function that a branch then edits, the test it
      serves is missed. Reseed after a harness change that adds such a call.
  - **What a seed run covers:** every T2 except the three p4d ones (`test_t2_vllm.py`, `test_t2_vllm_tp.py`,
    `test_tei_on_gpu_...`), with `-n 6` and `GPUBOX_AWS_MAX_INSTANCES=6` and 6 slots, plus the four Bedrock T2s.
    - That is 83 tests in about 5 hours at `-n 6`, and its verify sweep must leave nothing.
    - Rerun a failed test with `--cov-append`. Two failures are known: `test_t2_ray_cuda` meets ml.g6.xlarge
      InsufficientInstanceCapacity after about 37 min, and the reaper's ListModels throttles at `-n 6`, which the
      reaper retries adaptively.
    - `test_t2_logs`' probe group is `/aws/sagemaker/ProcessingJobs`, because the shared
      `/aws/sagemaker/TrainingJobs` group is readable.
    - The data holds contexts for 78 tests. The CLI-driven `test_cli_end_to_end_hero` carries 883 `cli.py` lines
      under its own node id, so the children are labelled.
    - The per-test durations are in the archived run log.
  - **On real edits:** a one-line change in `teardown.delete_streams` selects 6 tests (the training T2s that ran it)
    of the 83, and a docs-only change selects none. Any uncommitted change to the selector itself selects all, which
    is fail safe.

### Why there is no shared deployment

- **No shared read-only deployment.** Only 9 tests just read what they deploy, and only `test_t2_vendored` runs on
  the hero unchanged, so a shared hero saves about one CPU deploy (15 min, $0.05).
  - Making it work needs an xdist group or cross-process locks, and the hero's HOME copied into each reader.
  - It also needs the warm preset against the 14.7 min idle tail, and the hero holding `t2.lock` and an instance
    slot for its whole life.
  - And the hero must be down before `test_deploy_serves_then_down_leaves_nothing`, whose second `down` needs no
    other holder of the hero's blobs.
  - That costs more than it saves. If that is wrong, it costs about 15 min and $0.05 per full run.

## Test configuration (`.env`)

### Where it lives

- **Where it lives:** the account, profile names, role, cluster and namespaces the real-AWS tests use aren't in the
  repo (working-rules). They live in `.env` at the repo root, which git ignores (so do `.env.*`, except
  `.env.example`).
  - The committed `.env.example` lists every variable with a placeholder and a one-line comment: copy it to `.env`
    and complete it.
  - A worktree under `.worktrees/` without its own `.env` finds the main checkout's, because python-dotenv searches
    up from the working directory.
- **Loading:** `tests/conftest.py` loads it once with python-dotenv
  (`load_dotenv(find_dotenv(usecwd=True), override=False)`), so a variable already set in the shell wins.
  - `tests/harness/testenv.py` is the one reader for the test tree (`sm.py`, `t2.py` and the conftests).
  - The standalone reaper loads `.env` the same way and has its own reader (`_env`), so it imports nothing from
    `gpubox` or `tests/spike`. From `tests/harness/testenv.py` it takes where your profiles live, the profile check
    (`missing`) and the local folder (below).
- **Local files (`.integration/`):** the tests' local files live in one folder at the root of the main checkout,
  which git ignores, and nothing goes into your home folder:
  - `.integration/locks/` (mode 700, made on demand): the empty lock files that coordinate the real-AWS tests
    (Parallel runs, below).
  - `.integration/evidence/`: the records T2 tests write each run, redacted, instead of rewriting tracked evidence
    (`test_t2_p6_session_policy.py`'s `s8-rerun.json`, and `GPUBOX_SPIKE_RECORD`, below).
  - Anything else you choose to keep there, such as an AWS config with your test profiles
    (`GPUBOX_AWS_CONFIG_FILE=.integration/aws-config`). The tests generate nothing else in it.
  - Every worktree uses the main checkout's folder, so the locks serialise tests across worktrees.
  - `tests/harness/testenv.py` `local_dir()` is the one place that resolves it: `GPUBOX_TEST_LOCAL` if set, else
    `.integration` in the main checkout (`main_checkout()`: the folder above the repo's common git dir,
    `git rev-parse --path-format=absolute --git-common-dir`), else `.integration` in the checkout itself.
  - `tests/unit/test_no_home_test_paths.py` fails if a file under `tests/` builds a `~/.gpubox*` path (other than
    gpubox's own `~/.gpubox`) in the real home.

### Variables

- **Variables:**
  - The AWS settings are named `GPUBOX_AWS_*`, so gpubox may support another platform later. The few that aren't AWS
    keep `GPUBOX_TEST_*`.
  - `GPUBOX_AWS_PROFILE` (required): your admin profile for the test account. `GPUBOX_AWS_RO_PROFILE` (optional): a
    read-only profile for it.
  - `GPUBOX_AWS_ACCOUNT` (the account pin) and `GPUBOX_AWS_REGION` (default `us-east-1`, and `us-west-2` in the shell
    runs a session in the second region, whose kept stack is the harness's own there).
  - `GPUBOX_AWS_ADMIN_ROLE`: the role the admin profile assumes, which the session stack trusts as
    `DeployPrincipals`.
  - `GPUBOX_AWS_LLM_INSTANCE` (optional, default `ml.p4d.24xlarge`, every GPU test on p4d, not `ml.g6.xlarge`): the
    instance type of the LLM and embedding T2s' GPU deployments.
    - Those are `test_t2_vllm`, the GPU half of `test_t2_tei`, the GPU cases of `test_t2_plan_engines`,
      `test_t2_vllm_tp`, and `test_t2_vllm_layout`, which skips unless the type has 8 GPUs on NVLink.
    - Use one of the test account's GPU types only (`tests/harness/testenv.py` `TEST_TYPES`, and
      `harness.llm_instance` refuses another).
    - On `ml.p4d.24xlarge` (8 x A100 40 GB, $25.2513/h, billed whole) each model of the other tests fits one GPU, so
      their copy reserves one of the eight.
    - `test_t2_vllm_tp` reserves 2 GPUs (tensor parallel 2). So it skips on a type with fewer than 2 GPUs,
      `ml.g6.xlarge` included.
    - `test_t2_vllm_tp` also needs its staging directory (the test HOME's `~/.gpubox/staging`, under pytest's
      basetemp, so under `TMPDIR`) on a disk path (Tensor parallel on SageMaker, below). Its endpoint quota
      (`L-09F79647`) must be at least 1.
    - The test stack's `AllowedInstanceTypes` override allows only `TEST_TYPES` (ml.c6i.xlarge, ml.g6.xlarge and
      ml.p4d.24xlarge), and its `TrainInstanceTypes` override only `TEST_TRAIN_TYPES` (ml.c5.xlarge and
      ml.g6.xlarge), never the whole catalog (`tests/spike/conftest.py` `wanted_parameters`).
    - Nothing uses, updates or deletes a kept stack without gpubox:app=test-fixtures (`kept_stack_needs_update` and
      `require_test_stack`, the aws conftest's `stack_parameters`, and the reaper's `--delete-stack`, all through
      `reap.foreign_stack`).
    - The template's default for both is `ml.*`. Smaller models keep their own types.
    - These scale with the GPU: the hang-up's prompts ahead (`tests/harness/helpers.py` `stream_ahead`), the KV check
      (the plan's own), and the vLLM cores warning and the billed-whole warning (the type's own facts).
    - TEI's GPU rate also scales, and it re-pins `REF_IPS["gpu"]` only on ml.g6.xlarge. Another GPU records under its
      own key, and only an overestimate is a finding.
  - `GPUBOX_AWS_LAYOUT_BUDGET_USD` (optional, default 65): the layout benchmark's cap in dollars
    (`test_t2_vllm_layout`, below).
    - It keeps the layouts whose estimate fits, in priority order (`tests/harness/helpers.py` `layouts_within`: $65
      keeps all 8, about $56.4, and $45 keeps the first 6).
    - Before each layout it skips one whose live projection (this layout and every higher priority still to run, at
      the last served layout's minutes) would pass the cap.
    - The cap is soft: an admitted layout runs to its end, so a hang with no fatal line can bill about 30 min past
      its estimate.
  - `GPUBOX_AWS_CONFIG_FILE` and `GPUBOX_AWS_SHARED_CREDENTIALS_FILE` (optional): where your profiles live
    (Credentials, below).
  - `GPUBOX_TEST_HF_TOKEN` and `GPUBOX_TEST_HF_PRIVATE_REPO` (optional): your own Hugging Face read token, and your
    tiny private repo (`<user>/<name>`), for the gated and private repo tests in Integration, hub.
    - Personal data: `.env` only, which the guard checks.
    - Without them those tests skip. gpubox itself never reads either variable, and the offline tiers drop
      `GPUBOX_TEST_HF_*` from the environment.
    - Without a private test repo the two private-repo tests skip. Private repos take the gated path's code.
  - `GPUBOX_TEST_LOCAL`: the local folder (default `.integration/` in the main checkout). Set it only to use another
    folder.
  - `GPUBOX_SPIKE_RECORD=1` (a switch, not in `.env`): a T2 run of `test_t2_p6_session_policy.py` refreshes the
    tracked `docs/spikes/p6/s8-rerun.json`.
    - Without it the run writes its record to `.integration/evidence/`, and fails if any field but the run ID differs
      from the tracked file's. So a full run leaves the tree clean, and a changed result fails loudly.
    - A run that stops early still records `passed: false`.
  - The same switch makes a run of `test_t2_vllm_tp.py` refresh the tracked `docs/spikes/te/vllm-tp.json`. Without it
    the run writes `.integration/evidence/vllm-tp.json` and compares nothing, since timings differ every run.
  - It also makes a run of `test_t2_vllm_layout.py` write the tracked `docs/spikes/te/vllm-layout.json`, once every
    fixture is down. Without it the run writes `.integration/evidence/vllm-layout.json`.
    - `tests/unit/test_layout.py` pins target.py's `LAYOUT_RULE`, `EP_FIRST` and `LAYOUT_MEASURED` to what `derive`
      makes of the tracked file (the defaults while there is none).
  - `GPUBOX_TEST_PROTECTED_K3D`: comma-separated local k3d clusters that tests must never touch.

### When a value or a profile is missing

- **Missing values:** a real-AWS test whose values aren't set skips with the reason
  (`set GPUBOX_AWS_ACCOUNT in .env (see .env.example)`), and the reaper exits 2 with that message.
  - A value still set to `.env.example`'s `<placeholder>` counts as missing.
  - Unit and integration/local need no `.env` at all.
- **Missing profiles:** a profile `.env` names that your AWS files don't have skips the same way:
  `profile '<name>' isn't in <path>; create it (any method, e.g. aws configure sso) or set GPUBOX_AWS_CONFIG_FILE in .env`.
  - The read-only profile is optional for T2, where only the test that uses it skips without it. The spikes need it.

### The guard and the placeholders

- **The guard** (`tests/unit/test_no_account_info.py`, in the unit suite and in `make lint`, so the pre-commit hook
  runs it too). It fails when:
  - a tracked text file (or an untracked one git doesn't ignore) holds a 12-digit number that isn't in
    `tests/data/allowed_account_ids.txt`, which lists the AWS-owned accounts and the placeholders, each with its
    reason
  - `.env` is present and a tracked file holds one of its `GPUBOX_AWS_*` or `GPUBOX_TEST_*` values (other than the
    public defaults `.env.example` itself gives, and the two AWS file locations, which are paths) or this machine's
    home path
  - `.env`, or any `.env.*` but `.env.example`, is tracked.
- **Placeholders** for docs, plans and spike evidence:
  - `<test-account>` or `<account-id>` for IDs (`<retired-account>` and `<eks-test-account>` for the other two).
  - `gpubox-<account-id>-us-east-1` for the bucket, and `arn:aws:iam::<account-id>:role/…` for ARNs.
  - `<home>` or a relative path for local paths, and `<admin test profile>` for profile names.
  - Redact spike evidence JSON by value only, so it stays valid with every other field unchanged.

## Credentials and the account pin
- **Profiles:** your own AWS profiles, made any way you like, named in `.env`.
  - `GPUBOX_AWS_PROFILE` (admin) and `GPUBOX_AWS_RO_PROFILE` (read-only) for the test account in `.env`
    (`GPUBOX_AWS_ACCOUNT`). **Every AWS test, CPU and GPU, runs there**.
  - The profiles for `<retired-account>` are retired.
- **Where they live:** the standard AWS SDK chain. Nothing is generated.
  - `tests/harness/testenv.py` `aws_config()` is `GPUBOX_AWS_CONFIG_FILE`, else `AWS_CONFIG_FILE`, else
    `~/.aws/config` of the real home (read when `tests/harness/testenv.py` is imported, before a fixture moves
    HOME).
  - `aws_credentials_file()` is the same with `GPUBOX_AWS_SHARED_CREDENTIALS_FILE`,
    `AWS_SHARED_CREDENTIALS_FILE` and `~/.aws/credentials`.
  - A relative path is from the main checkout, so `.integration/aws-config` works from every worktree.
  - To keep test profiles out of `~/.aws/config`, put them in any file and name it in `.env`. Nothing writes to
    `~/.aws`.
- **Loading:** the harness, the spikes and the reaper give both files to botocore (`config_file`,
  `credentials_file`), and the CLI children get them as `AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE` (T2,
  below).
  - From a shell, prefix the CLI with `AWS_CONFIG_FILE=<that file>` when it isn't `~/.aws/config`, and use `aws ...`
    on this machine.
  - Tests never use or switch the `default` profile.
- **Account pin:** every session checks `sts get-caller-identity` and refuses any other account before its first call.
- **Parallel runs:** `make test-aws` runs T2 tests side by side (Integration/aws in practice, Parallel runs).
  - Different spike modules may run in parallel from separate sessions, and `.integration/locks/<module>.lock` locks
    each module. Within one session the spikes run serially.
  - A spike also holds `gpu.lock` when it's on the GPU type (`aws_gpu`), and an instance slot for each instance it
    can hold (`aws_instances(n)`), the cap T2 shares (Integration/aws in practice, The instance cap).
  - A sweep (`reap --apply` with `--all-test`, `--include-fixtures` or `--delete-stack`, and `reap --verify`) checks
    that no test session is running (below).

## Reaper

### How to run it
- `python -m tests.reaper.reap --run <run_id>` lists what a run left. Add `--apply` to delete it and verify.
- `--all-test` covers every `gpubox:app=test-*` resource except `test-fixtures`.
- **Bedrock application inference profiles:** the reaper finds them by tag and reaps them first
  (`inference-profile`: nothing depends on them).
  - The name sweep also lists `gpubox-*` APPLICATION profiles. It takes one only when its own `gpubox:app=test-*` tag
    confirms it, never by name alone, because a real deployment's profile starts `gpubox-` too.
- `--include-fixtures` adds the fixtures. Run it by hand only to clean up after a crash or once testing ends.
  - The `aws_stack` fixture's last session out sweeps as `--all-test` does, never the fixtures.
- `--verify` is the sweep `make test-aws` runs after every run (Verify sweep, below). It runs `--all-test --apply`,
  then exits 1 and names every `test-*` resource it found, whether or not it could delete it.
  - It refuses `--include-fixtures`, `--delete-stack`, `--force` and `--prefix`. So it never deletes the kept stack,
    its `weights/` and `bundles/` caches, the fixtures or a live session's resources.

### Credentials and the account
- The reaper is standalone. It imports nothing from `gpubox` or `tests/spike`.
- It pins the test account in `.env` (`GPUBOX_AWS_ACCOUNT`) and its region before any call.
- It loads `.env` itself. It exits 2 when the account or the admin profile isn't set, or the profile isn't in your AWS
  files.

### Parallel runs
- **No sweep under a live session.** Whenever `--apply` comes with `--all-test`, `--include-fixtures` or
  `--delete-stack` (and with `--verify`), the reaper takes `.integration/locks/stack-setup.lock`
  (`$GPUBOX_TEST_LOCAL/locks` when that is set).
- It then probes `stack-users.lock` with `LOCK_EX|LOCK_NB` exactly as `aws_stack`'s last session out does.
- A running T2 or spike session holds that lock shared. The reaper then refuses ("another test session is running")
  before any AWS call, unless you give `--force`.
- Every sweep without a run id (its S3 part is `spike/` whole) takes the lock (`reap.sweep_needs_lock`).
- A `--run <id> --apply` reap of one run's own resources needs no lock. So its `--prefix` never names the whole
  bucket or a key under `weights/`, `bundles/` or `leases/`.
  - There it names only the run's own `weights/test-<run>/` and `bundles/test-<run>/`, because parallel sessions hold
    leases on those.
- `--run` refuses an empty or blank run id (say `--run "$RUN"` with `RUN` unset), which would make `spike/` whole one
  run's.

### What the reaper owns, by name and tag
- **T2 source buckets and KMS keys** (`test_t2_local_weights`): the kinds `src-bucket` and `kms-key`.
  `_source_sweep` finds them for the session sweep and `--verify`. A `--run` takes one only when its tag is
  `test-<run>`.
  - It takes only a `gpubox:app=test-*` resource (never `test-fixtures`) in us-east-1 or us-west-2, with no `aws:` or
    `gpubox:deployment` tag (a frame's). A bucket must also carry the name `gpubox-test-src-*`.
  - `_delete` checks again (`source_refusal`).
  - The reaper empties a bucket of every version and delete marker, then deletes it.
  - It schedules a key not pending deletion for deletion in 7 days (KMS's minimum). It does not list a key pending
    deletion, and that key counts as gone for `--verify`.
  - Delete order: after `s3-object`, before `iam-role`.
- **Finding:** the reaper uses the Resource Groups Tagging API, plus a name sweep (`gpubox-<run>*` models, endpoint
  configs, endpoints, ICs and alarms).
  - A name match is deleted only when its tags confirm `gpubox:app=test-*`.
  - Scalable targets and log groups are matched to the IC and endpoint names it found.
- **IAM test roles:** a test's short-lived role is `gpubox-test-<run>`, tagged `gpubox:app=test-<run>`. With one
  gpubox role, no T2 test makes such a role.
  - The reaper takes a `gpubox-test-*` role only with a `test-*` tag (never `test-fixtures*`), inline policies first,
    after everything else.
  - It keeps and reports a role that the kept stack's `DeployPrincipals` still names (each entry trimmed, as
    CloudFormation trims them), as `named by the gpubox stack's parameters`, and never deletes it. Every later stack
    update would otherwise fail on an invalid principal.
  - While the stack's status ends in `_IN_PROGRESS` or `_FAILED`, the reaper keeps every test role (`the gpubox stack
    is <status>`), since an update or rollback in flight may yet name one.
  - Restore the stack's parameters first, and the next reap takes it.
- **Training runs:** a training T2's deployment starts `test-` (`t2.init_train`), so its outputs are
  `runs/test-<...>/`.
  - The session sweep (`--all-test`, `--verify`) takes `runs/test-` whole, matched by the deployment ID's prefix alone
    (S3 objects carry no tags). That is safe, because the bucket's own tags prove it the harness's first, and the
    sweep holds the session lock.
  - One run's reap never takes `runs/test-` whole, and `--prefix` takes only `runs/<run>/` (never `runs/` or another
    run's).
  - Its jobs, their trial components and their streams in the shared `/aws/sagemaker/TrainingJobs` group go by the
    test tag (streams only of a job it found, or of `gpubox-<run>-*` for one run).
  - `datasets/<digest>/` is shared like `weights/` and `bundles/`: refused as a `--prefix`, taken whole only by
    `--include-fixtures`, and `--verify` names one no lease holds.
- **Leases** (`leases/<blob key>/<deployment>`, interfaces 5.7) of live non-test deployments are never reaped.
  - `--run <id>` takes that deployment's own leases and the made-up `test-<id>-*` leases a test wrote.
  - `--all-test` takes the leases of the test deployments it found (by their `gpubox:deployment` tag) and every
    `test-*` lease.
  - Only `--include-fixtures` sweeps `leases/` whole.
- **Marked deployments:** `T2.cli` marks every deployment a test's gpubox made in `.integration/deployments/<id>`.
  - The session sweep takes a marked deployment's leases and its own `bundles/eks/<id>/` copies. An EKS test
    deployment's ID has no test prefix, and once its cluster is gone it has no tagged resource.
  - It clears the marks after a sweep that leaves nothing.
  - Both sweeps take a spike's `leases/spike/<run>/`.
- **The HyperPod tier's cluster:** `gpubox cluster create --name test-<run>` makes the stack and the HyperPod cluster
  `gpubox-<deployment>`, tagged `gpubox:app=test-<run>` and `gpubox:deployment=test-<run>-<hex6>`.
  - They are the reaper's only when the name is exactly `gpubox-` plus that deployment tag and both tags agree
    (`reap.frame_owned`). It never matches any other HyperPod cluster in the shared account, whatever its tags.
  - `gpubox cluster delete` deletes them first, and the reaper is the backstop.
  - The reaper finds the cluster through the tagging API, which lists `sagemaker:cluster`, and also by name (`--run`:
    the listed `gpubox-test-<run>-*`, and the sweep: every `gpubox-test-*`). It then proves it by its tags, in case
    the tagging API lags.
  - It deletes the cluster's task governance compute allocations before DeleteCluster.
  - AWS says delete HyperPod first, then EKS. So `hyperpod-cluster` (DeleteCluster, until DescribeCluster says
    `ResourceNotFound`, up to 30 minutes) goes first of all.
  - The reaper empties and deletes the lifecycle bucket `sagemaker-gpubox-<deployment>` right before the stack
    (`frame-bucket`: the listed `sagemaker-gpubox-test-<run>-*` with `--run`, every `sagemaker-gpubox-test-*` for the
    sweep, its name and tags agreeing).
  - The frame stack goes after the SageMaker kinds and before its leftovers (up to 45 minutes). Its delete takes the
    EKS cluster, its add-ons and access entries, the SSM instance, the endpoints, the VPC, its security group and the
    frame's roles.
  - Each DeleteStack first deletes the stack's EKS cluster's Pod Identity associations and its VPC's `available`
    network interfaces (found through the stack's own resources). The reaper deletes a `DELETE_FAILED` stack again on
    the next poll.
  - The pre-step is best effort: it logs an association or interface it can't delete, and still sends DeleteStack. So
    one stuck interface never leaves the frame billing for 45 minutes.
  - Then come HyperPod's log groups (`/aws/sagemaker/Clusters/gpubox-test-<run>-<hex6>/<id>`). `--run <run>` takes
    that exact pattern.
  - `--all-test` and `--verify` take a log group only when a frame they found proves it (its `<id>` is a kept
    cluster's, or its name a frame stack's). They keep any other as stuck (`not proven the frame's: reap --run
    <run>`), which `--verify` names.
  - Then come the per-session ECR repositories, `spike/<run>/`, and the tagged roles. The S3-mode apps'
    `gpubox-eks-<deployment>` is among them only with both the tag `test-<run>` and the harness's marker
    `gpubox:test-role=pod-identity` (a person's own role never has it). `--verify` fails and names each one while it
    exists.
  - The one thing the reaper can't see is a role whose session died between `create-role` and `tag-role`, which is
    untagged. So the test records that role's name before the create-role and tags it right after, and `Frame.down`
    deletes every recorded name, whatever its tags.

### Delete order
- **Delete order** (spec section 4):
  1. the HyperPod cluster
  2. scalable targets (their policies and scheduled actions first)
  3. alarms
  4. inference components
  5. endpoints
  6. endpoint configs
  7. models
  8. the frame's lifecycle bucket (emptied first), then test stacks (the frame, with its pre-step)
  8a. `auto-node`: a live EKS Auto Mode instance tagged `eks:eks-cluster-name` with a frame name the reaper proved its
     own (terminated, and its stack's delete normally takes it). One of another test frame's name is listed stuck for
     `--verify`, never deleted
  9. log groups
  10. `spike/<run>/` S3 objects, then single keys (leases)
  11. T2 source buckets (`src-bucket`), then their KMS keys (`kms-key`)
  12. `gpubox-test-*` and `gpubox-eks-hp-*` IAM roles
- **Verify:** the reaper retries each delete on every poll until Describe says "Could not find", for up to 15 minutes
  (30 for a HyperPod cluster, 45 for a frame stack: `reap.deadline_of`).

### Cleanup and the fixtures
- **Stack cleanup:** `--all-test --include-fixtures --apply --delete-stack` empties the bucket, then deletes the
  `gpubox` stack (bucket and roles) and waits until it's gone.
  - It refuses outside the test account.
  - It refuses a `gpubox` stack without `gpubox:app=test-fixtures` (one the harness didn't make) and names it
    (`reap.foreign_stack`).
  - It also refuses if the bucket isn't empty.
  - With `--include-fixtures` or `--delete-stack` that stack check runs before the reaper finds or deletes anything
    (`reap.fixture_refusal`).
- **The bucket's tags:** the reaper picks the bucket by name, so the bucket's own tags count too.
  - It lists and deletes nothing in a bucket without `gpubox:app=test-fixtures` (`reap.foreign_bucket`, in `find`
    through `bucket_sweep` and again in `_delete` through `delete_refusal`).
  - A tag read that fails (an `AccessDenied`: the admin profile needs `s3:GetBucketTagging`) refuses that bucket only
    and names the error.
  - The sweep of the endpoints, models and the rest goes on, and the reaper reports a refused S3 item as still there.
  - `--verify` fails and names the bucket when it couldn't look in it.
  - `--verify` also names every leftover it found.
- **Where the bucket's tags come from:** the template gives the bucket no Tags of its own. The bucket carries the
  stack's tags, which CloudFormation copies onto the resources it makes, and the harness creates the stack with
  `gpubox:app=test-fixtures`.
  - Every session checks this once, before its first test. The check is `aws_stack` (after its stack step, which makes
    the bucket on a fresh account) and the ft and ds spikes' own.
  - The check stops with the reason and a fix when the bucket's tags don't prove it is the harness's (`bucket_stop`).
  - Without that check the reaper would find nothing in the bucket, and every check of what a test left there
    (`T2.standing`) would pass without looking.
- **The spike stacks** (`gpubox-ft-spike`, `gpubox-ds-spike`) are created, updated and deleted only with their own
  fixture tag (`spike_stack_refusal`).
- **In every spike test:** the test calls `sm.teardown(run)` in `finally`, and fails if anything is left.
- **Backstop:** the bucket expires `spike/` objects after 2 days.
- **Fixtures** (`gpubox:app=test-fixtures`: the `weights/` and `bundles/` caches, their `leases/`, and the `gpubox`
  stack) stay up between test sessions.
  - `aws_stack` creates the stack if it's missing and updates it in place when the template differs. It never deletes
    it.
  - Each test reaps its own resources, and the last session out reaps any per-run `test-*` leftovers.
  - Delete the stack plus cache once testing ends, with `--all-test --include-fixtures --apply --delete-stack`.

## Part A in practice (M1a)
- **Unit and integration/local (`make test`):** neither suite can reach an account. An autouse guard in
  `tests/conftest.py` (`offline_tier`) clears every way botocore finds credentials or a role, container and
  web-identity credentials included.
  - It turns instance metadata off and points the AWS config files at nothing, for every test not marked `aws` or
    `network`.
  - "The AWS config files" are:
    - botocore's `AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE`
    - `.env`'s `GPUBOX_AWS_CONFIG_FILE` and `GPUBOX_AWS_SHARED_CREDENTIALS_FILE`, which `aws_config()` takes first
    - the copies `tests/spike/sm.py`, `tests/integration/aws/t2.py` and `tests/reaper/reap.py` resolved at import,
      during collection
  - So no offline test finds a real profile or runs its `credential_process`. This matters most in the tooling tier,
    which has no socket guard (`test_t2_harness.py::test_an_offline_test_finds_no_real_aws_profile`).
  - The two suites cover:
    - the unit tests
    - real subprocess writers for the concurrency and SIGKILL tests
    - a real pty for the consent prompt
    - real uvicorn on 127.0.0.1 and ::1 with httpx for `gpubox ui` (`tests/integration/local/test_ui_listen.py`:
      every loopback Host, foreign ones refused, and the ::1 cases skip on a machine with no IPv6 loopback)
    - Playwright's headless Chromium from `~/.cache/ms-playwright`, when it's there, loading the page `gpubox ui`
      opens and its localhost and `[::1]` links (`tests/integration/local/test_ui_browser.py` skips without it)
      - Its helpers are `tests/harness/browser.py` (the DevTools-protocol driver, `visit` and `editor`), shared with
        the dashboard T2, which fails without the shell rather than skipping.
      - Each page it opens records its CSP violations, and the dashboard's home and Overview tests assert there are
        none.
    - `gpubox ui --host`'s opt-in binds (0.0.0.0, ::, one address), only inside a fresh user, network, mount and UTS
      namespace (`unshare -rnmu`)
      - That namespace's one interface is lo, with documentation addresses on it (192.0.2.10, 2001:db8::10,
        fe80::10) for a machine's interfaces, and the hostname `gpubox-test-host`.
      - The driver is `tests/integration/local/test_ui_exposed.py`, which drives `netns_child.py`. That child refuses
        to run in the test's own network or mount namespace, or in one with any other interface.
      - A test that needs the machine's names to resolve somewhere (elsewhere, as a hostile resolver would answer, or
        to an FQDN of its own) bind-mounts a private `/etc/hosts` in that mount namespace. Nothing touches the real
        one. So nothing outside the machine can reach what they bind.
      - They skip, with the reason, where user namespaces are unavailable (or `unshare` or `ip` is missing).
      - The same namespace turns IPv6 off on lo for the IPv4-only fallback, and narrows `ip_local_port_range` for
        `--port 0`'s retry.
      - working-rules' loopback-only rule still holds outside a namespace: on the host's own network, tests bind
        loopback only (127.0.0.1, and ::1 now that the default listens there too).
    - real child processes signalled mid-phase (SIGHUP, SIGTERM) and SIGKILLed mid-apply
      (`tests/integration/local/apply_child.py`)
    - the CLI in-process (Click's runner) and as subprocesses
- **Model fixtures:** gpubox's product code names no model (`tests/unit/test_no_model_specific_code.py`). A test that
  needs one brings it.
  - `tests/fixtures/apps/gliner2/` is the GLiNER2 app (`deployment.py`, `config.yaml`, `code/requirements.txt`) and
    its own `playground.json` view.
  - `tests/harness/helpers.py` `use_gliner2_fixture` deploys it as the user's own code after `gpubox init`, as a user
    would: its files replace the generic skeleton in `app/`, the view goes beside `gpubox.toml`, and its example
    becomes the `[invoke]` example (the deploy's smoke request).
- **Integration/hub (`make test-network`):** real Hugging Face Hub calls, with fixture models pinned to their commit
  shas. `detect.hub.fetch` retries 429, 5xx and transport errors.
- No moto, botocore Stubber, `unittest.mock`, or fake Hub, AWS or Kubernetes responses anywhere. Part A makes no AWS
  calls.

## Read the first-day path by hand
The suite pins bytes and behaviour. Nothing in it judges whether a sentence gpubox prints is **true**. So read the
output as a user reads it, deliberately, after any change to messages, selection or the CLI's shape.

It costs nothing: `init` reads only the Hub, and `plan`, `recommend` and `status` are read-only (a plan does need
credentials and a stack, so use the test account's own profile — never the operator role).

Make a throwaway HOME so nothing touches your own `~/.gpubox`, with the test account's profile in its `config.toml`:

```bash
S=.scratch/firstday; mkdir -p $S/home/.gpubox
printf '[aws]\nprofile = "<the test profile>"\nregion = "us-east-1"\nstack = "gpubox"\n' > $S/home/.gpubox/config.toml
export HOME=$PWD/$S/home AWS_CONFIG_FILE=<the test AWS config>
```

Then walk the shapes, reading **every** line each command prints:

| Shape | Run |
|---|---|
| an embedder (TEI, CPU) | `gpubox init sentence-transformers/all-MiniLM-L6-v2 --dir $S/emb`, then `plan` |
| a chat model (vLLM, GPU) | `gpubox init Qwen/Qwen3-0.6B --dir $S/chat`, then `plan`, then `recommend` |
| your own code, no model | `gpubox init --blank --dir $S/blank`, then `plan` |
| a model that brings its own code | `gpubox init <a repo with auto_map> --custom --trust-remote-code --dir $S/own` |
| EKS | `gpubox init <model> --on eks --dir $S/eks` with and without `--context` |
| the wrong path | `gpubox plan --dir $S/no-such-dir` |

What to ask of each line:
- **Is it true on every target?** An app skeleton that says "for the SageMaker Ray image" is wrong on an EKS app.
- **Does it name the key it means?** `gpu-too-small` must not send the reader to raise `gpus` in `[eks]`, where it is
  not a key.
- **Does one command's advice survive the next command?** `recommend` must not rank types `plan` refuses with
  `instance-not-allowed`, and must not call such a type "the pick".
- **Does a refusal say how to get what it asks for?** `init --on eks` wants a `--context`, so it must say that
  `gpubox cluster create` makes a cluster and prints one.
- **Does it answer about what you named?** `plan --dir <a path that isn't there>` must plan that deployment, no other.
- **Is a crash a crash?** `internal-error: ProfileNotFound` with "report a bug" is wrong for a profile the command
  never needed.

Delete the scratch directory when you finish (it holds a HOME and an index, not credentials).

### The second day, for free
A paid run leaves a whole HOME for each test: the index, the ledgers, the events and the receipts of real
deployments that were really torn down. They sit under pytest's own temp tree, which `TMPDIR` puts in
`.integration/tmp`, and pytest links the last run as `pytest-current`. Point `HOME` at one and read what a user
reads the day after:

```bash
ls -d .integration/tmp/pytest-of-*/pytest-current/*/home   # the HOMEs the last run left; pick one
export HOME=$PWD/<the path you picked>
gpubox ls              # at COLUMNS=60 and 80 too: the ID is what every other command takes as -d
gpubox status -d <id>  # of a deployment that was taken down: cost, and whether anything was left
gpubox events -d <id>
gpubox logs -d <id>    # an empty read must say why, not print nothing
```

Watch for these: `ls` cutting the ID itself at 80 columns, `status` on a downed deployment saying only "deleted"
though the whole receipt is in `--json`, and `logs` printing nothing at all and exiting 0. Ask of each
command: **if the answer is empty, does it say why?** and **is the value I need to type next printed in full?**

`gpubox ui` refuses without a TTY on purpose ("an agent waits with gpubox events --follow"), so read the dashboard
through its own tier (`tests/integration/local/test_ui_dashboard.py`) rather than by starting a server here.

## Hostile inputs in tests
These rules apply to tests of what a project, an app or an engine can hand gpubox.
- **Never parse or regex-scan a big input.** Test a cap with an input of exactly cap + 1 bytes.
  - Assert that it is refused unread: give it content that would fail differently if read (a first byte that isn't
    UTF-8), or make it unreadable (mode 000), or make it sparse (no data blocks).
- **Keep catastrophic inputs tiny.** A backtracking regex gets a few characters, and the test shows the regex never
  ran by an outcome it would refuse (`tests/harness/helpers.py` `SLOW_VIEW`).
  - Never measure a blow-up. Reach a limit by lowering the bound instead:
    - `_print_reply`'s `pretty_max_*` and `show_cap` keywords
    - `bundle.build`'s and `build_files`' `max_bytes` (the packed cap, checked only after packing)
    - a real thread with a 256 KiB stack, where `json.loads` fails at about 2,000 levels. Run that in its own
      process (`tests/integration/local/sinks_child.py`).
- **A FIFO, or a link to one, must never hang the suite.** Run the read in a thread with a 1 s join, then release a
  blocked reader by opening the FIFO's write end. Or run the command as a subprocess with a timeout.
- **Terminal escaping** is checked on a real pty, with ONLCR off and `TERM=dumb`, so every byte read is one gpubox
  wrote (`test_terminal_sinks.py`, `test_consent_tty.py`).
- **Probes** run under `ulimit -v 4000000`. `make test` doesn't (xdist can't start its threads under it). Tests stop
  only the processes they started, by PID, never by pattern.

## Consent in tests
- **Library tests** approve through the `approve_plan` fixture (`tests/conftest.py`), which calls `gpubox.consent`
  in-process. No gpubox command, flag, env var or config file reaches it.
- **CLI tests:** a gated command never prompts (R10).
  - On a real pty, or with no TTY, it files `pending/<plan-hash>.json` and exits 3 without reading stdin
    (`tests/integration/local/test_consent_tty.py`).
  - `gpubox approve` answers on a pty (`tests/integration/local/test_approve.py`): `yes` applies, `no` refuses,
    anything else leaves the plan waiting. Nothing else in gpubox prompts.
  - gpubox refuses a person's own AWS profile that asks for a one-time code, classified, on a pty or with no terminal
    at all (`test_consent_tty.py`, with a scratch AWS config in the test's HOME and a dead local endpoint).
- **The consent endpoint** must refuse stale (`superseded`), changed (`plan-changed`) and expired plans, plus
  cross-origin, rebinding-host and missing-CSRF requests (`tests/integration/local/test_ui.py`).

## The skill (`skills/gpubox-deploy`)
- **`tests/unit/test_skill.py`** (in `make test`):
  - the frontmatter parses as YAML, `name` is the directory's name, and `description` is a string of at most 1024
    characters
  - `skills/` holds exactly one `SKILL.md` at any depth (one under `references/` would be a second skill), no
    symlink, no file over 64 KiB, and nothing but `SKILL.md` and `references/*.md` (sizes from lstat, and nothing is
    read)
  - SKILL.md, every reference and the README: every `gpubox <command>` and flag they name exists in the CLI, from
    Typer's own command tree, and SKILL.md and the README each name at least one
    - every backticked kebab-case code and snake_case key the pack names is text in `src/gpubox/`
    - the consent table's `--command` values are `gpubox approve --command`'s choices
    - no command's or option's help loses a `[` to Rich markup (a literal one is written `\[`)
  - SKILL.md links each `references/*.md` (`](references/<name>.md)`), and each one passes the model-name guard and
    is no symlink and no large file. Every relative `.md` link in the pack resolves
  - the pins read the whole pack (SKILL.md and `references/*.md`), so text can move to a reference. SKILL.md is a
    short plain procedure that guides the agent, with no jargon
    - the pins read what every trigger loads from SKILL.md alone: the consent sentence, the approval ask, the rules
      on errors, untrusted text and whose files win, the first run, the deploy steps, the consent table, and the
      Never list bullet for bullet
    - SKILL.md is at most 12 KiB (`CORE_MAX`) and the pack at most 160 KiB (`PACK_MAX`): move text to a reference
      before raising either
  - `gpubox agent`, `skills install` and `mfa` appear nowhere in `skills/`, the README or the design and interfaces
    specs, in any case. Neither the skill nor the README claims a "security boundary" or a "real boundary"
  - what the skill says a gated `stop` or `start` prints with `--json` (four lines, no cost and no deletes) is pinned
    against the real CLI in `tests/integration/local/test_consent_tty.py`
  - the skill names a gpubox version no newer than this one, the first run, "Will others call this?", the consent
    step and the consent sentence. The README names the install line, the consent sentence and the sandbox section,
    and both carry `aws.ONE_TIME_CODE_FIX` word for word.
- **The installer, by hand** (after a change to the skill's layout, and it needs the network). Use a scratch project
  under `.scratch/`, with `HOME` and `XDG_*` pointed at a scratch home so nothing reaches your real `~/.claude`,
  `~/.agents` or `~/.codex`, never `-g`, and with `DO_NOT_TRACK=1` and `DISABLE_TELEMETRY=1`:
  - `npx --yes skills add <clone> --list` lists `gpubox-deploy`
  - `npx --yes skills add <clone> --skill gpubox-deploy -a claude-code -a codex -y` lands
    `.agents/skills/gpubox-deploy/` (a copy, for Codex) and `.claude/skills/gpubox-deploy` (a symlink to that copy,
    for Claude Code), and writes `skills-lock.json` in the project
  - the update: edit a line of SKILL.md in a scratch copy of the clone, then run the same `npx skills add` line
    again. It reports "overwrites: Claude Code, Codex", both paths show the edit, and `skills-lock.json`'s
    `computedHash` changes
    - `npx skills update -y` doesn't update it: skills 1.7.2 skips a lock entry whose `sourceType` is `local` and
      answers "No project skills to update." (`npx skills update gpubox-deploy -p`: "No installed skills found
      matching: gpubox-deploy")
  - afterwards the real home's skill folders are as they were.
- **Under the agent's sandbox** (salvage T5, with AWS): `gpubox doctor --json` and `gpubox plan --json` under Claude
  Code's sandbox and under Codex's `workspace-write`, with the `.integration/` config, never the real `~/.gpubox`.
  Until then, the README's "Running under your agent's sandbox" lists what each must allow from what gpubox reads,
  writes and calls.
## Integration/aws (T2) in practice (M1a part B)

### How to run it
- **Run:** `make test-aws`, which is `GPUBOX_T2=1 TMPDIR=$(CURDIR)/.integration/tmp uv run --group dev --group spike --group models pytest -n $(GPUBOX_AWS_WORKERS) --dist loadgroup --no-loadscope-reorder --max-worker-restart 0 --durations=0 -m aws tests/integration/aws`, then the verify sweep.
- The tests run in parallel (Parallel runs, below), on real AWS, in the shared test account. The profiles refresh their credentials on their own.
- These tests run on CPU (ml.c6i.xlarge).
- The engine tests are vLLM, TEI and the Ray task apps. Their GPU tests run on `GPUBOX_AWS_LLM_INSTANCE` and carry the mark `aws_gpu` (The engine T2s, below).
- The engine T2s are written and collected offline. They run only at the end of the plan.
- Two instances behind one endpoint is a spike's result (`docs/spikes/m0/i.json`). T2 does not repeat it.

### The second region
- **One region per session** (W6, never two at once: the session locks are shared).
- Set `AWS_REGION` with `GPUBOX_AWS_REGION` for read-only checks. The verify sweep and `--delete-stack` take the region from `GPUBOX_AWS_REGION`.
- The us-west-2 stack's role names end in `-us-west-2`: `gpubox-us-west-2`, `gpubox-runtime-us-west-2` and `gpubox-train-us-west-2`, from `session_policy.role_suffix`. The T2s that run there read those names for the harness's region.
- `test_t2_e2e_cli.py` and `test_t2_p6_instance_cap.py` name us-east-1's roles, so they run in us-east-1 only.
- `test_t2_regions.py` ($0, any region's session) checks these:
  - every shipped rate against the Pricing API
  - every pinned image digest in each region of the lock's `checked` (the 18 regions the test account has enabled)
  - a Price List read for a region gpubox ships no rates for (eu-west-1: `allowlist.read_region` and `fixed_of`, no cache write)
  - the account's answer on a region it hasn't enabled (`aws.region_enabled`)
- gpubox itself deploys to any commercial region. The real tiers run in us-east-1 and us-west-2. That is a testing fact, not a product limit.
- In us-west-2 the $0 leg runs 16 tests, 2 of them with a Service Quotas retry in `sm.gpu_quota_ok`.
- The CPU leg runs 8 tests in 39 min: deploy, refusals, TEI on CPU, the training CLI, Bedrock end to end and the `us.` profile.
- The GPU leg does not run in us-west-2, so the two GPU AMIs there stay unproven.
- In us-east-1 the $0 leg runs 19 tests, with 1 skip, against the kept stack updated in place. Its three roles keep their CreateDates.
- A us-west-2 run spends about $0.88 on endpoints: two ml.c6i.xlarge for 23 min, and two ml.g6.xlarge for 42 min, one of them cut short. Spot training adds a few cents.
- A nothing-left check lists `gpubox-` names, not `gpubox-test`: a deployment's endpoint is `gpubox-<model>-<id>`.

### Credentials and identity
- **Identity:** gpubox runs as its operator role `gpubox`, assumed from the admin test profile (`GPUBOX_AWS_PROFILE`, spec 9.3). Only the harness's account pin, the session stack, the reaper and a few read-back checks run as admin.
- **A private HOME per test:** `~/.gpubox/config.toml` holds `profile = "<admin test profile>"`, `region = "<GPUBOX_AWS_REGION>"` and `stack = "gpubox"`.
- The harness renders your AWS config (`aws_config()`) into the test's temp dir (`harness.wrap`). It uses two kinds of profile:
  - **its own `credential_process`:** it runs as `/usr/bin/env HOME=<your home> <credential helper> ...`, because a credential helper reads its session from the real HOME.
  - **everything else** (a `role_arn` profile, which botocore assumes from its source profile, and every other profile and section): copied as it is.
- The harness only reads your files. It writes nothing to `~/.aws`.
- `AWS_CONFIG_FILE` points at the copy, for the CLI children and the in-process sessions alike. `AWS_SHARED_CREDENTIALS_FILE` points at your credentials file (`aws_credentials_file()`).
- **Account pin:** the test account in `.env` (`GPUBOX_AWS_ACCOUNT`), like every AWS test (working-rules). Any other account stops the test before its first call, and `T2.reap` checks the caller again before it deletes.

### The stack, names and tags
- **The session stack:** the `t2` fixture depends on `aws_stack`, imported from `tests/spike/conftest.py`, so T2 and the spikes share one stack and its locks (Fixtures, above).
- A session creates the `gpubox` stack if it's missing, or updates it to the checkout's template when no other session uses it.
- The last session out reaps per-run `test-*` leftovers and keeps the stack, `weights/` and `bundles/`.
- The fine-tuning spikes' `aws_stack` only checks that the stack exists, and holds the same shared lock while it runs.
- **Names and tags:** a test app is tagged `gpubox:app=test-<deployment id>`, so the reaper's run ID is the deployment ID.
- gpubox's names (`gpubox-<id>`, `gpubox-<id>-<hash8>`) and its content-addressed keys (`bundles/<sha256>.tar.gz`, `weights/<org>--<name>/<sha>/`) reach the leftovers checks (`T2.standing`, `T2.leftovers`) through `s3_prefixes`.
- They never reach the reaper's deletes: `--prefix` on the command line refuses them (above). Its leases go by name (above).
- The reaper also removes the lineage Actions and Contexts SageMaker made for a test endpoint (they carry its tags).

### What the tests check
- **Consent:** library tests approve with `approve_plan` (and `tests/integration/aws/deploy_child.py` the same way, in its own process). CLI tests approve with `gpubox approve` on a pty (`T2.pty`).
- A gated command itself never prompts.
- The end-to-end test approves the agent's non-TTY `deploy` through the real consent endpoint (spec 9.3's UI consent path), and `stop`, `start` and `down` on a pty.
- **Wake:** the lifecycle test runs spec 9.3's wake step once for the Ray CPU family. A raw InvokeEndpoint at 0 copies gets 400 "has no capacity", and the wake alarm returns a copy.
- The deploy tests check the scaling wiring with Describe calls (`harness.assert_scaling_armed`).
- **Operator deletes:** every `down` deletes as the operator. The bootstrap's IC statements allow DeleteInferenceComponent for that role.
- **Scoped reads:** `test_t2_scaling_iam.py` also asks the simulator about the operator's reads.
  - These reads are denied: DescribeModel and DescribeInferenceComponent on a made-up foreign Model and IC, and FilterLogEvents and DescribeLogStreams on a made-up foreign log group.
  - The same reads on `gpubox-*` names are allowed. The operator has no `cloudformation:DescribeStacks` at all.
  - GetLogEvents is authorized on the log-stream ARN. The simulator can't evaluate that ARN when the group name has a `/`, because it answers implicitDeny even for `logs:*` on `*`.
  - So the test makes three real GetLogEvents calls as the operator on made-up groups that don't exist. It gets `ResourceNotFoundException` on the two `gpubox-*` groups (allowed), and `AccessDeniedException` on a foreign one. Nothing is read.
- **Scaling IAM:** the bootstrap tag-scopes the Application Auto Scaling writes, as a guard against accidental changes to untagged foreign targets.
  - `test_t2_scaling_iam.py` asks IAM's policy simulator about the operator role's attached policy on a made-up scalable-target ARN. The test never creates or touches a foreign target.
  - Untagged changes are denied. A standalone TagResource is denied too, even with `gpubox:app`, and the test also makes it as one real call on that ARN, where nothing exists.
  - A registration that sends `gpubox:app` is the recorded residual (`RESIDUAL`).
  - The deploy tests make the real scaling calls as the operator on their own tagged targets.
- **The generic skeleton:** every other deploy test replaces the skeleton with the GLiNER2 fixture (`init_hero`'s default).
- `test_t2_skeleton.py` deploys the skeleton `init` writes (`fixture=False`), with only its two EDIT functions written. So its Serve class, load thread, routing and JSON-or-bytes handling run on the DLC.
- Offline, `tests/integration/local/test_skeleton_served.py` serves the same module on uvicorn. It runs the smoke's wait against a slow load.

### Cleanup
- **Cleanup:** every test ends with `t2.reap(dep)` in `finally` and fails if anything was left.
- A test that only expects a refusal does the same, so a regression that deploys anyway can't leave an endpoint billing.
- A passing test has already run `gpubox down`, so the reaper finds nothing.
- `down` also removes the weights prefix and the bundle when no other holder has them (no other gpubox Model references them and no other deployment leases them). The next test then stages them again (about 834 MB from the CLI host).
- The per-test reaper never deletes a shared, content-addressed key (`weights/`, `bundles/`) or another deployment's lease itself (`T2.reap` takes no prefixes, and `reap.SHARED`).
- The GLiNER2 app is the same bytes in every test (`tests/fixtures/apps/gliner2`, copied into each hero app's `app/` by `T2.init_hero`), so even a non-test deployment of it in the account has the same bundle key. Only the end-of-testing `--include-fixtures` sweep deletes them.
- A `down`'s receipt must keep exactly what other holders reference at down time (`T2.held_by_others`, read as admin). With other tests running beside it, a holder can come or go while `down` runs.
  - `test_t2_teardown.py` checks that the receipt keeps what was held both before and after it, and nothing nobody held.
  - `test_t2_deploy.py` runs alone and checks the exact set.
- A blob another holder has when a test checks what its `down` left (`T2.standing`) isn't that test's leftover: another test may stage it again right after.
- **Verify sweep:** after every `make test-aws`, and the aws step of `make coverage`, Make runs `python -m tests.reaper.reap --verify`. It runs whether the tests passed, failed or were interrupted.
  - The recipe's shell traps Ctrl-C, a closed terminal and a kill of make. It waits for pytest to end, then sweeps. On Ctrl-C the tests' `finally` teardowns run first.
  - It takes the sweep locks (Reaper, above). Then it finds every `gpubox:app=test-*` resource in the test account: endpoints, endpoint configs, models, ICs, alarms, scalable targets, log groups, training jobs with their trial components and streams, ECR repos, `spike/` and `runs/test-` objects, test leases and `gpubox-test-*` IAM roles. It deletes them and checks each is gone.
  - It fails when it found anything: `VERIFY FAILED: the test run left N test-* resource(s)`, one line per kind and name, then anything it couldn't delete. Each is something a test's own teardown and the last session's sweep missed. SageMaker's lineage Actions and Contexts are deleted without failing it: they outlive `down` by design.
  - It also names, read only, every model prefix and dataset (`datasets/<digest>/`) in the bucket that no lease holds (storage, not compute). It never deletes them. Only a sweep of the fixtures at the end of testing does, and the verify doesn't fail for them.
  - It never deletes the kept `gpubox` stack, its `weights/` and `bundles/` caches, the fixtures, or anything not tagged as a test's (no `--include-fixtures`, no `--delete-stack`).
  - While another test session runs (it holds `stack-users.lock`), it deletes nothing and fails with `VERIFY NOT RUN`. That session's last one out sweeps what it leaves. Run `uv run --group dev --group spike python -m tests.reaper.reap --verify` once it ends. With no test account in `.env` it skips (exit 0): no AWS test could have run.
- **Shared blobs:** the deploy test gives its blobs another holder before `down`: as admin, a second Model `gpubox-<id>-ref` (CreateModel is free) on the same weights prefix and bundle, and a lease for a made-up `test-<id>-other` deployment.
- `down` must keep both blobs, name both holders, delete its own leases and leave the other one.
- Once those holders are gone, a second `down` deletes both blobs, and a third finds nothing (`already-down`).

### Parallel runs
- **Workers:** pytest-xdist with `GPUBOX_AWS_WORKERS` workers (default 3, `--dist loadgroup --no-loadscope-reorder`, so conftest's order holds). Set it in the shell or on the make command line (`make test-aws GPUBOX_AWS_WORKERS=2`, and `0` runs serially in one process).
- A T2 test holds at most one endpoint of one instance at a time (MaxInstanceCount 1). A swap or a redeploy recreates the IC on the same endpoint. gpubox never updates an endpoint to a new config.
- The two tests that make a second deployment only plan it, or refuse it before any create.
- The `aws_gpu` tests share the xdist group `gpu` and come first, longest first (vLLM, then TEI on the GPU, then the plan-only ones). So they run in turn on one worker from the start, and no other worker idles on `gpu.lock`. That worker takes more work only once the short ones are left.
- No test may be both `aws_exclusive` and `aws_gpu`, and the order test refuses one: the gpu group would run it at the start, holding `t2.lock` exclusive.
- Each test names and tags its own resources (`test-<deployment id>`), so tests don't collide.
- **The instance cap:** `.env`'s `GPUBOX_AWS_MAX_INSTANCES` (default 3) is how many SageMaker instances the account may hold at once. It bounds the account, not one run.
  - A shared account allows only a few GPU instances. The test account allows up to 8 ml.p4d.24xlarge at once, which `test_t2_fill_node` checks before its first create.
  - The cap is for GPU, not CPU, so CPU T2s run 6 at a time, within the ml.c6i.xlarge quota of 8.
  - `tests/harness/testenv.py` `instance_slots` keeps that many slot files, `instance-slot-<i>.lock`, in the shared `.integration/locks/`.
  - Every T2 test (`t2_lock`) and every spike (`aws_lock`) holds one slot, with flock, for each instance it can hold at once (`aws_instances(n)`, else 1). `test_i_multi_instance` and the Ray CPU spike take 2 slots, and `test_ps8` takes 3.
  - A test holds its slots for its whole run, its reap included. So T2 runs, spike runs and other worktrees share the cap.
  - A test past the cap waits its turn and does not fail. It polls every 10 s for up to 3 h (`SLOT_WAIT`), then fails with a TimeoutError naming the cap.
  - A test that needs more slots than the cap is refused at once.
  - `gpu.lock` comes before the slots, so a test waiting for the GPU holds no slot.
  - GPU spikes (marked `aws_gpu`) take `gpu.lock` too: one GPU endpoint (one ml.p4d.24xlarge) at a time anywhere.
  - The one exception is `aws_gpu_shared` (the layout benchmark), which takes `gpu.lock` shared. That test counts every live ml.p4d.24xlarge against the account's cap itself before any create. The shared lock admits only another holder of the shared lock (a second benchmark run). Every other GPU test takes the lock exclusive, so the benchmark waits for it and it waits for the benchmark.
  - `gpu.lock` and a spike module's lock wait the same way as a slot (polling, up to 3 h). Then they fail with a TimeoutError naming the lock (`testenv.wait_flock`), so a test hung elsewhere never blocks the GPU group without a word.
  - The aws session refuses to start when its workers exceed the cap (`pytest_configure`, `harness.worker_cap_error`). Such a run would only wait.
- **A crashed worker:** its slot frees when its process dies (flock), but the endpoint it leaves isn't counted.
  - `--max-worker-restart 0` starts no replacement worker (R2-2). But xdist 3.8 still puts the dead worker's unfinished tests, the crashed one too, back on the queue. It hands them to the workers left before it stops the run. So a crash in the GPU group would deploy a second GPU endpoint beside the dead worker's.
  - For that reason the aws and spike conftests' controller-side `pytest_testnodedown` writes the run's crash marker (`.integration/locks/xdist-crashed-<testrunuid>`, `testenv.mark_crash`) before xdist reschedules.
  - Then `t2_lock` and the spikes' `aws_lock` skip every real-AWS test that starts after the marker, and name the crash. They check before the stack and any lock, and again after their waits (`crash_check`, R3-1). A test already past its locks finishes. The controller removes the marker when it ends.
  - A spike run under `-n 1` starts a replacement worker, which gets the dead one's tests: they skip the same way.
  - The cleanup sweep (the session's last one out, and `reap --verify` after the run) finds and deletes the endpoint.
  - The probe test `test_after_a_worker_crash_no_later_aws_test_of_that_run_starts` runs a real xdist run whose worker calls `os._exit`.
- **The guard before a create:** every run should read the same `GPUBOX_AWS_MAX_INSTANCES`, and a missing marker can't let a create pass.
  - Before anything is made, `testenv.require_held` refuses a GPU type unless the process holds `gpu.lock`. It also refuses a config that can hold k instances unless the process holds k slots.
  - `t2.llm_instance`, `sm.create_endpoint_config`, perf's `endpoint_config` and spike K2's code call it.
  - `testenv.HELD` records what `hold`, `spike_locks` and `instance_slots` hold.
  - The pins: the slot and lock tests in `test_t2_harness.py`, which run real processes on real flock.
- **`t2.lock` is a readers-writer lock** (fcntl, in `.integration/locks/`, where `harness.locks_for` picks the locks from a test's markers and `harness.hold` takes them).
  - An ordinary T2 test holds it shared, so up to `GPUBOX_AWS_WORKERS` (3) run together.
  - A test marked `aws_exclusive` holds it exclusive and runs alone. It waits for the running tests to finish, and the tests that come after it wait for it.
  - `t2-turnstile.lock` gives a waiting exclusive test priority over shared tests that arrive later, so a stream of them can't starve it.
  - Both wait like a slot (polling, up to 3 h). Then they fail with a TimeoutError naming the lock and who holds it (`testenv.wait_flock`), so a T2 session hung in another worktree never blocks this run without a word.
  - A test marked `aws_gpu` also holds `gpu.lock` exclusive, because some GPU endpoint quotas are 1 (the test account's ml.g6.xlarge quota, `L-D470D954`, is).
  - Every test takes `t2.lock` first, then `gpu.lock`, so no two deadlock.
  - Both markers are registered in `pyproject.toml`, and each `aws_exclusive` gives its reason.
- **Which tests run alone:** those that read or assert account-wide state, change shared state, or can't stand another test's resources existing at the same time:
  - `test_t2_preflight_paths.py`'s endpoint count: it asserts the account's exact endpoint counts and free quota.
  - `test_t2_plan.py`'s two tests: their quota checks count every endpoint in the account.
  - `test_t2_deploy.py`'s deploy: it checks that no other holder has the shared hero weights and bundle, then deletes them.
  - `test_t2_deploy.py`'s changed-plan refusal: it compares those shared prefixes before and after.
  - `test_t2_cli_text.py`'s plan: two plans whose weights and bundle actions follow whether those blobs are staged.

  No T2 test changes the shared stack. Only `aws_stack` does, and only when no other session uses it. `stack_parameters` (`tests/integration/aws/conftest.py`) is there for a test that must change it. It refuses to run outside an `aws_exclusive` test (`harness.require_exclusive`: this process holds `t2.lock` exclusive, and that lock is shared by every worktree). It holds `stack-setup.lock` for the whole change. Once the stack has settled, it restores the parameters it found, or raises `StackNotRestored`.
- **The IAM simulator:** the tests that use IAM's policy simulator (`test_t2_scaling_iam.py`'s two and `test_t2_p6_session_policy.py`'s) share the xdist group `iam-sim`. So `--dist loadgroup` runs them on one worker, in turn, because IAM throttles the simulator at a few calls a second. Their clients also retry adaptively (`harness.SIMULATOR`).
- **Order:** the conftest runs the long tests first (`LONG`: those that hold an endpoint for 10 minutes or more), each on its own worker, so they overlap. The other shared tests come next, and the `aws_exclusive` ones last. They then wait for one drain at the end, rather than stopping the run while the long tests still have most of their time to go.
- **Sessions:** each xdist worker is a session. Every T2 test holds the session stack (`aws_stack`: `stack-users.lock` shared) before its T2 locks, so the last worker out runs the last-one-out sweep and no worker sweeps under another's test. Other sessions (another worktree, a spike) share the same lock files.
- **Spikes stay serial:** no make target runs them, and under more than one xdist worker every spike skips with the reason (`tests/spike/conftest.py` `serial`).
  - The perf spikes time latency and throughput, and other tests on the same host (staging 834 MB of weights, CLI children) and in the account would skew their numbers.
  - Don't run T2 while a spike test runs: they share the account and its quotas.
  - If two sessions must overlap anyway, each holds a shared lock on `.integration/locks/stack-users.lock` for its whole run. For example, from the main checkout, run `flock -s .integration/locks/stack-users.lock -c '<pytest command>'`. Then neither session runs the last-one-out sweep over the other's `test-*` resources.

### Cost
- **Parallel cost:** the same resources as a serial run, overlapped in time. Each test still deploys and tears down its own endpoint, so the CPU tests cost the sum of the table below, about $0.27.
- Up to `GPUBOX_AWS_MAX_INSTANCES` instances bill at once (3 by default, the instance cap above: about $0.61/h on ml.c6i.xlarge), for about an hour instead of 100 minutes.
- The wall time is bound by the longest test (`test_stop_refuses_invoke_without_waking_then_start_serves`, about 33 minutes) plus the exclusive tests, which run alone at the end (about 27 minutes together).
- The engine T2s add their own cost (the table under The engine T2s, below). Their GPU tests hold `gpu.lock` one after another, so they, not the CPU tests, bound a full run's wall time.
- **Cost per test** (ml.c6i.xlarge at $0.204/h, us-east-1). Times are from a serial run, and costs are each test's receipt upper bounds, summed:

  | Test | Resources | Time | Cost |
  |---|---|---|---|
  | `test_t2_harness` (its offline tests run in `make test-tooling`), `test_t2_aws`, `test_t2_bootstrap`, `test_t2_plan`, `test_t2_scaling_iam` (the scaling writes and the scoped reads), `test_apply_refuses_a_changed_plan`, `test_a_create_refused_at_once_leaves_no_intent` | none | under 1 min each | $0 |
  | `test_t2_p6_iam` (operator cases only: the exact-key existence check, the plan-named operator session), `test_t2_p6_instance_cap`, `test_t2_p6_session_policy` | one endpoint config (deleted at once); `test_t2_p6_instance_cap`'s mixed case (review I2: an on-list variant beside an off-list instance pool or shadow variant, as the role alone) deletes any config IAM lets through at once; `test_t2_p6_session_policy` also assumes the operator role once with the longest from-run session policy and records STS's `PackedPolicySize` (review M6) | under 1 min each | $0 |
  | `test_t2_ship` | S3 under `spike/<run>/` | under 1 min (8 s) | under $0.01 |
  | `test_deploy_serves_then_down_leaves_nothing` | 1 x ml.c6i.xlarge | 10.3 min | $0.032 |
  | `test_killed_deploys_resume_then_down_takes_a_creating_ic_with_its_endpoint` | 1 x ml.c6i.xlarge (two killed deploys, one endpoint) | 11.2 min | $0.034 |
  | `test_stop_refuses_invoke_without_waking_then_start_serves` | 1 x ml.c6i.xlarge | 33.4 min | $0.111 |
  | `test_cli_end_to_end_hero` (`aws_exclusive`, as is `test_the_window_ends_a_deployment_under_traffic`: each files a hero plan that gpubox ui or gpubox approve renders again. The hash does not bind each blob's create or reuse, so another test's stage or down of the shared hero blobs between the two renders leaves the plan's hashed requests alone (`plan.hashed_requests`, product-decisions "Shared blobs in the consent hash"). `test_t2_expectations.py` keeps such tests exclusive until a T2 run shows they pass beside the others) | 1 x ml.c6i.xlarge | 16.9 min | $0.054 |
  | `test_the_generic_skeleton_written_deploys_waits_for_its_load_and_serves_json_and_bytes` (`test_t2_skeleton.py`: the generic skeleton itself, with a written `load` that sleeps 180 s and an echo `predict`, on `hf-internal-testing/tiny-random-bert`) | 1 x ml.c6i.xlarge | about 15 min | about $0.05 |
  | `test_a_start_whose_load_outlasts_the_scale_in_window_holds_its_copy_then_releases_it` (`test_t2_skeleton.py`, opt-in: skipped unless `GPUBOX_T2_SCALE_IN=1`; N5: a start whose load (23 min) outlasts the copy's 14.7 min scale-in window holds its copy (min copies 1) through the smoke, passes, and leaves the scalable target at min 0, max 1, with the hold and its release in the ledger; it writes `<.integration>/o3-scale-in.json`. target tracking may hold a woken copy, and start's smoke may then answer 503 `loading` for about 18 min) | 1 x ml.c6i.xlarge | about 60 min (estimate) | about $0.21 |
  | the session stack | a bucket and its three roles, kept between sessions | under 1 min when it exists | $0 |
  | the whole suite | | 83 min (17 passed) | about $0.27 |

### The other T2 suites
- **The dashboard T2** (`test_t2_dashboard.py`, in `LONG`, 14 min 21 s measured on one ml.c6i.xlarge, about $0.05): it deploys the hero, then checks gpubox ui's reads and pages against it.
  - Those are the list's row, status with its cost so far, the `ready` event, a 200 from `/logs`, and no response, the pages included, naming the account, an ARN or a `gpubox-<id>` resource.
  - It checks each response as it reads it, by its path, so the account is never printed.
  - It also checks the home, the Overview and the playground's Send in headless Chromium, then down, and the status's cost as its receipt. One ml.c6i.xlarge for about 20 minutes, about $0.07 (estimate).
  - Run it last, alone: `make coverage-rerun T=tests/integration/aws/test_t2_dashboard.py` (it ends with the verify sweep), then `make coverage-finish`.
- **The keep-warm T2s** ([plan](plans/2026-10-24-keep-warm.md)). Each takes one ml.c6i.xlarge at $0.204/h, us-east-1, and one instance slot. GPU is not needed: the hold and `idle_after` are the same Application Auto Scaling and CloudWatch calls on any type, and k > 1 is the fill-node T2's.

  | Test | What bills | Time | Cost |
  |---|---|---|---|
  | The wake check (`test_t2_idle_wake.py`, run first and alone, decision-driving): a plain and a FILL idle alarm at k = 1, a wake from 0 copies after each | deploy, to 0, wake + 15 min watch, twice, down, instance release | 1:26:35, measured; the record is `docs/spikes/te/idle-wake.json` | about $0.31 |
  | T2-H, the hold (`test_t2_keep_warm.py`): `[scale] hold = "25m"` past the 14.7 min idle tail, then `gpubox start --hold 20m`, then a plain `gpubox start` holds only the idle tail (Q3); records target tracking's k = 1 release after each hold (review M2) | deploy, hold 25 min, release; start, hold 20 min, release; start, down, instance release | 70 min measured (hold 1,500 s then released in 41 s, start hold 1,199 s then released in 31 s, and a plain start held 882 s, the idle tail) | about $0.25 |
  | T2-I, `idle_after` (`test_t2_keep_warm.py`): `idle_after = "20m"`, wake = "traffic"; the live alarm put back to the plain form, a redeploy upgrades it to FILL in place (the carry, at k = 1: a CPU type has no k > 1), a redeploy to "25m" updates its periods; a call keeps the copy past target tracking's tail; records the lag past `idle_after`; a wake from 0 copies stands | deploy, two redeploys, 24 min to the call, up to 33 min to 0, the wake + 10 min watch, down, release | 82 min measured (the copy stayed 1,689 s after the call, 189 s past `idle_after`, and the wake from 0 copies landed in 198 s and stood) | about $0.28 |
  | together | the wake check alone, then T2-H and T2-I in parallel (2 instances, CPU quota 8); alarms, S3 and logs under $0.01 | about 90 + 100 min wall | about $0.95, at most about $1.50 with retries |

  Run T2-H and T2-I together (82 min wall), then the verify sweep: `GPUBOX_AWS_REGION=us-east-1 AWS_REGION=us-east-1 make coverage-rerun T="tests/integration/aws/test_t2_keep_warm.py -n 2 --max-worker-restart 0"`. Both write `docs/spikes/te/keep-warm.json` (the hold's release seconds, `idle_after`'s lag, each test's wall time), also on a failure.

- **The Bedrock T2s** (`test_t2_bedrock.py`: 3 passed in 177 s measured, the session stack's setup included). They use no instance slot and no GPU.
  - The test models (B8's, a LEGACY one planned only, and a `us.` one) are data only, and every call is capped at `max_tokens` 64.
  - They make only their own `gpubox-test-*` profile, tagged `gpubox:app=test-<id>`, which `down` and the reaper remove.

  | Test | Resources | Time | Cost |
  |---|---|---|---|
  | The IAM simulator test (the operator invokes and deletes only tagged application profiles, creates only tagged ones, and invokes only allowlisted models) | none: the simulator only | 2 s, measured, after the session stack's 34 s setup | $0 |
  | The refusals (a plan of a model off the allowlist, the operator's Converse on it, and a LEGACY model's plan, which passes with its warning) | none: denied calls bill nothing and make nothing, and a plan makes nothing | 20 s, measured | $0 |
  | The end-to-end test (init, deploy, approve, invoke, `/r/`, status, down, approve, then the profile read back gone, and a redeploy that reuses the live profile before the CloudWatch wait) | one tagged application inference profile (4 calls of at most 64 output tokens: the smoke, the CLI invoke, one `/r/` call and one page call, 276 input and 161 output tokens. The redeploy adds a fifth, its smoke) | 108 s, measured: CloudWatch's lag 46 s, the admin's profile listed 0.1 s after its create | $0.0001, measured |
  | The `us.` profile test (`test_bedrock_us_profile_end_to_end`: a `us.` model's plan warns that its calls may be served in any destination Region, deploy, approve, one invoke, the profile deleted as admin and planned as a create again, then down at once with no CloudWatch wait, which meets it gone, and the profile read back gone) | one tagged application inference profile copied from the `us.` system profile (2 calls of at most 64 output tokens: the smoke and the CLI invoke) | under 2 min (estimate; the next run measures) | under $0.001 (estimate; the next run measures) |

- **The engine T2s.** `aws_gpu` marks every test that holds or counts a GPU endpoint (the test account's one ml.g6.xlarge, quota `L-D470D954` is 1). Those tests run one at a time under `gpu.lock`, and the CPU ones run beside the other CPU tests.
  - The GPU rows run on `GPUBOX_AWS_LLM_INSTANCE`, which is ml.p4d.24xlarge ($25.2513/h) in the GPU test account.
  - Times marked "measured" are the test's own duration in a real run, from pytest's slowest-five list. The endpoint's minutes are inside that duration, so a cost from it is an upper bound.
  - The ml.g6.xlarge figures are the tests' own estimates, because nothing ran on ml.g6.xlarge (ml.c6i.xlarge at $0.204/h, ml.g6.xlarge at $1.1267/h).
  - ml.p4d.24xlarge is billed whole: the copy reserves one of its eight A100s, but every endpoint minute costs the whole instance, about 22 times ml.g6.xlarge's rate:

  | Test | Marks | Resources | Time | Cost |
  |---|---|---|---|---|
  | `test_t2_plan_engines.py` (three plans: vLLM chat on the GPU, TEI on CPU, the throughput goal's TEI on the GPU) | `aws_gpu` on the two GPU plans | none: plans only, read-only | under 1 min each | $0 |
  | `test_vllm_serves_every_llm_route_then_down_leaves_nothing` (`test_t2_vllm.py`) | `aws_gpu`, `LONG` | 1 x `GPUBOX_AWS_LLM_INSTANCE` | ml.p4d.24xlarge: 64.4 min, measured (rerun 2, passed); ml.g6.xlarge: 101.1 min, measured (vLLM v2.7, passed) | ml.p4d.24xlarge: $25.25 an endpoint hour, at most about $27 for that run; ml.g6.xlarge: about $1.90 (the measured 101.1 min; up to about $2.15 with a slow GPU start) |
  | `test_tei_on_gpu_matches_the_reference_with_the_throughput_goal` (`test_t2_tei.py`) | `aws_gpu`, `LONG` | 1 x `GPUBOX_AWS_LLM_INSTANCE` | ml.p4d.24xlarge: 17.6 min, measured (rerun 2, passed); ml.g6.xlarge: about 30 min (estimate) | ml.p4d.24xlarge: at most about $7.40; ml.g6.xlarge: about $0.56 (estimate) |
  | `test_k_copies_pack_one_instance_each_on_its_own_gpu_then_down_leaves_nothing` (`test_t2_fill_node.py`, fill the node: 8 copies of a model-free Ray app, each on its own GPU, through deploy, `idle off` until the idle alarm, `idle on` and its all-at-once scale-in to 0 instances, the wake, stop, start, an update in place and down; evidence in `.integration/evidence/fill-node.json`, `docs/spikes/te/fill-node.json` with `GPUBOX_SPIKE_RECORD=1`) | `aws_gpu`, `aws_instances(2)`, `LONG` | 1 x ml.p4d.24xlarge, 2 during the update's surge | about 155 min (estimate), up to 3.7 h with slow GPU starts | about $76 (about 3.0 instance hours at $25.2513/h; the receipt's upper bound, 2 instances for every endpoint hour, about $130), up to about $100 (estimate) |
  | `test_the_layout_benchmark_measures_every_split_then_down_leaves_nothing` (`test_t2_vllm_layout.py`, the layout benchmark, below) | `aws_gpu` with `aws_gpu_shared` (gpu.lock shared), `aws_instances(4)`, `LONG` | 2 x ml.p4d.24xlarge at once, one a fixture (slots for 4: each ceiling allows a surge instance, which a recreate never uses) | about 134 endpoint min in all (estimate; run 2: 120.5), about 75-80 min wall with staging (run 2: 68) | about $56.4 (estimate; run 2: $50.73), at most the `GPUBOX_AWS_LAYOUT_BUDGET_USD` cap ($65) plus one layout's overrun |
  | `test_tei_on_cpu_embeds_and_reranks_through_the_proxy_and_boto3` and `test_tei_on_cpu_rate_and_overload_on_the_ic` (`test_t2_tei.py`) | the first `LONG` | 1 x ml.c6i.xlarge each | 13.3 min, measured (the first, rerun 3, passed); about 25 min (the second, with the benchmark plan's legs; estimate) | about $0.13 together (the first at most $0.05) |
  | `test_ray_task_apps_serve_their_contracts_then_down_leaves_nothing` (`test_t2_ray_tasks.py`) | `LONG` | 1 x ml.c6i.xlarge | 34.6 min, measured (the full run, passed) | at most about $0.12 |
  | the engine T2s together | | | GPU: one at a time | on ml.p4d.24xlarge, most of the run's $45.42 (below); on ml.g6.xlarge about $2.50 (estimate) |

- **Locks and instances:**
  - `test_t2_ray_cuda.py` pins ml.p4d.24xlarge, never ml.g6.xlarge, and holds `gpu.lock` (`aws_gpu`) and one instance.
  - The T2s of `test_t2_redeploy`, `test_t2_tei` (CPU), `test_t2_ray_tasks`, `test_t2_rolling` and `test_t2_auto` hold 2 x ml.c6i.xlarge, because an update in place holds the surge instance.
  - Own-image T2s add the `gpubox/*` ECR repo to the sweep.
  - **Shell traps:**
    - Set `AWS_REGION` for a read-only check of the test account. Use the session's region, us-east-1 unless `GPUBOX_AWS_REGION` says otherwise.
    - The shell's `AWS_REGION` beats `AWS_DEFAULT_REGION`, so a check without it reads another region and proves nothing. The reaper reads `GPUBOX_AWS_REGION`.
    - A T2 with big staging (vLLM TP stages up to 4.2 GB) needs `TMPDIR` on disk. The harness refuses pytest's basetemp on a tmpfs `/tmp`.
  - **Measured, the CPU half** (`-m "aws and not aws_gpu"`, 70 T2s, `-n 6`, `GPUBOX_AWS_MAX_INSTANCES=6`): 69 passed, 1 skipped (the opt-in N5 check) in 5:08:05.
    - The long tests alone: `test_t2_rolling` 72 min, `test_t2_one_prefix` 18 min, `test_t2_redeploy` + `test_t2_ray_tasks` 69 min together (`-n 2`).
  - **Measured, the GPU half**, one file at a time: `test_t2_ray_cuda` 11:19 (ml.g6.xlarge), `test_t2_plan_engines` 1:19, `test_t2_tei` 44:58 (3 tests), `test_t2_vllm_tp` 21:22, `test_t2_vllm` 1:00:19 (5 swaps rolled on ml.p4d.24xlarge, 2 p4d during each update).
  - End every run with the verify sweep clean and a read-only check in us-east-1 by the `gpubox-` prefix.
  - **The gate at merge:** unit+integration line 98.56%, function 99.94%, no file below 95%.
    - A line diff carries the earlier full runs' aws data onto HEAD.
    - A hit counts only on a line identical in an unchanged block of the file's diff, so every counted line ran in the same code. Changed lines count only from the reruns and the offline tiers.
  - **Measured cost of a full pass:** $55.40 of endpoint hours for 116 `gpubox-*` endpoints: ml.p4d.24xlarge $47.24, ml.c6i.xlarge $8.00, ml.g6.xlarge $0.16. It counts every rerun.
    - Read the cost from CloudTrail CreateEndpoint/DeleteEndpoint pairs times instances.json's rates, each endpoint at its config's instance count. So a surge instance is left out, and a copy scaled to zero still counts.

- **Measured cost of a suite run with its reruns:** CloudTrail's CreateEndpoint/DeleteEndpoint pairs over the window of the session-policy T2, the full suite and its reruns, times instances.json's rates. Endpoint hours only. S3, CloudWatch and the stack are cents. The tensor-parallel run (below) is extra to this window: its roughly $7.5 on top of the $45.42.

  | Instance type | Endpoints | Endpoint minutes | Cost |
  |---|---|---|---|
  | ml.c6i.xlarge ($0.204/h) | 19 | 259 | $0.88 |
  | ml.p4d.24xlarge ($25.2513/h) | 4 | 106 | $44.53 |
  | total | 23 | 365 | $45.42 |

  - **The four ml.p4d.24xlarge endpoints** are the vLLM T2 and the TEI GPU T2.
    - A GPU test that fails at the bundle phase creates no endpoint, and the `skipped` field records it (`docs/progress.md`).
    - Because p4d is billed whole, the vLLM T2 costs about $25 an hour of endpoint time, and the TEI GPU T2 the same rate for its shorter share.
    - CloudTrail's pairs give the minutes per type, not per test, so the per-test costs above are bounds from the tests' own durations.
  - **What the passing runs cost:** they took 64.4 and 17.6 min on ml.p4d.24xlarge, so at most about $27 for the vLLM T2 and about $7.40 for the TEI GPU one.
    - The same 106 endpoint minutes on ml.g6.xlarge would cost about $2 (heuristic: the rate ratio, and L4 times differ).
  - **Wall time:** the full suite (the aws step of `make coverage`) takes 1:58:25 with 3 workers. Its reruns took 53:03 and 1:52:53 with 3 workers, and 13:35 with 1 worker.
  - Every run holds the instance cap of 3 (`GPUBOX_AWS_MAX_INSTANCES`) and `gpu.lock`, so one ml.p4d.24xlarge at a time, and ends with the verify sweep clean (`no test-* resources left`).

- **Tensor parallel on SageMaker (`test_t2_vllm_tp.py`):** it deploys a model too big for one A100 (29.5 GB in bf16, 44.3 GB with the 1.5x headroom) on 2 of ml.p4d.24xlarge's 8 GPUs at tensor parallel 2, and passes in 23:39.
  - The live IC reserves 2 accelerators, 6 cores and 9216 MB. The chat, the 256-part stream and InvokeEndpoint answer, and down leaves nothing.
  - Measured (`docs/spikes/te/vllm-tp.json`): weights staged in 362 s with no Hub token, the IC InService 443 s after its create (1069 s from the deploy's start), first token 0.57 s, decode 78 tokens/s.
  - Cost: about 18 endpoint minutes, roughly $7.5 on one ml.p4d.24xlarge endpoint, extra to the $45.42 above.
  - **Staging:** it stages about 30 GB of weights from the test process, so it needs `TMPDIR` on a disk path.
    - gpubox stages one file at a time under `~/.gpubox/staging` (`ship/weights.stage`). So the disk holds the largest file and its margin (`weights.room_needed`), and gpubox refuses a file that can't fit before its download.
    - The test's HOME is the private one under pytest's basetemp, which follows `TMPDIR`. So where /tmp is a RAM tmpfs, still run the test with `TMPDIR` on a disk path.
    - Its harness check (`scratch_refusal`) refuses a staging directory on a memory filesystem, or without room for the largest file, before any AWS call.
    - A passing run's down deletes the staged weights, so every run after a passing one stages the 30 GB again. Only an earlier run that failed before down leaves them for reuse.

- **The layout benchmark (`test_t2_vllm_layout.py`):** a passing run serves all 8 layouts with no findings: 1:08 wall, 120.5 endpoint min, $50.73, its evidence `docs/spikes/te/vllm-layout.json`.
  - It takes two ml.p4d.24xlarge at once in us-east-1, one a fixture, within the account's 8.
  - It measures the splits of `tests/harness/helpers.py` `LAYOUTS`: a dense 8.19 B bf16 fixture at TP 1, 8, 4 and 2 beside a 128-expert block-FP8 MoE at TP 1, TP 2, EP 8 and EP 2.
  - Each fixture is its own app and deployment, and runs its layouts serially. Every step is a `gpus-changed` recreate.
  - The test's own thread plans and benches. Its deploys and downs run in their own processes (`deploy_child.py <dir> <plan.json>`).
  - **Capacity:** before any create it counts every live ml.p4d.24xlarge in the region, any test's or worktree's. It needs that count plus its peak of 4 within the account's 8, and 4 free in the endpoint quota.
    - So it holds gpu.lock shared (`aws_gpu_shared`), which excludes every other GPU test, because they take it exclusive.
    - It also holds 4 instance slots (`GPUBOX_AWS_MAX_INSTANCES` must be at least 4).
  - **Each layout's steps:** the plan's checks before its approval (tensor and expert parallel, the IC's request, BINPACK at k > 1, the ceiling, the card's layout line, the recreate), the deploy to k copies, vLLM's own KV size from `gpubox logs`, then a steady closed loop through InvokeEndpoint.
    - The loop holds 8 calls in flight for 240 answers or 150 s, then 64 for 90 s, with 256 tokens out with `ignore_eos`, and every prompt with its own first line.
  - **Findings:** a refusal or a failed check is a FINDING, and its fixture goes down. A layout that doesn't serve is a FINDING with its code and first error line.
    - That covers any error from the deploy: engine-start-failed at vLLM's first fatal line, a hang to the IC deadline, a failed health check, or fewer than k copies. Expert parallel on the A100 is the open risk, and a passing run serves it.
    - A fixture goes down at once, endpoint first, so an IC stuck Creating stops billing. The next layout then deploys fresh (a first deploy again, its weights staged again, unbilled).
  - **Offline:** the tooling suite runs the same checks on every layout's plan built offline first (`test_every_layouts_plan_passes_the_t2s_checks_offline`). `pytest tests/integration/aws/test_t2_vllm_layout.py -k offline` runs its offline selection alone (a network test).
  - After the run the main session prints `derive`'s constants for the tracked evidence and pastes them into target.py (the unit pin test holds them to it).
  - A row's `log_error` is the first ERROR line in `gpubox logs` from about a minute before its deploy to its first copy serving, before the load. So it can be the previous layout's shutdown.

  The estimate, at $25.2513/h ($0.421 a minute, billed whole):

  | Step | Minutes | Cost |
  |---|---|---|
  | a fixture's first layout (instance launch, IC start, bench); the two fixtures' run side by side | 16 | $6.7 |
  | each further layout (recreate about 12, bench about 4) | 16 | $6.7 |
  | a fixture's down | 3 | $1.3 |
  | a layout that can't start: to its fatal line (a hang: to the IC deadline), then a down | up to 45 | up to $19 |
  | priorities 1-4 (dense 8 x 1 and 1 x 8; MoE 8 x 1 and EP 1 x 8) | 70 | $29.5 |
  | priorities 1-6 (adds the MoE's TP 4 x 2 and EP 4 x 2) | 102 | $42.9 |
  | all 8 (the default within the $65 cap) | 134 | $56.4 |

  The basis: the tensor parallel T2's 707 s from CreateEndpoint to serving (its staging comes first, unbilled), a vLLM recreate's 704 s median (`docs/spikes/te/vllm-update.json`, ml.g6.xlarge), and estimates for the bench and the down. The endpoint minutes and dollars are the serial run's. Side by side, the wall time is the longer fixture's: about 67 min of layouts and down, after staging its weights (the 16 GB and 31 GB stage at once through this machine, about 6 min, unbilled). The live check projects over both fixtures against the one cap. The receipts' upper bounds are higher: each prices its ceiling's 2 instances for every endpoint hour.

- **The GPU T2:** `test_t2_vllm.py` (its marks, time and cost are in the table above). It holds the stream T2 too, so the account's one g6 holds one chat deploy.
  - Before any AWS call it checks every swap's selection and contract change from the Hub alone (`preflight_swaps`).
  - The test expects certain behaviour from vLLM, SageMaker and the model. Any other behaviour (vLLM generating for a client that left, the reranker's order, the hang-up's window) prints a `FINDING` line. It fails the test only at its end, after `down` and the reaper.
  - Its `status --serving` reads use status's session, the operator role, which holds `sagemaker:InvokeEndpoint` (and `InvokeEndpointWithResponseStream` for the stream T2) on gpubox's tagged endpoints.
  - Run it when the vLLM preset, the proxy's stream path or `engines.lock.json`'s vLLM entry changes.
  - On ml.p4d.24xlarge it prints 2244.1 tokens/s at concurrency 8, and `{'EnableDetailedObservability': False}` on the described endpoint config.
  - The update downtime it times prints only under `-s`. A run on ml.g6.xlarge read it back from the deployment's events.ndjson (`docs/spikes/te/vllm-update.json`): the five swaps' median is 704.2 s, so `target.UPDATE_DOWN_MIN[("vllm", "gpu")]` is 12. The IC start alone, 381.4 s, leaves out the old IC's delete.
  - The `vllm-cpu-cores` figure stays spike V's `target.V_DECODE`, an L4 figure. It needs a run with `-s` to re-measure.
- **The TEI T2:** `test_t2_tei.py` (marks, times and costs in the table above).
  - On CPU, `test_tei_on_cpu_embeds_and_reranks_through_the_proxy_and_boto3`: an embedder then a reranker on the same endpoint, through TEI's routes, the proxy's OpenAI and Cohere translations and boto3.
    - The batch limit is the proxy's own 413 `too-many-inputs` from the deployed contract, and TEI's own 422 restored from the `ModelError` through `invoke_deployment`.
  - On CPU, `test_tei_on_cpu_rate_and_overload_on_the_ic`: the IC's rate.
    - Then `gpubox recommend --benchmark` through the CLI, its bound first, the plan approved as this file's `down` is and the measured steps inside their caps.
    - Then a burst of 1.5x the in-flight cap.
    - Then after `stop` the benchmark's `not-serving` refusal, from the CLI and from the approved plan applied again, with the IC still at 0 desired copies.
  - On GPU, `test_tei_on_gpu_matches_the_reference_with_the_throughput_goal`: parity against the reference, and the rate.
  - Each checks its selection from the Hub alone before any AWS call.
  - The test expects certain behaviour from TEI, SageMaker and the model. Any other behaviour (the reranker's order, how SageMaker carries TEI's 422, the 429's body or timing, a parity miss in direction or length, a failed call while measuring, a rate outside `REF_IPS`'s band) prints a `FINDING` line. It fails the test only at its end, after `down` and the reaper, as in the GPU T2.
- **The training T2s:** every training run ends with `down --purge`, then `standing` over its ledger prefixes and `runs/<dep>/`. Training is billed per second (spot bills less than the rate):

  | Test | Marks | Resources | Time | Cost |
  |---|---|---|---|---|
  | `test_t2_train_iam.py` (the operator's training denials: isolation off, runtime cap + 1, an off-list type, no KeepAlive, no `gpubox:app` tag; training-log reads; down's stream delete in a missing log group) | | none: every create is refused | under 1 min | $0 |
  | `test_t2_train_cli.py` (first, `-x`, ruling R3: the echo run, a stopped run, `deploy --from-run` plan only, and the dataset upload, reuse and delete) | | 2 x ml.c5.xlarge spot jobs | 13:09 measured | 145 billable s, under $0.01 |
  | `test_t2_train_gpu.py` (`cuda=True` on the Ray CUDA image as a training job) | `aws_gpu`, `aws_instances(1)` | 1 x ml.g6.xlarge on-demand job | 20:30 measured, 16 min of it Pending for capacity | 144 billable s, about $0.05 |
  | `test_t2_train_from_run.py` (a real fine-tune, its gate, `deploy anyway`, the golden replay) | `LONG` | 1 x ml.c5.xlarge spot job (922 s, 754 of them training), then 1 x ml.c6i.xlarge endpoint | 35:38 measured | 286 billable s (spot saved 69%) plus the endpoint, about $0.10 |
  | `test_t2_train_from_scratch.py` (examples/sagemaker-train-from-scratch: own network, no base model, gate, `deploy --from-run` from a blank app, invoke) | `LONG` | 1 x ml.c5.xlarge on-demand job, then 1 x ml.c6i.xlarge endpoint | 17:21 measured | 179 billable s ($0.01) plus the endpoint, about $0.05 |
  | the training T2s together (the cli file alone, then 8 related files at `-n 3`, 14 tests in 1:08:45) | | GPU: one instance | | about $0.20 measured |

  The gate at merge: offline data at HEAD, plus the aws data of these runs and of the archived full runs, carried onto HEAD by the same line diff. Unit+integration line 98.54%, function 99.94%, no file below 95%.

  - The carry script is `.scratch/archive/m1c-sdd/covcarry/carry.py`, git-ignored, beside the combined aws data `aws-m1c.coverage` for the next gate to carry: 115 files copied, 120 remapped, 996 of 37,622 arcs dropped.
  - Coverage data for `bench.py` goes with its worktree, so rerun its TEI CPU rate test.

  Measured on the echo run (`-rP` MEASURED lines):

  - A job spends about 65 s Starting and 165 s Downloading (the Ray Serve image) before 10-30 s of training, so TrainingTimeInSeconds is about 3 min for an echo. Spot billed 81 and 64 s of it.
  - A Stopped job fills BillableTimeInSeconds. SageMaker kept the stopped job Stopping 5.4 s (the stop command's wall time, two gpubox processes, was 25.6 s).
  - DeleteTrainingJob took 1.1-1.2 s (DELETE_DEADLINE_S is 900) and leaves the job's trial component, which `down` deletes (2 of 2).
  - `gpubox logs` read all 12,000 lines past the 10,000-event first page.

- **The SGLang GPU run** (`test_t2_sglang_gpu.py`, `make test-sglang-gpu`, `aws_gpu`, `aws_instances(1)`): SGLang
  0.5.22 can't start without a GPU, so its answers to the adapter are reached only here.
  - The run uses one ml.g6.xlarge training job in us-east-1, as the stack's training role, network isolated, max
    runtime 1800 s. It reads the quota first (read only).
  - It uses the pinned SGLang DLC by digest, and its entrypoint `sglang_gpu_driver.py`. That entrypoint starts the
    DLC's own `serve` with the adapter bundle and gpubox's env under coverage, as the container tier does.
  - It drives the jobs protocol against real SGLang serving `yujiepan/stable-diffusion-3-tiny-random`, then sends the
    adapter SIGTERM.
  - Channels go under `bundles/test-<run>/` and output under `runs/test-<run>/`, all deleted after, then the run's
    reap.
  - The job's coverage goes to `build/aws-sglang-gpu.coverage`, stamped with the sha256 of the adapter files that ran
    (`build/aws-sglang-gpu.sha256.json`).
    - `coverage-finish` joins it only while they are unchanged (`tests/harness/gpu_stamp.py`). An edit to
      `src/gpubox/sglang_adapter` means `make test-sglang-gpu` again.
  - Measured: 13:40 in all (395 s Pending, 237 s downloading the image, 116 s running), 361 billable s, about $0.11.
- **The SGLang T2** (`test_t2_sglang.py`, `aws_gpu`, `aws_instances(2)`, `LONG`, up to about $44): two
  legs on ml.p4d.24xlarge in us-east-1, the image leg only after the video leg passes in the same run.
  - The video leg (Wan2.2-TI2V-5B, one replica over the 8 GPUs) runs jobs through `gpubox invoke --job`: text to
    video, image to video, the full 121-frame shape as a real hangup (SIGTERM once the job is submitted, then the
    printed resume line), the queue's `busy`, and `bad-request` and `job-gone` through SageMaker.
  - The image leg (Z-Image-Turbo, 8 replicas of 1 GPU) runs one job, then 8 at once.
  - Each leg checks its plan (`check_plan`), goes down, and checks that nothing is left.
  - Step 1 of each leg runs on the Hub by path (`pytest tests/integration/aws/test_t2_sglang.py -k offline`), and its
    pure helpers run in the tooling suite.
  - It stages 34 and 33 GB through the staging directory, so run it with `TMPDIR` on a disk path.
  - Run it under the aws coverage data, so `cli/invoke.py`'s `_job_invoke`, `invoke/jobs.py` and
    `invoke/sagemaker.py` count: `GPUBOX_AWS_REGION=us-east-1 AWS_REGION=us-east-1 make coverage-rerun T=tests/integration/aws/test_t2_sglang.py`.
  - Evidence goes to `docs/spikes/te/sglang.json` with `GPUBOX_SPIKE_RECORD=1`.
  - Cost (estimate): about 54 endpoint min, about $23. At worst about 104 min, about $44 (leg 1 passes, then leg 2's
    start fails and is held until its IC leaves Creating). Wall time about 1 h 15 min, plus staging.
- **The endpoint replace T2:** `test_t2_endpoint_replace.py`. An isolated hero on ml.c6i.xlarge serves.
  - `network = "open"` makes a new endpoint config, so one deploy plan deletes the scaling, the IC and the endpoint, then makes them again (the card's `update-downtime` warning).
  - The hero serves again, and `down` leaves nothing, both endpoint configs included. One ml.c6i.xlarge at a time, 22:47 measured, about $0.10.
  - Measured from the run's events and ledger (`coverage-rerun` runs without `-rP`, so no MEASURED line printed): the deletes took about 191 s, the new endpoint was InService at 330 s, and the new copy served at 555 s (9.3 min). The warning's "about 7 min plus the time the old endpoint takes to go" holds.
  - SageMaker refuses ml.c7i.xlarge for inference-component endpoints, so a change to that type fails at CreateEndpointConfig. The type is off the allowlist. The old endpoint stays untouched, because the config is made before the deletes.
- **The Ray T2:** `test_t2_ray_tasks.py` (marks, time and cost in the table above): `test_ray_task_apps_serve_their_contracts_then_down_leaves_nothing`.
  - It runs four representative Ray task apps in turn on the one endpoint (a regression scorer, an image classifier, speech to text with OpenAI's multipart route, text to speech). It calls them through the proxy, the OpenAI SDK and a user's own boto3 `InvokeEndpoint`, then runs `down` and the sweep.
  - Its speech leg times whisper-tiny's 60 s clip on the IC three times and records the slowest, T1's protocol (`ray-cpu.json` `asr_ic`, written with `GPUBOX_RECORD_RATES=1`).
  - **The IC's memory limit:** it also reads the copy's cgroup memory limit from the IC's CloudWatch log. The runtime writes that limit once at load (`serve_runtime.loading.memory_limit`): under cgroup v2 it is the smallest `memory.max` from the copy's own cgroup up to the namespace root, with its path relative to the root.
    - The test prints it as a `FINDING ic-memory-limit` line that fails nothing, and records it in `asr_ic` (`memory_limit_found`, `memory_limit_bytes`, `memory_limit_file`).
    - Whether a CPU type's fit caps at the IC's 4 GB reservation is still open, and so is the `asr_ic` re-pin. To decide it, run with `GPUBOX_RECORD_RATES=1`: without it the run writes no record, and pytest captures the printed line of a passing test.
    - A found line with null bytes means no limit visible from inside the copy, never "not enforced": a limit above the namespace root is out of a container's sight.
    - The unit pin reads the slower of `asr` and `asr_ic`, so the re-pin is a data update: the record, then the value the unit test names.
  - A time past the 55 s deadline, or a decode short of the token cap, is a `FINDING` that fails the test only at its end, after `down` and the reaper.
- **TEI's rates:** `docs/spikes/te/tei-throughput.json` holds the rates `engine_env.REF_IPS` is pinned to (`tests/unit/test_engine_env.py`). They are inputs per second at the maximum length for `BAAI/bge-small-en-v1.5`.
  - `REF_BYTES` is the bytes its copy computes with: on the CPU, float32, `sizing.cpu_bytes`, 133,442,048 (every tensor element at 4 bytes, its 512 integer ones included). For this float32 checkpoint that is about its staged size.
  - The CPU records are written in that unit, and `cpu_local`'s record holds its staged 134,411,157, 0.7% more, inside the pin's band.
  - The file holds `cpu_local` from the T1 rate test (TEI's CPU image on a 2-CPU quota of the machine that ran it, unpinned as on an IC, written only with `GPUBOX_RECORD_RATES=1`).
  - It also holds `cpu` and `gpu` from the T2 rate tests on the IC, which always write theirs unless a call failed. Each entry says what it was measured on (`where`).
  - `REF_IPS["cpu"]` is 1.89, rounded from the 1.885 inputs/s one run measured on the ml.c6i.xlarge IC. The `cpu` record holds 1.966 from a later run, inside the pin's band. `REF_IPS["cpu"]` stays at the lower of the two rates, so it errs safe.
  - `REF_IPS["gpu"]` is the estimate (400): the measured GPU rate ran on ml.p4d.24xlarge and is recorded under its own key, `gpu ml.p4d.24xlarge` (589.632 inputs/s for `sentence-transformers/all-MiniLM-L6-v2`), and only a run on ml.g6.xlarge re-pins it.
  - Re-measure when the TEI pin, the CPU IC's reservation or its instance type changes.
- **The records the unit tests read** (`docs/spikes/te/`). Each is evidence from a real run, redacted by value (Test configuration, above). Each unit test that reads a record names the value to change when a new record moves it. So a re-measure is a data update, never an edit of the test:
  - `tei-throughput.json`: `engine_env.REF_IPS` (`tests/unit/test_engine_env.py`). TEI's rates, above, has the rest.
  - `ray-cpu.json`: `select.ASR_GPU_BYTES` (`tests/unit/test_select_ray.py`). The containers suite and the Ray T2, above, say how each record is measured.
  - `v.json`: spike V, vLLM and TEI on a GPU IC: the routes, the env the image reads, the sizing and decode rates, the logs of starts that served, the errors seen. `test_sizing.py`, `test_render_engines.py`, `test_plan_engine_lines.py` (the `vllm-cpu-cores` figure, `target.V_DECODE`, until a run measures it), `test_engine_env.py`, `test_proxy_rules.py`, `test_invoke_classify.py` and `test_sagemaker_logs_paths.py` read it.
  - `v-stream-parts.json` and `v-stream-raw.json`: a real vLLM stream as SageMaker framed it, part by part and raw. `tests/unit/test_sse.py` parses them.
  - `r.json`: spikes R1 and R2, Ray on a CPU IC: the answers a starting copy gives and the headers it sees. `test_invoke_classify.py`, `test_invoke_sagemaker_paths.py` and `test_sagemaker_logs_paths.py` read it.
  - `r0.json`: spike R0, the pinned engine images probed locally: the env families that change what an image runs. `tests/unit/test_engines_lock.py` holds `engine_env.FORBIDDEN_ENV` to it.
  - `tei-start-cpu.log` and `tei-panic-cpu.log`: TEI's CPU start, healthy and failed. `test_sagemaker_logs_paths.py` classifies them.
  - `v-capacity.json` (a GPU capacity failure) and `upstream-ray-ping.md` are notes no test reads.
- No moto, botocore Stubber, `unittest.mock`, or fake Hub, AWS or Kubernetes responses anywhere. Request shapes are checked offline against botocore's bundled models (`render.validate`).
