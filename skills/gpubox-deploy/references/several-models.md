# Several models

**Default: one deployment per model.** Each bills its own instance, scales on its own and fails alone. Use that
unless the person wants the models on one instance, or one call that runs them in turn (embed, then rerank).

Two ways to share one instance:
- **Engine models (vLLM, TEI, SGLang):** `[models.<name>]` tables, one inference component each on one SageMaker
  endpoint. `gpubox init MODEL --instance-type T --add-model NAME=REPO` pins them, `gpubox invoke --model NAME` calls
  one. Details and codes in [engines](engines.md).
- **Models with their own code, or calls composed inside the instance:** one Ray app with several repos (below).

## GPU partitions (MIG)
Use this only when the person asks for it. Without `partition`, each copy uses whole GPUs.
- `partition = "<profile>"` cuts each GPU into slices. Each copy uses one slice. Set it beside `instance_type`, or
  on the main model and on every `[models.<name>]` (all or none: `partition-mixed`). Engines: vllm and tei. No `gpus`.
- Profiles: p4d mig-1g.5gb, 1g.10gb, 2g.10gb, 3g.20gb, 4g.20gb, 7g.40gb. p5 mig-1g.10gb, 1g.20gb, 2g.20gb, 3g.40gb,
  4g.40gb, 7g.80gb. g7 mig-1g.16gb, 2g.32gb. g7e mig-1g.24gb, 2g.48gb, 4g.96gb.
- The model must fit the slice's GB (`partition-too-small`). Plan cuts every GPU the same way: of each profile, its
  models' max copies over the GPUs, rounded up. The units must fit one GPU (7 compute, 8 memory on p4d and p5:
  `partition-layout-too-big`). The card shows each slice and the layout.
- A new layout is a new endpoint: one model replaces it, `[models]` stops `models-endpoint-change`.
- Bills the whole instance, as before. The card's share per model is an estimate (by compute units).
- Regions: us-east-1, us-east-2, us-west-2, ap-southeast-1, ap-northeast-1, eu-central-1, eu-west-1
  (`partition-region`). Other stops: `partition-unknown`, `partition-not-supported`, `partition-tp`,
  `partition-engine`, `partition-ami`.

```toml
instance_type = "ml.p4d.24xlarge"
partition = "mig-3g.20gb"      # the chat LLM
[models.embed]                 # with model, revision, task
partition = "mig-1g.5gb"       # each GPU: [mig-3g.20gb, mig-1g.5gb]
```

## One Ray app with several repos
Your own app (`task = "custom"`) can load other Hub repos besides `model`. Each `[weights.<name>]` table names one
(a name is 1-31 lowercase letters, digits and `-`, at most 8):

```toml
[weights.embed]
model = "org/embed-model"
revision = "<40-char sha>"
[weights.rerank]
model = "org/rerank-model"
revision = "<40-char sha>"
model_files = ["*.safetensors", "*.json"]   # optional, as the top-level key
```

`gpubox init org/main-model --custom --weights embed=org/embed-model --weights rerank=org/rerank-model` (or
`gpubox init --blank --dir <dir> --weights ...` when no repo is the main one) writes them with the revisions pinned. A table with no revision stops plan (`weights-unpinned`), and its fix gives the sha.
Plan reads each repo with the person's own Hub login, stages each once, and lists every file on the card. It bills
the one instance and the S3 copy of every repo's weights. In the app, `weights_of("embed")` (from `gpubox_serve`) is that
repo's folder. `load(weights)` still gets `model`'s. On EKS a gated repo needs S3 mode (the default).

## The pipeline recipe
One Serve deployment per model, each on the `gpubox_serve` Runtime (its own load and model thread). An ingress
awaits them through handles (Serve's `DeploymentHandle` composition). The pinned Ray 2.59 has no older DAGDriver
and InputNode graph API. Their `num_gpus` must add up to `GPUBOX_GPUS` (the copy's GPUs, `gpus` on EKS),
and their `num_cpus` to `GPUBOX_CPUS`.

```python
import asyncio, os
from pathlib import Path
from gpubox_serve import weights_of
from gpubox_serve.ingress import Runtime
from ray import serve

APP = Path(__file__).parent
GPUS, CPUS = int(os.environ.get("GPUBOX_GPUS") or 0), float(os.environ.get("GPUBOX_CPUS") or 1)

def load_embed(path): ...      # EDIT, as load()
def embed(model, doc): ...     # EDIT: runs on this deployment's model thread

@serve.deployment(ray_actor_options={"num_cpus": CPUS * 0.45, "num_gpus": GPUS * 0.5})
class Embed:
    def __init__(self):
        self.runtime = Runtime.from_app(APP, load=load_embed, weights=weights_of("embed"), threads=1)
    async def __call__(self, doc):
        loaded = self.runtime.loaded
        if loaded is None or loaded.model is None:
            raise RuntimeError(loaded.error if loaded else "loading")
        return await self.runtime.run(embed, loaded.model, doc)
    def check_health(self):
        self.runtime.check_health()

# class Rerank: the same, with weights_of("rerank") and the other half of the GPUs

@serve.deployment(ray_actor_options={"num_cpus": CPUS * 0.1})
class Ingress:
    def __init__(self, embed, rerank):
        self.embed, self.rerank = embed, rerank
        self.runtime = Runtime.from_app(APP, load=lambda _: None, handlers={
            "/embed": self.one_embed, "/rerank": self.one_rerank, "/search": self.search})
    async def one_embed(self, _, call):
        return await self.embed.remote(call.doc)
    async def one_rerank(self, _, call):
        return await self.rerank.remote(call.doc)
    async def search(self, _, call):  # the composed route
        found = await self.embed.remote(call.doc)
        return await self.rerank.remote({**call.doc, "candidates": found})
    async def __call__(self, request):
        return await self.runtime.handle(request)
    def check_health(self):
        self.runtime.check_health()

app = Ingress.bind(Embed.bind(), Rerank.bind())
```

`async def` handlers run off the model thread, so the ingress never blocks it. For independent calls,
`await asyncio.gather(self.embed.remote(a), self.rerank.remote(b))` runs them at once. Never await them one by one in
a loop. List every deployment in `app/config.yaml` (EKS scales each one it lists):

```yaml
applications:
  - name: app
    route_prefix: /
    import_path: deployment:app
    deployments:
      - name: Embed           # its own bounds: Serve adds Embed replicas alone
        autoscaling_config: {min_replicas: 0, max_replicas: 4, target_ongoing_requests: 2}
      - name: Rerank          # none: [scale]'s bounds
      - name: Ingress
```

Set `[invoke] routes = ["/embed", "/rerank", "/search"]` and point the example at `/search`, so the smoke runs the
full pipeline. On EKS each deployment idles to zero on its own. The first composed call after that waits for each
cold one.

## Each deployment scales on its own
A listed deployment with its own `autoscaling_config` (`min_replicas`, `max_replicas`, `target_ongoing_requests`)
scales between its own bounds. One without keeps `[scale]`'s. Never set a fixed `num_replicas`.
- **EKS:** unset keys take `[scale]`'s. The delays and `idle_after` always come from `[scale]`. Each replica past
  one gets a worker pod of its own, which the autoscaler adds when Serve asks. The worker group's ceiling is every
  deployment's max summed (1-64). That many workers can bill at the peak, none past what runs. Idle is on only
  when every min is 0. `eks-idle-mixed` names the ones that keep a replica, and their workers always bill. `gpubox idle
  on` takes all to zero, and `gpubox idle off` brings back each one's own min (1 at least). A fixed
  `num_replicas` stops `eks-own-scaling`.
- **SageMaker:** Serve scales replicas inside each copy, which bills whole. `[scale]` still adds whole copies by load.
  Unset keys take Serve's defaults (a hand-written `autoscaling_config` without `max_replicas` stays at 1.
  `num_replicas: auto` is 1 to 100). Plan prints each one's bounds (`pipeline-replicas`). It stops
  `pipeline-dont-fit` when the max replicas times the `num_gpus` (or `num_cpus`) in `ray_actor_options` in
  config.yaml is more than the copy's GPUs (cores). Plan does not check values set in Python: write them in config.yaml.

## Many same-shape models: multiplexing
For many fine-tunes of one base, each called now and then, use one deployment with `@serve.multiplexed(
max_num_models_per_replica=N)` on an `async def get_model(model_id)` that loads `weights_of(model_id)`. Each is a
`[weights.<name>]` repo: nothing is fetched at runtime. Serve evicts the least recently used one. The ingress reads
the id from `call.attrs`: `route=/predict,model=<name>` in CustomAttributes, which SageMaker's adapter passes on. On
EKS send the same `X-Amzn-SageMaker-Custom-Attributes` header. Then the ingress calls
`self.model.options(multiplexed_model_id=name).remote(...)`.
Limits: at most 8 repos. Every one is staged and billed in S3. A cold model loads on the call.

## Several applications in one config.yaml
Use one application with several deployments for composition and per-deployment scaling. Several `applications`
(each its own `name`, `route_prefix` and `import_path`) update independently and call each other with
`serve.get_app_handle(name)`. On EKS, gpubox renders and scales each at its `route_prefix` on the Serve Service. On
SageMaker, all start in each copy, but InvokeEndpoint reaches only the one at `route_prefix: /`: only a handle can
call the others.
