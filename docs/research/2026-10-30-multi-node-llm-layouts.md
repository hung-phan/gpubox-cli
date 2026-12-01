# Multi-node LLM layouts: tensor vs pipeline parallel on 8 p4ds (spike, 2026-10-30)

The question (human, 2026-10-30): with more nodes, what does each split of one model do? I measured it on an EKS Auto
Mode cluster that gpubox made. The cluster had 8 p4d.24xlarge (8 A100 40 GB each) from a capacity reservation in one
zone. The run used plain TCP between nodes (no EFA), Ray 2.58 with Ray Serve LLM and vLLM 0.26.

## The terms

- **TP (tensor parallel) n:** every layer's weights are cut over n GPUs. All n work on every layer and combine their
  results (an all-reduce) after each one. Inside a p4d this runs over NVLink. Across nodes it is a network round trip
  per layer.
- **PP (pipeline parallel) n:** the layers are cut into n consecutive groups, one per node. A token passes through the
  groups in turn. Only the activations (a small vector) cross the network, once per group.
- **Copies:** independent full models that share the requests (Serve's replicas).

`2 × (TP8 · PP4)` is 2 copies, each with 8 GPUs a layer (one node) and the layers over 4 nodes: 32 GPUs a copy.

## Method

- Model: Qwen3-235B-A22B-Instruct-2507, 470 GB bf16 (a test fixture, too large for one p4d's 320 GB).
- Every layout uses all 8 nodes (64 GPUs), so only the split changes. gpubox deployed the first layout, 4 copies of
  TP 8 × PP 2, which is gpubox's own pick. For each other layout I patched only the live RayService's serveConfigV2
  (`layout.py`). Each node read the weights from its NVMe again, but never downloaded them again.
- Load (`bench.py`): streaming chat calls of exactly 512 output tokens (`ignore_eos`). 1 client for 120 s, then 16
  and 64 clients for 180 s each. The load went through a `kubectl port-forward` on 127.0.0.1.
- Raw lines: `docs/spikes/tp-pp/results.jsonl`, with both scripts beside it.

## Results

| Layout | 1 client: decode tok/s | 16 clients: total tok/s | 64 clients: total tok/s | 64 clients: p50 / p95 latency | TTFT p50 at 64 | Errors |
|---|---|---|---|---|---|---|
| 4 × (TP8 · PP2) | 74 | 710 | **1991** | 15.7 / 17.5 s | 0.35 s | 0 |
| 2 × (TP8 · PP4) | 71 | 639 | 1790 | 17.8 / 19.5 s | 0.45 s | 0 |
| 1 × (TP8 · PP8) | 66 | 515 | 1518 | 21.6 / 21.7 s | 0.64 s | 0 |
| 4 × (TP16 · PP1) | 16 | 137 | 416 | 74.0 / 80.6 s | 0.63 s | 0 |
| 2 × (TP16 · PP2) | 11 | 116 | 336 | 97.5 / 98.2 s | 0.85 s | 0 |

## Findings

1. **TP across nodes over TCP is 4–5× slower.** Cut every layer over 2 nodes, and each of the 94 layers needs a
   network all-reduce for every token. Decode then falls from 74 to 16 tok/s for one call. Total throughput falls from
   about 2000 to about 400 tok/s. The first token stays under a second (prefill is one pass, not one per token).
2. **PP across nodes is cheap.** Each extra stage costs about 4% for one call (74 → 71 → 66 tok/s). It costs more at
   full load (1991 → 1790 → 1518 at 64 clients). A deeper pipeline has more bubbles to fill.
3. **More copies beat bigger copies.** On the same 8 nodes, 4 copies of the smallest layout that fits give about 30%
   more throughput than 1 copy over all 8. They also give lower latency.
4. **So the rule is: TP inside a node, PP only as far as the model needs to fit, then scale by copies.** gpubox
   already picks that (`pipeline_nodes`: the fewest nodes that hold the weights and a KV cache, TP = the node's GPUs).
   gpubox never splits TP across nodes. Nothing changes in the product. This is the evidence for it.
5. **Never offer cross-node TP**, and (6) EFA doesn't change that.

## Also found on the way

- **A copy over several nodes read as "waking" for ever** in deploy, status and invoke. Serve runs its proxy only on
  the node with the copy's replica. KubeRay's worker readiness probe reads that proxy. Fixed in a4ea03db.
- **A layout change can't roll on a full cluster.** Serve keeps the old copy's GPUs until the new copy runs. So a new
  layout that needs the same GPUs waits for ever. TP 16 after TP 8 · PP 8 gave "3 replicas that have taken more than
  30s to be scheduled". The spike removed the app first. gpubox's own redeploy is still to be checked. A new pipeline
  depth changes the worker group. That may make KubeRay build a new cluster (with new nodes) instead.
- Weights: 470 GB reached 8 nodes from the Hub in about 11 minutes (ConfigMap mode, every pod fetching its own copy).
  A layout change was ready in 4 to 10 minutes from the NVMe.

## EFA (second cluster, 2 reserved p4ds, branch `efa`)

How I turned it on: on Auto Mode a worker asks `vpc.amazonaws.com/efa: 4`. Auto Mode then launches a node with 4 EFA
devices (and 21120Mi of hugepages). No device plugin: Auto Mode runs it itself, and AWS's chart
keeps off Auto Mode nodes. Asking `hugepages-2Mi` as well (EKS's EFA page does) made Auto Mode find no p4d at all.
NCCL then logged `Selected provider is efa` and `via NET/Libfabric/0..3/GDRDMA` (all 4 NICs, GPUDirect RDMA). The Ray
LLM image already has aws-ofi-nccl and libfabric. The TCP comparison is the same nodes with `NCCL_NET=Socket`
(NCCL logged `Using network Socket`).

| One copy on 2 p4ds | Network | 1 client: decode tok/s | TTFT p50 | 4 clients: total tok/s | TTFT p50 |
|---|---|---|---|---|---|
| TP8 · PP2, short prompt | TCP (8-node run, 4 copies) | 74 | 0.28 s | – | – |
| TP8 · PP2, short prompt | EFA | 73.5 | 0.27 s | 201 | 0.32 s |
| TP8 · PP2, 6k-token prompt (unique) | EFA | 73.1 | 0.72 s | 158 | 1.60 s |
| TP8 · PP2, 6k-token prompt (unique) | NCCL sockets | 73.3 | 0.76 s | 159 | 1.61 s |
| TP16 · PP1, short prompt | TCP (8-node run) | 16 | 0.51 s | – | – |
| TP16 · PP1, short prompt | EFA | 14 | 0.31 s | 44 | 0.41 s |

6. **EFA buys nothing here.** Pipeline stages send little, even for a 6k-token prompt's prefill. Cross-node TP stays
   5x slower with EFA and GPUDirect RDMA on. Decode makes two small all-reduces per layer on every token across 16
   ranks. Round-trip time bounds those calls, not bandwidth. So gpubox does not ask EFA (the branch stays unmerged as
   the reference), and never splits TP across nodes.

### Retest: raw NCCL latency, EFA against TCP (third cluster, 2 reserved p4ds)

Finding 6 was a guess until this run. `allreduce.py` ran under torchrun in both worker pods (16 ranks, bf16, 200 timed
calls after 20 warm-ups). It ran next to the idle 235B deployment. It timed an all-reduce over all 16 ranks, and an
all-reduce over one node's 8. It also timed a send from rank 0 to rank 8 (what a pipeline stage does). NCCL's log
said `NET/Libfabric` for EFA and `NET/Socket`
with `NCCL_NET=Socket`. Microseconds a call (`nccl-results.jsonl`):

| Size | All-reduce 16, EFA | All-reduce 16, TCP | Send, EFA | Send, TCP |
|---|---|---|---|---|
| 8 KB | 240 | 268 | 64 | 60 |
| 64 KB | 263 | 450 | 74 | 67 |
| 512 KB | 343 | 1109 | 178 | 201 |
| 4 MB | 983 | 2685 | 400 | 1740 |
| 32 MB | 2254 | 16984 | 2815 | 14071 |

- **Why EFA buys nothing for serving:** decode's messages are small. One token's hidden state is 8 KB (4096 bf16),
  and a batch of 64 is 512 KB. At those sizes a cross-node call costs about 250 µs either way. So latency is the
  limit, and EFA's latency is no better than TCP's on p4d. EFA wins 3-8x only from about 4 MB up: bulk transfers, as
  in training.
- **TP8·PP2:** each decode step crosses nodes once, with a send of 8-512 KB in 60-200 µs. The whole step takes about
  14 ms (73 tok/s), so the network is about 1% of it, either way. A 6k-token prefill sends about 48 MB once. EFA saves
  about 11 ms of the 0.76 s TTFT. That matches the 0.72 against 0.76 s seen.
- **TP16:** two all-reduces per layer and 94 layers make 188 cross-node calls a token. 188 × 250 µs = 47 ms, a ceiling
  near 20 tok/s before any compute. The run measured 14-16 tok/s. Over EFA the floor stays, because it is round trips.
- One node's 8-rank all-reduce took 45-170 µs here, noisy because vLLM held the GPUs.

### S3 mode at this size (the same run)

The 235B's first deploy in S3 mode, from approve to serving: 1 h 50 min. Staging through this machine took 65 min
(470 GB, about 120 MB/s). The copy into the deployment's own prefix took about 11 min (in S3). Each node's
`aws s3 cp` took 15.6 min (about 500 MB/s, the CLI's default 10 parallel requests). vLLM's load took about 12 min.
ConfigMap mode's Hub fetch took 11 min on each node. Later starts skip the staging. The node copy can go faster with
more parallel requests.

## Not measured

- A dense model (more data per layer), p5's 3200 Gbps EFA, and training, where EFA is known to matter.
- The first prompts repeated one text, which vLLM's prefix cache answered without a prefill. The long-prompt runs
  start each prompt with a unique line.
- One model only (a mixture of experts with 22B active parameters). A dense model moves more data per layer.
