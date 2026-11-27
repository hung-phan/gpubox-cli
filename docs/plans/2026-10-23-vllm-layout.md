# The vLLM layout picker: the best split of one node for any model (plan, 2026-10-23)

**Revision 1 (2026-10-23).** This revision follows `.scratch/sdd/layout-plan-review.md` (0 Critical, 7 Important,
15 Minor) and the lead's rulings.

The Important findings. Each fix has a named test that fails on today's code.
- **I1:** the picker's loop has one fit check, `size_on(n)`. `vllm_gpus`' `allowlist.fit` call goes. It was the
  1.5 x rule that kept the human's example refused. Test: `test_the_human_example_fits_a_named_p4d`.
- **I2:** `fit_error` skips `expert-parallel-unusable` and `gpus-dont-split` as it skips the size refusals, so one
  type can't abort the walk. Test: `test_the_walk_skips_types_where_expert_parallel_cant_run`.
- **I3:** the type walk prefers types whose layout meets `KV_SEQS[goal]` and falls back to "holds one sequence".
  Goal cost keeps today's cheapest-first order. It is one sort key in `ranked_types`, not a second walk. Test:
  `test_the_walk_prefers_types_that_meet_the_goals_kv_target`.
- **I4:** a layout whose `max_model_len` is below the longest any layout keeps doesn't meet the KV target. The
  fallback prefers the longest length, then the KV per GPU. Test:
  `test_a_layout_that_cuts_the_context_misses_the_kv_target`.
- **I5:** the fallback test's config gets 64 KV heads. Test: `test_the_kv_target_falls_back_and_says_so`.
- **I6:** the MoE matrix measures 8 copies x 1 GPU. Test:
  `test_the_matrix_changes_k_at_every_step_and_measures_moe_copies`.
- **I7:** every benchmark call starts with its own first line, so prefix caching can't flatter copies. Test:
  `test_every_benchmark_prompt_has_its_own_first_line_and_one_length`.

The lead's rulings:
- **The T2 runs serially:** one p4d at a time. The human's rule is "perf spikes stay serial". The human approved all
  8 layouts at about $56. The default runs all 8. `GPUBOX_AWS_LAYOUT_BUDGET_USD` caps it (default 65), and
  `layouts_within` gives the order. The parallel variant and its client-contention check are gone.
- **Real-AWS runs:** us-east-1 only.
- **Open questions 1 and 8:** settled by I3 and the budget ruling.
- **Base:** main at 2aa0f67. `render.PACKED` now carries `AvailabilityZoneBalance` PERMISSIVE: SageMaker refuses
  BINPACK without it. The T2 asserts it at k > 1. No line reference below moved between 2fc505a and 2aa0f67, except
  `docs/verification.md:323` → `:324`.

The Minor findings:
- **Folded in:** M1 (EP uses no all-to-all at DP = 1). M2 (vLLM's padding path needs an explicit `moe_backend`). M3
  (NVLink is a hand table in `images.py`, with no catalog field, and the interconnect joins the sizing task, so there are
  4 tasks). M4 (the `recommend.rank` step is gone: vLLM never reaches it). M6 (the test list is fixed). M7
  (fixture fidelity). M8 (`bench.summary` takes pairs). M9 (the T2's goal is balanced, and IC cores are recorded). M10
  (stale cap text fixed, and serial). M11 (risk 9). M12 (shared experts are checked under TP too). M13 (one wording for
  `experts()`, with DBRX noted). M14 (vllm-cpu refuses `enable_expert_parallel`). M15 ("minimax" joins the guard's
  `MODEL_NAMES`, and risk 10: no copied config, a hand-built shape dict).
- **The review's sequencing note:** the branch merges with Task 4's measured constants (Task 4, after the run).
- **Rejected:** M5 (drop `close`). See the last line under Risks.

**Revision 2 (2026-10-23).** This revision follows the review's Task 5 addendum (T1-T5) and the lead's ruling.
- **Serial, as before:** one fixture at a time on one p4d, its layouts by recreate. T2-T5 cover the parallel run
  only, so they fall away.
- **T1's serial figure:** about $56.4 for the 8 layouts, under the cap `GPUBOX_AWS_LAYOUT_BUDGET_USD` (default 65).
- **The 8 layouts:** MoE 8 copies x 1 GPU (I6) takes the place of MoE 2 copies x 4 GPUs, so there are still 8.
- **The fast-fail note:** the run catches a layout vLLM can't start at its first fatal log line. It records the
  failure as a FINDING, and the run continues (Task 4 steps 3 and 6). The recreate after it carries `ic-failed`,
  which the step-3 assert accepts.
- **The licence (risk 10):** no model config with an "other" licence is in the repo. Task 1's fixture is the
  hand-built shape dict `MOE_BLOCK_FP8_256X1536` in `tests/helpers.py` (lead's ruling).

**Revision 3 (2026-10-23).** This revision folds in the re-review's N1-N9 (`layout-plan-review.md`, "Re-review 1"),
as it states them:
- **N1:** the walk's preference uses at least balanced's 4 sequences a GPU for every goal but cost:
  `max(KV_SEQS[goal], KV_SEQS["balanced"])`, through `Layout.per_gpu` and `prefers()`. Goal latency no longer walks
  to the L4: the dense fixture at latency ranks ml.g6e.xlarge first (I3 test).
- **N2:** the T2 asserts `MaxInstanceCount` is 1 plus the plan's surge, at most 2. `CurrentInstanceCount == 1` stays
  the guard. The test holds `aws_instances(2)`, as `test_t2_fill_node.py` does.
- **N3:** `layouts_within(7, rate)` keeps none, and `layouts_within(8, rate)` keeps priority 1 (19 min, $7.996).
- **N4:** the live budget check reserves the estimates of every not-yet-run layout with a higher priority.
- **N5:** `prefer` no longer depends on `instance_type`, so approve's re-render, which pins the planned type, ranks
  as plan did. A named type is picked whatever its rank.
- **N6:** an int `gpus` pin's split is checked once before the walk (`pin_refusal`), so `gpus-dont-split` names the
  heads or blocks, never a type's GPU count.
- **N7:** the KV shortfall is a plan warning, `vllm-kv-under-target`, on every type, one GPU included. It is no longer
  a clause of the layout's why.
- **N8:** the balanced g5.12xlarge assert in `test_pcie_nodes_take_copies` passes today. A 14 B-shaped case on
  ml.g6e.48xlarge at goal throughput takes its place. Only the KV target moves that case (n = 2, and today n = 1).
- **N9:** one prompt counter spans the whole run (warm-up, low and high, every layout), so no prompt repeats.

**Revision 4 (2026-10-23, Task 2 fix round 1).** The lead's ruling on the review's serving note b (wiki:
ml-training/inference-optimization §"12. Anti-Patterns": "Tensor parallelism over PCIe"): on a PCIe type the picker
never widens tensor parallel past the fewest GPUs that split and fit the weights. A KV shortfall there means copies and
the `vllm-kv-under-target` warning. So N8's 14 B shape on ml.g6e.48xlarge at throughput stays at n = 1 (k = 8) with
the warning. I4's g5.12xlarge case stays there too (n = 1 at 16384, and `gpus = 2` keeps 32768). I4's rule still holds on
NVLink, where its test now runs with a span of 1. A 70 B-class dense shape on ml.g6e.48xlarge stays at TP 4 (the
ruling's test). `Layout.per_gpu` counts sequences at the longest length any layout keeps, and the warning rounds it
down ("7.9", never "8.0" under 8, and I5 prints "1.3"). `vllm_layout` drops its unused `weights_bytes`.

**Ask (human, 2026-10-23):** "the idea of gpubox is to host any model with best config". For LLMs, "isn't more gpus
will be more efficient and also work for tensor parallel". Example: "i want to host a minimax model".
**Chosen (human):** "measure, then pick". One vLLM layout picker. The default rule is tensor parallel over every GPU
on NVLink nodes and copies on PCIe nodes, and one real p4d benchmark refines it. `gpus` lets a user set vLLM's GPUs
per copy. Decision text: `docs/product-decisions.md`, "The best layout for any model" and "Fill the node".

**Base:** `main` at 2aa0f67. Fill the node is merged: k = `render.per_instance(type, ic)` copies per instance, and
`render.PACKED` at k > 1. Line numbers below are main's at 2aa0f67. Implementers follow `.scratch/sdd/rules.md`.

**Scope:** vLLM on GPU types. TEI, Ray apps, own images and vLLM on Graviton keep today's rules, except that
vllm-cpu refuses `enable_expert_parallel` (M14). There are no AWS calls in Tasks 1-3. Task 4 is written by an
implementer and run by the main session, in us-east-1.

---

## 1. What the research found (cited)

**Today's rule.** `target.vllm_gpus` (`target.py:1049-1083`) takes the fewest GPUs, a power of two
(`sizing.tp_sizes`), that do three things:
- split the heads and the quantized shards (`sizing.tp_skip_reason`, `sizing.py:472-504`).
- hold the weights x 1.5 (`allowlist.fit`, `FIT_HEADROOM`).
- leave KV room for one sequence (`sizing.size_vllm`).

Fill the node then runs `G // n` copies. On an NVLink node this is often not the best layout. One copy over more GPUs
stores the weights once. So it leaves far more KV cache and cuts the time per token. (wiki:
ml-training/inference-optimization §"7.3 Tensor / Pipeline / Expert Parallelism at Serving Time", and §"1. Mental
Model": decode is bound by memory bandwidth.)

**Why gpubox refuses MiniMax-M2.7 on ml.p4d.24xlarge today.** There are two reasons, both found by running gpubox's
own code on the Hub's config.json (sha d494266) and its per-dtype counts (230.07 GB stored).
1. At TP 8, its experts' `intermediate_size` 1536 shards to 192, which is not whole 128 blocks. `tp_skip_reason`
   says "a quantized layer of 1536 doesn't split into whole groups of 128 over 8". This matches vLLM's own check at
   the pinned commit 1a3a7a8 (labelled 0.31.1): `fp8_utils.validate_fp8_block_shape_moe` raises when
   `intermediate_size_per_partition` isn't divisible by block_n or block_k
   ([source](https://github.com/vllm-project/vllm/blob/1a3a7a8/vllm/model_executor/layers/quantization/utils/fp8_utils.py)).
2. Weights x 1.5 is 345.1 GB, and the node has 8 x 42.95 = 343.6 GB, so `allowlist.fit` refuses it even at 8 GPUs.
   gpubox's own vLLM overhead model (`size_vllm`: the larger of 1.5 GB a GPU and 10 % of the weights, at 0.90
   utilization) leaves 56 GB. The 1.5 x factor counts the overhead twice for vLLM.

**Expert parallel in vLLM 0.31.1 (1a3a7a8).**
- **EP size:** `--enable-expert-parallel` shards the MoE layers over EP = TP x DP ranks. With DP = 1, the attention
  layers stay tensor parallel over the same TP ranks. The source says "EP_SIZE = TP_SIZE x DP_SIZE", and "When TP > 1:
  Attention weights are sharded using tensor parallelism"
  ([vLLM EP deployment](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)).
- **Whole experts:** at the pinned commit, `FusedMoEParallelConfig.make` gives the MoE layer its own TP size of 1.
  It also sets `ep_size` = tp x dp x pcp when EP is on. `FusedMoEConfig` then splits `intermediate_size` by that TP of 1, so each
  GPU holds whole experts
  ([config.py](https://github.com/vllm-project/vllm/blob/1a3a7a8/vllm/model_executor/layers/fused_moe/config.py)).
  The block check above then sees 1536, which is whole blocks. MiniMax-M2's experts take `config.intermediate_size`
  (`models/minimax_m2.py`, and the review read it).
- **No all-to-all at DP = 1 (M1):** `use_all2all_kernels` needs dp, pcp or sp above 1 (`fused_moe/config.py`), and
  `use_all2all` is false at DP = 1 (`config/parallel.py`). So EP's traffic is the same all-reduce TP does, and the
  PCIe rule treats EP like TP. The wiki's "Requires AlltoAll" (ml-training/inference-optimization §"7.3") assumes
  DP + EP.
- **Uneven experts:** vLLM allows experts that don't divide evenly (`determine_expert_map`,
  [docs](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/fused_moe/expert_map_manager/)). gpubox
  requires experts % GPUs == 0 anyway, so each GPU's share of the weights is even, as `size_vllm` assumes (opinion).
- **DP attention is out:** vLLM's data parallel for MoE (`--data-parallel-size`) isn't one of gpubox's layouts. Its
  DP ranks sync every forward pass
  ([vLLM DP deployment](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/)). gpubox's copies are
  separate SageMaker IC copies and can't share an EP group (risk 7).

**Block-FP8 MoE on Ampere (A100, CC 8.0) in 0.31.1.**
- **W8A16 on Ampere:** FP8 checkpoints run on Turing and Ampere as weight-only W8A16 through Marlin. The source says
  "Turing/Ampere GPUs are supported for W8A16 (weight-only FP8) utilizing Marlin kernels"
  ([vLLM FP8](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/)). The wiki's quantization page says FP8 needs
  H100 or L4 (wiki: ml-architectures/quantization §"FP8 (Hopper/Ada Native)"). The primary source wins. That page is
  out of date.
- **Marlin, not Triton, on an A100:** at 1a3a7a8 the MoE backend oracle tries TRITON before MARLIN
  ([oracle/fp8.py](https://github.com/vllm-project/vllm/blob/1a3a7a8/vllm/model_executor/layers/fused_moe/oracle/fp8.py)).
  Triton offers FP8 schemes only when `current_platform.supports_fp8()`, which on CUDA is `has_device_capability(89)`
  ([triton_moe.py](https://github.com/vllm-project/vllm/blob/1a3a7a8/vllm/model_executor/layers/fused_moe/experts/triton_moe.py),
  [cuda.py](https://github.com/vllm-project/vllm/blob/1a3a7a8/vllm/platforms/cuda.py)).
- **Marlin takes EP:** Marlin MoE needs CC 7.5, accepts only the `kFp8Static128BlockSym` weight key, and refuses only
  FlashInfer's two-sided NVL kernels
  ([marlin_moe.py](https://github.com/vllm-project/vllm/blob/1a3a7a8/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py)).
- **Refined blocks are Triton's only:** when a TP shard isn't whole 128 blocks, the oracle refines the blocks to
  gcd(...): 192 gives [64, 64]. "Only Triton-based kernels can consume the refined block shape". So on an A100, TP 8
  without EP fails for such an MoE, and EP (whole 128 blocks) runs on Marlin. On CC 8.9 and later, TP-only may load
  through Triton with refined blocks. gpubox keeps refusing it (risk 3).
- **Padding needs an explicit backend (M2):** `pad_tp_shard_to_weight_blocks` loads such shards by padding them (192
  to 256), but only with an explicit `moe_backend`. gpubox never sets one, and padding adds about 33 % to expert
  memory. Don't relax the check from this path.
- **No real run yet:** no real A100 run of a block-FP8 MoE with EP yet. Task 4 is the first.

**The interconnect: AWS publishes no NVLink field.**
- **Not in EC2's tables:** EC2's accelerated-computing spec tables list GPUs and their memory, with no interconnect
  column ([specs](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html), checked 2026-10-23).
  `DescribeInstanceTypes` has none either.
- **On the family pages:**
  - P4d and P4de have A100 with NVSwitch ([P4](https://aws.amazon.com/ec2/instance-types/p4/)).
  - P5, P5e and P5en have "up to 900 GB/s of NVSwitch GPU interconnect"
    ([P5](https://aws.amazon.com/ec2/instance-types/p5/)).
  - P6-B200 and P6-B300 have fifth-generation NVLink, "up to 1.8 TBp/s of bandwidth per GPU"
    ([P6](https://aws.amazon.com/ec2/instance-types/p6/)).
- **PCIe:** the multi-GPU G families connect their GPUs over PCIe. Those families are g4dn, g5, g6, g6e, g7 and
  g7e (T4, A10G, L4, L40S, RTX PRO 4500 and RTX PRO 6000 Server). Their datasheets list no NVLink. Task 1 cites each URL beside the family.
- **Where gpubox holds it (M3):** a hand table of families in `images.py`, beside `instance_family`. A unit test fails
  when the catalog has a multi-GPU family the table doesn't classify, so a catalog regeneration that adds one can't
  ship unclassified.

**TP over PCIe.** Tensor parallel all-reduces twice a layer, and PCIe "is not fast enough". The wiki's default at
serving time is "TP within a node, replica across nodes", and "Tensor-parallelize if a single GPU is too small.
NVLink-connected only" (wiki: ml-training/inference-optimization §"3. Hardware", §"7.3", §"10. Performance-Tuning
Playbook" steps 9-10, §"12. Anti-Patterns": "Tensor parallelism over PCIe"). At DP = 1 EP's traffic is TP's
all-reduce (M1).

**The scaling target must grow with the copy.**
- **Today:** gpubox's target-tracking `TargetValue` counts in-flight requests per copy. `sizing.target` = min(8,
  max(1, floor(0.5 x full-length concurrency))) (`sizing.py:616-618`, perf study 2.4). It was set for one-GPU copies.
- **The problem:** one copy over 8 GPUs would add a whole second p4d at 8 requests in flight, while 8 one-GPU copies
  hold 64.
- **The fix:** the cap becomes 8 per GPU of the copy, so the node's target is 8 x G whatever the layout.

**Prefix caching (I7).** vLLM 0.31.1 turns prefix caching on by default for a supported model
(`engine/arg_utils.py`, the review read it). gpubox can't turn it off: it isn't on `engine_args.VLLM`. A fixed
benchmark prompt would skip prefill on every call after a copy's first (wiki: ml-training/inference-optimization
§"6.4 KV-Cache Sharing").

---

## 2. The rule

Notation:
- G = the type's GPUs.
- n = GPUs per copy: vLLM's `--tensor-parallel-size`. With expert parallel, EP spans the same n GPUs, and DP = 1.
- k = G // n copies (`render.per_instance`, unchanged).

**Candidates.** For each n in `sizing.tp_sizes(G)` (1, 2, 4, 8), or the one n that `gpus` pins:
- tensor parallel only: (n, ep=False).
- for an MoE at n >= 2: (n, ep=True). An MoE is a config where `sizing.experts(config)` is not None. `experts()`
  takes the first key of `num_local_experts`, `n_routed_experts`, `num_experts` or `moe_num_experts` that the text
  config has with a positive count. It is None when there is none or that count is below 2 (M13). DBRX nests
  `moe_num_experts` under `ffn_config`, so it isn't detected and gets tensor parallel only.
- `[engine_args] enable_expert_parallel = true/false` (new) keeps only the matching candidates.

**Filters, in this order.** The skip reasons are kept for the refusal.
1. **Divisibility:** `sizing.tp_skip_reason(config, n, ep=ep)`. Today's check of heads, KV heads, `group_size` groups
   and FP8 `block_n`/`block_k` blocks, with two changes:
   - For both values of `ep`, the shared experts' widths join the TP-split widths (M12):
     `shared_expert_intermediate_size`, `shared_intermediate_size` (when positive) and `moe_intermediate_size x
     n_shared_experts`. vLLM TP-shards a shared MLP either way.
   - With `ep=True`:
     - the experts' width leaves them, since whole experts sit on each GPU. That width is `moe_intermediate_size`,
       or `intermediate_size` when the config has an expert count and no `moe_intermediate_size`.
     - the experts must divide n: "its 60 experts don't split evenly over 8 GPUs".
2. **Fit, one check (I1):** `size_on(n)` (`size_vllm` at n), and nothing else.
   - Its room is n x the GPU's memory x 0.90 (`UTILIZATION`), minus the stored weights (`sizing.stored_bytes`, one
     copy), minus vLLM's own overhead. That overhead is the larger of n x 1.5 GB and 10 % of the weights
     (`OVERHEAD_MIN`, `OVERHEAD_SHARE`). The room must be above 0, and the KV cache must hold one sequence (today's
     floor).
   - The 1.5 x factor no longer applies to vLLM on a GPU. `allowlist.fit` takes the same formula for
     `family="vllm"`, for `check_fit` and its fix text.
3. **KV target.** The copy's KV must hold `KV_SEQS[goal] x n` full-length sequences (`Sizing.concurrency >= C x n`),
   at the longest `max_model_len` any candidate keeps (I4). A candidate that `size_vllm` lowered below that length
   doesn't meet it. C counts full sequences per GPU of the copy, so the node holds C x G whatever the layout:

   | goal | C | why (opinion) |
   |---|---|---|
   | cost | 1 | today's floor: the fewest GPUs that serve |
   | latency | 2 | few requests in flight per copy. It scales out sooner |
   | balanced | 4 | half the per-GPU in-flight cap at full length (most requests are shorter) |
   | throughput | 8 | `TARGET_PER_GPU`: the scaling target's in-flight cap, every request at full length |

   (wiki: ml-architectures/attention §"KV-Cache Memory Formula": total KV = per token x length x batch.)
   (wiki: ml-training/inference-optimization §"10" step 5: "KV cache + weights must fit in HBM at your target batch size".)
   - **KV unknown** (a hybrid model, `Sizing.concurrency` None): the target can't be checked, so it passes, and the
     card says "KV unknown until the first start".
   - **No candidate meets the target:** the one with the longest `max_model_len` stays, then the most KV per GPU
     (concurrency / n). Plan warns `vllm-kv-under-target` with by how much it falls short, on every type, one GPU
     included (N7). On a type, the target never refuses.
4. **Interconnect.** When `images.nvlink(type)` is false (PCIe, or one GPU), n is the fewest survivors' n of filters
   1-2 (divisibility and fit), whatever the KV target. Copies then fill the node. A KV shortfall there is the warning,
   never a wider split over PCIe (Revision 4). A pin is the one exception.

**Choice** (n_min = the fewest GPUs among the survivors):
- **`gpus` pinned** (an int, or `"all"` = G): n = the pin.
- **PCIe:** n = the fewest GPUs that split and fit (filters 1-2). n_min is that n.
- **NVLink:** n = the largest surviving n <= min(G, n_min x `LAYOUT_RULE[(goal, moe)]["span"]`). The default span is 8
  for every goal, which means every GPU (the human's default rule). Task 4's evidence sets it per goal, dense or MoE.
- **Expert parallel at the chosen n:** if `enable_expert_parallel` is set, take that. Else, if only one candidate
  survives at n, take it. Else (both survive) take EP when `goal in EP_FIRST`. The default `EP_FIRST` is empty: EP
  only where tensor parallel can't split the model.

**The type walk (I3, N1, N5).** `ranked_types` sorts the types that fit by `(not prefer(t), rate, not tested,
name)`. `prefer(t)` is `prefers(layout on t, goal)`: true when the picked layout holds at least
`max(KV_SEQS[goal], KV_SEQS["balanced"])` full-length sequences a GPU (`Layout.per_gpu`). So the walk takes the
cheapest type that meets that, and the cheapest that holds one sequence when none does.
- **Latency:** it takes balanced's floor of 4 (N1), so it never walks to a slower-bandwidth GPU just because 2
  sequences fit there.
- **Goal cost, and every non-vLLM or CPU engine:** `prefer` is always true, which is today's order.
- **Quota:** a type that meets the target but has no quota falls through to the next in rank, as today.
- **Determinism (N5):** `prefer` depends only on the goal and the model's files, never on `instance_type`. So
  approve's re-render, which pins the planned type (`targets/__init__.py:188-189`), ranks as plan did. A named type is
  picked whatever its rank (walk step 8).
- **Example:** the dense fixture at goal balanced or latency ranks ml.g6e.xlarge first (20.8 sequences a GPU). It
  still ranks ml.g6.xlarge (3.0) behind every type that meets the floor. At goal cost, ml.g6.xlarge comes first, which
  is cheaper than today's ml.g6e.xlarge, since 1.5 x is gone.

**Refusals** (all `preflight`):
- **No candidate:** today's two refusals from `vllm_gpus`, unchanged: `model-too-large` with the skip reasons, or
  the last size's `model-too-large` / `kv-too-small`.
- **`gpus` pinned to a split that fails:** NEW `gpus-dont-split`.
  - Cause: `gpus = 4: a quantized layer of 768 doesn't split into whole groups of 128 over 4`.
  - Fix: `set gpus to a size that splits it (1 or 2; 2, 4 or 8 with expert parallel), or remove gpus to let plan
    pick`, with the sizes found by the same filter for n in 1..G.
- **`gpus` pinned below fit:** the size's own `model-too-large` / `kv-too-small`, with fix `raise gpus or remove it`.
- **`enable_expert_parallel = true` that can't run:** no experts, n = 1, experts that don't divide n, or vllm-cpu
  (M14). NEW `expert-parallel-unusable`, with fix `remove enable_expert_parallel, or set gpus to a size that divides
  its <E> experts`.
- **An int `gpus` pin, before the walk (N6):** its split doesn't depend on the type. So `plan_deploy` runs
  `pin_refusal(config, pin, ep)` once before the walk, and `gpus-dont-split` names the heads or blocks rather than
  "ml.g6.xlarge has 0 GB of GPUs (3 wanted)".
- **During the walk (I2):** `fit_error` skips `gpus-dont-split` and `expert-parallel-unusable` like the size
  refusals, so a type where they hold drops out. `ranked_types` still raises the first type's error when every type
  fails, so a dense model with EP on still gets `expert-parallel-unusable`.
- **Unchanged:** `too-many-gpus` and `gpus-on-cpu`. `gpus` with TEI keeps `gpus-not-for-engine`, with fix `remove
  gpus: TEI runs on one GPU`.

**What the benchmark changes.** Only the constants: `LAYOUT_RULE` (span and close per goal x dense/MoE), `EP_FIRST`
and `LAYOUT_MEASURED` ("ml.p4d.24xlarge, <date>").
- The main session derives them with `tests/unit/test_layout.py::derive` from `docs/spikes/te/vllm-layout.json`, and
  a unit test pins them to it.
- A user's deploy never benchmarks. `gpubox recommend --benchmark` is unchanged: it measures the deployed layout
  (risk 6).

**Worked outcomes.** These use gpubox's sizing at 2aa0f67 on the fixtures in Task 1, under the default rule. They
are the tests' values.

| model (fixture) | type | n_min (balanced) | pick | why |
|---|---|---|---|---|
| dense 8.19 B bf16, 16.38 GB, 32/8 heads | ml.p4d.24xlarge (NVLink) | 1 (17.1 seqs) | 1 copy x 8 GPUs | span 8 |
| same, `gpus = 1` | p4d | 1 | 8 copies x 1 GPU | pinned |
| same | ml.g6e.48xlarge (PCIe) | 1 | 8 copies x 1 GPU | PCIe |
| same | ml.g5.12xlarge (PCIe, 4 x A10G) | 1 (fits, 2.96 seqs < 4) | 4 copies x 1 GPU, warns | PCIe (Revision 4) |
| same, goal cost | g5.12xlarge | 1 (3.0 >= 1) | 4 copies x 1 GPU | PCIe |
| same, goal cost, `max_model_len = 32768` | g5.12xlarge | 1 (fits, cut to 16384) | 4 copies x 1 GPU at 16384, warns. `gpus = 2` keeps 32768 | PCIe (Revision 4) |
| same, no type named, balanced / cost | the walk | | ml.g6e.xlarge / ml.g6.xlarge | I3 |
| MoE 128 experts, width 768, FP8 [128,128], 31.17 GB | p4d | 1 (5.4 seqs) | 1 copy x 8 GPUs, EP | TP 8 cuts 768 to 96 |
| same, `gpus = 4` | p4d | - | 2 copies x 4 GPUs, EP | TP 4 cuts it to 192 |
| same, `gpus = 4`, `enable_expert_parallel = false` | p4d | - | `gpus-dont-split` | |
| same, goal throughput | p4d | 2 (TP 1: 5.4 < 8) | 1 copy x 8 GPUs, EP | span 8 |
| same | g6e.48xlarge (PCIe) | 1 (11.1 seqs) | 8 copies x 1 GPU | PCIe |
| 256 experts, width 1536, FP8, 230.07 GB, KV unknown | p4d (named) | 8 | 1 copy x 8 GPUs, EP | today refused twice (§1) |
| same | ml.p5.48xlarge | 4 | 1 copy x 8 GPUs, EP | span 8. TP 8 cuts 1536 |
| same | ml.g7e.24xlarge (PCIe, 4 x 103 GB) | 4 | 1 copy x 4 GPUs, TP 4 | 1536 / 4 = 384 = 3 x 128 |

---

## 3. Map: what changes where

Lines are main's at 2aa0f67.

**Sizing, fit and the interconnect (Task 1):**

| file:line | today | change |
|---|---|---|
| `images.py` beside `instance_family` :129 | | `NVLINK`, `PCIE` family sets. `nvlink(t) = instance_family(t) in NVLINK and allowlist.gpu_count(t) > 1` (M3, and `images` already imports `allowlist`) |
| `allowlist.py:162-169` `max_gpus` | vLLM: every GPU | vLLM honors an int `gpus` (`min(count, gpus)`). Unset or "all": every GPU |
| `allowlist.py:196-213` `fit` | weights x 1.5 | `family == "vllm"` on a GPU: need = weights + max(n x OVERHEAD_MIN, OVERHEAD_SHARE x weights), have = n x memory x UTILIZATION, against "... at 0.90 utilization" |
| `target.py:152-160` `check_fit.fit_on` | its gpus-too-few branch prices x 1.5 | prices vLLM with `allowlist.fit`'s vLLM need |
| `sizing.py:472-509` `tp_skip_reason`, `tp_ok` | TP only, no shared experts | kw `ep=False`. Shared widths in both modes. `experts()`, `EXPERT_KEYS`, `SHARED_KEYS` |
| `sizing.py:616-618` `target` | cap 8 a copy | `target(sizing, gpus=1)`: cap `TARGET_PER_GPU x gpus`. KV unknown: `gpus` (1 at one GPU, as today) |
| `sizing.py:621-634` `non_stream_tokens` | `target(sizing)` | `target(sizing, gpus)` |
| `sizing.py`, new | | `KV_SEQS`, `TARGET_PER_GPU = 8`, `meets_kv(size, goal, gpus, longest) -> bool` |

**The picker, `gpus`, expert parallel and the walk (Task 2):**

| file:line | today | change |
|---|---|---|
| `target.py:1049-1083` `vllm_gpus` | fewest GPUs, with `allowlist.fit` x 1.5 | replaced by `vllm_layout` (§2) and `Layout`, with no `allowlist.fit` call (I1). `LAYOUT_RULE`, `EP_FIRST`, `LAYOUT_MEASURED` beside it |
| `target.py:988-1030` `engine_render` | `vllm_gpus`, `sizing.target(size)`. The CPU path takes any args | `vllm_layout(..., goal=cfg.goal, gpus=cfg.gpus, ep=raw.get("enable_expert_parallel"))`. `sizing.target(size, gpus)`. `EngineRender.layout`. The CPU path refuses EP on (M14) |
| `target.py:183-196` `check_gpus` | refuses vLLM and TEI | refuses TEI only |
| `target.py:548-567` `fit_error` | skips model-too-large, kv-too-small | also skips `gpus-dont-split`, `expert-parallel-unusable` (I2). Kw `layouts: dict` records each type's `Layout` (I3) |
| `target.py:378-414` `ranked_types`, `:417-445` `walk` | key (rate, not tested, name) | kw `prefer=lambda _t: True`. Key `(not prefer(t), rate, not tested, name)`. `walk` passes it through (I3) |
| `target.py:1849-1864` `plan_deploy` | `fit_check` | `pin_refusal` before the walk (N6). A `layouts` dict. `prefer = lambda t: prefers(layouts.get(t), cfg.goal)` for vLLM on a GPU, whatever `instance_type` (I3, N1, N5) |
| `target.py:1234-1256` `plan_warnings` | vLLM's sizing notes | adds `vllm-kv-under-target` when `eng.layout` fell back, on any type (N7) |
| `engine_args.py:59-74`, `:101-104` | | `"enable_expert_parallel": BOOL` in `VLLM` and in `DERIVED["vllm"]` |
| `engine_env.py:186-224` `vllm_env` | | kw `ep=False`: derived `enable_expert_parallel` = "true" or "" (merge drops "": no flag) |

**The card, docs and tests (Task 3):**

| file:line | today | change |
|---|---|---|
| `target.py:1305-1341` `engine_doc` | `gpus: {reserved, instance}` | plus `layout: {copies, gpus, ep, link, why, close}` on a multi-GPU vLLM render, not hashed (interfaces :585) |
| `consent.py:1126-1145` `engine_lines` | "(n of the instance's G GPUs, tensor parallel n)" | adds ", expert parallel". NEW `layout:` line |
| `tests/unit/test_multi_gpu.py` :137-143 (`vllm_gpus`), :187-201 (`sizing.target(big)`), :203, :213, :223, :236, :243, :296-303 ("tensor parallel 4" for LARGE), :370, :420. `test_instance_walk.py:261` | pin the old rule | updated (M6). test_multi_gpu.py:385 is the own-image fit, which keeps x 1.5: leave it |
| `tests/integration/aws/test_t2_vllm_tp.py`, `test_t2_vllm.py:642` | expect TP 2, and no TP | their apps pin `gpus = 2` and `gpus = 1`, keeping the shapes they test. Docstrings |
| `tests/unit/test_no_model_specific_code.py:29` `MODEL_NAMES` | | `"minimax"` (M15, and `engines/vllm*.json` are `VENDORED`, so they stay skipped) |
| docs: interfaces :280, :364, :374, :585. `skills/gpubox-deploy/references/own-images.md:36-40`, `engines.md:32-33`, `generation.md` | | the new rule, in the same change |

**Unchanged on purpose:** `render.per_instance`/k and every fill-the-node rule, `render.PACKED` included. Also
`update_mode`'s `gpus-changed`, and `detect.rules`' x 1.5 any-type bound (it only refuses a model no type holds).
Also TEI, Ray, own-image and Graviton fits, and `recommend.rank`. vLLM never reaches `rank`: `recommended_rows` returns
`VLLM_NOTE` first (`target.py:2132-2133`, M4).

---

## Task 1: sizing, fit and the interconnect (pure)

**Files:**
- `src/gpubox/contracts/sizing.py`, `src/gpubox/targets/sagemaker/allowlist.py`, `src/gpubox/targets/sagemaker/images.py`.
- `src/gpubox/targets/sagemaker/target.py` (`check_fit.fit_on` only).
- NEW `tests/fixtures/configs/` (two files). `tests/helpers.py` (one hand-built shape).
- `tests/unit/test_sizing.py`, `tests/unit/test_multi_gpu.py`, `tests/unit/test_sagemaker_rates.py` (the
  classification test).
- `tests/unit/test_no_model_specific_code.py` (`MODEL_NAMES`).

**Fixture files.** They are test data only: the guard scans `src/gpubox`, `skills` and `frontend/src`. Each holds
only the config.json fields gpubox's sizing reads, copied from the Hub at the sha in its name (M7).
- `tests/fixtures/configs/Qwen--Qwen3-8B@b968826.json`:
  - fields: `architectures`, `model_type`, `num_hidden_layers` 36, `num_attention_heads` 32, `num_key_value_heads` 8,
    `head_dim` 128, `hidden_size` 4096, `intermediate_size` 12288, `max_position_embeddings` 40960, `torch_dtype`
    bfloat16.
  - params `{"BF16": 8190735360}`.
- `tests/fixtures/configs/Qwen--Qwen3-30B-A3B-Instruct-2507-FP8@5a5a776.json`:
  - fields: the same keys, with `num_experts` 128, `moe_intermediate_size` 768, `num_experts_per_tok` 8,
    `decoder_sparse_step` 1, `mlp_only_layers` [], `intermediate_size` 6144, `hidden_size` 2048, 48 layers and 32/4
    heads.
  - `quantization_config` `{"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
    "weight_block_size": [128, 128]}`. The Hub's `modules_to_not_convert` list (lm_head, the norms, mlp.gate) is left
    out, since gpubox doesn't read it.
  - params `{"BF16": 636948480, "F8_E4M3": 29896998912}`.
- `MOE_BLOCK_FP8_256X1536` and `MOE_BLOCK_FP8_256X1536_PARAMS` in `tests/helpers.py`. These are a hand-built
  config dict and its per-dtype counts, named by their shape and never by a model. By the lead's ruling (2026-10-23)
  no model's config with an "other" licence is in the repo. So the fixtures stay licence-free and the guard stays
  clean. Only this plan's prose cites the motivating case (§1).
  - fields: `architectures` `["XForCausalLM"]` and `model_type` "x" (test_multi_gpu.py's made-up names),
    `num_local_experts` 256, `intermediate_size` 1536, `shared_intermediate_size` 0, `num_hidden_layers` 62,
    `num_attention_heads` 48, `num_key_value_heads` 8, `head_dim` 128, `hidden_size` 3072, `attn_type_list` (62
    ones), `max_position_embeddings` 204800, `torch_dtype` bfloat16, and `quantization_config` `{"quant_method":
    "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}`.
  - params `{"F32": 48774656, "BF16": 1230021632, "F8_E4M3": 227_410_968_576}` (230.07 GB stored).
  - a one-line comment: a hand-built shape, 256 block-FP8 experts of width 1536.
- A test helper `fixture(name) -> dict` reads the two files. Their params sit beside it as dict literals.

**Interfaces:**
```python
# sizing.py
EXPERT_KEYS = ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts")
SHARED_KEYS = ("shared_expert_intermediate_size", "shared_intermediate_size")
TARGET_PER_GPU = 8  # the in-flight cap a GPU of a copy carries (perf study 2.4's 8, for one GPU)
KV_SEQS = {"cost": 1, "latency": 2, "balanced": 4, "throughput": 8}  # full sequences per GPU of a copy (opinion)
def experts(config: dict) -> int | None: ...  # the first EXPERT_KEYS count present and positive; None below 2
def tp_skip_reason(config: dict, n: int, *, ep: bool = False) -> str: ...
def tp_ok(config: dict, n: int, *, ep: bool = False) -> bool: ...
def meets_kv(size: Sizing, goal: str, gpus: int, longest: int) -> bool: ...
    # size.max_model_len == longest and (size.concurrency is None or size.concurrency >= KV_SEQS[goal] * gpus)
def target(sizing: Sizing, gpus: int = 1) -> int: ...
# images.py
NVLINK = frozenset({"p4d", "p4de", "p5", "p5e", "p5en", "p6-b200", "p6-b300"})  # NVSwitch/NVLink: AWS's family pages
PCIE = frozenset({"g4dn", "g5", "g6", "g6e", "g7", "g7e"})  # GPU to GPU over PCIe: each GPU's datasheet, no NVLink
def nvlink(instance_type: str) -> bool: ...
# allowlist.py: fit() gains the vLLM GPU branch; max_gpus() honors vLLM's int gpus
```

**Steps:**
1. `experts`: walk `EXPERT_KEYS` in `text_config(config)` and take the first key present with a positive `_count`.
   Return it when it is 2 or more, else None.
2. `tp_skip_reason(config, n, *, ep=False)`:
   - With `ep`: no experts gives "it has no experts to spread". `n == 1` gives "expert parallel needs 2 or more
     GPUs". `experts % n` gives f"its {e} experts don't split evenly over {n} GPUs".
   - The widths split by n (`mlp`): today's `intermediate_size` and `moe_intermediate_size`, plus the shared widths in
     both modes (M12): the positive `SHARED_KEYS`, and `moe_intermediate_size x n_shared_experts`. With `ep`, the
     expert width leaves `mlp`: that is `moe_intermediate_size`, or `intermediate_size` when experts are set and
     `moe_intermediate_size` isn't.
   - Shortcut line: `# shortcut: an MoE with dense layers of its experts' width and no moe_intermediate_size is
     checked as all-MoE under expert parallel; vLLM's own check refuses it at start`.
   - `ep=False` returns today's strings for every config with no shared-expert key. The existing tests pin them.
3. `target(sizing, gpus=1)`: `min(TARGET_PER_GPU * gpus, max(1, int(0.5 * sizing.concurrency)))` when concurrency is
   known, else `gpus`. At `gpus=1` it is today's value in both branches. The docstring says the node's target is 8 x
   its GPUs whatever the layout.
4. `non_stream_tokens`: use `target(sizing, gpus)`.
5. `meets_kv`: as the interface comment says.
6. `allowlist.fit`, for `i.gpu and family == "vllm"`:
   - `n = max(1, min(gpus, count))`.
   - `have = i.gpu["memory_gb"] * 1e9 * n * sizing.UTILIZATION`.
   - `need = weights + max(n * sizing.OVERHEAD_MIN, sizing.OVERHEAD_SHARE * weights)`.
   - `against = "gpu memory at 0.90 utilization"`, or `"gpu memory (n GPUs) at 0.90 utilization"`.

   Import `from gpubox.contracts import sizing`. The sizing module imports nothing from targets, so there's no cycle.
   `FIT_HEADROOM`'s comment says it no longer covers vLLM on a GPU.
7. `allowlist.max_gpus`: `if gpus == "all" or (family in SHARDED and gpus is None): return count`, then today's
   lines.
8. `check_fit.fit_on` (`target.py:152-160`): the branch for a type with fewer GPUs than `gpus` takes its `need_gb`
   from `allowlist.fit(run, t, gpus=..., family=family)` for vLLM.
9. `images.NVLINK`, `PCIE` and `nvlink`, each family with its source URL on its line. The sources are §1's AWS pages
   for NVLINK and the NVIDIA datasheet for each PCIe GPU, as `scripts/sagemaker_rates.py`'s `GPUS` cites them. A one-GPU type
   (p5.4xlarge's one H100) is false.
10. `MODEL_NAMES` gains `"minimax"`.

**Tests (pure, with values computed with 2aa0f67's sizing):**
- `test_expert_parallel_keeps_whole_experts_and_needs_them_to_divide` (MoE fixture):
  - TP only: `tp_skip_reason(c, 8) == "a quantized layer of 768 doesn't split into whole groups of 128 over 8"`. At 4
    it says "over 4". At 2 it is "".
  - EP: `tp_skip_reason(c, n, ep=True) == ""` for n in 8, 4, 2. At n = 1 it says "2 or more GPUs".
  - `num_experts` 60 at n = 8 with ep says "60 experts don't split evenly". The dense fixture with ep says no
    experts.
- `test_expert_parallel_on_a_mixtral_style_config_drops_intermediate_size` (`MOE_BLOCK_FP8_256X1536`): `tp_skip_reason(c, 8)
  == "a quantized layer of 1536 doesn't split into whole groups of 128 over 8"`; with `ep=True`, "".
- `test_shared_experts_split_under_both_modes` (M12), on the MoE fixture plus `shared_expert_intermediate_size` 704:
  - TP only at n = 2 is refused, naming 704 (704 / 2 = 352, not 128 blocks). This fails on today's code, which
    accepts it.
  - EP at n = 8 is refused too (704 / 8 = 88).
- `test_the_scaling_target_is_per_gpu_and_unchanged_at_one`: for concurrency None, 0.5, 3, 17.1 and 40,
  `target(s, 1)` equals today's formula. `target(s232, 8) == 64` (concurrency 232.5), and `target(unknown, 8) == 8`.
- `test_vllms_fit_is_its_own_overhead_not_one_and_a_half`:
  - `allowlist.fit(230_066_110_464, "ml.p4d.24xlarge", gpus=8, family="vllm")["ok"]` is true, and false without
    family (345.1 > 343.6).
  - the MoE's 31170895872 on p4d at gpus=1 with vllm is true (34.29 <= 38.65), and false without.
  - TEI and Ray rows are unchanged.
- `test_meets_kv_counts_full_sequences_per_gpu_at_the_longest_length`:
  - dense on p4d at n = 1, 2, 4, 8: concurrency 17.1, 48.0, 109.5, 232.5 (kv_tokens 139940, 392848, 896791,
    1904677). Every goal meets at every n.
  - g5.12xlarge at n = 1 (24279 tokens, 3.0): meets for cost and latency, not balanced or throughput.
  - a size at 16384 against longest 32768: false whatever its KV.
- `test_max_gpus_honors_vllms_gpus`: `max_gpus(P4D, "vllm", 2) == 2`, `max_gpus(P4D, "vllm", "all") == 8`,
  `max_gpus(P4D, "vllm") == 8`.
- `test_nvlink_is_the_family_table_and_every_multi_gpu_family_is_classified` (in `test_sagemaker_rates.py`):
  - every catalog family with a multi-GPU row is in `NVLINK | PCIE`, and `NVLINK & PCIE` is empty.
  - `nvlink` is true for ml.p4d.24xlarge and ml.p5.48xlarge, false for ml.p5.4xlarge (one GPU), ml.g6e.48xlarge,
    ml.g6.xlarge and ml.c6i.xlarge.
- `test_the_guard_names_minimax`: a planted "MiniMax" line in a tmp product file is found (the existing planted-name
  test's pattern).
- Update the pins in `test_multi_gpu.py`: :187-201 recomputes with `sizing.target(big, gpus=4)`. Leave :385 alone (the
  own-image fit keeps x 1.5). List each changed assertion in the report.

**Acceptance:** lint and unit green. Per-file coverage of `sizing.py`, `allowlist.py` and `images.py` >= 95 %. No
change to TEI, Ray or own-image fits (their tests are untouched and green).

---

## Task 2: the picker, `gpus`, expert parallel and the walk's preference

**Files:** `src/gpubox/targets/sagemaker/target.py`, `src/gpubox/contracts/engine_args.py`,
`src/gpubox/targets/sagemaker/engine_env.py`, NEW `tests/unit/test_layout.py`, `tests/unit/test_multi_gpu.py`,
`tests/unit/test_instance_walk.py`.

**Interfaces:**
```python
# target.py, in vllm_gpus' place
@dataclass(frozen=True)
class Layout:
    gpus: int            # per copy: vLLM's tensor parallel size; expert parallel spans the same GPUs
    ep: bool
    fewest: int          # n_min: the fewest GPUs a copy that meets the filters takes
    meets: bool          # the copy meets the goal's own KV target (False: the fallback; plan warns, N7)
    per_gpu: float | None  # the pick's sequences a GPU at the longest length a layout keeps; None when KV is unknown
    why: str             # the card's reason, one clause
    close: tuple[int, ...] = ()  # other GPUs-per-copy shown as "close" (from the evidence, or the copies end)
LAYOUT_RULE: dict[tuple[str, bool], dict] = {(g, moe): {"span": 8, "close": ()} for g in GOALS for moe in (False, True)}
EP_FIRST: frozenset[str] = frozenset()
LAYOUT_MEASURED = ""  # "ml.p4d.24xlarge, 2026-10-xx" once Task 4's evidence sets the rule
def vllm_layout(instance: str, config: dict, size_on: Callable[[int], sizing.Sizing], *,
                goal: str, gpus: int | str | None = None, ep: bool | None = None,
                rule: dict[tuple[str, bool], dict] | None = None) -> tuple[Layout, sizing.Sizing]: ...
                # rule: LAYOUT_RULE when None (the one test seam, so tests need no monkeypatch)
# EngineRender: + layout: Layout | None = None
def ranked_types(..., prefer: Callable[[str], bool] = lambda _t: True) -> list[str]: ...
def walk(..., prefer: Callable[[str], bool] = lambda _t: True) -> Walk: ...
def fit_error(cfg, p, meta, t, *, cpu_size, accept, layouts: dict[str, Layout] | None = None) -> GpuboxError | None: ...
def prefers(layout: Layout | None, goal: str) -> bool: ...
    # goal == "cost" or layout is None or layout.per_gpu is None
    # or layout.per_gpu >= max(KV_SEQS[goal], KV_SEQS["balanced"])  (N1)
def pin_refusal(config: dict, gpus: int, ep: bool | None, count: int) -> GpuboxError | None: ...
    # gpus-dont-split when neither TP only nor EP (if allowed by ep and the experts) splits at the pin (N6)
```

**Steps:**
1. `vllm_layout` is §2, exactly.
   - It loops over the candidates (n, ep) with `vllm_gpus`' skip and last-error handling. It has no `allowlist.fit`
     call (I1): `size_on(n)`'s refusal is the fit.
   - It keeps the `(n, ep, size)` survivors and raises nothing until none survive.
   - `longest` = the largest `size.max_model_len` among them. Then come the KV target (`meets_kv(size, goal, n,
     longest)`) and the fallback (the longest length, then the most KV per GPU). After them come the interconnect,
     the span and the EP choice, as §2 orders them.
   - `Layout.meets` is false only when the fallback was taken.
   - `Layout.per_gpu` is the pick's `concurrency / n` when it keeps `longest`, 0.0 when it was cut, and None when
     KV is unknown. `prefers` reads it for the walk (N1).
   - Pinned: n = the pin only. With none surviving, refuse `gpus-dont-split` (divisibility), or re-raise the size's
     refusal with fix `raise gpus or remove it`. The sizes that split come from `tp_skip_reason` over 1..G.
   - `ep=True` with none surviving for EP reasons gives `expert-parallel-unusable`.
2. `why`, one clause each, exact text (tests match it):
   - pinned: `"gpus = {n} in gpubox.toml"`.
   - PCIe: `"PCIe between GPUs: a copy splits only as far as the model needs, and copies fill the instance"`.
   - NVLink, unmeasured: `"NVLink between GPUs: one copy over more GPUs stores the weights once, for more KV cache and
     less time per token (the default rule, not yet measured)"`.
   - NVLink, measured: `f"NVLink between GPUs: goal {goal}'s best split in the benchmark ({LAYOUT_MEASURED})"`.
   - when EP was the only way, add `"; expert parallel: tensor parallel would cut its experts into partial quantization
     blocks"`; for EP_FIRST, add `f"; expert parallel: measured faster for goal {goal}"`.
   - The KV shortfall isn't a why clause: it is step 10's warning (N7).
3. `close`:
   - measured: the `LAYOUT_RULE[...]["close"]` spans times `fewest`, kept when they survive and aren't the pick.
   - unmeasured, on NVLink: `(fewest,)` when it isn't the pick (the copies end).
   - else ().
4. `engine_render` (`target.py:988-1030`):
   - the vLLM GPU path: `layout, size = vllm_layout(instance, loaded, stored, size_on, goal=cfg.goal, gpus=cfg.gpus,
     ep=raw.get("enable_expert_parallel"))`, and `gpus = layout.gpus`. `knobs.check` has already checked the value
     is a bool.
   - the CPU path (`cpu_llm`) raises `expert-parallel-unusable` when `raw.get("enable_expert_parallel") is True`
     (M14), else `Layout(1, False, 1, True, None, "")`.
   - pass `ep=layout.ep` to `engine_env.vllm_env` and `gpus` to `sizing.target`. `EngineRender(..., layout=layout if
     gpu else None)`.
5. `check_gpus`: refuse only `engine == "tei"` (`gpus-not-for-engine`, fix `remove gpus: TEI runs on one GPU`). vLLM
   on a CPU type with `gpus` still meets `gpus-on-cpu`. Keep `too-many-gpus`.
6. `engine_args.VLLM["enable_expert_parallel"] = BOOL`, and `DERIVED["vllm"]` gains it. `vllm_env(..., ep=False)`
   sets `derived["enable_expert_parallel"] = "true" if ep else ""`, so the image gets the bare flag
   `--enable-expert-parallel` (engine_env's header rule). `ENGINE_ENV_NAMES` already covers `SM_VLLM_<VLLM key>`.
7. `fit_error` (I2, I3):
   - add `"gpus-dont-split"` and `"expert-parallel-unusable"` to the codes it returns instead of raising.
   - when `layouts` is given and the vLLM render ran, store `layouts[t] = render.layout`.
8. `ranked_types` and `walk`: `prefer` as in the interfaces, with the sort key `(not prefer(t), rates[t], not
   catalog[t].tested, t)`. `walk` passes it to `ranked_types`.
9. `plan_deploy` (`target.py:1849-1864`):
   - before the walk, when `sel.engine == "vllm"` and `cfg.gpus` is an int: raise `pin_refusal(loaded config,
     cfg.gpus, ep, max GPU count of the catalog)` if it returns one (N6). `vllm_layout` uses the same helper for its
     pinned case.
   - `layouts: dict[str, Layout] = {}`.
   - `fit_check` passes `layouts=layouts`.
   - `prefer = (lambda t: prefers(layouts.get(t), cfg.goal)) if sel.engine == "vllm" and sel.accelerator == "gpu"
     else (lambda _t: True)`. No `instance_type` term (N5); `prefers` returns true for goal cost.
   - pass `prefer` to `walk`. `gpu_fix` and `recommender_types` keep the default.
10. `plan_warnings` (`target.py:1234-1256`): when `eng.layout` and not `eng.layout.meets`, add `{"code":
    "vllm-kv-under-target", "message": f"its KV cache holds {per_gpu:.1f} full sequences a GPU, under goal {goal}'s
    {C}: a type with more GPU memory holds more"}`, on any type, one GPU included (N7). `per_gpu` here is the pick's
    concurrency / n at its own length.
11. Delete `vllm_gpus`. Point `test_multi_gpu.py:137-143` and `test_instance_walk.py:261` at `vllm_layout` and the
    new skips.

**Tests.** They are pure, in `tests/unit/test_layout.py` unless named, on Task 1's fixtures. `engine_render` runs
with `CHAT`, `cfg(...)` and `files(...)`, as `test_multi_gpu.py` builds them. "Fails today" marks the review's I
tests.
- `test_the_default_rule_fills_an_nvlink_node_with_one_copy`. Dense fixture, `weights_bytes` 16381470720, on P4D:
  - `out.env["SM_VLLM_TENSOR_PARALLEL_SIZE"] == "8"`, `out.ic == render.gpu_ic(P4D, 8)` and `render.per_instance(P4D,
    out.ic) == 1`.
  - `out.layout.fewest == 1`, the why has "not yet measured", and `out.layout.close == (1,)`.
  - `out.target == 64.0`.
- `test_pcie_nodes_take_copies`:
  - the dense fixture on g6e.48xlarge gives n = 1 and k = 8. On g5.12xlarge goal cost gives n = 1 and k = 4 (today n =
    2, since x 1.5 refuses TP 1).
  - N8: a 14 B-shaped config (`{**SMALL, "num_hidden_layers": 40, "num_attention_heads": 40, "num_key_value_heads":
    8, "head_dim": 128, "hidden_size": 5120}`, weights 29_540_000_000) on ml.g6e.48xlarge at goal throughput gives
    n = 2 and k = 4. TP 1 holds 7.98 sequences, under 8. TP 2 holds 20.1 a GPU. Only the KV target moves it: today
    n = 1, since x 1.5 fits TP 1 (44.31 <= 48.0). (Revision 4: n = 1 and k = 8, and plan warns "7.9 ... under goal
    throughput's 8". A 70 B-class shape there stays at TP 4.)
- `test_gpus_pins_the_split`: on P4D, `cfg(gpus=1)` gives no TP env and k = 8. `gpus=2` gives TP 2 and k = 4.
  `gpus="all"` gives TP 8.
- `test_a_block_fp8_moe_takes_expert_parallel_where_tensor_parallel_cuts_its_experts` (MoE fixture on P4D):
  - by default, `env["SM_VLLM_ENABLE_EXPERT_PARALLEL"] == "true"`, TP 8 and k 1, and the why has "partial
    quantization blocks".
  - `cfg(gpus=4)` gives EP, TP 4 and k 2.
  - `cfg(gpus=2)` gives no EP env (TP only survives, `EP_FIRST` is empty), TP 2 and k 4.
  - `cfg(gpus=2, engine_args={"enable_expert_parallel": True})` gives EP at 2.
  - `cfg(gpus=1)` gives TP 1 and k 8 (5.4 sequences).
- `test_refusals`:
  - MoE `gpus=4` with `enable_expert_parallel=False` gives `gpus-dont-split`, with "1 or 2" in the fix.
  - dense with `enable_expert_parallel=True` gives `expert-parallel-unusable`.
  - MoE `gpus=1` with EP true gives `expert-parallel-unusable`.
  - vLLM on a Graviton type with EP true gives `expert-parallel-unusable` (M14).
  - TEI with `gpus=2` gives `gpus-not-for-engine`.
  - dense `gpus=3` on P4D gives `gpus-dont-split`, naming its 32 attention heads that don't split over 3.
- N6 `test_an_int_gpus_pin_that_doesnt_split_is_refused_before_the_walk` (in `test_instance_walk.py`, and it fails today:
  `gpus-not-for-engine`). Dense `gpus = 3` with no type gives `gpus-dont-split` naming the 32 heads. It never says a
  type's GPU count.
- **I1** `test_the_human_example_fits_a_named_p4d` (fails today: refused). `MOE_BLOCK_FP8_256X1536`, weights
  230_066_110_464:
  - on P4D: EP, TP 8, k 1, and the KV note "unknown".
  - on ml.p5.48xlarge: EP 8 (fewest 4).
  - on ml.g7e.24xlarge: TP 4, no EP, and the PCIe why.
- **I2** `test_the_walk_skips_types_where_expert_parallel_cant_run` (in `test_instance_walk.py`, and it fails today: the arg
  is refused). The MoE fixture with `enable_expert_parallel = true` and no type: `ranked_types` over
  `allowlist.of_accelerator("gpu")` with `fit_error` as `fit_check`. Its first type has 2 or more GPUs, and that
  type's render has EP. A dense model with EP true and no type still gets `expert-parallel-unusable`.
- **I3** `test_the_walk_prefers_types_that_meet_the_goals_kv_target` (in `test_instance_walk.py`, and it fails today: under
  x 1.5 ml.g6.xlarge isn't ranked at all). The dense fixture, no type named:
  - balanced: the ranked list starts with ml.g6e.xlarge, and ml.g6.xlarge is in it after every type that meets the
    target.
  - latency (N1): ml.g6e.xlarge is first too, since balanced's floor of 4 applies.
  - cost: ml.g6.xlarge is first.
  - named ml.g6.xlarge at balanced: plan picks it (a named type is picked whatever its rank, N5), and
    `out.layout.meets` is false. `plan_warnings` holds `vllm-kv-under-target` with "under goal balanced's 4" (N7).
- **I4** `test_a_layout_that_cuts_the_context_misses_the_kv_target` (fails today: n = 1 at 16384). The dense fixture
  on g5.12xlarge with `[engine_args] max_model_len = 32768` at goal cost: n = 2, k = 2, and `max_model_len == 32768`.
  (Revision 4: on PCIe n = 1, k = 4 at 16384, and plan warns "0.7 ... under goal cost's 1", and `gpus = 2` keeps 32768.
  The rule is tested on p4d with a span of 1: TP 1 is cut to 20480 and out, TP 2 keeps 40960. A cut pick of unknown
  KV gets no KV warning, only the lowered-length note.)
- **I5** `test_the_kv_target_falls_back_and_says_so` (fails today: n = 4 and no note). `{**LARGE,
  "num_key_value_heads": 64}`, weights 60e9, on P4D at goal throughput:
  - TP 2 is cut to 4096, so it is out under I4. TP 4 holds 1.02 sequences a GPU and TP 8 holds 1.38.
  - the pick is TP 8, `out.layout.meets` is false, and `plan_warnings` holds `vllm-kv-under-target` with "1.4 full
    sequences a GPU, under goal throughput's 8" (N7). (Revision 4: "1.3", rounded down.)
- `test_the_goal_moves_the_span_when_the_rule_says_so`: with `rule={(throughput, False): {"span": 1, "close": (8,)},
  ...}`, the dense fixture on P4D at goal throughput gives n = 1, k = 8 and `close == (8,)`.
- `test_one_gpu_types_are_unchanged`: on g6.xlarge `out.layout.gpus == 1`, there is no TP or EP env, and `out.target ==`
  today's value.
- Update `test_multi_gpu.py`'s vLLM tests to the picker's numbers (:137-143, :203, :213, :223, :236, :243, :296-303,
  :370, :420). :213's LARGE at 60 GB is now TP 8 by the default rule. Pin `gpus=4` where a test is about "the fewest
  that hold it".

**Acceptance:** lint and unit green. `target.py` coverage >= 95 %. `rg vllm_gpus src tests` finds nothing. Each I
test fails with the change reverted by hand and passes with it.

---

## Task 3: the plan card and the docs

**Files:**
- code: `src/gpubox/targets/sagemaker/target.py` (`engine_doc`), `src/gpubox/consent.py` (`engine_lines`).
- tests: where `engine_lines` is tested (`tests/unit/test_plan_engine_lines.py`).
- docs: `docs/specs/2026-10-11-gpubox-interfaces.md`, `skills/gpubox-deploy/references/{own-images,engines,generation}.md`.
- T2s: `tests/integration/aws/test_t2_vllm_tp.py`, `tests/integration/aws/test_t2_vllm.py`.

**Steps:**
1. `engine_doc` (`target.py:1339-1341`): beside `doc["gpus"]`, when `eng.layout` is set and the instance has more
   than 1 GPU, set `doc["layout"] = {"copies": G // n, "gpus": n, "ep": ep, "link": "nvlink" | "pcie", "why": why,
   "close": [{"copies": G // m, "gpus": m} for m in close]}`. It isn't hashed: the env and IC in the requests carry
   it.
2. `engine_lines`:
   - the engine line's tp clause becomes `", tensor parallel {n}" + (", expert parallel" if ep)`.
   - after the engine line, add `layout:   {copies} cop{y|ies} x {n} GPU{s} ({NVLink|PCIe}): {why}`.
   - when there is a `close`, add `; close: {c} cop{y|ies} x {m} GPU{s} (set gpus = {m})`, at most 2.
   - escape every field with `_s`.

   Example:

   ```
   layout:   1 copy x 8 GPUs (NVLink): NVLink between GPUs: one copy over more GPUs stores the weights once, for
   more KV cache and less time per token (the default rule, not yet measured); close: 8 copies x 1 GPU (set gpus = 1)
   ```
3. Docs, each in the same change (rules.md):
   - interfaces :280: `gpus` is also vLLM's GPUs per copy. Add the new refusals. `gpus-not-for-engine` is TEI only.
   - interfaces :364: replace "the fewest of the type's GPUs ... one sequence" with §2's rule in six sentences:
     candidates, filters, the KV target table, the choice, EP and the walk's preference. Add "Not yet run on
     SageMaker: expert parallel, and a layout picked by the default rule".
   - interfaces :374: vLLM's fit is its own overhead, and the walk prefers types that meet the goal's KV target.
   - interfaces :585: the engine doc's `layout`.
   - skills, as plain procedures with no jargon (`docs/working-rules.md` skill style):
     - `own-images.md:38-39`: vLLM takes `gpus` too.
     - `engines.md:32-33`: "On a multi-GPU type plan splits the instance between copies and GPUs per copy. The
       `layout` line says how and why. Set `gpus` to change it."
     - `generation.md`: one bullet, "Big models and MoE models: plan picks the split. `gpus = N` sets the GPUs per
       copy. `[engine_args] enable_expert_parallel` forces expert parallel on or off."
4. T2s that pin today's shapes:
   - `test_t2_vllm_tp.py`'s app sets `gpus = 2`. Its asserts stay (TP 2, k 4). Fix the docstring's "x 1.5" sentence
     and the `choice` comment.
   - `test_t2_vllm.py`'s app sets `gpus = 1`, so its 8 copies and the :642 no-TP assert stay. A comment says why:
     the layout T2 tests the default rule.
   - Check `test_t2_tei.py`, `test_t2_plan_engines.py` and `test_t2_fill_node.py` with rg for vLLM layout asserts on
     p4d. Change none unless one breaks. `test_t2_fill_node.py` runs a Ray app.

**Tests:**
- `engine_lines` on a p4d EP doc gives the two lines above, exactly.
- On g6.xlarge there is no `layout:` line.
- A `close` of two entries prints both.
- `engine_doc` on a one-GPU type has no `layout` key.
- The T2 modules import, and their pure helpers' tests pass.

**Acceptance:** lint, unit and `make test-local` green. `rg -n "fewest of the type's GPUs" docs skills` finds nothing
stale.

---

## Task 4: the p4d benchmark T2 that sets the rule (written by an implementer, run by the main session)

**Serial.** One ml.p4d.24xlarge at a time, in us-east-1. The human's rule is "perf spikes stay serial". The account
now allows 8 p4d at once, but this test uses one: one deployment per fixture, with a `gpus-changed` recreate between
layouts.

**Files:**
- NEW `tests/integration/aws/test_t2_vllm_layout.py`: `aws` + `aws_gpu` (one GPU test at a time under `gpu.lock`), on
  the harness `tests/integration/aws/t2.py`, wired like `test_t2_vllm_tp.py`. It holds 2 instance slots
  (`aws_instances(2)`), as `test_t2_fill_node.py` does: the endpoint's ceiling allows the surge instance, which a
  recreate never uses (N2).
- `tests/integration/aws/conftest.py`: add `test_t2_vllm_layout` to `LONG`, first.
- `tests/fixtures/models.json`: `Qwen/Qwen3-8B` at sha `b968826d9c46dd6066d109eabc6255188de91218`, and
  `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` at sha `5a5a776300a41aaa681dd7ff0106608ef2bc90db`. Both are `task` "chat"
  and `use` ["t2"]. Both are Apache-2.0 and not gated (read 2026-10-23).
- `tests/unit/test_layout.py`: `derive`, the pin test, `layouts_within`, the matrix test and the prompt test.
- `docs/verification.md`: the T2, its variable and its cost table.
- `.env.example`: `GPUBOX_AWS_LAYOUT_BUDGET_USD=65`.

**Fixtures (generic: chosen by shape, never named in `src/`):**
- **dense:** 8.19 B bf16 (16.38 GB), with 32 heads and 8 KV heads. It fits one A100 40 GB with room (17.1 full 8K
  sequences), and every n in 1, 2, 4 and 8 splits.
- **MoE:** block-FP8 [128, 128], 128 experts of width 768, 31.17 GB.
  - 768 / 8 = 96 and 768 / 4 = 192 are not whole 128 blocks, so TP 4 and TP 8 are refused. EP 8 then exercises
    expert parallel.
  - TP 2 (384) splits, so the same-span pair TP 2 vs EP 2 exists.
  - It fits one A100 with the new fit (5.4 sequences), so 8 copies x 1 GPU is measured too (I6).

**Layouts and their order.** `LAYOUTS` is a module constant: the priority order the budget cuts from.

| priority | fixture | gpus | enable_expert_parallel | copies x GPUs |
|---|---|---|---|---|
| 1 | dense | 1 | (unset) | 8 x 1 |
| 2 | dense | 8 | (unset) | 1 x 8 |
| 3 | MoE | 1 | (unset) | 8 x 1 |
| 4 | MoE | 8 | true | 1 x 8 |
| 5 | MoE | 2 | false | 4 x 2 |
| 6 | MoE | 2 | true | 4 x 2 (EP: the same-span pair with 5) |
| 7 | dense | 4 | (unset) | 2 x 4 |
| 8 | dense | 2 | (unset) | 4 x 2 |

- **Run order** within a fixture: dense gpus 1, 8, 4, 2 (k 8, 1, 2, 4). MoE gpus 1, 2 TP, 8 EP, 2 EP (k 8, 4, 1,
  4). Every step changes k, so every update is a `gpus-changed` recreate and never a surge instance. Any subset the
  budget keeps, taken in run order, changes k at every step too.
- `layouts_within(budget_usd, rate) -> list[int]` (pure): the most priorities whose estimate fits the budget.
  - The estimate, per fixture used: first layout 16 min, each further layout 16 min, and down 3 min, priced at
    `rate`.
  - The default $65 keeps all 8 (134 min, $56.4). $45 keeps priorities 1-6 ($42.9).
  - The layouts it leaves out are recorded as `{"why": "budget"}`.
- **A live check (N4):** before each layout L, sum the projection, priced at the rate:
  - the endpoint minutes so far.
  - L's estimate (the last layout's measured minutes, else 16).
  - the estimates of every not-yet-run layout with a higher priority than L. This is `MOE_RESERVE_MIN`, made general:
    while dense runs first, its priorities 7 and 8 hold back room for the MoE's 3-6.
  - the downs left.

  If the projection passes the budget, L is skipped and recorded "budget", and the run goes on to the next layout.

**App per fixture:**
- `gpubox init` with the fixture pinned at its sha, as `test_t2_vllm_tp.py`'s app.
- `instance_type` = the type, and `goal = "balanced"` (M9: vLLM's default performance mode for every layout).
- `[scale] preset = "fixed"`, `max = 1`: one instance with k copies, so target tracking moves no copies under load.
- `wake` and `warm_window` as the TP T2's.
- per layout, `harness.rewrite_app` rewrites `gpus` and, for the MoE, `[engine_args] enable_expert_parallel`.

**Steps:**
1. **Offline**, before any AWS call: the selection on the Hub's small files only, as the TP T2's `choice`. Record
   each fixture's `fewest` per goal and its `default_pick` (`vllm_layout` with no `gpus`).
2. **Read-only pre-checks:**
   - `harness.llm_instance()` is a type with 8 GPUs and `images.nvlink` true, else skip, saying so. The test
     account's is ml.p4d.24xlarge.
   - `harness.REGION` is us-east-1.
   - Service Quotas `L-09F79647` (ml.p4d.24xlarge for endpoint usage) has 1 free. Every step is a recreate, so 1 is
     enough.
   - the standing check finds no endpoint of ours up, and staging goes to a disk path (the TP T2's
     `scratch_refusal`).
3. **Plan each layout (read-only).** These hard asserts are what gpubox controls:
   - `SM_VLLM_TENSOR_PARALLEL_SIZE == str(n)` (absent at 1), and `SM_VLLM_ENABLE_EXPERT_PARALLEL == "true"` iff ep.
   - the IC's `ComputeResourceRequirements == render.gpu_ic(type, n)`, and `render.per_instance == k`.
   - at k > 1 the IC's `SchedulingConfig == render.PACKED` (BINPACK with PERMISSIVE zone balance, 2aa0f67). At
     k = 1, none.
   - `MaxInstanceCount` is 1 plus the plan's surge, at most 2. The ceiling is `nodes + inp.surge`
     (`render.py:524-528`), and plan sets the surge to 1 when the quota has max + 1 free (N2).
     `CurrentInstanceCount == 1` (a FINDING, step 6) stays the real guard.
   - the card's `layout:` line starts `layout:   {k} cop… x {n} GPU…`.
   - from a fixture's second layout on, the update is `recreate`. Its reason is `gpus-changed`, or `ic-failed`
     after a layout that didn't start. A rolling update stops the test before approval, since it would add a surge
     p4d.
   - record the plan's `kv_tokens`, `concurrency` and the IC's `NumberOfCpuCoresRequired` (M9: 3 vCPU a 1-GPU copy
     against 24 at TP 8 is a confound the evidence names).
4. **Deploy**, approved through the harness, to serving (`wait_in_service`, IC `CurrentCopyCount == k`):
   - record `start_s`, the deploy's start to serving. A fixture's first deploy stages the weights before its
     endpoint exists (unbilled).
   - read vLLM's own KV size: `gpubox logs`, filtered with rg for `GPU KV cache size` and the first error line.
     Record `kv_tokens_vllm` per copy, or null when absent.
5. **Load:**
   - **Client:** boto3 `sagemaker-runtime` from the harness's operator session, with
     `Config(max_pool_connections=64, read_timeout=70, retries={"max_attempts": 1})`, calling
     `InvokeEndpoint(EndpointName, InferenceComponentName=f"gpubox-{dep}")`.
   - **Body:** the vLLM T2's chat body, `max_tokens` 256, `ignore_eos` true, `temperature` 0. Its prompt is
     `prompt(i)` (I7), the call's own first line `f"Request {i:06d}."` and then a fixed English text. `i` comes
     from one counter (`itertools.count()`) for the whole run: warm-up, low and high, and every layout (N9). So no
     phase restarts at 0 and repeats prompts. Every call has the same length and shares no prefix block with
     another. Record the mean `usage.prompt_tokens`, about 512.
   - **Per call:** (gpubox code or "ok", ms, `usage.completion_tokens`). `bench.summary` takes the (code, ms) pairs
     (M8). `tok_s = sum(completion_tokens of ok) / took`.
   - **A steady closed loop:** W workers, each sending its next call when one returns. This is a 10-line
     `ThreadPoolExecutor` helper, not `bench.load`'s rounds, which sync every call to the slowest.
   - **Phases:**
     - warm-up: 16 calls at W = 8, not counted.
     - low: W = 8 (one per GPU), until 240 answered or 150 s.
     - high: W = 64 (the node's scaling target, 8 a GPU), for 90 s.
6. **FINDINGs**, asserted empty only after cleanup (`harness.finding`):
   - **a layout vLLM can't start, for example EP on the A100 (fast fail):**
     - apply's start watch stops the deploy at the first engine-fatal log line (`engine-start-failed`,
       `apply.start_failed`), and the test records that line as a FINDING.
     - SageMaker refuses to delete an IC while it is Creating, so the test waits for the IC to leave Creating. The
       wait is bounded by `render.ic_deadline` (both startup timeouts plus 300 s). The test records its minutes, and
       the live budget check counts them.
     - the run then moves on to the next layout's recreate (reason `ic-failed`).
     - an EP layout that fails on the A100 is the risk-2 signal.
   - more than 1 % failed calls at a load.
   - the plan's KV over vLLM's by more than 10 %: the estimate promised more than vLLM gave.
   - `CurrentInstanceCount` other than 1 at any point.
   - a p50 at high load over 55 s.
7. **After each fixture:**
   - `gpubox down`, then the receipt and `harness.down_record`.
   - DescribeEndpoint is NotFound, and no IC and no endpoint config of it is left.
   - `gone_prefixes` shows its weights prefix deleted.
   - at the end, the standing check and the reaper.
   - on any exception, the harness's finally-down runs first.
8. **Evidence:** `docs/spikes/te/vllm-layout.json` with `GPUBOX_SPIKE_RECORD=1`, else `.integration/evidence/`. No
   account information. Shape:
   ```json
   {"at": "...", "region": "us-east-1", "instance_type": "ml.p4d.24xlarge", "vllm": "0.31.1", "goal": "balanced",
    "load": {"prompt_tokens": 0, "max_tokens": 256, "low": 8, "high": 64},
    "fixtures": {"dense": {"model": "...", "sha": "...", "fewest": {"cost": 1, "latency": 1, "balanced": 1,
                 "throughput": 1}, "default_pick": {"gpus": 8, "ep": false},
                 "layouts": [{"gpus": 1, "ep": false, "copies": 8, "cores": 3, "start_s": 0, "kv_tokens_plan": 0,
                              "kv_tokens_vllm": 0, "low": {"ok": 0, "p50_ms": 0, "p95_ms": 0, "tok_s": 0.0},
                              "high": {"ok": 0, "p50_ms": 0, "p95_ms": 0, "tok_s": 0.0}}],
                 "skipped": [{"gpus": 2, "ep": false, "why": "budget"}]},
                 "moe": {}},
    "cost": {"rate_usd_h": 25.2513, "endpoint_minutes": 0.0, "usd": 0.0}}
   ```

**`derive(evidence) -> dict` (in `tests/unit/test_layout.py`, pure).** For each kind (dense gives moe False, MoE
gives True), over the layouts with both loads measured:
- latency: the lowest `low.p50_ms`.
- throughput and cost: the highest `high.tok_s`. It is one type at a whole-instance rate, so tokens per dollar follow
  tokens/s.
- balanced: the highest `high.tok_s` among layouts whose `low.p50_ms` <= 1.2 x the best (opinion).
- span = winner.gpus // fewest[goal].
- close = the other layouts within 10 % of the winner on the goal's metric, as spans. Latency means p50 <= 1.10 x.
  For the rest, tok_s >= 0.90 x.
- `EP_FIRST` = the goals where the MoE's EP 2 beats its TP 2 on the goal's metric by more than 5 % (noise,
  opinion). Without both of them, the default.
- a kind with no measured layout keeps the default.
- `LAYOUT_MEASURED = f"{instance_type}, {at[:10]}"`.

**Tests in `tests/unit/test_layout.py` (pure):**
- `test_the_layout_rule_matches_its_evidence`: if the evidence file exists, `target.LAYOUT_RULE`, `EP_FIRST` and
  `LAYOUT_MEASURED` equal `derive(json)`. Else they equal the defaults.
- `test_derive_on_hand_built_evidence`: one dict where copies win throughput and TP 8 wins latency, and one with the
  MoE skipped.
- **I6** `test_the_matrix_changes_k_at_every_step_and_measures_moe_copies`:
  - `LAYOUTS` holds MoE (1, unset) and both (2, false) and (2, true).
  - for every budget's `layouts_within` subset, each fixture's run order changes k at every step.
  - `layouts_within(65, 25.2513)` keeps all 8, `layouts_within(45, 25.2513)` keeps priorities 1-6,
    `layouts_within(8, 25.2513)` keeps priority 1 alone (16 + 3 = 19 min, $7.996), and 7 keeps none (N3).
- **I7** `test_every_benchmark_prompt_has_its_own_first_line_and_one_length`: `prompt(0)` and `prompt(999999)` have
  the same length and different first lines, and `prompt(i)` for i < 1000 are pairwise different in their first 16
  characters.

**After the run (main session):**
1. `uv run python -c "from tests.unit.test_layout import derive; ..."` prints the constants.
2. Paste them into `target.py`.
3. Commit them with the evidence, the cost line in `docs/verification.md` and a `docs/product-decisions.md` note of the
   result.
4. The branch merges then, with Tasks 1-3 and the measured constants together. A live p4d deployment is then never
   recreated twice, once for the unmeasured span and once for the measured rule (the review's sequencing note).

**Cost table** (ml.p4d.24xlarge $25.2513/h = $0.421/min, billed whole).

Basis:
- The TP T2: 707 s from CreateEndpoint to serving for 30 GB at TP 2 (measured). Its staging, 362 s, comes before the
  endpoint and isn't billed (`docs/verification.md:324`).
- A vLLM recreate: a 704 s median from the deploy's start to the smoke's 200 (`docs/spikes/te/vllm-update.json`, on
  ml.g6.xlarge, and p4d's is assumed equal).
- A bench is about 4 min, and a down about 3 min (estimates).

| step | minutes | $ |
|---|---|---|
| a fixture's first layout (instance launch, IC start, bench) | 16 | 6.7 |
| each further layout (recreate 12, bench 4) | 16 | 6.7 |
| a fixture's down | 3 | 1.3 |
| a layout that fails to start: its minutes until the IC leaves Creating (unmeasured, at most `render.ic_deadline`) | up to 45 | up to 19 |
| priorities 1-4 (dense 8x1, 1x8, and MoE 8x1, EP 1x8) | 70 | 29.5 |
| priorities 1-6 (adds MoE TP 4x2, EP 4x2: the same-span EP pair) | 102 | 42.9 |
| all 8, the default within the $65 cap (the human approved about $56) | 134 | 56.4 |

Wall time is about 2.5 h, plus staging the 16 GB and 31 GB through this machine (about 3 + 6 min, unbilled). One p4d
runs at a time, well under the account's cap of 8.

**Acceptance:**
- Offline: lint and unit green: `derive`, the pin test, `layouts_within`, the matrix test, the prompt test and the
  evidence path all pass with no evidence file.
- `pytest --collect-only` collects the T2, and `pytest tests/integration/aws/test_t2_vllm_layout.py -k offline` runs
  the offline selection (a network test, by path).
- The main session runs the T2 in us-east-1. It then checks that nothing is left: the receipts, a read-only
  DescribeEndpoint per endpoint, the standing check and the reaper.

---

## Risks and open questions (each with a recommended answer)

1. **Settled (I3):** the walk prefers types that meet `KV_SEQS[goal]`. Goal cost and named types keep today's order.
   What remains is an accepted cliff at the threshold. At goal throughput, a 14 B bf16 model on ml.g6e.xlarge holds
   7.98 sequences against 8. So the walk prefers ml.g7e.2xlarge (one 96 GB GPU, 44.9 sequences, $4.20/h) to
   ml.g6e.xlarge ($2.61/h). `goal = "balanced"` or a named type keeps the cheaper one.
2. **Expert parallel on A100 with block FP8 hasn't run for real.** The source says Marlin MoE takes EP and 128
   blocks (§1). **Recommend:** Task 4's MoE layouts are the proof. If EP fails to start on CC 8.0, plan refuses EP
   for block-FP8 MoE below CC 8.9. Its fix names a Hopper type, and we record the refusal as a decision.
3. **vLLM 0.31.1 may load TP-only MoE shards that aren't whole blocks on CC >= 8.9** (refined [64, 64] blocks through
   Triton, §1). **Recommend:** keep refusing them in this slice. EP covers the case, and relaxing needs a Hopper run.
4. **One type and two fixtures set the rule for every NVLink type and size.** H100 and B200 change the balance of
   compute and communication, and a model under about 1 GB is CPU-bound per step, where TP buys little.
   **Recommend:** the why says "measured on ml.p4d.24xlarge", and `gpus` overrides. Add a small-model or H100 point
   only if a user's numbers disagree.
5. **A re-plan of a running vLLM deployment may move its layout (k) and recreate it** (`gpus-changed`, about 12 min
   down). **Recommend:** no stickiness in this slice. The plan's update line and consent already say "recreate" and
   why. Pin `gpus` to keep a layout.
6. **`recommend --benchmark` sweeps 1-8 calls in flight** (`bench.STEPS`), below a multi-GPU node's target of 8 a
   GPU. **Recommend:** a later slice extends its steps to the plan's target. It measures latency correctly today.
7. **vLLM's own DP + EP ("DP attention") is not a candidate.** An MoE with MLA attention (small KV per token,
   replicated under TP) can serve better with attention DP and experts EP inside one container. **Recommend:** out of
   scope. It needs `--data-parallel-size` inside one IC copy and its own load-balancing check. Revisit for MLA MoE on
   p5/p6.
8. **Settled:** the budget. All 8 layouts serially, about $56, under the $65 cap.
9. **The human's example has "KV unknown" only because of `attn_type_list` (M11).** That key is in `UNKNOWN_KEYS`
   (`sizing.py:66-72`). MiniMax-M2.7's list is all full attention, and vLLM's `minimax_m2.py` never reads it. So the
   KV target and kv-too-small can't check it. The formula would give about 221K tokens (about 27 sequences at 8K) on
   p4d at EP 8. **Recommend:** out of scope. Reading `attn_type_list` values is its own small change, with a test on
   hybrid configs.
10. **Resolved (lead, 2026-10-23): the licence (M15).** No model config with an "other" licence is in the repo.
    Task 1's hand-built `MOE_BLOCK_FP8_256X1536` dict carries the same fields and numbers under a shape name, and
    copies no file. The plan's prose names the motivating model only as the case.
11. **The KV target's C values and the 1.2 x, 10 % and 5 % thresholds are opinions.** **Recommend:** keep them as
    named constants in one place, each with "(opinion)" on its line. The evidence file records the raw numbers, so a
    later reading can re-derive them.

**Rejected:** M5 (drop `close`). The lead's brief asks the card for the runners-up when the goal or the measurement
was close. `close` is that, from one rule field, and the undefined `CLOSE_NOTE` is gone from the map.

## Sources

- **Wiki (ml-review):**
  - ml-training/inference-optimization §"1. Mental Model", §"3. Hardware", §"6.4 KV-Cache Sharing", §"7.3 Tensor /
    Pipeline / Expert Parallelism at Serving Time", §"10. Performance-Tuning Playbook", §"12. Anti-Patterns".
  - ml-architectures/attention §"KV-Cache Memory Formula".
  - ml-libraries/vllm §"3. Prefix Caching", §"5. Tensor/Pipeline/Data/Expert Parallelism", Gotchas 5.
  - ml-architectures/mixture-of-experts §"8 — Gotchas".
  - ml-architectures/quantization §"FP8", which is out of date for Ampere (§1).
- **vLLM docs:** [expert parallel deployment](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/),
  [data parallel deployment](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/),
  [FP8 W8A8](https://docs.vllm.ai/en/stable/features/quantization/llm_compressor/fp8/),
  [determine_expert_map](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/fused_moe/expert_map_manager/).
- **vLLM source at the pinned commit 1a3a7a8:**
  - `vllm/model_executor/layers/fused_moe/`: `config.py`, `oracle/fp8.py`, `experts/marlin_moe.py`,
    `experts/triton_moe.py`.
  - `vllm/model_executor/layers/quantization/`: `fp8.py`, `utils/fp8_utils.py`.
  - `vllm/model_executor/models/minimax_m2.py`, `vllm/config/parallel.py`, `vllm/platforms/cuda.py`,
    `vllm/engine/arg_utils.py`.
  - the last four are as the review read them.
- **AWS:** [EC2 accelerated computing specs](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html),
  [P4](https://aws.amazon.com/ec2/instance-types/p4/), [P5](https://aws.amazon.com/ec2/instance-types/p5/),
  [P6](https://aws.amazon.com/ec2/instance-types/p6/).
- **Hugging Face Hub**, read 2026-10-23: the config.json and safetensors counts of the three fixtures at the shas
  above.
