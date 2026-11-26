"""SGLang's split of one GPU node (research 2026-10-23 section 3): a replica's GPUs, how many replicas, the sequence
parallel split and FSDP. Shared by the SageMaker and EKS targets (EKS step 1, research 2026-11-11), so one node sizes
the same on both."""

from __future__ import annotations

import json

from gpubox import instances
from gpubox.contracts import sizing
from gpubox.errors import GpuboxError

VIDEO_WHY = "video: each job over every GPU of its replica"
IMAGE_WHY = "images: a replica on the fewest GPUs that hold it, replicas fill the instance"
IMAGE_ALL_WHY = "images: one replica over every GPU, as no fewer GPUs hold it without FSDP"


def sglang_layout(
    instance: str,
    size: sizing.DiffusionSize,
    *,
    video: bool,
    goal: str,
    gpus: int | str | None,
    raw_args: dict,
    layerwise: frozenset[str] = frozenset(),
) -> sizing.SglangLayout:
    """SGLang's split of `instance` (research section 3: SGLang's measured guidance; I5, I9, M1). A replica's `n` GPUs:
    gpubox.toml's count (replicas fill the instance, but one under FSDP), every GPU for "all" and for video, and for
    images the fewest of the powers of two that hold the weights without FSDP (replicas fill the instance), else one
    replica over every GPU. FSDP where [engine_args] use_fsdp_inference says, else when the DiT is over FSDP_SHARE of
    one GPU; it always means one replica: SGLang's FSDP mesh spans the whole world (with --dp-size it would span the
    replicas, multimodal_gen/runtime/server_args/server_args.py:967-971 at v0.5.22). Weights over RESIDENT_SHARE of
    a GPU (sizing.per_gpu) are offloaded (`fits` False): SGLang moves each component onto the GPUs whole as it runs,
    so the DiT's share must fit one, or SGLang must stream it layer by layer, which it does only for the models whose
    `layerwise` modes (engines.SglangCaps.layerwise_modes) hold the performance mode, and never under FSDP (auto_tune.py
    _should_auto_enable_dit_layerwise_offload); and each of the replicas' ranks pins its own copy of the weights in
    host memory (runtime/loader/weight_utils.py:78), which HOST_SHARE of the instance's memory must hold (the IC's
    reservation is a scheduling minimum, not a limit: M16). Else model-too-large. The split: [engine_args]
    ulysses_degree and ring_degree (one alone takes the rest of n; together they must make n: gpus-dont-split), else
    sizing.sp_split; with enable_cfg_parallel, of half of n. `raw_args`: [engine_args] as the TOML gives them (bools and ints, M9)."""
    row = instances.load()[instance]
    count, mem, host = instances.gpu_count(instance), (row.gpu or {})["memory_gb"] * 1e9, row.memory_gib * 2**30
    user_fsdp = raw_args.get("use_fsdp_inference")
    mode = str(raw_args.get("performance_mode") or ("memory" if goal == "cost" else "auto"))  # I9

    def fsdp(n: int) -> bool:
        return user_fsdp if isinstance(user_fsdp, bool) else n > 1 and size.dit > sizing.FSDP_SHARE * mem

    def fits(n: int) -> bool:
        return sizing.per_gpu(size, n, fsdp(n)) <= sizing.RESIDENT_SHARE * mem

    user = {k: raw_args[k] for k in ("ulysses_degree", "ring_degree") if k in raw_args}

    def sp_of(m: int) -> int:  # CFG parallel runs the two guidance branches on half the GPUs each
        return m // 2 if raw_args.get("enable_cfg_parallel") is True and m > 1 else m

    def ring_refused(m: int) -> bool:  # the split for an m-GPU replica rings, and SGLang has no ring kernel here
        split = sizing.sp_split(size.heads, sp_of(m))
        return bool(split and split[1] > 1 and size.head_dim is not None and not sizing.ring_backend(cc, size.head_dim))

    cc = row.compute_capability
    fewest = 0
    if isinstance(gpus, int):  # check_gpus refused a count above the type's
        n, replicas = gpus, 1 if fsdp(gpus) else count // gpus
    elif gpus == "all" or video:
        n, replicas = count, 1
    else:
        fewest = next((m for m in sizing.tp_sizes(count) if fits(m) and not fsdp(m)), 0)
        n = fewest or count
        replicas = count // n
    ring_note = ""
    if gpus is None and not user and ring_refused(n):  # the largest replica with no ring split (1 always has none)
        n = next(m for m in range(n, 0, -1) if count % m == 0 and not ring_refused(m))
        replicas = 1 if fsdp(n) else count // n
        ring_note = f"no ring kernel for head dim {size.head_dim} on {instance}: Ulysses only"
    held, ranks, room = fits(n), n * replicas, sizing.RESIDENT_SHARE * mem
    share = size.dit / n if fsdp(n) else size.dit
    streams = not held and share > room
    # shortcut: auto mode also streams a "memory"-only model's DiT when it overflows a GPU under the model's own
    # keep-resident bar (auto_tune.py:759-800), which plan doesn't seal, so such a model plans only at mode memory (the
    # fix says so), upgrade: seal each config's keep_resident_min_available_gb
    # a user's speed keeps every component on the GPUs (auto_tune.py:620-643), and manual offloads none
    # (server_args.py:673-674): only auto and memory offload
    if not held and mode not in {"auto", "memory"}:
        raise GpuboxError(
            "preflight",
            "model-too-large",
            f"the model is about {size.total / 1e9:.1f} GB as stored, "
            f"over the {room * n / 1e9:.1f} GB a replica of {n} GPUs on {instance} holds, and SGLang's "
            f"{mode} mode keeps it all on the GPUs",
            "set instance_type in gpubox.toml (or pass "
            "--instance-type) to a type with more GPU memory, or [engine_args] performance_mode = "
            '"auto" or "memory" to let SGLang offload it',
        )
    # speed and manual shard the resident components under FSDP (server_args.py should_use_fsdp_for_component), and
    # without it each GPU holds them all
    resident = sizing.per_gpu(size, n, True) if fsdp(n) else size.total
    reserve = max(sizing.SPEED_RESERVE_SHARE * mem, sizing.SPEED_RESERVE_MIN)
    if held and mode not in {"auto", "memory"} and mem - resident < reserve:
        raise GpuboxError(
            "preflight",
            "headroom-too-small",
            f"in SGLang's {mode} mode every component stays on the "
            f"GPUs: about {resident / 1e9:.1f} GB of weights on each GPU of {instance}, leaving "
            f"{(mem - resident) / 1e9:.1f} GB, under the {reserve / 1e9:.1f} GB NCCL's buffers, the "
            "activations and the decode need",
            '[engine_args] performance_mode = "auto" or "memory", '
            "or set instance_type in gpubox.toml (or pass --instance-type) to a type with more GPU "
            "memory",
        )
    if streams and (mode not in layerwise or fsdp(n)):
        memory = ' or [engine_args] performance_mode = "memory"' if "memory" in layerwise and not fsdp(n) else ""
        held_by = f"sharded over {n} GPUs (FSDP), about {share / 1e9:.1f} GB a GPU" if fsdp(n) else "as stored"
        raise GpuboxError(
            "preflight",
            "model-too-large",
            f"its DiT is about {size.dit / 1e9:.1f} GB {held_by}, over "
            f"the {room / 1e9:.1f} GB a GPU of {instance} holds, and gpubox can't confirm that SGLang "
            f"streams this model's DiT from host memory in {mode} mode without FSDP: it isn't a model "
            "SGLang registers by name to do so (one SGLang knows only by family may)",
            "set "
            "instance_type in gpubox.toml (or pass --instance-type) to a type with more GPU "
            f"memory{memory}, or pick a smaller variant of the model",
        )
    if not held and size.total * ranks > sizing.HOST_SHARE * host:
        raise GpuboxError(
            "preflight",
            "model-too-large",
            f"the model is about {size.total / 1e9:.1f} GB as stored; a "
            f"replica of {n} GPUs on {instance} holds {room * n / 1e9:.1f} GB, and each of its {ranks} "
            f"SGLang rank(s) pins its own copy in host memory, about {size.total * ranks / 1e9:.1f} GB, "
            f"over the host's {sizing.HOST_SHARE * host / 1e9:.1f} GB",
            "set instance_type in "
            "gpubox.toml (or pass --instance-type) to a type with more GPU memory, or pick a smaller "
            "variant of the model",
        )
    # Ulysses x ring splits one replica's GPUs, half of them beside CFG parallel (CFG runs the two branches on half each)
    sp = sp_of(n)
    half = f" (half of {n}: CFG parallel)" if sp != n else ""
    split = sizing.sp_split(size.heads, sp)
    if user:
        u = user.get("ulysses_degree") or sp // user["ring_degree"]
        r = user.get("ring_degree") or sp // u
        if u * r != sp:
            named = " and ".join(f"{k} = {v}" for k, v in user.items())
            raise GpuboxError(
                "preflight",
                "gpus-dont-split",
                f"[engine_args] {named}: Ulysses x ring must make a replica's {sp} GPUs{half}",
                f"set them so ulysses_degree x ring_degree = {sp}, or remove them to let plan split",
            )
        split = (u, r)
    if split and split[1] > 1 and size.head_dim is not None and not sizing.ring_backend(cc, size.head_dim):
        raise GpuboxError(
            "preflight",
            "ring-unsupported",
            f"the split is Ulysses {split[0]} x ring {split[1]} over a replica's {sp} GPUs{half}, but SGLang's attention on "
            f"{instance} for head dim {size.head_dim} is not FlashAttention, so it has no kernel that ring attention can use "
            "(it would fail at start)",
            "remove ring_degree (and ulysses_degree) from [engine_args], or set gpus in gpubox.toml to a count whose heads "
            "split with ring 1 (or remove gpus to let plan pick one), or pick a model with a head dim of 32 to 256 in steps of 32",
        )
    why = [
        VIDEO_WHY
        if video
        else f"gpus = {json.dumps(gpus)} in gpubox.toml"
        if gpus is not None
        else IMAGE_WHY
        if fewest
        else IMAGE_ALL_WHY
    ]
    if split:
        why.append(
            f"Ulysses {split[0]} x ring {split[1]}: "
            + ("[engine_args]" if user else f"the DiT's {size.heads} heads don't split {sp} ways")
        )
    if ring_note:
        why.append(ring_note)
    if fsdp(n):
        why.append(f"FSDP shards the {size.dit / 1e9:.1f} GB DiT over the {n} GPUs, one replica")
    return sizing.SglangLayout(n, replicas, split, fsdp(n), held, mode, "; ".join(why), size.total, streams)
