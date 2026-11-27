"""NCCL latency: all-reduce over 16 ranks (2 nodes) and 8 (one node), and a cross-node send/recv."""
import json, os, time
import torch
import torch.distributed as dist

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
groups = [dist.new_group(list(range(i, i + 8))) for i in range(0, world, 8)]
node = groups[rank // 8]
SIZES = [8 << 10, 64 << 10, 512 << 10, 4 << 20, 32 << 20]
out = {"net": os.environ.get("NCCL_NET", "default"), "rows": []}


def timed(fn, iters=200, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); dist.barrier()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e6


for size in SIZES:
    x = torch.ones(size // 2, dtype=torch.bfloat16, device="cuda")
    row = {"bytes": size, "allreduce16_us": timed(lambda: dist.all_reduce(x))}
    row["allreduce8_us"] = timed(lambda: dist.all_reduce(x, group=node))
    def p2p():
        if rank == 0:
            dist.send(x, 8)
        elif rank == 8:
            dist.recv(x, 0)
    row["p2p_us"] = timed(p2p)
    out["rows"].append(row)
if rank == 0:
    print("RESULT " + json.dumps(out), flush=True)
dist.destroy_process_group()
