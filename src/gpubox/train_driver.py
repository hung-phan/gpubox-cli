"""gpubox's driver for a training run on EKS (spec 2026-11-06 B), shipped beside train.py in the code ConfigMap as
gpubox_train.py: the RayJob's entrypoint. It runs train.py's main() on every Ray Train worker, one per GPU (one per node
on CPU), with the rank variables set, while rank 0 syncs GPUBOX_OUT to the run's output prefix: every SYNC_S, then
once when train.py ends. Ray Train starts the process group (NCCL on GPU, gloo on CPU). The standard library, Ray and
boto3 only: the image's."""

import os
import signal
import threading
from collections.abc import Callable
from pathlib import Path

START_FILE = "gpubox-started"  # rank 0's first write: a missing PutObject right fails the run in seconds
# Ray Train v2 writes its run state there (default ~/ray_results: the image's HOME is read-only); the pods' ray-tmp
STORAGE = "/tmp/ray/gpubox-train"  # noqa: S108  an emptyDir mount path inside the pod (render.RAY_TMP)
# shortcut: a stop keeps what the last sync saw (up to SYNC_S old), and a file fit() is still writing can land half
# written until the next sync; upgrade to a sync on SIGTERM or checkpoint hooks once runs resume
SYNC_S = 120.0


def scaling(nodes: int, gpus: int, cpus: int) -> dict:
    """ScalingConfig's arguments (pure): a worker per GPU of every node, else a worker per node on all its CPUs."""
    if gpus:
        return {"num_workers": nodes * gpus, "use_gpu": True, "resources_per_worker": {"GPU": 1}}
    return {"num_workers": nodes, "use_gpu": False, "resources_per_worker": {"CPU": cpus}}


def rank_env(rank: int, local_rank: int, world_size: int, nodes: int) -> dict[str, str]:
    """The environment train.py reads (pure): torchrun's names, which the template reads, and gpubox's own."""
    names = {"RANK": rank, "LOCAL_RANK": local_rank, "WORLD_SIZE": world_size}
    return {
        **{k: str(v) for k, v in names.items()},
        **{f"GPUBOX_{k}": str(v) for k, v in names.items()},
        "GPUBOX_NODES": str(nodes),
    }


def output_keys(out: Path, prefix: str) -> list[tuple[Path, str]]:
    """Each file under `out` and its key under `prefix` (pure but for the walk), sorted."""
    return [(p, prefix + p.relative_to(out).as_posix()) for p in sorted(out.rglob("*")) if p.is_file()]


def changed(out: Path, prefix: str, seen: dict[str, tuple[int, int]]) -> list[tuple[Path, str, tuple[int, int]]]:
    """output_keys' files new or changed (size, mtime) since `seen`, with their mark: the caller records the mark in
    `seen` once the upload succeeds, so a failed upload is tried again by the next sync."""
    todo = []
    for path, key in output_keys(out, prefix):
        st = path.stat()
        if seen.get(key) != (mark := (st.st_size, st.st_mtime_ns)):
            todo.append((path, key, mark))
    return todo


def sync_every(every: float, sync: Callable[[], None]) -> Callable[[], None]:
    """Run `sync` every `every` s on a daemon thread (a failed one is printed, and the next tries again); the call it
    returns stops the thread and syncs once more, raising what that last sync raises."""
    done = threading.Event()

    def run() -> None:
        while not done.wait(every):
            try:
                sync()
            except Exception as e:  # the run goes on; the next sync, or the last, tries again
                print(f"gpubox-train: a sync of GPUBOX_OUT failed ({e}); the next one tries again", flush=True)

    t = threading.Thread(target=run, daemon=True)
    t.start()

    def finish() -> None:
        done.set()
        t.join()
        sync()

    return finish


def quiet_signals() -> None:
    """Ray Train runs the loop off the main thread, where signal.signal raises: there it keeps the handler."""
    real = signal.signal

    def only_main(sig, handler):
        return real(sig, handler) if threading.current_thread() is threading.main_thread() else signal.getsignal(sig)

    signal.signal = only_main  # pyrefly: ignore[bad-assignment]  the same call shape, by name


def loop(config: dict) -> None:
    import boto3
    import ray.train

    ctx = ray.train.get_context()
    os.environ.update(rank_env(ctx.get_world_rank(), ctx.get_local_rank(), ctx.get_world_size(), config["nodes"]))
    bucket, prefix = os.environ.get("GPUBOX_BUCKET"), os.environ.get("GPUBOX_RUN_OUTPUT", "")
    s3 = boto3.client("s3") if bucket else None  # none: no bucket (the k3d tier), so nothing is uploaded
    rank0 = ctx.get_world_rank() == 0
    if rank0 and s3:
        s3.put_object(Bucket=bucket, Key=prefix.removesuffix("output/model/") + START_FILE, Body=b"")
    finish = None
    if rank0 and s3:
        out, seen = Path(os.environ["GPUBOX_OUT"]), {}

        def sync() -> None:
            for path, key, mark in changed(out, prefix, seen):
                s3.upload_file(str(path), bucket, key)
                seen[key] = mark

        finish = sync_every(SYNC_S, sync)
    quiet_signals()
    import train  # pyrefly: ignore[missing-import]  the run's own, beside it; imported after the env it reads

    try:
        code = train.main()
    finally:
        if finish is not None:  # a failed run keeps what fit() saved too
            finish()
            print(f"gpubox-train: synced {os.environ['GPUBOX_OUT']} to s3://{bucket}/{prefix}", flush=True)
    if code != 0:
        raise RuntimeError(f"train.py's main() returned {code}")


def main() -> None:
    from ray.train import FailureConfig, RunConfig, ScalingConfig
    from ray.train.torch import TorchConfig, TorchTrainer

    nodes, gpus = int(os.environ["GPUBOX_NODES"]), int(os.environ.get("GPUBOX_GPUS", "0"))
    trainer = TorchTrainer(
        loop,
        train_loop_config={"nodes": nodes},
        scaling_config=ScalingConfig(**scaling(nodes, gpus, int(os.environ["GPUBOX_CPUS"]))),
        torch_config=TorchConfig(backend="nccl" if gpus else "gloo"),
        run_config=RunConfig(storage_path=STORAGE, failure_config=FailureConfig(max_failures=0)),
    )
    trainer.fit()


if __name__ == "__main__":
    main()
