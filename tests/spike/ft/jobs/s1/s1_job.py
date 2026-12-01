# ruff: noqa: INP001  a job script copied into the training container, not a package
"""S1/S2 job script: runs inside the isolated PyTorch 2.14 AL2023 CPU training DLC (Python 3.12) in script mode.

Modes (hyperparameter `mode`):
- `probe` (S1): what the isolated container can reach, installs the vendored wheels from the `deps` channel with
  `pip --no-index`, prints metric lines, exercises checkpoint sync (write, delete, write), and writes outputs under
  /opt/ml/model and /opt/ml/output/data so the `CompressionType=NONE` layout can be read back.
- `sigterm` (S1): waits to be stopped; the SIGTERM handler writes /opt/ml/model/sigterm.json within the 120 s window.
- `noop` (S2's good request): exits at once.

Everything it learns is printed as one `S1-REPORT {json}` line and written to /opt/ml/model/s1-report.json.
"""

import importlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

T0 = time.time()
MODEL, OUT_DATA, CKPT = Path("/opt/ml/model"), Path("/opt/ml/output/data"), Path("/opt/ml/checkpoints")


def _hyperparameters() -> dict:
    """SM_HPS when the training toolkit launched this script (the DLC's default entrypoint), else the raw file (a
    ContainerEntrypoint that runs this script as PID 1, without the toolkit)."""
    if "SM_HPS" in os.environ:
        return json.loads(os.environ["SM_HPS"])
    raw = json.loads(Path("/opt/ml/input/config/hyperparameters.json").read_text(encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


HPS = _hyperparameters()


def log(msg: str) -> None:
    print(f"[s1 +{time.time() - T0:6.1f}s] {msg}", flush=True)


def attempt(fn) -> str:
    try:
        return f"ok: {str(fn())[:200]}"
    except Exception as e:  # every probe failure is a result here
        return f"{type(e).__name__}: {str(e)[:200]}"


def probes(bucket: str, key: str) -> dict:
    os.environ.setdefault("AWS_METADATA_SERVICE_TIMEOUT", "1")
    os.environ.setdefault("AWS_METADATA_SERVICE_NUM_ATTEMPTS", "1")
    res: dict = {
        "env_names": sorted(k for k in os.environ if k.startswith(("AWS_", "SM_", "SAGEMAKER", "TRAINING", "HF_"))),
        "container_credentials_uri_set": "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI" in os.environ,
    }

    def imds() -> str:
        req = urllib.request.Request(
            "http://169.254.169.254/latest/api/token",
            method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
        )
        return urllib.request.urlopen(req, timeout=2).status  # noqa: S310  fixed link-local URL

    def ecs_creds() -> str:
        uri = os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
        if not uri:
            raise RuntimeError("no AWS_CONTAINER_CREDENTIALS_RELATIVE_URI")
        return urllib.request.urlopen("http://169.254.170.2" + uri, timeout=2).status

    def boto_creds() -> str:
        import boto3

        c = boto3.Session().get_credentials()
        return "none" if c is None else f"found via {c.method}"

    def put_object() -> str:
        import boto3
        from botocore.config import Config

        cfg = Config(connect_timeout=3, read_timeout=3, retries={"max_attempts": 1})
        boto3.client("s3", region_name="us-east-1", config=cfg).put_object(Bucket=bucket, Key=key, Body=b"x")
        return "put"

    res["imds_v2_token"] = attempt(imds)
    res["container_credentials"] = attempt(ecs_creds)
    res["boto3_credentials"] = attempt(boto_creds)
    res["s3_put_object"] = attempt(put_object)
    res["dns_pypi"] = attempt(lambda: socket.getaddrinfo("pypi.org", 443)[0][4])
    res["dns_s3"] = attempt(lambda: socket.getaddrinfo("s3.us-east-1.amazonaws.com", 443)[0][4])
    res["tcp_1_1_1_1"] = attempt(lambda: socket.create_connection(("1.1.1.1", 443), timeout=3).close())
    pypi = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--no-deps",
            "--retries",
            "0",
            "--timeout",
            "3",
            "-d",
            tempfile.mkdtemp(prefix="pypi-"),
            "six",
        ],
        capture_output=True,
        text=True,
    )
    res["pip_from_pypi"] = {"rc": pypi.returncode, "tail": pypi.stderr.strip().splitlines()[-1:]}
    return res


def vendored(deps: Path) -> dict:
    t, target = time.time(), tempfile.mkdtemp(prefix="vendor-")
    cmd = [sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(deps)]
    cmd += ["--target", target, "-r", str(deps / "lock.txt")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    res: dict = {
        "pip_rc": r.returncode,
        "pip_s": round(time.time() - t, 1),
        "pip_tail": r.stdout.strip().splitlines()[-2:],
    }
    if r.returncode:
        res["pip_stderr"] = r.stderr[-1000:]
        return res
    sys.path.insert(0, target)
    for mod in ("xxhash", "orjson"):
        m = importlib.import_module(mod)
        res[mod] = {"version": getattr(m, "__version__", getattr(m, "VERSION", "?")), "file": m.__file__}
    xx, oj = importlib.import_module("xxhash"), importlib.import_module("orjson")
    res["use"] = {"xxh64": xx.xxh64(b"gpubox").hexdigest(), "orjson": oj.dumps({"a": 1}).decode()}
    return res


def checkpoint_sync() -> dict:
    """Write two checkpoints, let SageMaker sync them, delete one (that delete needs s3:DeleteObject in S3), write a
    third. The test compares the S3 prefix afterwards."""
    phases, wait = {}, float(HPS.get("ckpt_wait", 60))
    CKPT.mkdir(parents=True, exist_ok=True)
    for n in (1, 2):
        (CKPT / f"ckpt-{n}.bin").write_bytes(os.urandom(1024))
    phases["written_1_2"] = sorted(p.name for p in CKPT.iterdir())
    time.sleep(wait)
    (CKPT / "ckpt-1.bin").unlink()
    phases["deleted_1"] = sorted(p.name for p in CKPT.iterdir())
    time.sleep(wait)
    (CKPT / "ckpt-3.bin").write_bytes(os.urandom(1024))
    phases["written_3"] = sorted(p.name for p in CKPT.iterdir())
    time.sleep(wait / 2)
    return phases


def configs() -> dict:
    out = {}
    for name in ("resourceconfig.json", "inputdataconfig.json", "checkpointconfig.json"):
        p = Path("/opt/ml/input/config") / name
        out[name] = json.loads(p.read_text()) if p.exists() else None
    out["hyperparameter_keys"] = sorted(HPS)
    out["channels"] = {
        p.name: sorted(q.name for q in p.iterdir())[:20] for p in Path("/opt/ml/input/data").iterdir() if p.is_dir()
    }
    return out


def write_outputs(report: dict) -> None:
    (MODEL / "adapter").mkdir(parents=True, exist_ok=True)
    (MODEL / "adapter" / "adapter_model.safetensors").write_bytes(os.urandom(4096))
    (MODEL / "gpubox-run.json").write_text(json.dumps({"spike": "s1"}))
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    (OUT_DATA / "extra.txt").write_text("output/data")
    (MODEL / "s1-report.json").write_text(json.dumps(report, indent=2, default=str))


def main() -> int:
    mode = HPS.get("mode", "probe")
    log(f"mode={mode} pid={os.getpid()} python={sys.version.split()[0]} cwd={Path.cwd()} argv={sys.argv[1:]}")
    if mode == "noop":
        MODEL.mkdir(parents=True, exist_ok=True)
        (MODEL / "noop.txt").write_text("noop")
        return 0
    if mode == "sigterm":
        got: dict = {}

        def on_term(signum, frame):
            got["at"] = time.time()
            MODEL.mkdir(parents=True, exist_ok=True)
            info = {"signal": signum, "after_s": round(got["at"] - T0, 1), "pid": os.getpid()}
            (MODEL / "sigterm.json").write_text(json.dumps(info))
            log("SIGTERM: wrote /opt/ml/model/sigterm.json")
            sys.exit(0)

        signal.signal(signal.SIGTERM, on_term)
        log("ready: waiting for StopTrainingJob")
        for i in range(360):  # 30 min: longer than any S1 MaxRuntime, so the job ends only by a stop
            print(f"step={i} loss={1.0 / (i + 1):.4f}", flush=True)
            time.sleep(5)
        return 0
    report: dict = {"python": sys.version, "mode": mode}
    try:
        import torch

        report["torch"] = torch.__version__
    except ImportError as e:
        report["torch"] = repr(e)
    report["configs"] = configs()
    train = Path(os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    report["train_rows"] = sum(1 for f in train.glob("*.jsonl") for _ in f.open())
    report["probes"] = probes(HPS.get("bucket", ""), HPS.get("probe_key", "runs/probe.txt"))
    log(f"probes: {json.dumps(report['probes'])}")
    report["vendored"] = vendored(Path(os.environ.get("SM_CHANNEL_DEPS", "/opt/ml/input/data/deps")))
    log(f"vendored: {json.dumps(report['vendored'])}")
    for step in range(1, 4):
        print(f"step={step} loss={1.0 / step:.4f} lr=0.001 val_f1={0.1 * step:.4f}", flush=True)
    report["checkpoints"] = checkpoint_sync()
    report["elapsed_s"] = round(time.time() - T0, 1)
    write_outputs(report)
    print("S1-REPORT " + json.dumps(report, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
