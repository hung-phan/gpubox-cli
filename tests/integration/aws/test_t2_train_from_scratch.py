"""T2: examples/sagemaker-train-from-scratch end to end, its own files: a network the person wrote (no base model, no
Hub) trained by `gpubox train` on one ml.c5.xlarge on-demand job, gated (accuracy on 60 held-out flowers), served by
`deploy --from-run` from a blank app (its load reads model.pt and model.json from GPUBOX_RUN) on ml.c6i.xlarge,
invoked through `gpubox invoke`, then `down` of the app and `down --purge` of the run, nothing standing. Each approval
is gpubox approve on a pty of the plan the command filed (exit 3). Cost: the job for about 5 min and the endpoint for
about 15 min, about $0.07."""

import json
import shutil

import pytest

from gpubox import state
from tests.integration.aws import t2 as harness

pytestmark = pytest.mark.aws
EXAMPLE = harness.REPO / "examples/sagemaker-train-from-scratch"


def _flat(out: str) -> str:
    return " ".join(out.split())


def test_the_from_scratch_example_trains_serves_its_run_and_goes(t2):
    dep, d = t2.init_train("scratch", spot=False, max_runtime_s=1800, max_cost_usd=2.0)
    serve = None
    try:
        shutil.copy(EXAMPLE / "run/train/train.py", d / "train" / "train.py")
        shutil.copytree(EXAMPLE / "run/data", d / "data", dirs_exist_ok=True)
        assert t2.cli("train", "run", "--dir", str(d), timeout=900).returncode == 3
        rc, out = t2.on_pty("approve", "-d", dep, "--command", "train")
        assert rc == 0 and "training job started on ml.c5.xlarge" in _flat(out), out[-2000:]
        st = t2.wait_run(dep)
        gated = st.get("gate") or {}
        assert st["state"] == "trained" and (gated["verdict"], gated["n"]) == ("passed", 60), st
        harness.measured("train-from-scratch-run", **t2.job_times(st["job"]["name"]), usd=st["job"]["usd"])
        serve, s = t2.init_blank("scratch-serve")
        shutil.copy(EXAMPLE / "serve/app/deployment.py", s / "app" / "deployment.py")
        shutil.copy(EXAMPLE / "serve/examples/request.json", s / "examples" / "request.json")
        r = t2.cli("deploy", "--from-run", dep, "--dir", str(s), timeout=900)
        assert r.returncode == 3, r.stderr.decode()[-2000:]
        rc, out = t2.on_pty("approve", "-d", serve, "--command", "deploy")  # a passed gate: "yes" applies it
        assert rc == 0, out[-3000:]
        r = t2.cli("invoke", "--dir", str(s), "--file", str(s / "examples/request.json"), "--json", timeout=300)
        assert r.returncode == 0, r.stderr.decode()[-2000:]
        reply = json.loads(r.stdout)["body"]
        assert reply[0]["label"] == "Iris-virginica" and len(reply) == 3, reply
        harness.measured("train-from-scratch-invoke", top=reply[0])
        assert t2.cli("down", "--dir", str(s)).returncode == 3
        rc, out = t2.on_pty("approve", "-d", serve, "--command", "down")
        assert rc == 0, out[-2000:]
        assert t2.cli("down", "--purge", "--dir", str(d)).returncode == 3
        rc, out = t2.on_pty("approve", "-d", dep, "--command", "down")
        assert rc == 0, out[-2000:]
        for x in (serve, dep):
            assert json.loads(state.receipt_path(x).read_text(encoding="utf-8"))["leftovers"] == [], x
    finally:
        left = [t2.reap(dep, (f"runs/{dep}/",)), *([t2.reap(serve)] if serve else [])]
        assert left == [[] for _ in left], left
