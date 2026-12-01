"""T2: `deploy --from-run` end to end on the GLiNER2 LoRA fixtures (tests/fixtures/apps/gliner2_lora, gliner2_tuned).
The run: the hero as its base, S3's synthetic split (tests/spike/ft/s3_data.py), one ml.c5.xlarge spot job; its gate
is insufficient-evidence (S3's 9 template units < 50). A TEI app is refused from-run-needs-ray-app (it has no code to
read GPUBOX_RUN). The serving app (the hero, with the tuned fixture's code) is deployed --from-run: the failed gate is
marked first on the card, "yes" leaves it waiting, "deploy anyway" applies it, and the run's output is copied under
the one prefix's gpubox-run/ (plan_deploy's from_run hook: the run in the digest, the Inputs and the finish). Then
golden.jsonl (fit's base and tuned replies to 20 val rows, never test: R8) replays through invoke with each row's own
threshold, adapter "none" and "tuned": the same spans, scores within 1e-3 (S3: 1.2e-7). Then `down` of the app,
`down --purge` of the run, and nothing standing. Each approval is gpubox approve on a pty (t2.on_pty) of the plan the
command filed (exit 3). Cost: one ml.c5.xlarge spot job for about 17 min, then one ml.c6i.xlarge endpoint for about
25 min, about $0.15."""

import json
import shutil

import pytest

from gpubox import state
from gpubox.config import APP_FILE, UserConfig, load_app
from gpubox.errors import GpuboxError
from gpubox.invoke.request import InvokeRequest
from gpubox.invoke.sagemaker import SageMakerCaller
from gpubox.ship import model_dir
from gpubox.targets.sagemaker import train
from tests.integration.aws import t2 as harness
from tests.spike.ft import ft, s3_data

pytestmark = pytest.mark.aws
FIXTURES = harness.REPO / "tests/fixtures/apps"
EMBED = "BAAI/bge-small-en-v1.5"  # a TEI app (test_t2_plan_engines): no code of its own to serve a run's output


def _flat(out: str) -> str:
    return " ".join(out.split())


def _keys(s3, bucket: str, prefix: str) -> list[str]:
    """Every key under `prefix`, without it, sorted."""
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    return sorted(o["Key"][len(prefix) :] for page in pages for o in page.get("Contents", []))


@pytest.mark.aws_exclusive(
    reason="gpubox approve renders the from-run plan again over the shared hero weights, which another test's stage or "
    "down changes",
)
def test_a_lora_run_deploys_from_run_past_its_failed_gate_and_replays_its_golden(t2):
    dep, d = t2.init_train("lora", model=harness.HERO, max_runtime_s=3600)  # wait_run's deadline below
    serve = emb = None
    prefixes: tuple[str, ...] = ()
    try:
        shutil.copy(FIXTURES / "gliner2_lora/train/train.py", d / "train" / train.SCRIPT)
        shutil.copy(FIXTURES / "gliner2_lora/requirements.txt", d / "requirements.txt")
        s3_data.build(d / "data")
        assert t2.cli("train", "run", "--dir", str(d), timeout=1200).returncode == 3
        rc, out = t2.on_pty("approve", "-d", dep, "--command", "train")
        assert rc == 0 and "training job started on ml.c5.xlarge (spot)" in _flat(out), out[-2000:]
        # while it trains: an app with no code of its own can't serve a run
        emb, e = t2.init_model("emb", EMBED)
        cfg = load_app(e / APP_FILE)
        cfg.from_run = dep
        harness.rewrite_app(e, cfg)
        with pytest.raises(GpuboxError) as refused:
            harness.plan("deploy", e)
        assert refused.value.code == "from-run-needs-ray-app", refused.value
        st = t2.wait_run(dep, timeout_s=3600)
        assert st["state"] == "trained", st
        job, gated = st["job"]["name"], st["gate"]
        assert gated["verdict"] == "insufficient-evidence" and gated["n"] < gated["min_units"], gated
        harness.measured("train-lora-run", **t2.job_times(job))
        # the serving app: the hero with the tuned fixture's code (both handles; the request picks one)
        serve, s = t2.init_hero("tuned")
        shutil.copy(FIXTURES / "gliner2_tuned/deployment.py", s / "app" / "deployment.py")
        shutil.copy(FIXTURES / "gliner2_tuned/requirements.txt", s / "requirements.txt")
        r = t2.cli("deploy", "--from-run", dep, "--dir", str(s), timeout=1200)
        assert r.returncode == 3, r.stderr.decode()[-2000:]
        rc, out = t2.on_pty("approve", "-d", serve, "--command", "deploy")  # "yes" to a failed gate
        flat = _flat(out)
        assert rc == 10 and "the plan was not approved; it still waits" in flat, out[-3000:]
        assert f"eval gate: insufficient-evidence for {job}" in flat and 'only "deploy anyway"' in flat, out[-3000:]
        assert flat.index("eval gate:") < flat.index("runs:"), out[-3000:]  # marked first, with cost and deletes
        rc, out = t2.on_pty("approve", "-d", serve, "--command", "deploy", answer=b"deploy anyway\n")
        assert rc == 0, out[-3000:]
        doc = state.last_plan(serve) or {}
        prefixes = harness.blob_prefixes(doc)
        q = next(r["request"] for r in doc["requests"] if r["kind"] == "model-dir")
        run_prefix, s3 = train.output_prefix(dep, job), t2.admin.client("s3")
        names = sorted(n for n, _ in q["RunFiles"])
        assert q["Run"] == run_prefix and names == _keys(s3, q["Bucket"], run_prefix), q
        assert {"eval.json", "golden.jsonl", "threshold.json", "adapter/adapter_config.json"} <= set(names), names
        assert _keys(s3, q["Bucket"], f"{q['Prefix']}{model_dir.RUN}/") == names  # the finish copied each one
        body = s3.get_object(Bucket=q["Bucket"], Key=f"{run_prefix}golden.jsonl")["Body"].read()
        golden = [json.loads(x) for x in body.decode().splitlines() if x.strip()]
        user = UserConfig.load()

        def call(req: dict) -> dict:
            reply = SageMakerCaller.connect(serve, user=user, region=harness.REGION, account=harness.ACCOUNT).call(
                InvokeRequest(json.dumps(req).encode(), route="/predict")
            )
            return json.loads(reply.body)

        # compare_golden reads each model's labels: the fixture keeps one list a row, both models' (labels_of(val))
        rows = [{**g, **{k: {**g[k], "labels": g["labels"]} for k in ("base", "tuned")}} for g in golden]
        replay = ft.compare_golden(rows, call)
        harness.measured(
            "train-lora-replay",
            **{k: replay[k] for k in ("rows", "requests", "max_abs_score_delta")},
            borderline=len(replay["borderline"]),
        )
        assert golden and replay["passed"], replay
        assert t2.cli("down", "--dir", str(s)).returncode == 3
        rc, out = t2.on_pty("approve", "-d", serve, "--command", "down")
        assert rc == 0, out[-2000:]
        served = json.loads(state.receipt_path(serve).read_text(encoding="utf-8"))
        assert t2.cli("down", "--purge", "--dir", str(d)).returncode == 3
        rc, out = t2.on_pty("approve", "-d", dep, "--command", "down")
        assert rc == 0, out[-2000:]
        rec = json.loads(state.receipt_path(dep).read_text(encoding="utf-8"))
        assert served["leftovers"] == [] and rec["leftovers"] == [], (served, rec)
        harness.measured("train-lora-down", **harness.down_record(dep, rec))
        assert t2.standing(serve, harness.gone_prefixes(harness.ledger_prefixes(serve), served)) == []
        assert t2.standing(dep, harness.gone_prefixes((*harness.ledger_prefixes(dep), f"runs/{dep}/"), rec)) == []
    finally:
        left = [t2.reap(dep, (f"runs/{dep}/",)), *(t2.reap(x) for x in (serve, emb) if x is not None)]
        if serve is not None:
            assert t2.model_dir_left(serve, prefixes) == []  # review E-14: gone, or another live lease holds it
        assert left == [[] for _ in left], left
