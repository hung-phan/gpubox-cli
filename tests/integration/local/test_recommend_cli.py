"""`gpubox recommend` as the CLI runs it (T0, $0): offline, no credentials, no AWS call. A blank app has no model, so
there is no Hub read either (the Hub path is tests/integration/hub/test_recommend_hub.py)."""

import json

from typer.testing import CliRunner

from gpubox import bench, instances, state
from gpubox.card.cost import WAKE_S
from gpubox.cli import app
from gpubox.config import APP_FILE, load_app
from gpubox.events import validate_doc
from gpubox.ledger import Ledger
from gpubox.targets.sagemaker.lifecycle import IDLE_TAIL_CPU
from tests.harness.helpers import deployed
from tests.integration.local.test_init_image import URI

runner = CliRunner()


def run(home, *args):
    return runner.invoke(app, list(args), env={"HOME": str(home)})


def blank(home, tmp_path):
    r = run(home, "init", "--blank", "--dir", str(tmp_path / "my-app"), "--json")
    assert r.exit_code == 0, r.stderr
    return tmp_path / "my-app"


def test_recommend_json_validates_and_labels_every_number(gpubox_home, tmp_path):
    d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "recommend", "--dir", str(d), "--json")
    assert r.exit_code == 0, r.stderr
    doc = json.loads(r.stdout)
    validate_doc("recommend", doc)
    assert doc["goal"] == "balanced" and 3 <= len(doc["rows"]) <= 4
    assert {x["instance_type"] for x in doc["rows"]} <= set(instances.picks("cpu")) | set(instances.picks("gpu"))
    first = doc["rows"][0]
    assert first["instance_type"] == "ml.c6i.xlarge"
    assert (first["fit_evidence"], first["quota"]) == ("unknown", "unknown")  # no model to size, no credentials
    assert first["start_evidence"] == "estimate"  # a blank app runs its own code: M0 (b) timed TEI
    assert doc["rows"][1]["preset"] == "warm" and doc["rows"][1]["first_200_s"] is None


def test_recommend_text_has_a_header_and_a_line_per_row_with_its_labels(gpubox_home, tmp_path):
    d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "recommend", "--dir", str(d))
    assert r.exit_code == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0].startswith("my-app-") and "goal balanced: prices are static us-east-1 rate" in lines[0]
    rows = [x for x in lines if x.startswith("ml.")]
    assert 3 <= len(rows) <= 4
    assert "[AWS-published]" in rows[0] and "[fit unknown, quota unknown]" in rows[0]
    assert "  scale to zero  " in rows[0]
    assert f"first reply ~{WAKE_S['cpu']} s after a cold start [estimate: " in rows[0]
    warm = next(x for x in rows if "  kept warm  " in x)
    assert "no cold start; idle $0.204/h [AWS-published], ~$148.92/month [estimate] (" in warm
    tail_min = round(IDLE_TAIL_CPU["to_zero_instances_s"] / 60)  # as recommend.DEMO_IDLE renders it
    assert (
        f"idle $0.0/h [estimate] ($0 once billing stops, about {tail_min} min after the last call "
        "(the idle tail)" in rows[0]
    )
    assert "M0" not in r.stdout  # trial 2: no internal milestone in user-facing text
    tie = next(x for x in rows if x.startswith("ml.c5.xlarge  "))  # $0.204/h, as the pick
    assert "$0.204/h [AWS-published] (same price as ml.c6i.xlarge)" in tie and "same price" not in rows[0]
    assert "ml.p4d.24xlarge" not in r.stdout


def test_recommend_of_an_own_image_says_why_it_ranks_nothing(gpubox_home, tmp_path):
    d = tmp_path / "srv"
    assert run(gpubox_home, "init", "--image", URI, "--dir", str(d), "--json").exit_code == 0
    doc = json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)
    validate_doc("recommend", doc)
    assert doc["rows"] == [] and doc["note"].startswith("your own image")
    text = run(gpubox_home, "recommend", "--dir", str(d))
    assert text.exit_code == 0 and text.stdout.strip().startswith("your own image")


def test_recommend_of_an_eks_app_ranks_no_types_and_benchmarks_only_what_is_deployed(gpubox_home, tmp_path):
    """EKS (plan 2026-11-01 Task 2): no rows, since the node pool picks the node; a benchmark needs a deployment (the
    k3d tier runs one: tests/integration/k3d/test_k3d_benchmark.py)."""
    d = tmp_path / "e"
    args = ["init", "--blank", "--dir", str(d), "--on", "eks", "--context", "my-cluster", "-n", "ml-apps", "--json"]
    assert run(gpubox_home, *args).exit_code == 0
    doc = json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)
    validate_doc("recommend", doc)
    assert doc["rows"] == [] and "node pool" in doc["note"] and "benchmark" not in doc
    r = run(gpubox_home, "recommend", "--dir", str(d), "--benchmark", "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "not-deployed", r.stdout


def test_recommend_in_a_dir_with_no_app_names_the_missing_deployment(gpubox_home, tmp_path):
    r = run(gpubox_home, "recommend", "--dir", str(tmp_path), "--json")
    assert r.exit_code == 2
    assert "no deployments yet" in r.stderr + r.stdout


def test_recommend_prices_a_region_with_no_shipped_rates_from_the_reference_one(gpubox_home, tmp_path):
    """It used to refuse `rates-unknown` here and send the reader to `gpubox plan`, which needs the credentials and
    the account stack this command exists to work without: a loop for everyone outside us-east-1 and us-west-2
    (cold-start trial, 2026-11-19). Now the rows come from the reference region, and the note and each row's
    `price_source` say so. A region AWS does not have is still refused."""
    d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "recommend", "--dir", str(d), "--region", "eu-west-1", "--json")
    assert r.exit_code == 0, r.stdout
    doc = json.loads(r.stdout)
    validate_doc("recommend", doc)
    assert doc["rows"] and all(row["usd_per_hour"] > 0 for row in doc["rows"]), doc
    assert "no eu-west-1 rates" in doc["note"] and "us-east-1" in doc["note"]
    assert all("us-east-1" in row["price_source"] for row in doc["rows"])
    r = run(gpubox_home, "recommend", "--dir", str(d), "--region", "mars-north-1", "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "region-unsupported", r.stdout


COST = {
    "instance_type": "ml.c6i.xlarge",
    "max_s": 435,
    "usd_up_to": 0.13,  # the bound carries the idle tail the run leaves (IDLE_TAIL_CPU, 30 min)
    "cost_evidence": "estimate",
    "cost_basis": f"$0.204/h x (at most 435 s of load + the {IDLE_TAIL_CPU['to_zero_instances_s']} s idle tail its "
    "calls restart); instance time only, not SageMaker's per-GB data processing",
}
COST_LINE = (
    "benchmark: gpubox recommend --benchmark files a plan to measure what is deployed (ml.c6i.xlarge) while it "
    f"serves, for at most 435 s of load; it can cost up to about ${COST['usd_up_to']} [estimate: {COST['cost_basis']}]"
)
STEP = {
    "concurrency": 1,
    "calls": 300,
    "ok": 300,
    "failed": {},
    "seconds": 15.1,
    "rps": 19.87,
    "p50_ms": 48,
    "p95_ms": 61,
}


def deployed_blank(home, tmp_path):
    """A blank app with what a finished deploy leaves on disk (tests.harness.helpers.deployed: ml.c6i.xlarge, $0.204/h)."""
    d = blank(home, tmp_path)
    dep = load_app(d / APP_FILE).deployment
    deployed(dep)
    return dep, d


def filed(dep: str) -> list:
    pdir = state.pending_dir(dep)
    return sorted(pdir.iterdir()) if pdir.exists() else []


def test_recommend_of_a_deployed_app_says_first_what_a_benchmark_can_cost(gpubox_home, tmp_path):
    dep, d = deployed_blank(gpubox_home, tmp_path)
    doc = json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)
    validate_doc("recommend", doc)
    assert doc["benchmark"] == COST  # no AWS call: the offline tier has no credentials
    assert COST_LINE in run(gpubox_home, "recommend", "--dir", str(d)).stdout.splitlines()
    state.update_deployment(dep, state="deleted")  # gpubox down took it
    assert "benchmark" not in json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)


def test_a_benchmark_of_an_app_never_deployed_is_refused_with_no_aws_call(gpubox_home, tmp_path):
    d = blank(gpubox_home, tmp_path)
    assert "benchmark" not in json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)
    r = run(gpubox_home, "recommend", "--dir", str(d), "--benchmark", "--json")
    err = json.loads(r.stdout)["error"]
    assert r.exit_code == 10 and err["code"] == "not-deployed" and "gpubox deploy" in err["fix"]


def test_a_benchmark_reads_the_state_before_it_files_anything(gpubox_home, tmp_path):
    """Review focus 9: --profile is refused as on every gated command (exit 2, before any read); then the state is
    read before the gate files a plan (R7). Offline that read stops at no-credentials, and nothing is filed."""
    dep, d = deployed_blank(gpubox_home, tmp_path)
    assert run(gpubox_home, "recommend", "--dir", str(d), "--benchmark", "--profile", "other").exit_code == 2
    r = run(gpubox_home, "recommend", "--dir", str(d), "--benchmark", "--json")
    assert r.exit_code == 10 and json.loads(r.stdout)["error"]["code"] == "no-credentials", r.stdout
    assert filed(dep) == []


def test_a_benchmark_files_nothing_when_plain_recommend_would_refuse(gpubox_home, tmp_path):
    """R7: the filing's checks run after plain recommend's own, so none refuses after a paid run. A model that
    recommend cannot read (a gated or missing repo, the Hub down; offline, the Hub is unreachable) refuses
    --benchmark with recommend's own error, before anything is filed."""
    dep, d = deployed_blank(gpubox_home, tmp_path)
    toml = d / APP_FILE
    toml.write_text(toml.read_text().replace('model = ""', 'model = "no-such-org/no-such-model"'))
    plain = json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)["error"]["code"]
    r = run(gpubox_home, "recommend", "--dir", str(d), "--benchmark", "--json")
    assert r.exit_code != 0 and json.loads(r.stdout)["error"]["code"] == plain != "no-credentials", r.stdout
    assert filed(dep) == []


def test_recommend_shows_the_last_run_until_what_is_deployed_changes(gpubox_home, tmp_path):
    """R9, review focus 8: the run the approval saved (bench.save, as bench.run writes it) shows under the bound,
    labelled measured with when it ran, until another type, engine or copies' bounds is deployed: then the bound
    alone."""
    dep, d = deployed_blank(gpubox_home, tmp_path)
    ran = {
        "at": "2026-10-19T12:00:00.000Z",
        "engine": "ray",
        "copies": 1,
        "evidence": "measured",
        "basis": "closed loop",
        "steps": [STEP],
    }
    bench.save(dep, bench.as_deployed(dep), ran)
    doc = json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)
    validate_doc("recommend", doc)
    assert doc["benchmark"] == {**COST, **ran}
    assert run(gpubox_home, "recommend", "--dir", str(d)).stdout.splitlines()[-3:] == [
        COST_LINE,
        "measured on ml.c6i.xlarge as deployed (ray, 1 copy) at 2026-10-19T12:00:00.000Z [measured: closed loop]:",
        "  concurrency 1: 19.87 req/s, p50 48 ms, p95 61 ms (300 of 300 calls answered in 15.1 s)",
    ]
    Ledger(state.ledger_path(dep)).append("setting", key="max_copies", value=3)  # an idle verb or a redeploy since
    again = json.loads(run(gpubox_home, "recommend", "--dir", str(d), "--json").stdout)["benchmark"]
    # dropped, not shown stale; the bound follows max_copies 3 ($0.204/h, the tail plus a wake per extra instance)
    # a GPU type's bound, which carries its own idle tail (30 min since 2026-11-23)
    assert "steps" not in again and again["usd_up_to"] == 0.45


def test_recommend_in_us_west_2_ranks_at_its_rates(gpubox_home, tmp_path):
    d = blank(gpubox_home, tmp_path)
    r = run(gpubox_home, "recommend", "--dir", str(d), "--region", "us-west-2")
    assert r.exit_code == 0, r.stderr
    assert "goal balanced: prices are static us-west-2 rate" in r.stdout.splitlines()[0]
