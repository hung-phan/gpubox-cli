"""The targets' result views (targets.result_view, by the plan's target) and the log reader by target (views.log_reader)."""

import pytest

from gpubox import state, targets, views
from gpubox.config import TargetName
from gpubox.errors import GpuboxError
from gpubox.targets.eks import logs as eks_logs
from gpubox.targets.sagemaker import logs as sagemaker_logs

DEP = "my-app-0a1b2c"


def test_an_eks_training_run_prints_the_training_lines_and_the_eks_down():
    view = targets.result_view(TargetName.EKS_TRAINING)
    train = {"command": "train", "deployment": DEP, "target": "eks-training", "instance_type": "ml.g6.xlarge"}
    assert view.lines({**train, "spot": True, "max_usd": 3}) == [
        (
            f"{DEP}: training job started on ml.g6.xlarge (spot); it bills at most $3. Follow it: gpubox status -d {DEP}, "
            f"gpubox logs -d {DEP} --follow; gpubox stop -d {DEP} stops it."
        )
    ]
    stop = {"command": "stop", "deployment": DEP, "target": "eks-training", "job": "j", "status": None}
    assert view.lines(stop) == [f"{DEP}: stop done; its training job is gone and bills no more."]
    down = {"command": "down", "deployment": DEP, "target": "eks", "receipt": {"deleted": [1], "leftovers": []}}
    assert view.lines(down)[0].startswith(f"{DEP} is down: 1 removed, 0 left.")


def test_logs_with_no_lines_says_why_rather_than_printing_nothing():
    """Read by hand 2026-11-22: `gpubox logs -d <a deployment taken down>` printed nothing at all and exited 0, so
    there was no telling "no lines" from "the command did nothing". Its log groups had gone with the down, which is
    an answer gpubox holds."""
    assert views.no_lines_note("deleted").startswith("no log lines: its log groups went with gpubox down")
    assert "(it is stopped)" in views.no_lines_note("stopped")
    assert (
        views.no_lines_note("") == "no log lines: nothing was logged in that window; --since <time> reads further back"
    )


def test_status_of_a_deployment_taken_down_says_what_it_cost():
    """Read by hand 2026-11-22: `gpubox status -d <a downed deployment>` printed "<id>: deleted" and nothing else,
    though the whole receipt was already in --json and `down` had said the cost at the time. A day later the two
    things a person wants are what it cost and whether anything was left behind."""
    doc = {
        "deployment": DEP,
        "state": "deleted",
        "receipt": {"usd_upper_bound": 5.1626, "deleted": [1, 2, 3], "leftovers": []},
    }
    assert views.status_lines(doc)[0] == f"{DEP}: deleted. Cost: $5.1626 (upper bound), 3 removed, 0 left"
    priceless = {**doc, "receipt": {"deleted": [], "leftovers": [1]}}  # a receipt that could not price it
    assert views.status_lines(priceless)[0] == f"{DEP}: deleted. Cost: unknown, 0 removed, 1 left"
    assert views.status_lines({"deployment": DEP, "state": "deployed"})[0] == f"{DEP}: deployed"  # live: unchanged
    # gpubox ui has a cost field of its own, so its lines keep the counts and drop the money (no number twice)
    assert views.status_lines(doc, cost=False)[0] == f"{DEP}: deleted. 3 removed, 0 left"


def test_the_log_reader_is_the_targets_and_a_cluster_reads_as_sagemaker(gpubox_home):
    for target, read in (
        (TargetName.EKS, eks_logs.read),
        (TargetName.EKS_TRAINING, eks_logs.read),
        (TargetName.SAGEMAKER_TRAINING, sagemaker_logs.read),
        (TargetName.CLUSTER, sagemaker_logs.read),
    ):
        state.update_deployment(DEP, target=target)
        assert views.log_reader(DEP) is read
    state.update_deployment(DEP, target=TargetName.BEDROCK)
    with pytest.raises(GpuboxError) as e:  # before any read
        views.log_reader(DEP)
    assert e.value.code == "not-for-bedrock"
