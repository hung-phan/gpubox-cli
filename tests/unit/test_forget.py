"""`gpubox forget` (cli/observe.forget, state.forget): the local record of a deployment that is already gone.

The human, 2026-11-18: "i feel like we pollute the .gpubox/index.json and deployment folder for project that we clean
up. can we somehow control them". Nothing pruned the index before, so every deployment a person ever made stayed
forever: a real home had 7 records (6 taken down, 1 never deployed) and 8 folders with nothing live.

The rule that matters is the refusal. A live deployment's record is how `down` finds what it made, so forgetting one
would orphan cloud resources that keep billing. Only `deleted` (what down leaves) and `initialized` (which never
reached a cloud resource) may go."""

from gpubox import state


def _row(dep: str, st: str) -> None:
    state.update_deployment(dep, state=st, target="sagemaker", app="a")


def test_only_a_deployment_that_is_already_gone_may_be_forgotten(gpubox_home):
    _row("gone-1", "deleted")
    _row("never-ran", "initialized")
    for st in ("deployed", "stopped", "scaled-to-zero", "creating", "failed", "down-incomplete", ""):
        _row("live", st)
        bad = state.forgettable("live", state.get_deployment("live") or {})
        assert bad is not None and bad.code == "forget-not-down", st
        # the fix names the order: down deletes what it made, then the record is free to go
        assert "gpubox down -d live" in bad.fix
    for ok in ("gone-1", "never-ran"):
        assert state.forgettable(ok, state.get_deployment(ok) or {}) is None


def test_forget_removes_the_record_and_its_folder_and_leaves_the_rest(gpubox_home):
    _row("gone-1", "deleted")
    _row("gone-2", "deleted")
    _row("live", "deployed")
    for dep in ("gone-1", "gone-2", "live"):
        state.dep_dir(dep).mkdir(parents=True, exist_ok=True)
        (state.dep_dir(dep) / "events.ndjson").write_text("{}\n")
    assert state.forget(["gone-1", "gone-2"]) == ["gone-1", "gone-2"]
    left = state.load_index()["deployments"]
    assert sorted(left) == ["live"]  # the live one is untouched, record and folder
    assert not state.dep_path("gone-1").exists() and not state.dep_path("gone-2").exists()
    assert (state.dep_path("live") / "events.ndjson").exists()


def test_forgetting_what_is_not_there_is_nothing_to_do(gpubox_home):
    assert state.forget(["never-existed"]) == []  # no record, no folder: nothing removed, no error
    _row("folder-only", "deleted")
    state.load_index()  # the record exists; now drop it the way an interrupted forget would
    state.update_index(lambda idx: idx["deployments"].pop("folder-only", None))
    state.dep_dir("folder-only").mkdir(parents=True, exist_ok=True)
    assert state.forget(["folder-only"]) == ["folder-only"]  # a folder with no record is still forgettable
    assert not state.dep_path("folder-only").exists()


def test_the_selection_takes_every_record_already_gone_and_no_other(gpubox_home):
    """What `gpubox forget` with no -d chooses. The CLI is a shell around this, so the choice is what gets tested."""
    _row("gone-1", "deleted")
    _row("never-ran", "initialized")
    _row("live", "deployed")
    _row("stopped-one", "stopped")  # stopped still has resources: a node group at 0, an endpoint config, a record
    assert state.to_forget(state.load_index()["deployments"]) == ["gone-1", "never-ran"]
    assert state.to_forget({}) == []


def test_a_folder_no_record_names_is_forgotten_too(gpubox_home):
    """Found on a real home 2026-11-18: seven records and EIGHT folders, so a record-driven sweep left one behind.
    No command can reach such a folder, `down` included, because every one finds a deployment through the index."""
    _row("has-a-record", "deleted")
    for dep in ("has-a-record", "folder-only-1", "folder-only-2"):
        state.dep_dir(dep).mkdir(parents=True, exist_ok=True)
    rows = state.load_index()["deployments"]
    assert state.orphan_dirs(rows) == ["folder-only-1", "folder-only-2"]  # the record's own folder is not an orphan
    assert state.forget(state.to_forget(rows) + state.orphan_dirs(rows)) == [
        "has-a-record",
        "folder-only-1",
        "folder-only-2",
    ]
    assert state.orphan_dirs({}) == [] and not list((state.root() / "deployments").iterdir())


def test_a_live_deployments_folder_is_never_an_orphan(gpubox_home):
    """The rule that protects billing: a deployed record keeps both its entry and its folder."""
    _row("live", "deployed")
    state.dep_dir("live").mkdir(parents=True, exist_ok=True)
    rows = state.load_index()["deployments"]
    assert state.orphan_dirs(rows) == [] and state.to_forget(rows) == []
