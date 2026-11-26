def test_every_create_and_delete_step_is_one_the_event_schema_names():
    """try 1 of make test-cluster: `nodepool` was emitted but not in the schema, so the apply died mid-create."""
    from gpubox.events import HYPERPOD_STEPS
    from gpubox.targets.cluster import steps

    full = {"hyperpod": [["ml.m5.xlarge", 1]], "gpu": True, "task_governance": True}
    named = {"stack", *steps.steps_of(full), *steps.delete_steps([("hyperpod-cluster", "x")])}
    assert named <= set(HYPERPOD_STEPS), named - set(HYPERPOD_STEPS)
