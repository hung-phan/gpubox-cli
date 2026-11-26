# Tests that read source as text (audit, 2026-11-09)

Human, 2026-11-09: "why would we test by search file like that? That is odd test to write". A read-only audit found
71 tests under tests/ that read Python or TS source as text (getsource, ast.parse, rglob + regex) to check the code.
Verdicts: REPLACE 51, DELETE 11, KEEP 9. Done already: the DescribeInstances one (row 9) went to one helper,
`spec.instance_pages`, and its grep test was deleted (branch no-fmt-skip).

## KEEP (repo-wide guards the human asked for, no structural fix)
- `test_no_account_info.py` (no account IDs, .env values or home paths in git).
- `test_no_model_specific_code.py` main checks (no model names in product code or skills).
- `test_no_token_in_product_code.py` (gpubox never stores or passes an HF token).
- `test_skill.py::test_every_code_and_key_the_pack_names_is_in_the_code` (until codes come from one registry).
- `test_sglang_adapter.py::test_the_adapter_parses_as_python_3_12` (a compile check).
- `test_t2_select.py` import-graph check (needs import-linter to replace).

## REPLACE, biggest first
1. Apply step order (test_idle_tail_hold.py x9, test_fill_node.py x3, test_smoke_arming, test_rolling_apply):
   a pure planner `hold_steps(plan, live) -> list[Action]` that apply runs. Unit test its output. About 20 tests.
2. `test_operator_paths.py` x6: `assume_read(name)` (no tags or policy) and `with operator_session(plan)` for the
   approved apply only.
3. Async bodies off the event loop (test_proxy_rules x3, test_serve_runtime x1): behaviour tests on the real local
   server.
4. Required parameters instead of greps: `Endpoint(engine=...)` required, `call_endpoint(wake=, copies=)`
   keyword-only required, and a TypedDict per phase detail (pyrefly checks keys).
5. Ruff and eslint rules instead of greps: `banned-api` for jsonschema entry points, no subprocess ignore in
   doctor.py, and frontend `no-eval` / `no-restricted-*`.
6. Harness: a collection hook adds aws_gpu and takes gpu.lock. `init_app()` retags. Click checks argv before
   spawn (test_t2_harness, test_t2_expectations).
7. Smaller: `bedrock.runtime_client(aws)`, `_admin` verbs as `Literal[...]`, stubs that export one tuple of class
   names, and an import-in-a-fresh-interpreter check for the runtime's imports.

## DELETE (trivial or enforced elsewhere)
- test_doctor's self-test of its own guard.
- test_unit_purity's AST marker check (real collection already checks it).
- test_invoke_classify's private-uvicorn import check.
- test_t2_harness's gpubox.toml write check (write_app is create-only).
- four single-T2 body checks in test_t2_expectations.
- test_explicit_wake's cost-note check.
- two file-list checks in test_no_model_specific_code.
