"""Merge re-review N1, N2 (controller: gpubox never evaluates a project-supplied jsonschema). Ruff's banned-api
(.ruff.toml) holds jsonschema to the files that validate against gpubox's own fixed schemas (events.py,
templates/playground.py, serve_runtime/validate.py) and `referencing` (the registry a project schema's $refs would
need) to those too; validate.py's registry is empty with no retrieval (test_schemas: a remote $ref is Unresolvable).
The runtime's SchemaStore takes no root (test_schemas) and its private state is ruff's SLF001; what no rule carries is
a write to validate.ROOT from another module, so this file still scans src for one."""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "gpubox"


def test_nothing_points_the_schema_store_at_another_folder():
    """A write to validate's ROOT (bootstrap.py's ROOT is an account-root ARN regex, its own module's) would point the
    store elsewhere."""
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                targets = [node.target]
            else:
                continue
            for t in targets:
                assert not (isinstance(t, ast.Attribute) and t.attr == "ROOT"), rel
                if isinstance(t, ast.Name) and t.id == "ROOT" and rel.startswith("serve_runtime/"):
                    assert rel == "serve_runtime/validate.py", rel


def test_check_body_takes_no_schema():
    import inspect

    from gpubox.invoke.request import check_body

    assert list(inspect.signature(check_body).parameters) == ["body"]
