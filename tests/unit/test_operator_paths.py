"""Test 10.1-11: an apply's session is the approved plan's. connect_operator checks the binding itself, and an apply
takes only the OperatorAws it returns (pyrefly refuses connect's Aws there). Two AST scans stay, as no type can say
them: the operator session is stored nowhere but an apply's locals, and the stack's operator ARN is read only where the
role is assumed (aws.py) or reported (bootstrap status)."""

import ast
from pathlib import Path

import pytest

from gpubox.consent import Approval
from gpubox.errors import GpuboxError
from gpubox.targets.sagemaker.aws import connect_operator
from tests.harness.helpers import DEP, hashed, sample_doc

SRC = Path(__file__).resolve().parents[2] / "src" / "gpubox"


def _scan(match) -> set[tuple[str, str]]:
    """(file, enclosing Class.function) for every node of src/gpubox that `match` takes ("" at module level)."""
    found: set[tuple[str, str]] = set()

    def visit(node: ast.AST, rel: str, where: str) -> None:
        for child in ast.iter_child_nodes(node):
            if match(child):
                found.add((rel, where))
            here = where
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                here = f"{where}.{child.name}" if where else child.name
            visit(child, rel, here)

    for path in sorted(SRC.rglob("*.py")):
        visit(ast.parse(path.read_text(encoding="utf-8")), path.relative_to(SRC).as_posix(), "")
    return found


def _calls(name: str, *, attribute: bool = True):
    def match(n: ast.AST) -> bool:
        if not isinstance(n, ast.Call):
            return False
        f = n.func
        return (isinstance(f, ast.Name) and f.id == name) or (
            attribute and isinstance(f, ast.Attribute) and f.attr == name
        )

    return match


def test_connect_operator_refuses_another_plans_approval_and_an_edited_plan_before_any_call():
    """M1: whichever caller asks (approve_operator, fresh_session's re-assume, EKS S3 mode), the operator session is for the
    approved plan only: connect_operator checks the binding itself before it reads the user's config or calls AWS (no
    user here). An apply takes only its OperatorAws, so a read's or an invoke's session (connect's Aws) can't reach one:
    pyrefly holds that."""
    plan = hashed(sample_doc(deployment=DEP))
    with pytest.raises(GpuboxError, match="the approval is for another plan"):
        connect_operator(None, plan, Approval(DEP, "9" * 64, "fixture", "now"))
    with pytest.raises(GpuboxError, match="don't match its hash"):
        connect_operator(None, {**plan, "region": "us-west-2"}, Approval(DEP, plan["plan_hash"], "fixture", "now"))


def test_the_operator_session_never_outlives_its_apply():
    """R210 (design 3.5 item 4): the operator session lives in one apply's locals and is dropped at its end. Nothing
    in src/gpubox stores what connect_operator, approve_operator or _approved returns anywhere but a plain local name
    (no attribute, subscript, global or class field), and ui/server.py never reaches them (its Sessions hold invoke
    sessions: connect(write=True))."""
    gates = ("connect_operator", "approve_operator", "_approved")

    def gate_call(n: ast.AST) -> bool:
        return any(_calls(name)(n) for name in gates)

    def stored_elsewhere(n: ast.AST) -> bool:
        if not isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            return False
        value = n.value
        if not (isinstance(value, ast.Call) and gate_call(value)):
            return False
        targets = n.targets if isinstance(n, ast.Assign) else [n.target]
        return not all(isinstance(t, ast.Name) for t in targets)

    assert _scan(stored_elsewhere) == set()
    assert not _scan(lambda n: isinstance(n, (ast.Global, ast.Nonlocal)) and "aws" in n.names)
    ui = {where for rel, where in _scan(gate_call) if rel.startswith("ui/")}
    assert ui == set()


def test_the_operator_arn_is_read_only_where_it_is_assumed_or_reported():
    reads = _scan(lambda n: isinstance(n, ast.Attribute) and n.attr == "role_arn")
    assert reads == {
        ("targets/sagemaker/aws.py", "assume_read"),  # a read's, an invoke's and doctor's role check's
        ("targets/sagemaker/aws.py", "connect"),
        ("targets/sagemaker/aws.py", "connect_operator"),
        ("targets/sagemaker/bootstrap.py", "status_doc_for"),
    }, reads
