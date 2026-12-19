"""Isolation test ensuring baseline/ does not import from new project packages."""

import ast
from pathlib import Path

FORBIDDEN_ROOTS = {"utils", "generation", "core", "retrieval", "ingestion"}


def test_baseline_has_no_imports_from_new_packages():
    baseline_dir = Path(__file__).resolve().parent.parent / "baseline"
    py_files = list(baseline_dir.glob("*.py"))
    assert py_files, "Expected Python files in baseline/"

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_ROOTS:
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_ROOTS:
                    violations.append(f"{path.name}: from {node.module} import ...")

    assert not violations, f"Forbidden imports found in baseline/: {violations}"
