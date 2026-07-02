"""Architecture constraints: cross-module import boundaries.

Rules enforced:
1. scoring/ must only import from evaluation/ through its public API
   (from analysis_v2.evaluation import X), not internal submodules
   (from analysis_v2.evaluation.fast_batch_evaluator import X).

IC duplication constraint is enforced by tests/test_evaluation/test_ic_source_of_truth.py.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCORING_DIR = PROJECT_ROOT / "analysis_v2" / "scoring"


def _find_py_files(root: pathlib.Path) -> list[pathlib.Path]:
    return sorted(root.rglob("*.py"))


def _relative_to_project(path: pathlib.Path) -> str:
    return str(path.relative_to(PROJECT_ROOT))


def _check_evaluation_internal_imports(tree: ast.Module, rel_name: str) -> list[str]:
    """Check for direct imports from evaluation/ internal submodules.

    Uses AST to only inspect actual import statements, not comments/docstrings.
    """
    issues: list[str] = []
    for node in ast.walk(tree):
        # from analysis_v2.evaluation.XXX import YYY
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.startswith("analysis_v2.evaluation."):
                # This imports from a submodule, bypassing __init__.py
                level = "" if node.level is None else "." * node.level
                names = ", ".join(a.name for a in node.names)
                issues.append(
                    f"  {rel_name}:{node.lineno}: "
                    f"'{level}{node.module}' imports {names}"
                )
    return issues


def test_scoring_uses_evaluation_public_api_only() -> None:
    """scoring/ must not import from evaluation/ internal submodules."""
    py_files = _find_py_files(SCORING_DIR)
    all_issues: list[str] = []

    for path in py_files:
        try:
            tree = ast.parse(path.read_text(), filename=str(path))
        except SyntaxError:
            pytest.fail(f"Syntax error in {_relative_to_project(path)}")

        rel = _relative_to_project(path)
        issues = _check_evaluation_internal_imports(tree, rel)
        all_issues.extend(issues)

    if all_issues:
        pytest.fail(
            "scoring/ imports from evaluation/ internal submodules.\n"
            "Use 'from analysis_v2.evaluation import X' instead:\n"
            + "\n".join(all_issues)
        )
