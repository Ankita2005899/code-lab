"""Live output and code diff utilities using Python's standard difflib."""

import difflib

from pydantic import BaseModel, Field


class DiffResult(BaseModel):
    """Structured diff comparison between expected and actual outputs."""

    is_exact_match: bool
    unified_diff: list[str] = Field(default_factory=list)


def compute_diff(expected: str, actual: str, label_expected: str = "expected", label_actual: str = "actual") -> DiffResult:
    """Compute a line-by-line unified diff between expected and actual text."""
    expected_lines = expected.splitlines(keepends=True)
    actual_lines = actual.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            expected_lines,
            actual_lines,
            fromfile=label_expected,
            tofile=label_actual,
        )
    )
    return DiffResult(
        is_exact_match=(expected == actual),
        unified_diff=diff_lines,
    )
