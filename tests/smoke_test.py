"""Quick standalone offline smoke test covering normal pass, TLE, RE, and AST similarity."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.diff_checker import FACULTY_REVIEW_NOTE, compare_submissions
from backend.grader import Grader, load_problem
from backend.sandbox_runner import SandboxRunner

SAMPLE_PROBLEM_PATH = Path(__file__).resolve().parent / "sample_problem.json"


def _docker_mock(side_effect):
    def _wrapped(cmd, *args, **kwargs):
        if len(cmd) >= 2 and cmd[1] == "rm":
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return side_effect(cmd, *args, **kwargs)

    return _wrapped


def run_smoke_suite() -> None:
    """Execute the 4 core smoke checks (pass, TLE, RE, AST similarity) offline."""
    problem = load_problem(SAMPLE_PROBLEM_PATH)

    # 1. Normal Pass (AC)
    def ok_run(cmd, input="", **kwargs):
        a, b = map(int, input.split())
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=f"{a + b}\n", stderr="")

    with patch("backend.sandbox_runner.subprocess.run", side_effect=_docker_mock(ok_run)):
        pass_report = Grader(runner=SandboxRunner()).grade_problem(
            problem,
            "a, b = map(int, input().split())\nprint(a + b)\n",
        )
    assert pass_report.verdict == "AC"
    assert pass_report.passed == 4 and pass_report.total == 4
    assert pass_report.score == 100.0
    print("[PASS] 1. Normal pass (AC, 4/4, 100.0%)")

    # 2. Infinite Loop / Timeout (TLE)
    def tle_run(cmd, *args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=2.0, output="", stderr="")

    with patch("backend.sandbox_runner.subprocess.run", side_effect=_docker_mock(tle_run)):
        tle_report = Grader(runner=SandboxRunner(timeout_seconds=2.0)).grade_problem(
            problem,
            "while True:\n    pass\n",
        )
    assert tle_report.verdict == "TLE"
    assert tle_report.passed == 0
    assert tle_report.cases[0].status == "tle"
    print("[PASS] 2. Infinite loop / timeout handling (TLE)")

    # 3. Runtime Error (RE)
    def re_run(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout="",
            stderr="Traceback (most recent call last):\nZeroDivisionError: division by zero\n",
        )

    with patch("backend.sandbox_runner.subprocess.run", side_effect=_docker_mock(re_run)):
        re_report = Grader(runner=SandboxRunner()).grade_problem(problem, "print(1 / 0)\n")
    assert re_report.verdict == "RE"
    assert re_report.passed == 0
    assert re_report.cases[0].status == "re"
    assert "ZeroDivisionError" in (re_report.cases[0].stderr or "")
    print("[PASS] 3. Runtime error handling (RE)")

    # 4. AST Structural Similarity Scoring
    sub_a = '"""Doc."""\ndef solve(x, y):\n    total = x + y\n    return total\n'
    sub_b = "def add_nums(first, second):\n    ans = first + second\n    return ans\n"
    sub_diff = "for i in range(5):\n    print(i * 2)\n"

    dup = compare_submissions(sub_a, sub_b)
    distinct = compare_submissions(sub_a, sub_diff)
    assert dup.analysis_mode == "ast" and dup.similarity_score == 1.0 and dup.flagged is True
    assert dup.review_note == FACULTY_REVIEW_NOTE
    assert distinct.similarity_score < 0.7 and distinct.flagged is False
    print(f"[PASS] 4. AST similarity (duplicate={dup.similarity_percent}%, distinct={distinct.similarity_percent}%)")


if __name__ == "__main__":
    run_smoke_suite()
    print("ALL 4 SMOKE CHECKS PASSED.")
