"""Fast offline pytest smoke tests for sandbox runner, grader, AST diff, and queue worker."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

from backend.diff_checker import FACULTY_REVIEW_NOTE, compare_submissions
from backend.grader import Grader, load_problem
from backend.queue_worker import QueueWorker, SubmissionJob
from backend.sandbox_runner import SandboxResult, SandboxRunner

SAMPLE_PROBLEM_PATH = Path(__file__).resolve().parent / "sample_problem.json"


def _make_docker_mock(side_effect_fn):
    """Wrap subprocess.run so docker rm -f cleanup succeeds while docker run is mocked."""

    def _mock_subprocess_run(cmd, *args, **kwargs):
        if len(cmd) >= 2 and cmd[1] == "rm":
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return side_effect_fn(cmd, *args, **kwargs)

    return _mock_subprocess_run


def test_grader_normal_pass() -> None:
    """Verify all 4 test cases pass when mocked Docker returns expected outputs."""
    problem = load_problem(SAMPLE_PROBLEM_PATH)
    captured_cmds: list[list[str]] = []

    def fake_run(cmd, input="", **kwargs):
        captured_cmds.append(cmd)
        a, b = map(int, input.split())
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=f"{a + b}\n",
            stderr="",
        )

    runner = SandboxRunner(timeout_seconds=problem.time_limit_seconds, memory_limit_mb=problem.memory_limit_mb)
    grader = Grader(runner=runner)

    with patch("backend.sandbox_runner.subprocess.run", side_effect=_make_docker_mock(fake_run)):
        report = grader.grade_problem(problem, "a, b = map(int, input().split())\nprint(a + b)\n")

    assert report.total == 4
    assert report.passed == 4
    assert report.score == 100.0
    assert all(case.passed and case.status == "ok" for case in report.cases)
    assert len(captured_cmds) == 4
    assert "--network=none" in captured_cmds[0]
    assert "--rm" in captured_cmds[0]
    assert "--read-only" in captured_cmds[0]


def test_grader_wrong_answer_and_hidden_redaction() -> None:
    """Verify wrong answers fail cleanly and hidden expected outputs are never leaked."""
    problem = load_problem(SAMPLE_PROBLEM_PATH)

    def fake_wrong_answer(cmd, input="", **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="999999\n", stderr="")

    grader = Grader(runner=SandboxRunner())

    with patch("backend.sandbox_runner.subprocess.run", side_effect=_make_docker_mock(fake_wrong_answer)):
        report = grader.grade_problem(problem, "print(999999)\n")

    assert report.total == 4
    assert report.passed == 0
    assert report.score == 0.0

    public_cases = [c for c in report.cases if not c.hidden]
    hidden_cases = [c for c in report.cases if c.hidden]
    assert len(public_cases) == 3
    assert len(hidden_cases) == 1
    assert public_cases[0].expected_stdout == "5\n"
    assert public_cases[0].actual_stdout == "999999\n"

    hidden = hidden_cases[0]
    assert hidden.passed is False
    assert hidden.expected_stdout is None
    assert hidden.actual_stdout is None
    assert hidden.stderr is None


def test_sandbox_timeout_handling() -> None:
    """Verify infinite loops trigger TLE, force container cleanup, and clear stderr."""
    cleanup_calls: list[list[str]] = []

    def fake_subprocess(cmd, *args, **kwargs):
        if len(cmd) >= 2 and cmd[1] == "rm":
            cleanup_calls.append(cmd)
            return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=2.0, output="", stderr="")

    runner = SandboxRunner(timeout_seconds=2.0)
    with patch("backend.sandbox_runner.subprocess.run", side_effect=fake_subprocess):
        result = runner.run("while True:\n    pass\n")

    assert result.status == "tle"
    assert "Time Limit Exceeded" in result.stderr
    assert len(cleanup_calls) == 1
    assert cleanup_calls[0][:3] == ["docker", "rm", "-f"]


def test_sandbox_mle_and_input_limits() -> None:
    """Verify OOM exit code 137 maps to MLE and oversized input is rejected early."""
    runner = SandboxRunner(memory_limit_mb=128, max_source_bytes=32, max_stdin_bytes=16)

    oversized = runner.run("x = 1\n" * 20)
    assert oversized.status == "re"
    assert "Input Limit Exceeded" in oversized.stderr

    def fake_oom(cmd, *args, **kwargs):
        return subprocess.CompletedProcess(args=cmd, returncode=137, stdout="", stderr="")

    with patch("backend.sandbox_runner.subprocess.run", side_effect=_make_docker_mock(fake_oom)):
        oom_result = runner.run("a = [0] * 10**8\n")

    assert oom_result.status == "mle"
    assert "Memory Limit Exceeded" in oom_result.stderr


def test_ast_similarity_scoring() -> None:
    """Verify AST normalization flags renamed duplicates and differentiates distinct logic."""
    code_a = '''"""Student A solution."""
def compute_sum(first_num, second_num):
    """Add two integers."""
    total_val = first_num + second_num
    return total_val
'''
    code_b = """def add_two(x, y):
    ans = x + y
    return ans
"""
    different_code = """for idx in range(5):
    if idx % 2 == 0:
        print(idx)
"""

    high_report = compare_submissions(code_a, code_b)
    assert high_report.analysis_mode == "ast"
    assert high_report.similarity_score == 1.0
    assert high_report.similarity_percent == 100.0
    assert high_report.flagged is True
    assert high_report.review_note == FACULTY_REVIEW_NOTE

    low_report = compare_submissions(code_a, different_code)
    assert low_report.analysis_mode == "ast"
    assert low_report.similarity_score < 0.7
    assert low_report.flagged is False
    assert len(low_report.block_summary) > 0

    syntax_fallback = compare_submissions("def broken(:\n", "def broken(:\n")
    assert syntax_fallback.analysis_mode == "token_fallback"


def test_queue_worker_memory_fallback() -> None:
    """Verify QueueWorker grades and stores results keyed by submission_id offline."""

    class StubRunner:
        def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
            a, b = map(int, stdin_data.split())
            return SandboxResult(status="ok", stdout=f"{a + b}\n", stderr="", duration_ms=4.2)

    worker = QueueWorker(runner=StubRunner(), force_memory=True)
    assert worker.backend_mode == "memory"

    job = SubmissionJob(
        submission_id="smoke-001",
        student_id="alice",
        problem_id="sum-two-numbers",
        source_code="a, b = map(int, input().split())\nprint(a + b)\n",
        reference_code="x, y = map(int, input().split())\nprint(x + y)\n",
    )
    queued = worker.enqueue(job)
    assert queued.status == "queued"

    processed = worker.process_next()
    assert processed is not None
    assert processed.status == "completed"

    stored = worker.get_result("smoke-001")
    assert stored is not None
    assert stored.grade is not None
    assert stored.grade.passed == 4
    assert stored.grade.score == 100.0
    assert stored.diff is not None
    assert stored.diff.similarity_score == 1.0
