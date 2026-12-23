"""Automated test-case and sandbox-review grader for student code submissions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from backend.sandbox_runner import SandboxResult, SandboxRunner, StatusType

GradingMode = Literal["test_case", "sandbox_review"]
ExecutionMode = Literal["auto_grade", "sandbox_review"]


class TestCase(BaseModel):
    """Single stdin/stdout test case definition."""

    name: str
    stdin: str = ""
    expected_stdout: str = ""
    hidden: bool = False


class ProblemDefinition(BaseModel):
    """Problem specification loaded from a problem JSON file or created by faculty."""

    id: str
    title: str
    description: str = ""
    starter_code: str = ""
    grading_mode: GradingMode = "test_case"
    execution_mode: ExecutionMode = "auto_grade"
    manual_image_url: str | None = None
    reference_output_note: str = ""
    time_limit_seconds: float = 5.0
    memory_limit_mb: int = 128
    test_cases: list[TestCase] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_problem_content_and_mode(self) -> ProblemDefinition:
        has_text = bool(self.description.strip())
        has_image = bool(self.manual_image_url and self.manual_image_url.strip())
        if not has_text and not has_image:
            raise ValueError("Problem must include statement text and/or a manual image.")

        if self.grading_mode == "sandbox_review":
            self.execution_mode = "sandbox_review"
        elif self.execution_mode == "sandbox_review":
            self.grading_mode = "sandbox_review"

        return self


class TestCaseOutcome(BaseModel):
    """Grading result for an individual test case (redacts hidden case details)."""

    name: str
    hidden: bool = False
    passed: bool
    status: StatusType
    duration_ms: float = 0.0
    actual_stdout: str | None = None
    expected_stdout: str | None = None
    stderr: str | None = None


class GradeReport(BaseModel):
    """Aggregated grading report across all test cases or sandbox-review execution."""

    problem_id: str
    grading_mode: GradingMode = "test_case"
    execution_mode: ExecutionMode = "auto_grade"
    needs_faculty_review: bool = False
    passed: int = 0
    total: int = 0
    score: float | None = 0.0
    sandbox_output: SandboxResult | None = None
    cases: list[TestCaseOutcome] = Field(default_factory=list)


def normalize_output(text: str) -> str:
    """Normalize line endings and trailing whitespace for stdout comparison."""
    return text.replace("\r\n", "\n").rstrip()


def load_problem(problem_path: str | Path) -> ProblemDefinition:
    """Load and validate a problem JSON file from disk."""
    path = Path(problem_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return ProblemDefinition.model_validate(data)


class Grader:
    """Evaluates student submissions against problem test cases or sandbox-review mode."""

    def __init__(self, runner: SandboxRunner | None = None) -> None:
        self.runner = runner

    def _get_runner(self, timeout_seconds: float, memory_limit_mb: int) -> SandboxRunner:
        if self.runner is not None:
            return self.runner
        return SandboxRunner(
            timeout_seconds=timeout_seconds,
            memory_limit_mb=memory_limit_mb,
        )

    def grade(
        self,
        problem_id: str,
        source_code: str,
        test_cases: list[TestCase],
        timeout_seconds: float = 5.0,
        memory_limit_mb: int = 128,
    ) -> GradeReport:
        """Execute and auto-grade source_code against all test_cases."""
        runner = self._get_runner(timeout_seconds, memory_limit_mb)
        outcomes: list[TestCaseOutcome] = []
        passed_count = 0

        for case in test_cases:
            result: SandboxResult = runner.run(source_code=source_code, stdin_data=case.stdin)
            case_passed = (
                result.status == "ok"
                and normalize_output(result.stdout) == normalize_output(case.expected_stdout)
            )
            if case_passed:
                passed_count += 1

            # Never leak hidden expected outputs (or hidden case payloads) on failure/pass.
            if case.hidden:
                outcomes.append(
                    TestCaseOutcome(
                        name=case.name,
                        hidden=True,
                        passed=case_passed,
                        status=result.status,
                        duration_ms=result.duration_ms,
                        actual_stdout=None,
                        expected_stdout=None,
                        stderr=None,
                    )
                )
            else:
                outcomes.append(
                    TestCaseOutcome(
                        name=case.name,
                        hidden=False,
                        passed=case_passed,
                        status=result.status,
                        duration_ms=result.duration_ms,
                        actual_stdout=result.stdout,
                        expected_stdout=case.expected_stdout,
                        stderr=result.stderr,
                    )
                )

        total = len(test_cases)
        score = round((passed_count / total) * 100.0, 2) if total > 0 else 0.0

        return GradeReport(
            problem_id=problem_id,
            grading_mode="test_case",
            execution_mode="auto_grade",
            needs_faculty_review=False,
            passed=passed_count,
            total=total,
            score=score,
            cases=outcomes,
        )

    def grade_sandbox_review(
        self,
        problem: ProblemDefinition,
        source_code: str,
    ) -> GradeReport:
        """Run code once in the sandbox and flag the output for faculty review."""
        runner = self._get_runner(problem.time_limit_seconds, problem.memory_limit_mb)
        result: SandboxResult = runner.run(source_code=source_code, stdin_data="")
        ran_cleanly = result.status == "ok"

        outcome = TestCaseOutcome(
            name="sandbox_review_run",
            hidden=False,
            passed=ran_cleanly,
            status=result.status,
            duration_ms=result.duration_ms,
            actual_stdout=result.stdout,
            expected_stdout=problem.reference_output_note or None,
            stderr=result.stderr,
        )

        return GradeReport(
            problem_id=problem.id,
            grading_mode="sandbox_review",
            execution_mode="sandbox_review",
            needs_faculty_review=True,
            passed=1 if ran_cleanly else 0,
            total=1,
            score=None,
            sandbox_output=result,
            cases=[outcome],
        )

    def grade_problem(self, problem: ProblemDefinition, source_code: str) -> GradeReport:
        """Grade a submission using a validated ProblemDefinition."""
        if problem.grading_mode == "sandbox_review" or problem.execution_mode == "sandbox_review":
            return self.grade_sandbox_review(problem, source_code)

        return self.grade(
            problem_id=problem.id,
            source_code=source_code,
            test_cases=problem.test_cases,
            timeout_seconds=problem.time_limit_seconds,
            memory_limit_mb=problem.memory_limit_mb,
        )


def grade_submission(
    problem: ProblemDefinition | str | Path,
    source_code: str,
    runner: SandboxRunner | None = None,
) -> GradeReport:
    """Load problem if needed and grade source_code against all its test cases."""
    problem_def = problem if isinstance(problem, ProblemDefinition) else load_problem(problem)
    return Grader(runner=runner).grade_problem(problem_def, source_code)
