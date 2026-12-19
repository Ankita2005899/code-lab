"""Automated test-case grader for student code submissions."""

from pydantic import BaseModel, Field


class TestCase(BaseModel):
    """Single input/output test case definition."""

    name: str
    stdin: str = ""
    expected_stdout: str = ""
    hidden: bool = False


class TestCaseOutcome(BaseModel):
    """Grading result for an individual test case."""

    name: str
    passed: bool
    actual_stdout: str = ""
    expected_stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


class GradeReport(BaseModel):
    """Aggregated grading report across all test cases for a submission."""

    problem_id: str
    passed_count: int = 0
    total_count: int = 0
    score: float = 0.0
    outcomes: list[TestCaseOutcome] = Field(default_factory=list)


class Grader:
    """Evaluates student submissions against problem test cases."""

    def grade(self, problem_id: str, source_code: str, test_cases: list[TestCase]) -> GradeReport:
        """Execute and grade source_code against the given test_cases."""
        raise NotImplementedError("Grader evaluation logic will be implemented in a later step.")
