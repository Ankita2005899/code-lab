"""FastAPI application entry point for the Sandboxed Code Lab + Live Diff Grader."""

from __future__ import annotations

from contextlib import asynccontextmanager
from itertools import combinations
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.diff_checker import FACULTY_REVIEW_NOTE, compare_submissions
from backend.grader import ProblemDefinition, load_problem
from backend.queue_worker import QueueWorker, SubmissionJob, SubmissionRecord

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
PROBLEMS_DIR = BASE_DIR / "tests"


class SubmissionCreateRequest(BaseModel):
    """Request payload for submitting Python code for grading."""

    problem_id: str = Field(..., min_length=1)
    source_code: str = Field(..., min_length=1)
    student_id: str = Field(default="anonymous", min_length=1)
    reference_code: str | None = None


def _discover_problems(problems_dir: Path) -> list[ProblemDefinition]:
    """Load all valid problem JSON definitions from the problems directory."""
    if not problems_dir.exists():
        return []
    problems: list[ProblemDefinition] = []
    for json_file in sorted(problems_dir.glob("*.json")):
        try:
            problems.append(load_problem(json_file))
        except Exception:
            continue
    return problems


def _sanitize_problem_for_client(problem: ProblemDefinition) -> dict[str, Any]:
    """Return problem metadata and visible sample test cases without leaking hidden cases."""
    visible_cases = [case.model_dump() for case in problem.test_cases if not case.hidden]
    hidden_count = sum(1 for case in problem.test_cases if case.hidden)
    return {
        "id": problem.id,
        "title": problem.title,
        "description": problem.description,
        "starter_code": problem.starter_code,
        "time_limit_seconds": problem.time_limit_seconds,
        "memory_limit_mb": problem.memory_limit_mb,
        "sample_cases": visible_cases,
        "total_test_cases": len(problem.test_cases),
        "hidden_test_cases": hidden_count,
    }


def _compute_top_similarity_pairs(
    records: list[SubmissionRecord],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Compute top AST/token similarity pairs across completed submissions per problem."""
    completed = [r for r in records if r.status == "completed" and r.source_code.strip()]
    pairs: list[dict[str, Any]] = []

    for rec_a, rec_b in combinations(completed, 2):
        if rec_a.problem_id != rec_b.problem_id:
            continue
        if rec_a.student_id == rec_b.student_id and rec_a.student_id != "anonymous":
            continue
        report = compare_submissions(
            code_a=rec_a.source_code,
            code_b=rec_b.source_code,
            label_a=f"{rec_a.student_id}:{rec_a.submission_id}",
            label_b=f"{rec_b.student_id}:{rec_b.submission_id}",
        )
        pairs.append(
            {
                "problem_id": rec_a.problem_id,
                "submission_a": rec_a.submission_id,
                "student_a": rec_a.student_id,
                "submission_b": rec_b.submission_id,
                "student_b": rec_b.student_id,
                "similarity_score": report.similarity_score,
                "similarity_percent": report.similarity_percent,
                "flagged": report.flagged,
                "analysis_mode": report.analysis_mode,
                "unified_diff": report.unified_diff,
                "block_summary": [block.model_dump() for block in report.block_summary],
                "review_note": report.review_note,
            }
        )

    pairs.sort(key=lambda item: item["similarity_score"], reverse=True)
    return pairs[:top_k]


def create_app(
    worker: QueueWorker | None = None,
    problems_dir: Path = PROBLEMS_DIR,
    frontend_dir: Path = FRONTEND_DIR,
    start_worker: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_worker = worker or QueueWorker(problems_dir=problems_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_worker:
            active_worker.start_background()
        try:
            yield
        finally:
            if start_worker:
                active_worker.stop()

    application = FastAPI(
        title="Sandboxed Code Lab + Live Diff Grader",
        description="Offline-friendly Python sandbox runner, queue worker, and live diff grader.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.worker = active_worker

    @application.get("/health")
    def health_check() -> dict[str, str]:
        """Return service and queue backend health status."""
        return {"status": "ok", "queue_backend": active_worker.backend_mode}

    @application.get("/problems")
    def list_problems() -> dict[str, list[dict[str, Any]]]:
        """List available coding problems with public sample cases."""
        problems = [_sanitize_problem_for_client(p) for p in _discover_problems(problems_dir)]
        return {"problems": problems}

    @application.post("/submissions", status_code=status.HTTP_202_ACCEPTED)
    def submit_code(payload: SubmissionCreateRequest) -> dict[str, Any]:
        """Enqueue a student submission for sandboxed grading and diff analysis."""
        known_problems = {p.id: p for p in _discover_problems(problems_dir)}
        problem = known_problems.get(payload.problem_id)
        if problem is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Problem '{payload.problem_id}' not found.",
            )

        job = SubmissionJob(
            student_id=payload.student_id.strip() or "anonymous",
            problem_id=problem.id,
            source_code=payload.source_code,
            reference_code=payload.reference_code,
            time_limit_seconds=problem.time_limit_seconds,
            memory_limit_mb=problem.memory_limit_mb,
            test_cases=problem.test_cases,
        )
        record = active_worker.enqueue(job)
        return {
            "submission_id": record.submission_id,
            "student_id": record.student_id,
            "problem_id": record.problem_id,
            "status": record.status,
            "created_at": record.created_at,
        }

    @application.get("/submissions/{submission_id}")
    def get_submission(submission_id: str) -> dict[str, Any]:
        """Return submission status, score, per-case outcomes, and public live diffs."""
        record = active_worker.get_result(submission_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Submission '{submission_id}' not found.",
            )

        grade_data = record.grade.model_dump() if record.grade else None
        return {
            "submission_id": record.submission_id,
            "student_id": record.student_id,
            "problem_id": record.problem_id,
            "status": record.status,
            "score": grade_data["score"] if grade_data else None,
            "passed": grade_data["passed"] if grade_data else None,
            "total": grade_data["total"] if grade_data else None,
            "cases": grade_data["cases"] if grade_data else [],
            "live_diffs": {k: v.model_dump() for k, v in record.live_diffs.items()},
            "error": record.error,
            "created_at": record.created_at,
            "completed_at": record.completed_at,
        }

    @application.get("/faculty/submissions")
    def list_faculty_submissions(
        limit: int = Query(default=50, ge=1, le=200),
        top_pairs: int = Query(default=10, ge=1, le=50),
    ) -> dict[str, Any]:
        """List recent submissions and top AST/token similarity pairs for faculty review."""
        records = active_worker.list_results(limit=limit)
        summaries = [
            {
                "submission_id": rec.submission_id,
                "student_id": rec.student_id,
                "problem_id": rec.problem_id,
                "status": rec.status,
                "score": rec.grade.score if rec.grade else None,
                "passed": rec.grade.passed if rec.grade else None,
                "total": rec.grade.total if rec.grade else None,
                "source_code": rec.source_code,
                "created_at": rec.created_at,
                "completed_at": rec.completed_at,
                "error": rec.error,
            }
            for rec in records
        ]
        pairs = _compute_top_similarity_pairs(records, top_k=top_pairs)
        return {
            "submissions": summaries,
            "top_similarity_pairs": pairs,
            "review_note": FACULTY_REVIEW_NOTE,
        }

    if frontend_dir.exists():
        @application.get("/teacher")
        def serve_teacher_ui() -> FileResponse:
            """Serve the teacher/faculty grader console."""
            return FileResponse(frontend_dir / "teacher.html")

        application.mount(
            "/",
            StaticFiles(directory=str(frontend_dir), html=True),
            name="frontend",
        )

    return application


app = create_app()
