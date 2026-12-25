"""FastAPI application entry point for the Sandboxed Code Lab + Live Diff Grader."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default as email_default_policy
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError, field_validator

from backend.diff_checker import DEFAULT_SIMILARITY_THRESHOLD, FACULTY_REVIEW_NOTE, compare_submissions
from backend.exam_telemetry import (
    DEFAULT_EXAM_DURATION_SECONDS,
    ExamTelemetryStore,
    TelemetryEventType,
    compute_code_sha256,
)
from backend.grader import ExecutionMode, GradingMode, MatchMode, ProblemDefinition, TestCase, load_problem
from backend.persistence import SQLiteStore
from backend.queue_worker import QueueWorker, SubmissionJob, SubmissionRecord
from backend.sandbox_runner import MAX_SOURCE_BYTES, LanguageType

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = Path(os.getenv("CODE_LAB_FRONTEND_DIR", str(BASE_DIR / "frontend")))
PROBLEMS_DIR = Path(os.getenv("CODE_LAB_PROBLEMS_DIR", str(BASE_DIR / "tests")))
UPLOADS_DIR = Path(os.getenv("CODE_LAB_UPLOADS_DIR", str(BASE_DIR / "uploads")))
DATA_DIR = Path(os.getenv("CODE_LAB_DATA_DIR", str(BASE_DIR / "data")))
ARTIFACTS_DIR = Path(os.getenv("CODE_LAB_ARTIFACTS_DIR", str(BASE_DIR / "artifacts")))
DEFAULT_DB_PATH = DATA_DIR / "codelab.db"

SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB
ALLOWED_IMAGE_MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
ALLOWED_IMAGE_EXTENSIONS = frozenset(ALLOWED_IMAGE_MIME_TO_EXT.values()) | {".jpeg"}
ALLOWED_DOC_MIME_TO_EXT = {
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
}
ALLOWED_DOC_EXTENSIONS = frozenset({".pdf", ".txt", ".md"})
MAX_MANUAL_FILE_BYTES = MAX_IMAGE_BYTES


def _is_safe_path_within(base_dir: Path, candidate: Path, must_exist: bool = True) -> bool:
    """Ensure candidate resolves inside base_dir (prevents path traversal/symlinks)."""
    try:
        resolved_base = base_dir.resolve(strict=must_exist)
        resolved_candidate = candidate.resolve(strict=must_exist)
    except OSError:
        return False
    return resolved_candidate.is_relative_to(resolved_base)


def _slugify_problem_id(title: str) -> str:
    """Derive a safe problem identifier slug from a problem title."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return (slug[:48] or f"problem-{uuid.uuid4().hex[:6]}").strip("-")


def _matches_pdf_signature(data: bytes) -> bool:
    """Verify binary header matches PDF."""
    return data.startswith(b"%PDF-")


def _is_clean_text_document(data: bytes) -> bool:
    """Ensure uploaded .txt/.md document is valid UTF-8 without NUL bytes."""
    if b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False
    """Verify binary magic header matches PNG, JPEG, GIF, or WebP."""
def _matches_image_signature(data: bytes) -> bool:
    """Verify binary magic header matches PNG, JPEG, GIF, or WebP."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if data.startswith(b"\xff\xd8\xff"):
        return True
    if data.startswith((b"GIF87a", b"GIF89a")):
        return True
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return True
    return False


def _save_uploaded_manual_asset(
    upload: _UploadedImageData,
    problem_id: str,
    uploads_dir: Path,
) -> tuple[str, str, str]:
    """Validate and store a lab-manual image or document under uploads/.

    Returns (kind, url_path, original_filename) where kind is 'image' or 'document'.
    """
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    raw_name = Path(upload.filename or "").name
    ext = Path(raw_name).suffix.lower() if raw_name else ""
    payload = upload.data

    if not payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded lab-manual file is empty.",
        )
    if len(payload) > MAX_MANUAL_FILE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded file exceeds {MAX_MANUAL_FILE_BYTES // (1024 * 1024)} MB limit.",
        )

    is_image = content_type in ALLOWED_IMAGE_MIME_TO_EXT or (
        not content_type and ext in ALLOWED_IMAGE_EXTENSIONS
    )
    is_doc = content_type in ALLOWED_DOC_MIME_TO_EXT or ext in ALLOWED_DOC_EXTENSIONS

    if is_image and content_type in ALLOWED_IMAGE_MIME_TO_EXT:
        chosen_ext = ext if ext in ALLOWED_IMAGE_EXTENSIONS else ALLOWED_IMAGE_MIME_TO_EXT[content_type]
        if chosen_ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported image file extension. Allowed: .png, .jpg, .jpeg, .webp, .gif.",
            )
        if not _matches_image_signature(payload):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file contents do not match a valid PNG, JPEG, WebP, or GIF image.",
            )
        safe_ext = ".jpg" if chosen_ext == ".jpeg" else chosen_ext
        kind = "image"
    elif is_doc:
        chosen_ext = ext if ext in ALLOWED_DOC_EXTENSIONS else ALLOWED_DOC_MIME_TO_EXT.get(content_type, "")
        if chosen_ext not in ALLOWED_DOC_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported document format. Allowed: .pdf, .txt, .md.",
            )
        if chosen_ext == ".pdf" and not _matches_pdf_signature(payload):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDF does not have a valid %PDF- header.",
            )
        if chosen_ext in (".txt", ".md") and not _is_clean_text_document(payload):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded text/markdown document must be valid UTF-8.",
            )
        safe_ext = chosen_ext
        kind = "document"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Allowed images: PNG, JPEG, WebP, GIF; documents: PDF, TXT, MD.",
        )

    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_filename = f"{problem_id}_{uuid.uuid4().hex[:8]}{safe_ext}"
    dest_path = uploads_dir / safe_filename
    if not _is_safe_path_within(uploads_dir, dest_path, must_exist=False):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid upload path.")

    dest_path.write_bytes(payload)
    return kind, f"/uploads/{safe_filename}", raw_name or safe_filename


@dataclass
class _UploadedImageData:
    """Normalized representation of an uploaded image from multipart form data."""

    filename: str
    content_type: str
    data: bytes


def _parse_multipart_stdlib(content_type: str, body: bytes) -> tuple[dict[str, str], _UploadedImageData | None]:
    """Parse multipart/form-data using Python's stdlib email parser (offline fallback)."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    message = BytesParser(policy=email_default_policy).parsebytes(header_bytes + body)
    fields: dict[str, str] = {}
    uploaded: _UploadedImageData | None = None

    if not message.is_multipart():
        return fields, uploaded

    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        raw_payload = part.get_payload(decode=True) or b""
        if filename:
            uploaded = _UploadedImageData(
                filename=filename,
                content_type=part.get_content_type(),
                data=raw_payload,
            )
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = raw_payload.decode(charset, errors="replace")

    return fields, uploaded


def _save_uploaded_manual_image(
    upload: _UploadedImageData,
    problem_id: str,
    uploads_dir: Path,
) -> str:
    """Validate MIME type, extension, magic bytes, and size before saving under uploads/."""
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_IMAGE_MIME_TO_EXT:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported image MIME type. Allowed: PNG, JPEG, WebP, GIF.",
        )

    raw_name = Path(upload.filename or "").name
    ext = Path(raw_name).suffix.lower() if raw_name else ALLOWED_IMAGE_MIME_TO_EXT[content_type]
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported image file extension. Allowed: .png, .jpg, .jpeg, .webp, .gif.",
        )

    payload = upload.data
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(payload) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Uploaded image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.",
        )
    if not _matches_image_signature(payload):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file contents do not match a valid PNG, JPEG, WebP, or GIF image.",
        )

    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_ext = ".jpg" if ext == ".jpeg" else ext
    safe_filename = f"{problem_id}_{uuid.uuid4().hex[:8]}{safe_ext}"
    dest_path = uploads_dir / safe_filename
    if not _is_safe_path_within(uploads_dir, dest_path, must_exist=False):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid upload path.")

    dest_path.write_bytes(payload)
    return f"/uploads/{safe_filename}"


class SubmissionCreateRequest(BaseModel):
    """Request payload for submitting student code for grading with strict input bounds."""

    problem_id: str = Field(..., min_length=1, max_length=64)
    source_code: str = Field(..., min_length=1, max_length=MAX_SOURCE_BYTES)
    language: LanguageType = "python"
    student_id: str = Field(default="anonymous", min_length=1, max_length=64)
    reference_code: str | None = Field(default=None, max_length=MAX_SOURCE_BYTES)
    priority: int = Field(default=0, ge=0, le=10)
    max_retries: int = Field(default=2, ge=0, le=5)
    exam_session_id: str | None = Field(default=None, max_length=64)

    @field_validator("problem_id", "student_id")
    @classmethod
    def validate_safe_identifier(cls, value: str) -> str:
        cleaned = value.strip()
        if not SAFE_IDENTIFIER_RE.match(cleaned):
            raise ValueError("Identifier must match ^[A-Za-z0-9_-]{1,64}$ (no path separators).")
        return cleaned

    @field_validator("source_code")
    @classmethod
    def validate_source_code(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source_code must not be empty or whitespace-only.")
        if len(value.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ValueError(f"source_code exceeds {MAX_SOURCE_BYTES} byte limit.")
        return value

    @field_validator("reference_code")
    @classmethod
    def validate_reference_code(cls, value: str | None) -> str | None:
        if value is not None and len(value.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ValueError(f"reference_code exceeds {MAX_SOURCE_BYTES} byte limit.")
        return value


class ExamSessionStartRequest(BaseModel):
    """Request payload for starting or fetching a server-side exam timer session."""

    student_id: str = Field(default="anonymous", min_length=1, max_length=64)
    problem_id: str = Field(..., min_length=1, max_length=64)
    duration_seconds: int = Field(default=DEFAULT_EXAM_DURATION_SECONDS, ge=30, le=14_400)
    reset_if_expired: bool = False

    @field_validator("student_id", "problem_id")
    @classmethod
    def validate_session_identifiers(cls, value: str) -> str:
        cleaned = value.strip()
        if not SAFE_IDENTIFIER_RE.match(cleaned):
            raise ValueError("Identifier must match ^[A-Za-z0-9_-]{1,64}$.")
        return cleaned


class TelemetryEventRequest(BaseModel):
    """Request payload for recording exam window telemetry (e.g. tab switches)."""

    session_id: str = Field(..., min_length=1, max_length=64)
    event_type: TelemetryEventType
    detail: str = Field(default="", max_length=240)

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not SAFE_IDENTIFIER_RE.match(cleaned):
            raise ValueError("Invalid session_id format.")
        return cleaned


class ExamLockRequest(BaseModel):
    """Request payload for proctor/server lock/unlock of an exam session."""

    locked: bool
    reason: str = Field(default="", max_length=240)


class ProblemCreateRequest(BaseModel):
    """Validated JSON schema for creating a problem via POST /problems."""

    id: str | None = Field(default=None, max_length=64)
    title: str = Field(..., min_length=1, max_length=160)
    description: str = Field(default="", max_length=16_000)
    starter_code: str = Field(default="", max_length=MAX_SOURCE_BYTES)
    default_language: LanguageType = "python"
    allowed_languages: list[LanguageType] = Field(
        default_factory=lambda: ["python", "c", "cpp", "java", "javascript"]
    )
    grading_mode: GradingMode = "test_case"
    execution_mode: ExecutionMode = "auto_grade"
    match_mode: MatchMode = "normalized"
    reference_output_note: str = Field(default="", max_length=8_000)
    rubric: list[str] = Field(default_factory=list)
    time_limit_seconds: float = Field(default=5.0, gt=0.1, le=30.0)
    memory_limit_mb: int = Field(default=128, ge=32, le=512)
    test_cases: list[TestCase] = Field(default_factory=list)


def _discover_problems(problems_dir: Path) -> list[ProblemDefinition]:
    """Load all valid problem JSON definitions safely contained within problems_dir."""
    if not problems_dir.exists():
        return []
    problems: list[ProblemDefinition] = []
    for json_file in sorted(problems_dir.glob("*.json")):
        if json_file.is_symlink() or not _is_safe_path_within(problems_dir, json_file):
            continue
        try:
            problem = load_problem(json_file)
            if SAFE_IDENTIFIER_RE.match(problem.id):
                problems.append(problem)
        except Exception:
            continue
    return problems


def _find_problem_file_and_def(problems_dir: Path, problem_id: str) -> tuple[Path, ProblemDefinition] | None:
    """Locate the JSON file and parsed ProblemDefinition for problem_id safely."""
    if not problems_dir.exists() or not SAFE_IDENTIFIER_RE.match(problem_id):
        return None
    for json_file in sorted(problems_dir.glob("*.json")):
        if json_file.is_symlink() or not _is_safe_path_within(problems_dir, json_file):
            continue
        try:
            problem = load_problem(json_file)
            if problem.id == problem_id:
                return json_file, problem
        except Exception:
            continue
    return None


def _require_staff_role(request: Request) -> None:
    """Ensure only staff/teachers can delete problems, test cases, or uploaded files."""
    role = (request.headers.get("x-role") or "").strip().lower()
    if role != "staff":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only staff/teachers can delete test cases or uploaded problem files.",
        )


def _delete_upload_by_url(uploads_dir: Path, asset_url: str | None) -> bool:
    """Safely remove an uploaded file referenced by /uploads/<filename>."""
    if not asset_url or not asset_url.startswith("/uploads/"):
        return False
    filename = Path(asset_url.removeprefix("/uploads/")).name
    if not filename:
        return False
    candidate = uploads_dir / filename
    if not _is_safe_path_within(uploads_dir, candidate, must_exist=True):
        return False
    try:
        candidate.unlink()
        return True
    except OSError:
        return False


def _sanitize_problem_for_client(problem: ProblemDefinition) -> dict[str, Any]:
    """Return problem metadata and visible sample test cases without leaking hidden cases."""
    visible_cases = [case.model_dump() for case in problem.test_cases if not case.hidden]
    hidden_count = sum(1 for case in problem.test_cases if case.hidden)
    return {
        "id": problem.id,
        "title": problem.title,
        "description": problem.description,
        "starter_code": problem.starter_code,
        "default_language": problem.default_language,
        "allowed_languages": problem.allowed_languages,
        "grading_mode": problem.grading_mode,
        "execution_mode": problem.execution_mode,
        "match_mode": problem.match_mode,
        "manual_image_url": problem.manual_image_url,
        "manual_document_url": problem.manual_document_url,
        "manual_document_name": problem.manual_document_name,
        "reference_output_note": problem.reference_output_note,
        "rubric": problem.rubric,
        "time_limit_seconds": problem.time_limit_seconds,
        "memory_limit_mb": problem.memory_limit_mb,
        "sample_cases": visible_cases,
        "total_test_cases": len(problem.test_cases),
        "hidden_test_cases": hidden_count,
    }


def _compute_top_similarity_pairs(
    records: list[SubmissionRecord],
    top_k: int = 10,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    min_similarity: float = 0.0,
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
            threshold=threshold,
        )
        if report.similarity_score < min_similarity:
            continue
        pairs.append(
            {
                "problem_id": rec_a.problem_id,
                "submission_a": rec_a.submission_id,
                "student_a": rec_a.student_id,
                "submission_b": rec_b.submission_id,
                "student_b": rec_b.student_id,
                "similarity_score": report.similarity_score,
                "similarity_percent": report.similarity_percent,
                "threshold": report.threshold,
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
    uploads_dir: Path = UPLOADS_DIR,
    artifacts_dir: Path | None = ARTIFACTS_DIR,
    telemetry_store: ExamTelemetryStore | None = None,
    db_path: Path | None = DEFAULT_DB_PATH,
    start_worker: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    storage = SQLiteStore(db_path) if db_path is not None else None
    active_worker = worker or QueueWorker(
        problems_dir=problems_dir,
        storage=storage,
        artifacts_dir=artifacts_dir,
    )
    active_telemetry = telemetry_store or ExamTelemetryStore(
        redis_url=active_worker.redis_url,
        force_memory=(active_worker.backend_mode == "memory"),
        storage=storage,
    )
    uploads_dir.mkdir(parents=True, exist_ok=True)
    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)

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
        version="0.2.0",
        lifespan=lifespan,
    )
    application.state.worker = active_worker
    application.state.telemetry = active_telemetry

    @application.get("/health")
    def health_check(response: Response) -> dict[str, Any]:
        """Return service, Redis/fallback status, queue depth, and worker health."""
        response.headers["Cache-Control"] = "no-store"
        summary = active_worker.health_summary()
        summary["active_exam_sessions"] = sum(
            1 for s in active_telemetry.list_sessions(limit=200) if s.current_status() == "active"
        )
        return summary

    @application.post("/exam/sessions", status_code=status.HTTP_200_OK)
    def start_or_get_exam_session(
        payload: ExamSessionStartRequest,
        response: Response,
    ) -> dict[str, Any]:
        """Start or retrieve a server-authoritative exam session timer."""
        response.headers["Cache-Control"] = "no-store"
        known_problems = {p.id: p for p in _discover_problems(problems_dir)}
        if payload.problem_id not in known_problems:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Problem '{payload.problem_id}' not found.",
            )
        session = active_telemetry.start_or_get_session(
            student_id=payload.student_id,
            problem_id=payload.problem_id,
            duration_seconds=payload.duration_seconds,
            reset_if_expired=payload.reset_if_expired,
        )
        return session.to_public_dict()

    @application.get("/exam/sessions/{session_id}")
    def get_exam_session(session_id: str, response: Response) -> dict[str, Any]:
        """Fetch live server-authoritative timer and telemetry for an exam session."""
        response.headers["Cache-Control"] = "no-store"
        if not SAFE_IDENTIFIER_RE.match(session_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid session_id format.",
            )
        session = active_telemetry.get_session(session_id)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Exam session '{session_id}' not found.",
            )
        return session.to_public_dict()

    @application.post("/exam/sessions/{session_id}/lock")
    def lock_exam_session(session_id: str, payload: ExamLockRequest) -> dict[str, Any]:
        """Lock or unlock a student's exam session from server/proctor controls."""
        if not SAFE_IDENTIFIER_RE.match(session_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid session_id format.",
            )
        session = active_telemetry.set_lock(session_id, locked=payload.locked, reason=payload.reason)
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Exam session '{session_id}' not found.",
            )
        return session.to_public_dict()

    @application.post("/exam/telemetry", status_code=status.HTTP_202_ACCEPTED)
    def record_exam_telemetry(payload: TelemetryEventRequest) -> dict[str, Any]:
        """Record an exam window telemetry event (tab switch, blur, timer expiration)."""
        session = active_telemetry.record_event(
            session_id=payload.session_id,
            event_type=payload.event_type,
            detail=payload.detail,
        )
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Exam session '{payload.session_id}' not found.",
            )
        return session.to_public_dict()

    @application.get("/faculty/telemetry")
    def list_faculty_telemetry(
        response: Response,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        """Return exam session timers, tab-switch counts, and audit logs for faculty."""
        response.headers["Cache-Control"] = "no-store"
        sessions = [s.to_public_dict() for s in active_telemetry.list_sessions(limit=limit)]
        return {
            "sessions": sessions,
            "total_sessions": len(sessions),
        }

    @application.get("/problems")
    def list_problems() -> dict[str, list[dict[str, Any]]]:
        """List available coding problems with public sample cases."""
        problems = [_sanitize_problem_for_client(p) for p in _discover_problems(problems_dir)]
        return {"problems": problems}

    @application.get("/problems/{problem_id}")
    def get_problem(problem_id: str) -> dict[str, Any]:
        """Return a single problem definition without leaking hidden test cases."""
        if not SAFE_IDENTIFIER_RE.match(problem_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid problem_id format.",
            )
        known_problems = {p.id: p for p in _discover_problems(problems_dir)}
        problem = known_problems.get(problem_id)
        if problem is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Problem '{problem_id}' not found.",
            )
        return _sanitize_problem_for_client(problem)

    @application.post("/problems", status_code=status.HTTP_201_CREATED)
    async def create_problem(request: Request) -> dict[str, Any]:
        """Create a teacher problem in Test-Case Mode or Manual / Output-Only Mode."""
        content_type = request.headers.get("content-type") or ""
        uploaded_file: _UploadedImageData | None = None

        if "multipart/form-data" in content_type.lower():
            try:
                form = await request.form()
                fields = {k: str(v) for k, v in form.items() if not hasattr(v, "read")}
                maybe_file = form.get("manual_file") or form.get("manual_image")
                if maybe_file is not None and hasattr(maybe_file, "read") and getattr(maybe_file, "filename", None):
                    raw_bytes = await maybe_file.read(MAX_MANUAL_FILE_BYTES + 1)
                    uploaded_file = _UploadedImageData(
                        filename=str(getattr(maybe_file, "filename", "")),
                        content_type=str(getattr(maybe_file, "content_type", "") or ""),
                        data=raw_bytes,
                    )
            except (RuntimeError, AssertionError):
                raw_body = await request.body()
                fields, uploaded_file = _parse_multipart_stdlib(content_type, raw_body)

            raw_test_cases = (fields.get("test_cases") or "[]").strip()
            try:
                parsed_cases = json.loads(raw_test_cases) if raw_test_cases else []
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Invalid test_cases JSON: {exc}",
                ) from exc

            raw_rubric = (fields.get("rubric") or "[]").strip()
            try:
                if raw_rubric.startswith("["):
                    parsed_rubric = [str(item).strip() for item in json.loads(raw_rubric) if str(item).strip()]
                else:
                    parsed_rubric = [line.strip() for line in raw_rubric.splitlines() if line.strip()]
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Invalid rubric JSON: {exc}",
                ) from exc

            raw_payload: dict[str, Any] = {
                "id": fields.get("id") or None,
                "title": fields.get("title") or "",
                "description": fields.get("description") or "",
                "starter_code": fields.get("starter_code") or "",
                "default_language": fields.get("default_language") or "python",
                "grading_mode": fields.get("grading_mode") or "test_case",
                "execution_mode": fields.get("execution_mode") or "auto_grade",
                "match_mode": fields.get("match_mode") or "normalized",
                "reference_output_note": fields.get("reference_output_note") or "",
                "rubric": parsed_rubric,
                "time_limit_seconds": fields.get("time_limit_seconds") or 5.0,
                "memory_limit_mb": fields.get("memory_limit_mb") or 128,
                "test_cases": parsed_cases,
            }
        else:
            try:
                raw_payload = await request.json()
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Request body must be JSON or multipart/form-data.",
                ) from exc

        try:
            req = ProblemCreateRequest.model_validate(raw_payload)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=exc.errors(),
            ) from exc

        problem_id = (req.id or "").strip() or _slugify_problem_id(req.title)
        if not SAFE_IDENTIFIER_RE.match(problem_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Problem id must match ^[A-Za-z0-9_-]{1,64}$.",
            )

        existing_ids = {p.id for p in _discover_problems(problems_dir)}
        if problem_id in existing_ids:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Problem '{problem_id}' already exists.",
            )

        manual_image_url: str | None = None
        manual_document_url: str | None = None
        manual_document_name: str | None = None
        if uploaded_file is not None:
            asset_kind, asset_url, orig_name = _save_uploaded_manual_asset(
                uploaded_file, problem_id, uploads_dir
            )
            if asset_kind == "image":
                manual_image_url = asset_url
            else:
                manual_document_url = asset_url
                manual_document_name = orig_name

        effective_grading_mode: GradingMode = (
            "sandbox_review"
            if req.grading_mode == "sandbox_review" or req.execution_mode == "sandbox_review"
            else "test_case"
        )
        effective_execution_mode: ExecutionMode = (
            "sandbox_review" if effective_grading_mode == "sandbox_review" else "auto_grade"
        )

        if effective_grading_mode == "test_case" and len(req.test_cases) == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Test-Case Mode requires at least one test case.",
            )

        if not req.description.strip() and not manual_image_url and not manual_document_url:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Provide problem statement text and/or an uploaded lab-manual image or document.",
            )

        clean_rubric = [item.strip() for item in req.rubric if item.strip()]

        problem = ProblemDefinition(
            id=problem_id,
            title=req.title.strip(),
            description=req.description.strip(),
            starter_code=req.starter_code,
            default_language=req.default_language,
            allowed_languages=req.allowed_languages or ["python", "c", "cpp", "java", "javascript"],
            grading_mode=effective_grading_mode,
            execution_mode=effective_execution_mode,
            match_mode=req.match_mode,
            manual_image_url=manual_image_url,
            manual_document_url=manual_document_url,
            manual_document_name=manual_document_name,
            reference_output_note=req.reference_output_note.strip(),
            rubric=clean_rubric,
            time_limit_seconds=req.time_limit_seconds,
            memory_limit_mb=req.memory_limit_mb,
            test_cases=[] if effective_grading_mode == "sandbox_review" else req.test_cases,
        )

        problems_dir.mkdir(parents=True, exist_ok=True)
        dest_file = problems_dir / f"{problem.id}.json"
        if not _is_safe_path_within(problems_dir, dest_file, must_exist=False):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid problem path.")
        dest_file.write_text(problem.model_dump_json(indent=2), encoding="utf-8")

        return _sanitize_problem_for_client(problem)

    @application.get("/faculty/problems")
    def list_faculty_problems(request: Request, response: Response) -> dict[str, Any]:
        """List full problem definitions (including hidden test cases) for staff management."""
        _require_staff_role(request)
        response.headers["Cache-Control"] = "no-store"
        return {"problems": [p.model_dump() for p in _discover_problems(problems_dir)]}

    @application.delete("/problems/{problem_id}")
    def delete_problem(problem_id: str, request: Request) -> dict[str, Any]:
        """Staff-only: delete a problem JSON file and any uploaded lab-manual attachments."""
        _require_staff_role(request)
        if not SAFE_IDENTIFIER_RE.match(problem_id):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid problem_id format.")
        found = _find_problem_file_and_def(problems_dir, problem_id)
        if found is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Problem '{problem_id}' not found.")
        problem_file, problem = found
        _delete_upload_by_url(uploads_dir, problem.manual_image_url)
        _delete_upload_by_url(uploads_dir, problem.manual_document_url)
        problem_file.unlink()
        return {"deleted": True, "problem_id": problem_id}

    @application.delete("/problems/{problem_id}/test-cases/{case_name}")
    def delete_problem_test_case(problem_id: str, case_name: str, request: Request) -> dict[str, Any]:
        """Staff-only: delete a single test case from a problem."""
        _require_staff_role(request)
        if not SAFE_IDENTIFIER_RE.match(problem_id) or not case_name.strip():
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid identifier.")
        found = _find_problem_file_and_def(problems_dir, problem_id)
        if found is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Problem '{problem_id}' not found.")
        problem_file, problem = found

        remaining = [tc for tc in problem.test_cases if tc.name != case_name]
        if len(remaining) == len(problem.test_cases):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Test case '{case_name}' not found.")

        updated_mode: GradingMode = problem.grading_mode
        updated_exec: ExecutionMode = problem.execution_mode
        if len(remaining) == 0:
            updated_mode = "sandbox_review"
            updated_exec = "sandbox_review"

        updated = problem.model_copy(
            update={
                "test_cases": remaining,
                "grading_mode": updated_mode,
                "execution_mode": updated_exec,
            }
        )
        problem_file.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
        return {"deleted": True, "problem_id": problem_id, "case_name": case_name, "problem": updated.model_dump()}

    @application.delete("/problems/{problem_id}/manual-asset")
    def delete_problem_manual_asset(problem_id: str, request: Request) -> dict[str, Any]:
        """Staff-only: remove uploaded lab-manual image/document from a problem."""
        _require_staff_role(request)
        if not SAFE_IDENTIFIER_RE.match(problem_id):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid problem_id format.")
        found = _find_problem_file_and_def(problems_dir, problem_id)
        if found is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Problem '{problem_id}' not found.")
        problem_file, problem = found

        if not problem.manual_image_url and not problem.manual_document_url:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No uploaded manual file to delete.")

        _delete_upload_by_url(uploads_dir, problem.manual_image_url)
        _delete_upload_by_url(uploads_dir, problem.manual_document_url)

        updated_desc = problem.description.strip() or f"Solve {problem.title}."
        updated = problem.model_copy(
            update={
                "description": updated_desc,
                "manual_image_url": None,
                "manual_document_url": None,
                "manual_document_name": None,
            }
        )
        problem_file.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
        return {"deleted": True, "problem_id": problem_id, "problem": updated.model_dump()}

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

        allowed, block_reason, exam_session = active_telemetry.validate_submission_allowed(
            student_id=payload.student_id,
            problem_id=problem.id,
            session_id=payload.exam_session_id,
        )
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=block_reason or "Submission blocked by server exam policy.",
            )

        code_digest = compute_code_sha256(payload.source_code)
        job = SubmissionJob(
            student_id=payload.student_id,
            problem_id=problem.id,
            language=payload.language,
            source_code=payload.source_code,
            reference_code=payload.reference_code,
            grading_mode=problem.grading_mode,
            execution_mode=problem.execution_mode,
            match_mode=problem.match_mode,
            reference_output_note=problem.reference_output_note,
            rubric=problem.rubric,
            time_limit_seconds=problem.time_limit_seconds,
            memory_limit_mb=problem.memory_limit_mb,
            priority=payload.priority,
            max_retries=payload.max_retries,
            exam_session_id=exam_session.session_id if exam_session else payload.exam_session_id,
            tab_switch_count=exam_session.tab_switch_count if exam_session else 0,
            code_sha256=code_digest,
            test_cases=problem.test_cases,
        )
        record = active_worker.enqueue(job)
        if exam_session is not None:
            active_telemetry.attach_submission(
                exam_session.session_id,
                record.submission_id,
                code_digest,
            )

        return {
            "submission_id": record.submission_id,
            "student_id": record.student_id,
            "problem_id": record.problem_id,
            "language": record.language,
            "status": record.status,
            "grading_mode": record.grading_mode,
            "execution_mode": record.execution_mode,
            "needs_faculty_review": record.needs_faculty_review,
            "exam_session_id": record.exam_session_id,
            "tab_switch_count": record.tab_switch_count,
            "code_sha256": record.code_sha256,
            "priority": record.priority,
            "attempt": record.attempt,
            "max_retries": record.max_retries,
            "queue_position": active_worker.queue_position(record.submission_id),
            "queue_depth": active_worker.queue_depth(),
            "created_at": record.created_at,
        }

    @application.get("/submissions")
    def list_submissions_history(
        response: Response,
        student_id: str | None = Query(default=None, max_length=64),
        problem_id: str | None = Query(default=None, max_length=64),
        limit: int = Query(default=25, ge=1, le=200),
    ) -> dict[str, Any]:
        """Return submission history (filtered optionally by student_id and/or problem_id)."""
        response.headers["Cache-Control"] = "no-store"
        records = active_worker.list_results(limit=200)
        filtered: list[dict[str, Any]] = []
        for rec in records:
            if student_id and rec.student_id != student_id.strip():
                continue
            if problem_id and rec.problem_id != problem_id.strip():
                continue
            filtered.append(
                {
                    "submission_id": rec.submission_id,
                    "student_id": rec.student_id,
                    "problem_id": rec.problem_id,
                    "language": rec.language,
                    "status": rec.status,
                    "grading_mode": rec.grading_mode,
                    "execution_mode": rec.execution_mode,
                    "needs_faculty_review": rec.needs_faculty_review,
                    "verdict": rec.grade.verdict if rec.grade else ("RE" if rec.status == "failed" else None),
                    "score": rec.grade.score if rec.grade else None,
                    "passed": rec.grade.passed if rec.grade else None,
                    "total": rec.grade.total if rec.grade else None,
                    "code_sha256": rec.code_sha256,
                    "created_at": rec.created_at,
                    "started_at": rec.started_at,
                    "completed_at": rec.completed_at,
                }
            )
            if len(filtered) >= limit:
                break
        return {"submissions": filtered, "count": len(filtered)}

    @application.get("/submissions/{submission_id}")
    def get_submission(submission_id: str, response: Response) -> dict[str, Any]:
        """Return live submission status, queue position, retry state, and grading results."""
        response.headers["Cache-Control"] = "no-store"
        if not SAFE_IDENTIFIER_RE.match(submission_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid submission_id format.",
            )

        record = active_worker.get_result(submission_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Submission '{submission_id}' not found.",
            )

        queue_pos = (
            active_worker.queue_position(submission_id)
            if record.status in ("queued", "retrying")
            else None
        )
        grade_data = record.grade.model_dump() if record.grade else None
        artifact_url = (
            f"/artifacts/{record.submission_id}.json"
            if artifacts_dir is not None and record.status in ("completed", "failed")
            else None
        )
        return {
            "submission_id": record.submission_id,
            "student_id": record.student_id,
            "problem_id": record.problem_id,
            "language": record.language,
            "status": record.status,
            "grading_mode": record.grading_mode,
            "execution_mode": record.execution_mode,
            "needs_faculty_review": record.needs_faculty_review,
            "exam_session_id": record.exam_session_id,
            "tab_switch_count": record.tab_switch_count,
            "code_sha256": record.code_sha256,
            "artifact_url": artifact_url,
            "priority": record.priority,
            "attempt": record.attempt,
            "max_retries": record.max_retries,
            "queue_position": queue_pos,
            "match_mode": grade_data.get("match_mode") if grade_data else "normalized",
            "verdict": grade_data.get("verdict") if grade_data else ("RE" if record.status == "failed" else None),
            "rubric": grade_data.get("rubric", []) if grade_data else [],
            "score": grade_data["score"] if grade_data else None,
            "passed": grade_data["passed"] if grade_data else None,
            "total": grade_data["total"] if grade_data else None,
            "sandbox_output": grade_data.get("sandbox_output") if grade_data else None,
            "cases": grade_data["cases"] if grade_data else [],
            "live_diffs": {k: v.model_dump() for k, v in record.live_diffs.items()},
            "error_code": record.error_code,
            "error": record.error,
            "retry_history": record.retry_history,
            "created_at": record.created_at,
            "started_at": record.started_at,
            "updated_at": record.updated_at,
            "completed_at": record.completed_at,
        }

    @application.post("/submissions/{submission_id}/retry", status_code=status.HTTP_202_ACCEPTED)
    def retry_submission(submission_id: str) -> dict[str, Any]:
        """Re-enqueue a failed or completed submission for a fresh grading attempt."""
        if not SAFE_IDENTIFIER_RE.match(submission_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid submission_id format.",
            )
        try:
            record = active_worker.retry_submission(submission_id)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Submission '{submission_id}' not found.",
            )
        return {
            "submission_id": record.submission_id,
            "status": record.status,
            "attempt": record.attempt,
            "max_retries": record.max_retries,
            "queue_position": active_worker.queue_position(record.submission_id),
        }

    @application.delete("/submissions/{submission_id}")
    def delete_submission_history(
        submission_id: str,
        request: Request,
        student_id: str | None = Query(default=None, max_length=64),
    ) -> dict[str, Any]:
        """Allow students to remove their own submission history (or staff to remove any)."""
        if not SAFE_IDENTIFIER_RE.match(submission_id):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid submission_id format.",
            )
        record = active_worker.get_result(submission_id)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Submission '{submission_id}' not found.",
            )

        role = (request.headers.get("x-role") or "").strip().lower()
        if role != "staff":
            req_student = (student_id or "").strip()
            if not req_student or req_student != record.student_id:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Students can only remove their own submission history.",
                )

        deleted = active_worker.delete_submission(submission_id)
        return {"deleted": deleted, "submission_id": submission_id}

    @application.get("/faculty/submissions")
    def list_faculty_submissions(
        response: Response,
        limit: int = Query(default=50, ge=1, le=200),
        top_pairs: int = Query(default=10, ge=1, le=50),
        similarity_threshold: float = Query(default=DEFAULT_SIMILARITY_THRESHOLD, ge=0.0, le=1.0),
        min_similarity: float = Query(default=0.0, ge=0.0, le=1.0),
    ) -> dict[str, Any]:
        """List recent submissions and top AST/token similarity pairs for faculty review."""
        response.headers["Cache-Control"] = "no-store"
        records = active_worker.list_results(limit=limit)
        sessions_by_id = {s.session_id: s for s in active_telemetry.list_sessions(limit=200)}
        summaries = [
            {
                "submission_id": rec.submission_id,
                "student_id": rec.student_id,
                "problem_id": rec.problem_id,
                "language": rec.language,
                "status": rec.status,
                "grading_mode": rec.grading_mode,
                "execution_mode": rec.execution_mode,
                "needs_faculty_review": rec.needs_faculty_review,
                "exam_session_id": rec.exam_session_id,
                "tab_switch_count": (
                    sessions_by_id[rec.exam_session_id].tab_switch_count
                    if rec.exam_session_id and rec.exam_session_id in sessions_by_id
                    else rec.tab_switch_count
                ),
                "disconnect_count": (
                    sessions_by_id[rec.exam_session_id].disconnect_count
                    if rec.exam_session_id and rec.exam_session_id in sessions_by_id
                    else 0
                ),
                "reconnect_count": (
                    sessions_by_id[rec.exam_session_id].reconnect_count
                    if rec.exam_session_id and rec.exam_session_id in sessions_by_id
                    else 0
                ),
                "code_sha256": rec.code_sha256,
                "priority": rec.priority,
                "attempt": rec.attempt,
                "max_retries": rec.max_retries,
                "score": rec.grade.score if rec.grade else None,
                "verdict": rec.grade.verdict if rec.grade else ("RE" if rec.status == "failed" else None),
                "passed": rec.grade.passed if rec.grade else None,
                "total": rec.grade.total if rec.grade else None,
                "rubric": rec.grade.rubric if rec.grade else [],
                "sandbox_output": rec.grade.sandbox_output.model_dump()
                if rec.grade and rec.grade.sandbox_output
                else None,
                "source_code": rec.source_code,
                "created_at": rec.created_at,
                "started_at": rec.started_at,
                "updated_at": rec.updated_at,
                "completed_at": rec.completed_at,
                "error_code": rec.error_code,
                "error": rec.error,
            }
            for rec in records
        ]
        pairs = _compute_top_similarity_pairs(
            records,
            top_k=top_pairs,
            threshold=similarity_threshold,
            min_similarity=min_similarity,
        )
        return {
            "queue_backend": active_worker.backend_mode,
            "queue_depth": active_worker.queue_depth(),
            "similarity_threshold": similarity_threshold,
            "min_similarity": min_similarity,
            "submissions": summaries,
            "top_similarity_pairs": pairs,
            "review_note": FACULTY_REVIEW_NOTE,
        }

    @application.get("/faculty/gradebook")
    def export_faculty_gradebook(
        response: Response,
        format: Literal["json", "csv"] = Query(default="json"),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> Any:
        """Export durable gradebook records and telemetry counters as JSON or CSV."""
        records = active_worker.list_results(limit=limit)
        sessions_by_id = {s.session_id: s for s in active_telemetry.list_sessions(limit=limit)}

        rows = []
        for rec in records:
            sess = sessions_by_id.get(rec.exam_session_id) if rec.exam_session_id else None
            rows.append(
                {
                    "submission_id": rec.submission_id,
                    "student_id": rec.student_id,
                    "problem_id": rec.problem_id,
                    "language": rec.language,
                    "status": rec.status,
                    "grading_mode": rec.grading_mode,
                    "execution_mode": rec.execution_mode,
                    "needs_faculty_review": rec.needs_faculty_review,
                    "verdict": rec.grade.verdict if rec.grade else ("RE" if rec.status == "failed" else ""),
                    "score": rec.grade.score if rec.grade else None,
                    "passed": rec.grade.passed if rec.grade else None,
                    "total": rec.grade.total if rec.grade else None,
                    "tab_switch_count": sess.tab_switch_count if sess else rec.tab_switch_count,
                    "disconnect_count": sess.disconnect_count if sess else 0,
                    "reconnect_count": sess.reconnect_count if sess else 0,
                    "exam_session_id": rec.exam_session_id or "",
                    "code_sha256": rec.code_sha256,
                    "created_at": rec.created_at,
                    "started_at": rec.started_at,
                    "completed_at": rec.completed_at,
                }
            )

        if format == "csv":
            buf = io.StringIO()
            fieldnames = [
                "submission_id",
                "student_id",
                "problem_id",
                "language",
                "status",
                "grading_mode",
                "execution_mode",
                "needs_faculty_review",
                "verdict",
                "score",
                "passed",
                "total",
                "tab_switch_count",
                "disconnect_count",
                "reconnect_count",
                "exam_session_id",
                "code_sha256",
                "created_at",
                "started_at",
                "completed_at",
            ]
            writer = csv.DictWriter(buf, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            return Response(
                content=buf.getvalue(),
                media_type="text/csv; charset=utf-8",
                headers={
                    "Content-Disposition": 'attachment; filename="codelab-gradebook.csv"',
                    "Cache-Control": "no-store",
                },
            )

        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Disposition"] = 'attachment; filename="codelab-gradebook.json"'
        return {
            "exported_count": len(rows),
            "durable_storage": str(storage.db_path) if storage is not None else "memory",
            "gradebook": rows,
        }

    application.mount(
        "/uploads",
        StaticFiles(directory=str(uploads_dir.resolve())),
        name="uploads",
    )

    if artifacts_dir is not None:
        application.mount(
            "/artifacts",
            StaticFiles(directory=str(artifacts_dir.resolve())),
            name="artifacts",
        )

    if frontend_dir.exists():
        teacher_file = (frontend_dir / "teacher.html").resolve()

        @application.get("/teacher")
        def serve_teacher_ui() -> FileResponse:
            """Serve the teacher/faculty grader console."""
            if not _is_safe_path_within(frontend_dir, teacher_file):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
            return FileResponse(teacher_file)

        application.mount(
            "/",
            StaticFiles(directory=str(frontend_dir.resolve()), html=True),
            name="frontend",
        )

    return application


app = create_app()
