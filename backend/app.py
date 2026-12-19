"""FastAPI application entry point for the Sandboxed Code Lab + Live Diff Grader."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(
    title="Sandboxed Code Lab + Live Diff Grader",
    description="Offline-friendly Python sandbox runner, queue worker, and live diff grader.",
    version="0.1.0",
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/")
def serve_student_ui() -> FileResponse:
    """Serve the student Code Lab page."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/teacher")
def serve_teacher_ui() -> FileResponse:
    """Serve the teacher grader & problem management page."""
    return FileResponse(FRONTEND_DIR / "teacher.html")


@app.get("/styles.css")
def serve_styles() -> FileResponse:
    """Serve the stylesheet directly for relative HTML links."""
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")
