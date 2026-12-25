"""Fast offline pytest smoke tests for sandbox runner, grader, AST diff, and queue worker."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.diff_checker import FACULTY_REVIEW_NOTE, compare_submissions
from backend.grader import Grader, ProblemDefinition, load_problem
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


def _asgi_request(
    app,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    """Invoke a FastAPI ASGI app in-process without requiring httpx."""
    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]
    clean_path, _, query = path.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": clean_path,
        "raw_path": clean_path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": raw_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }

    response_status = 500
    response_headers: dict[str, str] = {}
    response_body: list[bytes] = []

    async def _run_asgi():
        done = asyncio.Event()
        sent_chunks = [body]

        async def receive():
            if sent_chunks:
                return {"type": "http.request", "body": sent_chunks.pop(0), "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal response_status, response_headers
            if message["type"] == "http.response.start":
                response_status = message["status"]
                response_headers = {
                    k.decode("latin-1"): v.decode("latin-1")
                    for k, v in message.get("headers", [])
                }
            elif message["type"] == "http.response.body":
                response_body.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done.set()

        await app(scope, receive, send)

    asyncio.run(_run_asgi())
    return response_status, response_headers, b"".join(response_body)


def test_problem_builder_two_modes_and_image_upload(tmp_path: Path) -> None:
    """Verify POST /problems (Test-Case & Manual/Image modes), GET /problems/{id}, and sandbox_review."""
    pytest.importorskip("fastapi")
    from backend.app import create_app

    class StubRunner:
        def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
            return SandboxResult(status="ok", stdout="hello lab\n", stderr="", duration_ms=6.5)

    problems_dir = tmp_path / "problems"
    uploads_dir = tmp_path / "uploads"
    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    worker = QueueWorker(runner=StubRunner(), problems_dir=problems_dir, force_memory=True)
    app = create_app(
        worker=worker,
        problems_dir=problems_dir,
        frontend_dir=frontend_dir,
        uploads_dir=uploads_dir,
        start_worker=False,
    )

    # 1. Test-Case Mode via JSON
    tc_payload = json.dumps(
        {
            "id": "multiply-two",
            "title": "Multiply Two Numbers",
            "description": "Multiply two integers.",
            "grading_mode": "test_case",
            "test_cases": [
                {"name": "public_1", "stdin": "3 4\n", "expected_stdout": "12\n", "hidden": False},
                {"name": "secret_1", "stdin": "9 9\n", "expected_stdout": "81\n", "hidden": True},
            ],
        }
    ).encode("utf-8")
    status_code, _, body = _asgi_request(
        app,
        "POST",
        "/problems",
        headers={"content-type": "application/json"},
        body=tc_payload,
    )
    assert status_code == 201
    created_tc = json.loads(body)
    assert created_tc["grading_mode"] == "test_case"
    assert created_tc["total_test_cases"] == 2
    assert created_tc["hidden_test_cases"] == 1
    assert len(created_tc["sample_cases"]) == 1

    # 2. GET /problems/{id} omits hidden cases and blocks traversal
    status_get, _, get_body = _asgi_request(app, "GET", "/problems/multiply-two")
    assert status_get == 200
    fetched = json.loads(get_body)
    assert fetched["id"] == "multiply-two"
    assert len(fetched["sample_cases"]) == 1

    status_bad, _, _ = _asgi_request(app, "GET", "/problems/bad..id")
    assert status_bad == 400

    # 3. Manual / Output-Only Mode with uploaded PNG lab-manual image via multipart/form-data
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    boundary = "----CodeLabBoundary123"
    multipart_body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="title"\r\n\r\nLab Manual Print Task\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="grading_mode"\r\n\r\nsandbox_review\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="execution_mode"\r\n\r\nsandbox_review\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="reference_output_note"\r\n\r\nhello lab\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="manual_image"; filename="sheet.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + png_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    status_img, _, img_body = _asgi_request(
        app,
        "POST",
        "/problems",
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
        body=multipart_body,
    )
    assert status_img == 201
    created_manual = json.loads(img_body)
    assert created_manual["grading_mode"] == "sandbox_review"
    assert created_manual["execution_mode"] == "sandbox_review"
    assert created_manual["manual_image_url"].startswith("/uploads/")
    assert created_manual["reference_output_note"] == "hello lab"

    # Uploaded image is served statically
    status_static, static_headers, static_bytes = _asgi_request(
        app, "GET", created_manual["manual_image_url"]
    )
    assert status_static == 200
    assert static_bytes == png_bytes
    assert "image/png" in static_headers.get("content-type", "")

    # 4. Reject spoofed non-image bytes claiming to be image/png
    bad_multipart = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="title"\r\n\r\nBad Image Test\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="grading_mode"\r\n\r\nsandbox_review\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="manual_image"; filename="fake.png"\r\n'
        f"Content-Type: image/png\r\n\r\n"
        f"<script>alert(1)</script>\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    status_spoof, _, _ = _asgi_request(
        app,
        "POST",
        "/problems",
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
        body=bad_multipart,
    )
    assert status_spoof == 400

    # 5. Submitting to sandbox_review problem executes in sandbox and flags for review
    sub_payload = json.dumps(
        {
            "problem_id": created_manual["id"],
            "student_id": "carol",
            "source_code": "print('hello lab')\n",
        }
    ).encode("utf-8")
    status_sub, _, sub_body = _asgi_request(
        app,
        "POST",
        "/submissions",
        headers={"content-type": "application/json"},
        body=sub_payload,
    )
    assert status_sub == 202
    sub_id = json.loads(sub_body)["submission_id"]
    processed = worker.process_next()
    assert processed is not None
    assert processed.needs_faculty_review is True

    status_poll, _, poll_body = _asgi_request(app, "GET", f"/submissions/{sub_id}")
    assert status_poll == 200
    polled = json.loads(poll_body)
    assert polled["needs_faculty_review"] is True
    assert polled["execution_mode"] == "sandbox_review"
    assert polled["score"] is None
    assert polled["sandbox_output"]["stdout"] == "hello lab\n"


def test_sandbox_hardened_flags_verdicts_and_teardown(tmp_path: Path) -> None:
    """Verify hardened Docker flags, AC/WA/TLE/MLE/RE verdicts, and crash teardown."""
    from backend.sandbox_runner import run_in_sandbox

    runner = SandboxRunner(timeout_seconds=3.0, memory_limit_mb=64, cpu_limit=0.25, pids_limit=32)
    cmd = runner.build_docker_command(tmp_path, "codelab-audit")
    assert "--network=none" in cmd
    assert "--rm" in cmd
    assert "--read-only" in cmd
    assert "--memory=64m" in cmd
    assert "--memory-swap=64m" in cmd
    assert "--cpus=0.25" in cmd
    assert "--pids-limit=32" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd
    assert "10001:10001" in cmd
    assert f"{tmp_path.resolve()}:/sandbox/code:ro" in cmd
    assert "-I" in cmd

    # Invalid caps are rejected
    with pytest.raises(ValueError):
        SandboxRunner(timeout_seconds=0)
    with pytest.raises(ValueError):
        SandboxRunner(memory_limit_mb=8)

    # AC and WA verdicts
    with patch(
        "backend.sandbox_runner.subprocess.run",
        side_effect=_make_docker_mock(
            lambda c, **kw: subprocess.CompletedProcess(args=c, returncode=0, stdout="42\r\n", stderr="")
        ),
    ):
        ac_res = runner.run("print(42)", expected_stdout="42\n")
        wa_res = runner.run("print(42)", expected_stdout="99\n")
    assert ac_res.status == "ok" and ac_res.verdict == "AC" and ac_res.exit_code == 0
    assert wa_res.status == "ok" and wa_res.verdict == "WA"

    # RE verdict on non-zero exit code
    with patch(
        "backend.sandbox_runner.subprocess.run",
        side_effect=_make_docker_mock(
            lambda c, **kw: subprocess.CompletedProcess(args=c, returncode=1, stdout="", stderr="ZeroDivisionError")
        ),
    ):
        re_dict = run_in_sandbox("1/0")
    assert re_dict["status"] == "re" and re_dict["verdict"] == "RE" and re_dict["exit_code"] == 1

    # Container and temp dir cleanup on OSError crash
    cleanup_calls: list[list[str]] = []
    created_temp_dirs: list[Path] = []
    orig_mkdtemp = __import__("tempfile").mkdtemp

    def tracked_mkdtemp(*args, **kwargs):
        d = Path(orig_mkdtemp(*args, **kwargs))
        created_temp_dirs.append(d)
        return str(d)

    def crash_subprocess(c, *args, **kwargs):
        if len(c) >= 2 and c[1] == "rm":
            cleanup_calls.append(c)
            return subprocess.CompletedProcess(args=c, returncode=0, stdout="", stderr="")
        raise OSError("simulated daemon pipe failure")

    with (
        patch("backend.sandbox_runner.tempfile.mkdtemp", side_effect=tracked_mkdtemp),
        patch("backend.sandbox_runner.subprocess.run", side_effect=crash_subprocess),
    ):
        crash_res = runner.run("print('hi')")

    assert crash_res.status == "re" and crash_res.verdict == "RE"
    assert len(cleanup_calls) == 1 and cleanup_calls[0][:3] == ["docker", "rm", "-f"]
    assert len(created_temp_dirs) == 1 and not created_temp_dirs[0].exists()


def test_queue_priority_fifo_retry_fallback_and_concurrent_polling(tmp_path: Path) -> None:
    """Verify deterministic FIFO/priority order, retries/error states, Redis fallback, and concurrent polling."""
    pytest.importorskip("fastapi")
    import concurrent.futures
    from backend.app import create_app

    class FlakyThenOkRunner:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
            self.calls += 1
            if "FLAKY_ONCE" in source_code and self.calls == 1:
                raise RuntimeError("transient sandbox pipe glitch")
            if "ALWAYS_CRASH" in source_code:
                raise RuntimeError("persistent sandbox error")
            a, b = map(int, stdin_data.split())
            return SandboxResult(status="ok", stdout=f"{a + b}\n", stderr="", duration_ms=3.0)

    # 1. Clean offline/LAN fallback when Redis port is unreachable
    worker = QueueWorker(
        redis_url="redis://127.0.0.1:6399/0",
        runner=FlakyThenOkRunner(),
        force_memory=False,
    )
    assert worker.backend_mode == "memory"
    assert worker.fallback_reason is not None

    # 2. Deterministic FIFO + priority ordering
    worker.enqueue(SubmissionJob(submission_id="fifo-1", student_id="s1", priority=0, source_code="a,b=map(int,input().split())\nprint(a+b)"))
    worker.enqueue(SubmissionJob(submission_id="fifo-2", student_id="s2", priority=0, source_code="a,b=map(int,input().split())\nprint(a+b)"))
    worker.enqueue(SubmissionJob(submission_id="prio-1", student_id="s3", priority=5, source_code="a,b=map(int,input().split())\nprint(a+b)"))

    assert worker.queue_depth() == 3
    assert worker.queue_position("prio-1") == 1
    assert worker.queue_position("fifo-1") == 2
    assert worker.queue_position("fifo-2") == 3

    order = [worker.process_next().submission_id for _ in range(3)]
    assert order == ["prio-1", "fifo-1", "fifo-2"]
    assert worker.queue_depth() == 0

    # 3. Retry on transient error -> retrying -> completed
    flaky_runner = FlakyThenOkRunner()
    retry_worker = QueueWorker(runner=flaky_runner, force_memory=True)
    retry_worker.enqueue(
        SubmissionJob(
            submission_id="retry-ok",
            student_id="s4",
            source_code="# FLAKY_ONCE\na,b=map(int,input().split())\nprint(a+b)",
            max_retries=2,
        )
    )
    first_pass = retry_worker.process_next()
    assert first_pass is not None
    assert first_pass.status == "retrying"
    assert first_pass.error_code == "RETRY_SCHEDULED"
    assert first_pass.attempt == 2
    assert len(first_pass.retry_history) == 1

    second_pass = retry_worker.process_next()
    assert second_pass is not None
    assert second_pass.status == "completed"
    assert second_pass.attempt == 2

    # 4. Exhausted retries -> failed with MAX_RETRIES_EXCEEDED
    always_crash_worker = QueueWorker(runner=FlakyThenOkRunner(), force_memory=True)
    always_crash_worker.enqueue(
        SubmissionJob(
            submission_id="retry-fail",
            student_id="s5",
            source_code="# ALWAYS_CRASH",
            max_retries=1,
        )
    )
    assert always_crash_worker.process_next().status == "retrying"
    exhausted = always_crash_worker.process_next()
    assert exhausted is not None
    assert exhausted.status == "failed"
    assert exhausted.error_code == "MAX_RETRIES_EXCEEDED"

    # 5. Permanent error (missing problem) fails immediately without retry
    always_crash_worker.enqueue(
        SubmissionJob(
            submission_id="bad-prob",
            student_id="s6",
            problem_id="nonexistent-problem",
            source_code="print(1)",
            max_retries=2,
        )
    )
    perm_fail = always_crash_worker.process_next()
    assert perm_fail is not None
    assert perm_fail.status == "failed"
    assert perm_fail.error_code == "PROBLEM_NOT_FOUND"

    # 6. FastAPI live polling, retry endpoint, and concurrent student submissions
    class FastStubRunner:
        def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
            a, b = map(int, stdin_data.split())
            return SandboxResult(status="ok", stdout=f"{a + b}\n", stderr="", duration_ms=1.5)

    problems_dir = Path(__file__).resolve().parent
    api_worker = QueueWorker(runner=FastStubRunner(), problems_dir=problems_dir, force_memory=True)
    app = create_app(
        worker=api_worker,
        problems_dir=problems_dir,
        uploads_dir=tmp_path / "uploads",
        start_worker=False,
    )

    health_status, health_headers, health_body = _asgi_request(app, "GET", "/health")
    assert health_status == 200
    assert health_headers.get("cache-control") == "no-store"
    health_json = json.loads(health_body)
    assert health_json["fallback_active"] is True
    assert health_json["queue_backend"] == "memory"

    # Concurrent enqueue from 10 students
    def submit_student(idx: int) -> str:
        payload = json.dumps(
            {
                "problem_id": "sum-two-numbers",
                "student_id": f"concurrent-{idx}",
                "source_code": "a,b=map(int,input().split())\nprint(a+b)\n",
            }
        ).encode("utf-8")
        sc, _, body = _asgi_request(
            app, "POST", "/submissions", headers={"content-type": "application/json"}, body=payload
        )
        assert sc == 202
        return json.loads(body)["submission_id"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        sub_ids = list(pool.map(submit_student, range(10)))

    assert api_worker.queue_depth() == 10

    # Retrying an already queued submission returns 409 Conflict
    sc_conflict, _, _ = _asgi_request(app, "POST", f"/submissions/{sub_ids[0]}/retry")
    assert sc_conflict == 409

    # Poll queued item -> includes queue_position and no-store header
    sc_poll_q, poll_headers, poll_q_body = _asgi_request(app, "GET", f"/submissions/{sub_ids[0]}")
    assert sc_poll_q == 200
    assert poll_headers.get("cache-control") == "no-store"
    assert json.loads(poll_q_body)["status"] == "queued"

    while api_worker.process_next() is not None:
        pass

    for sid in sub_ids:
        sc_done, _, done_body = _asgi_request(app, "GET", f"/submissions/{sid}")
        assert sc_done == 200
        done_json = json.loads(done_body)
        assert done_json["status"] == "completed"
        assert done_json["score"] == 100.0
        assert done_json["queue_position"] is None

    # Manual retry after completion re-queues cleanly
    sc_retry, _, retry_body = _asgi_request(app, "POST", f"/submissions/{sub_ids[0]}/retry")
    assert sc_retry == 202
    assert json.loads(retry_body)["status"] == "queued"


def test_exact_normalized_diff_hidden_isolation_and_doc_rubric(tmp_path: Path) -> None:
    """Verify exact/normalized diffing, hidden isolation, line diffs, PDF upload, and rubric review."""
    pytest.importorskip("fastapi")
    from backend.app import create_app
    from backend.diff_checker import compute_diff
    from backend.grader import TestCase

    # 1. Exact vs normalized stdout diffing & line-by-line entries
    diff_norm = compute_diff("a\nb\n", "a   \r\nb\r\n\n", normalize=True)
    assert diff_norm.is_exact_match is False
    assert diff_norm.is_normalized_match is True

    diff_lines = compute_diff("line1\nline2\nline3\n", "line1\nLINE_TWO\nline3\nline4\n")
    assert diff_lines.is_exact_match is False
    assert diff_lines.is_normalized_match is False
    kinds = [entry.kind for entry in diff_lines.line_diffs]
    assert kinds == ["equal", "replace", "equal", "insert"]

    # 2. Grader match_mode="exact" vs "normalized" and strict hidden isolation
    class WhitespaceRunner:
        def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
            return SandboxResult(status="ok", stdout="5   \r\n", stderr="", duration_ms=2.0)

    cases = [
        TestCase(name="pub_case", stdin="", expected_stdout="5\n", hidden=False),
        TestCase(name="hid_case", stdin="", expected_stdout="5\n", hidden=True),
    ]
    norm_report = Grader(runner=WhitespaceRunner()).grade("p1", "print(5)", cases, match_mode="normalized")
    assert norm_report.verdict == "AC"
    assert norm_report.passed == 2 and norm_report.score == 100.0
    assert norm_report.cases[0].verdict == "AC"
    assert norm_report.cases[0].exact_match is False
    assert norm_report.cases[0].normalized_match is True
    assert norm_report.cases[0].live_diff is not None
    # Hidden case strictly redacted even on pass
    assert norm_report.cases[1].live_diff is None
    assert norm_report.cases[1].expected_stdout is None
    assert norm_report.cases[1].actual_stdout is None
    assert norm_report.cases[1].exact_match is None
    assert norm_report.cases[1].normalized_match is None

    exact_report = Grader(runner=WhitespaceRunner()).grade("p1", "print(5)", cases, match_mode="exact")
    assert exact_report.verdict == "WA"
    assert exact_report.passed == 0 and exact_report.score == 0.0
    assert exact_report.cases[0].verdict == "WA"
    assert exact_report.cases[1].verdict == "WA"
    assert exact_report.cases[1].live_diff is None and exact_report.cases[1].expected_stdout is None

    # 3. PDF lab-manual document upload + rubric review mode via POST /problems
    class OkRunner:
        def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
            return SandboxResult(status="ok", stdout="rubric output\n", stderr="", duration_ms=4.0)

    problems_dir = tmp_path / "problems"
    uploads_dir = tmp_path / "uploads"
    worker = QueueWorker(runner=OkRunner(), problems_dir=problems_dir, force_memory=True)
    app = create_app(
        worker=worker,
        problems_dir=problems_dir,
        uploads_dir=uploads_dir,
        start_worker=False,
    )

    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n"
    boundary = "----RubricBoundary456"
    rubric_json = json.dumps(["Correct recursion (5 pts)", "Base case handled (5 pts)"])
    multipart_body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="title"\r\n\r\nLab 5 PDF Rubric Task\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="grading_mode"\r\n\r\nsandbox_review\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="rubric"\r\n\r\n{rubric_json}\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="manual_file"; filename="lab5.pdf"\r\n'
        f"Content-Type: application/pdf\r\n\r\n"
    ).encode("utf-8") + pdf_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    sc_create, _, create_body = _asgi_request(
        app,
        "POST",
        "/problems",
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
        body=multipart_body,
    )
    assert sc_create == 201
    created = json.loads(create_body)
    assert created["manual_document_url"].startswith("/uploads/")
    assert created["manual_document_name"] == "lab5.pdf"
    assert created["rubric"] == ["Correct recursion (5 pts)", "Base case handled (5 pts)"]

    sc_pdf, _, served_pdf = _asgi_request(app, "GET", created["manual_document_url"])
    assert sc_pdf == 200 and served_pdf == pdf_bytes

    sub_body = json.dumps(
        {"problem_id": created["id"], "student_id": "dana", "source_code": "print('rubric output')"}
    ).encode("utf-8")
    sc_sub, _, sub_resp = _asgi_request(
        app, "POST", "/submissions", headers={"content-type": "application/json"}, body=sub_body
    )
    assert sc_sub == 202
    sid = json.loads(sub_resp)["submission_id"]
    worker.process_next()

    sc_poll, _, poll_resp = _asgi_request(app, "GET", f"/submissions/{sid}")
    assert sc_poll == 200
    polled = json.loads(poll_resp)
    assert polled["needs_faculty_review"] is True
    assert polled["rubric"] == ["Correct recursion (5 pts)", "Base case handled (5 pts)"]


def test_server_exam_timer_telemetry_and_auditability(tmp_path: Path) -> None:
    """Verify server-side exam timers, tab-switch telemetry, lock/expiry enforcement, and SHA-256 audit."""
    pytest.importorskip("fastapi")
    import time as time_mod
    from backend.app import create_app
    from backend.exam_telemetry import ExamTelemetryStore, compute_code_sha256

    class StubRunner:
        def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
            a, b = map(int, stdin_data.split())
            return SandboxResult(status="ok", stdout=f"{a + b}\n", stderr="", duration_ms=1.0)

    problems_dir = Path(__file__).resolve().parent
    worker = QueueWorker(runner=StubRunner(), problems_dir=problems_dir, force_memory=True)
    telemetry = ExamTelemetryStore(force_memory=True)
    app = create_app(
        worker=worker,
        problems_dir=problems_dir,
        uploads_dir=tmp_path / "uploads",
        telemetry_store=telemetry,
        start_worker=False,
    )

    # 1. Start server-side exam session
    sc_start, _, start_body = _asgi_request(
        app,
        "POST",
        "/exam/sessions",
        headers={"content-type": "application/json"},
        body=json.dumps({"student_id": "eve", "problem_id": "sum-two-numbers", "duration_seconds": 600}).encode("utf-8"),
    )
    assert sc_start == 200
    sess = json.loads(start_body)
    session_id = sess["session_id"]
    assert sess["status"] == "active"
    assert 590 <= sess["remaining_seconds"] <= 600

    # 2. Record tab-switch telemetry events
    sc_tel, _, tel_body = _asgi_request(
        app,
        "POST",
        "/exam/telemetry",
        headers={"content-type": "application/json"},
        body=json.dumps({"session_id": session_id, "event_type": "tab_hidden", "detail": "switched tab"}).encode("utf-8"),
    )
    assert sc_tel == 202
    assert json.loads(tel_body)["tab_switch_count"] == 1

    # 3. Submit while active -> accepted with SHA-256 audit digest and tab_switch_count
    source = "a, b = map(int, input().split())\nprint(a + b)\n"
    sc_sub, _, sub_body = _asgi_request(
        app,
        "POST",
        "/submissions",
        headers={"content-type": "application/json"},
        body=json.dumps(
            {
                "problem_id": "sum-two-numbers",
                "student_id": "eve",
                "source_code": source,
                "exam_session_id": session_id,
            }
        ).encode("utf-8"),
    )
    assert sc_sub == 202
    sub_json = json.loads(sub_body)
    assert sub_json["exam_session_id"] == session_id
    assert sub_json["tab_switch_count"] == 1
    assert sub_json["code_sha256"] == compute_code_sha256(source)

    # 4. Proctor lock blocks subsequent submissions with 403, unlock restores access
    sc_lock, _, lock_body = _asgi_request(
        app,
        "POST",
        f"/exam/sessions/{session_id}/lock",
        headers={"content-type": "application/json"},
        body=json.dumps({"locked": True, "reason": "Proctor pause"}).encode("utf-8"),
    )
    assert sc_lock == 200 and json.loads(lock_body)["status"] == "locked"

    sc_blocked, _, blocked_body = _asgi_request(
        app,
        "POST",
        "/submissions",
        headers={"content-type": "application/json"},
        body=json.dumps(
            {
                "problem_id": "sum-two-numbers",
                "student_id": "eve",
                "source_code": source,
                "exam_session_id": session_id,
            }
        ).encode("utf-8"),
    )
    assert sc_blocked == 403
    assert "Proctor pause" in json.loads(blocked_body)["detail"]

    _asgi_request(
        app,
        "POST",
        f"/exam/sessions/{session_id}/lock",
        headers={"content-type": "application/json"},
        body=json.dumps({"locked": False, "reason": "Resumed"}).encode("utf-8"),
    )

    # 5. Server timer expiration blocks submissions with 403
    stored_sess = telemetry.get_session(session_id)
    assert stored_sess is not None
    stored_sess.expires_at = time_mod.time() - 5.0
    telemetry._save_session(stored_sess)

    sc_expired, _, expired_body = _asgi_request(
        app,
        "POST",
        "/submissions",
        headers={"content-type": "application/json"},
        body=json.dumps(
            {
                "problem_id": "sum-two-numbers",
                "student_id": "eve",
                "source_code": source,
                "exam_session_id": session_id,
            }
        ).encode("utf-8"),
    )
    assert sc_expired == 403
    assert "expired" in json.loads(expired_body)["detail"].lower()

    # 6. Faculty telemetry feed surfaces session, tab switches, and blocked audit events
    sc_fac_tel, _, fac_tel_body = _asgi_request(app, "GET", "/faculty/telemetry")
    assert sc_fac_tel == 200
    fac_sessions = json.loads(fac_tel_body)["sessions"]
    assert len(fac_sessions) == 1
    assert fac_sessions[0]["status"] == "expired"
    assert fac_sessions[0]["tab_switch_count"] == 1
    assert fac_sessions[0]["submission_count"] == 1


def test_durable_sqlite_persistence_disconnects_threshold_and_gradebook(tmp_path: Path) -> None:
    """Verify SQLite persistence across restarts, disconnect telemetry, AST threshold, and CSV/JSON export."""
    pytest.importorskip("fastapi")
    import csv
    import io
    from backend.app import create_app
    from backend.exam_telemetry import ExamTelemetryStore
    from backend.persistence import SQLiteStore

    class StubRunner:
        def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
            a, b = map(int, stdin_data.split())
            return SandboxResult(status="ok", stdout=f"{a + b}\n", stderr="", duration_ms=2.0)

    db_file = tmp_path / "data" / "codelab.db"
    problems_dir = Path(__file__).resolve().parent

    # Instance 1: Create sessions, record disconnect, submit two similar solutions & one distinct
    store_1 = SQLiteStore(db_file)
    worker_1 = QueueWorker(runner=StubRunner(), problems_dir=problems_dir, force_memory=True, storage=store_1)
    tel_1 = ExamTelemetryStore(force_memory=True, storage=store_1)
    app_1 = create_app(
        worker=worker_1,
        problems_dir=problems_dir,
        uploads_dir=tmp_path / "uploads",
        telemetry_store=tel_1,
        db_path=None,
        start_worker=False,
    )

    _, _, s1_body = _asgi_request(
        app_1,
        "POST",
        "/exam/sessions",
        headers={"content-type": "application/json"},
        body=json.dumps({"student_id": "stu_a", "problem_id": "sum-two-numbers"}).encode("utf-8"),
    )
    sess_a_id = json.loads(s1_body)["session_id"]
    _, _, dis_body = _asgi_request(
        app_1,
        "POST",
        "/exam/telemetry",
        headers={"content-type": "application/json"},
        body=json.dumps({"session_id": sess_a_id, "event_type": "client_disconnect", "detail": "offline"}).encode("utf-8"),
    )
    assert json.loads(dis_body)["disconnect_count"] == 1
    _, _, rec_body = _asgi_request(
        app_1,
        "POST",
        "/exam/telemetry",
        headers={"content-type": "application/json"},
        body=json.dumps({"session_id": sess_a_id, "event_type": "client_reconnect", "detail": "online"}).encode("utf-8"),
    )
    assert json.loads(rec_body)["reconnect_count"] == 1

    submissions = [
        ("stu_a", "x, y = map(int, input().split())\nprint(x + y)\n", sess_a_id),
        ("stu_b", "p, q = map(int, input().split())\nprint(p + q)\n", None),
        ("stu_c", "nums = [int(v) for v in input().split()]\ntotal = 0\nfor n in nums:\n    total += n\nprint(total)\n", None),
    ]
    for student, code, sid in submissions:
        payload = {"problem_id": "sum-two-numbers", "student_id": student, "source_code": code}
        if sid:
            payload["exam_session_id"] = sid
        sc, _, _ = _asgi_request(
            app_1, "POST", "/submissions", headers={"content-type": "application/json"}, body=json.dumps(payload).encode("utf-8")
        )
        assert sc == 202

    while worker_1.process_next() is not None:
        pass

    # Instance 2: Simulate fresh app/process restart reading from the same SQLite database
    store_2 = SQLiteStore(db_file)
    worker_2 = QueueWorker(runner=StubRunner(), problems_dir=problems_dir, force_memory=True, storage=store_2)
    tel_2 = ExamTelemetryStore(force_memory=True, storage=store_2)
    app_2 = create_app(
        worker=worker_2,
        problems_dir=problems_dir,
        uploads_dir=tmp_path / "uploads",
        telemetry_store=tel_2,
        db_path=None,
        start_worker=False,
    )

    # 1. Threshold filtering: min_similarity=0.95 returns only the exact-structure stu_a vs stu_b pair
    sc_fac, _, fac_body = _asgi_request(
        app_2,
        "GET",
        "/faculty/submissions?similarity_threshold=0.95&min_similarity=0.95",
    )
    assert sc_fac == 200
    fac_json = json.loads(fac_body)
    assert len(fac_json["submissions"]) == 3
    assert len(fac_json["top_similarity_pairs"]) == 1
    pair = fac_json["top_similarity_pairs"][0]
    assert {pair["student_a"], pair["student_b"]} == {"stu_a", "stu_b"}
    assert pair["flagged"] is True
    assert "not proof of cheating" in pair["review_note"].lower()

    # 2. Gradebook export in JSON and CSV formats retains persisted records & disconnect counts
    sc_gb_json, _, gb_json_body = _asgi_request(app_2, "GET", "/faculty/gradebook?format=json")
    assert sc_gb_json == 200
    gb_data = json.loads(gb_json_body)
    assert gb_data["exported_count"] == 3
    stu_a_row = [r for r in gb_data["gradebook"] if r["student_id"] == "stu_a"][0]
    assert stu_a_row["score"] == 100.0
    assert stu_a_row["disconnect_count"] == 1
    assert stu_a_row["reconnect_count"] == 1
    assert stu_a_row["started_at"] is not None

    # 3. Student submission history endpoint returns filtered history with run timestamps
    sc_hist, _, hist_body = _asgi_request(app_2, "GET", "/submissions?student_id=stu_a&problem_id=sum-two-numbers")
    assert sc_hist == 200
    hist_json = json.loads(hist_body)
    assert hist_json["count"] == 1
    assert hist_json["submissions"][0]["verdict"] == "AC"
    assert hist_json["submissions"][0]["started_at"] is not None
    assert hist_json["submissions"][0]["completed_at"] >= hist_json["submissions"][0]["started_at"]

    sc_gb_csv, csv_headers, gb_csv_body = _asgi_request(app_2, "GET", "/faculty/gradebook?format=csv")
    assert sc_gb_csv == 200
    assert "text/csv" in csv_headers.get("content-type", "")
    csv_rows = list(csv.DictReader(io.StringIO(gb_csv_body.decode("utf-8"))))
    assert len(csv_rows) == 3
    assert any(r["student_id"] == "stu_a" and r["disconnect_count"] == "1" for r in csv_rows)


def test_worker_pool_concurrency_and_artifacts(tmp_path: Path) -> None:
    """Verify multi-thread worker pool drains concurrent jobs and saves JSON artifacts."""
    pytest.importorskip("fastapi")
    import time as time_mod
    from backend.app import create_app
    from backend.persistence import SQLiteStore

    class SlowStubRunner:
        def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
            time_mod.sleep(0.02)
            a, b = map(int, stdin_data.split())
            return SandboxResult(status="ok", stdout=f"{a + b}\n", stderr="", duration_ms=20.0)

    problems_dir = Path(__file__).resolve().parent
    artifacts_dir = tmp_path / "artifacts"
    db_file = tmp_path / "data" / "pool.db"
    worker = QueueWorker(
        runner=SlowStubRunner(),
        problems_dir=problems_dir,
        force_memory=True,
        storage=SQLiteStore(db_file),
        artifacts_dir=artifacts_dir,
        worker_count=4,
    )
    app = create_app(
        worker=worker,
        problems_dir=problems_dir,
        uploads_dir=tmp_path / "uploads",
        artifacts_dir=artifacts_dir,
        db_path=None,
        start_worker=False,
    )

    worker.start_background(poll_interval=0.01)
    try:
        health = worker.health_summary()
        assert health["worker_pool_size"] == 4
        assert health["active_workers"] == 4
        assert health["worker_alive"] is True

        sub_ids = []
        for idx in range(8):
            payload = json.dumps(
                {
                    "problem_id": "sum-two-numbers",
                    "student_id": f"pool-{idx}",
                    "source_code": "a, b = map(int, input().split())\nprint(a + b)\n",
                }
            ).encode("utf-8")
            sc, _, body = _asgi_request(
                app, "POST", "/submissions", headers={"content-type": "application/json"}, body=payload
            )
            assert sc == 202
            sub_ids.append(json.loads(body)["submission_id"])

        deadline = time_mod.time() + 5.0
        while time_mod.time() < deadline:
            if all(worker.get_result(sid) and worker.get_result(sid).status == "completed" for sid in sub_ids):
                break
            time_mod.sleep(0.05)

        for sid in sub_ids:
            sc_poll, _, poll_body = _asgi_request(app, "GET", f"/submissions/{sid}")
            assert sc_poll == 200
            polled = json.loads(poll_body)
            assert polled["status"] == "completed"
            assert polled["score"] == 100.0
            assert polled["artifact_url"] == f"/artifacts/{sid}.json"

            sc_art, _, art_body = _asgi_request(app, "GET", polled["artifact_url"])
            assert sc_art == 200
            assert json.loads(art_body)["submission_id"] == sid
    finally:
        worker.stop()


def test_language_selector_and_simple_test_cases(tmp_path: Path) -> None:
    """Verify multi-language sandbox command building and submission language propagation."""
    pytest.importorskip("fastapi")
    from backend.app import create_app

    runner = SandboxRunner()
    assert "gcc /sandbox/code/solution.c" in " ".join(runner.build_docker_command(tmp_path, "c1", language="c"))
    assert "g++ /sandbox/code/solution.cpp" in " ".join(runner.build_docker_command(tmp_path, "c2", language="cpp"))
    assert "javac -d /tmp /sandbox/code/Main.java" in " ".join(runner.build_docker_command(tmp_path, "c3", language="java"))
    assert "node /sandbox/code/solution.js" in " ".join(runner.build_docker_command(tmp_path, "c4", language="javascript"))

    class LangStubRunner:
        def run(self, source_code: str, stdin_data: str = "", language: str = "python") -> SandboxResult:
            a, b = map(int, stdin_data.split())
            return SandboxResult(status="ok", stdout=f"{a + b}\n", stderr="", duration_ms=1.0)

    problems_dir = Path(__file__).resolve().parent
    worker = QueueWorker(runner=LangStubRunner(), problems_dir=problems_dir, force_memory=True)
    app = create_app(worker=worker, problems_dir=problems_dir, uploads_dir=tmp_path / "uploads", db_path=None, start_worker=False)

    sc, _, body = _asgi_request(
        app,
        "POST",
        "/submissions",
        headers={"content-type": "application/json"},
        body=json.dumps(
            {
                "problem_id": "sum-two-numbers",
                "language": "cpp",
                "student_id": "lang-stu",
                "source_code": "#include <iostream>\nint main(){return 0;}",
            }
        ).encode("utf-8"),
    )
    assert sc == 202
    sub_json = json.loads(body)
    assert sub_json["language"] == "cpp"
    worker.process_next()
    sc_get, _, get_body = _asgi_request(app, "GET", f"/submissions/{sub_json['submission_id']}")
    assert sc_get == 200
    assert json.loads(get_body)["language"] == "cpp"


def test_role_protected_deletions_and_student_history_removal(tmp_path) -> None:
    """Only staff may delete problems/test cases/uploaded assets; students may delete only their own submission history."""
    from backend.app import create_app
    from backend.persistence import SQLiteStore

    class StubRunner:
        def run(self, source_code: str, stdin_data: str = "") -> SandboxResult:
            return SandboxResult(status="ok", stdout=stdin_data, stderr="", duration_ms=5.0)

    problems_dir = tmp_path / "problems"
    uploads_dir = tmp_path / "uploads"
    artifacts_dir = tmp_path / "artifacts"
    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    worker = QueueWorker(
        force_memory=True,
        runner=StubRunner(),
        problems_dir=problems_dir,
        storage=SQLiteStore(tmp_path / "delete_roles.db"),
        artifacts_dir=artifacts_dir,
    )
    app = create_app(
        worker=worker,
        problems_dir=problems_dir,
        frontend_dir=frontend_dir,
        uploads_dir=uploads_dir,
        start_worker=False,
    )

    # 1. Teacher creates a problem with uploaded file + 1 test case via multipart/form-data
    boundary = "----CodeLabDeleteBoundary"
    cases_json = json.dumps([
        {"name": "tc1", "stdin": "2\n", "expected_stdout": "2\n", "hidden": False}
    ])
    multipart_body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="title"\r\n\r\nDelete Guard Test\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="description"\r\n\r\nCheck role permissions on delete.\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="grading_mode"\r\n\r\ntest_case\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="execution_mode"\r\n\r\nauto_grade\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="test_cases"\r\n\r\n{cases_json}\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="manual_file"; filename="lab_note.txt"\r\n'
        f"Content-Type: text/plain\r\n\r\nReference manual\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")

    sc_create, _, body_create = _asgi_request(
        app,
        "POST",
        "/problems",
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
        body=multipart_body,
    )
    assert sc_create == 201
    prob = json.loads(body_create)
    prob_id = prob["id"]
    assert len(list(uploads_dir.iterdir())) == 1

    # 2. Student submits code
    sub_payload = json.dumps({
        "student_id": "stu_owner",
        "problem_id": prob_id,
        "source_code": "print(input())\n",
        "language": "python",
    }).encode("utf-8")
    sc_sub, _, body_sub = _asgi_request(
        app,
        "POST",
        "/submissions",
        headers={"content-type": "application/json"},
        body=sub_payload,
    )
    assert sc_sub == 202
    sub_id = json.loads(body_sub)["submission_id"]
    worker.process_next()
    assert (artifacts_dir / f"{sub_id}.json").exists()

    # 3. Student/non-staff cannot list faculty problems or delete problems, test cases, or uploaded assets
    assert _asgi_request(app, "GET", "/faculty/problems")[0] == 403
    assert _asgi_request(app, "DELETE", f"/problems/{prob_id}/test-cases/tc1")[0] == 403
    assert _asgi_request(app, "DELETE", f"/problems/{prob_id}/manual-asset")[0] == 403
    assert _asgi_request(app, "DELETE", f"/problems/{prob_id}")[0] == 403

    # 4. Another student cannot delete stu_owner's history; owning student can
    assert _asgi_request(app, "DELETE", f"/submissions/{sub_id}?student_id=other_stu")[0] == 403
    sc_del_sub, _, body_del_sub = _asgi_request(
        app, "DELETE", f"/submissions/{sub_id}?student_id=stu_owner"
    )
    assert sc_del_sub == 200
    assert json.loads(body_del_sub)["deleted"] is True
    assert _asgi_request(app, "GET", f"/submissions/{sub_id}")[0] == 404
    assert not (artifacts_dir / f"{sub_id}.json").exists()

    # 5. Staff CAN list faculty problems, delete uploaded asset, delete test case (converting to sandbox_review), and delete problem
    sc_fac, _, fac_body = _asgi_request(app, "GET", "/faculty/problems", headers={"x-role": "staff"})
    assert sc_fac == 200
    assert any(p.get("id") == prob_id for p in json.loads(fac_body)["problems"])

    sc_del_asset, _, _ = _asgi_request(
        app, "DELETE", f"/problems/{prob_id}/manual-asset", headers={"x-role": "staff"}
    )
    assert sc_del_asset == 200
    assert len(list(uploads_dir.iterdir())) == 0

    sc_del_case, _, _ = _asgi_request(
        app, "DELETE", f"/problems/{prob_id}/test-cases/tc1", headers={"x-role": "staff"}
    )
    assert sc_del_case == 200
    updated_prob = json.loads((problems_dir / f"{prob_id}.json").read_text(encoding="utf-8"))
    assert updated_prob["test_cases"] == []
    assert updated_prob["grading_mode"] == "sandbox_review"

    sc_del_prob, _, _ = _asgi_request(
        app, "DELETE", f"/problems/{prob_id}", headers={"x-role": "staff"}
    )
    assert sc_del_prob == 200
    assert not (problems_dir / f"{prob_id}.json").exists()








