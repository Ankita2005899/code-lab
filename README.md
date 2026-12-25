# Sandboxed Code Lab + Live Diff Grader

Offline-first Python coding lab and automated grading platform built with **FastAPI**, **Docker**, **Redis** (with automatic in-memory fallback), and Python's standard **`ast` / `difflib`** modules.

---

## Project Structure

```text
code-lab/
├── backend/
│   ├── __init__.py
│   ├── app.py              # FastAPI routes, uploads, gradebooks & static serving
│   ├── queue_worker.py     # Concurrent worker pool (Redis + SQLite/memory fallback)
│   ├── sandbox_runner.py   # Hardened Docker runner (AC, WA, TLE, MLE, RE)
│   ├── grader.py           # Test-case & sandbox_review grader + hidden redaction
│   ├── diff_checker.py     # Exact/normalized line diff & AST/token similarity
│   ├── exam_telemetry.py   # Server-side exam timers, tab/disconnect logs, SHA-256 audit
│   └── persistence.py      # Durable SQLite WAL storage across restarts
├── frontend/
│   ├── index.html          # Bright animated Student Workspace + History & Telemetry
│   ├── teacher.html        # Faculty Console (Problem Builder, Similarity Table, Audit)
│   └── styles.css          # Offline-ready bright light theme & reduced-motion CSS
├── tests/
│   ├── sample_problem.json # 4-case seed problem (public + hidden edge case)
│   ├── smoke_test.py       # Standalone quick smoke test (pass, TLE, RE, AST diff)
│   └── test_grader_local.py# Full offline pytest suite (13 tests)
├── docker/
│   └── Dockerfile.python   # Minimal Python 3.12 non-root sandbox image
└── requirements.txt
```

---

## 1. Setup in VS Code (PowerShell)

Open `code-lab/` in VS Code and create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Air-gapped lab tip:** On a connected machine, download wheels once (`pip download -r requirements.txt -d wheelhouse`), copy `wheelhouse/` to lab PCs, and install offline with:
> `pip install --no-index --find-links wheelhouse -r requirements.txt`

---

## 2. Start Redis (or Use Automatic In-Memory Fallback)

### Option A — Local Redis via Docker (Recommended for persistence & multi-worker scaling)
```powershell
docker run -d --name code-lab-redis -p 6379:6379 redis:7-alpine
```

### Option B — Zero-Redis Fallback Mode (Quick Local Testing)
Do nothing—if `redis://localhost:6379/0` is not running, `QueueWorker` automatically switches to its thread-safe in-memory queue (`"queue_backend": "memory"` in `GET /health`).

---

## 3. Build the Docker Sandbox Image

Build the unprivileged Python 3.12 sandbox image (`code-lab-python:3.12`):

```powershell
docker build -t code-lab-python:3.12 -f docker/Dockerfile.python .
```

Verify the hardened image runs offline and read-only:

```powershell
docker run --rm --network=none --read-only code-lab-python:3.12 python3 -c "print('sandbox ok')"
```

### Air-Gapped `.tar` Transfer (No Internet on Lab PCs)
```powershell
# On connected machine:
docker save -o code-lab-python.tar code-lab-python:3.12

# On each offline lab PC:
docker load -i code-lab-python.tar
```

---

## 4. Run the Server (Local or Classroom LAN)

Start FastAPI with an embedded concurrent worker pool (`CODE_LAB_WORKERS=4` by default) and durable SQLite + JSON artifact storage (`data/codelab.db`, `artifacts/`):

```powershell
# Local single-PC testing:
uvicorn backend.app:app --reload --port 8002

# Classroom / Lab LAN hosting (accessible by students on the local network):
$env:CODE_LAB_WORKERS="4"
uvicorn backend.app:app --host 0.0.0.0 --port 8002
```

Open in your browser:
- **Student Code Lab:** `http://127.0.0.1:8002/` (or `http://<HOST_LAN_IP>:8002/` on student PCs)
- **Faculty Live Diff Console:** `http://127.0.0.1:8002/teacher`
- **Health Check:** `http://127.0.0.1:8002/health`
- **Gradebook Exports:** `http://127.0.0.1:8002/faculty/gradebook?format=csv` and `?format=json`

### Optional Environment Variables (Offline / LAN Configuration)
- `CODE_LAB_WORKERS` (default `4`): Number of concurrent worker pool threads.
- `CODE_LAB_DATA_DIR` (default `data/`): SQLite database directory (`codelab.db`).
- `CODE_LAB_ARTIFACTS_DIR` (default `artifacts/`): Per-submission JSON report artifacts.
- `CODE_LAB_UPLOADS_DIR` (default `uploads/`): Teacher-uploaded lab-manual images and PDF/TXT/MD files.
- `CODE_LAB_PROBLEMS_DIR` (default `tests/`): Stored problem definition JSON files.
- `REDIS_URL` (default `redis://localhost:6379/0`): Optional Redis broker (falls back cleanly to in-memory + SQLite if unreachable).

*(Optional)* Run extra external worker processes when using Redis:

```powershell
python -m backend.queue_worker
```

---

## 5. Run Offline Smoke Tests

Run the quick 4-check standalone smoke script (normal pass, TLE, RE, AST similarity):

```powershell
python tests/smoke_test.py
```

Run the full mocked-Docker `pytest` suite (all 13 offline tests):

```powershell
python -m pytest -v tests/test_grader_local.py
```

---

## 6. Remaining Manual Setup Steps (Host Machine)

1. **Install & Start Docker Desktop** (not currently installed on `PATH` on this PC) so real student submissions execute inside isolated containers rather than returning `Docker executable 'docker' was not found`.
2. **Build the Sandbox Container Image** once Docker is running:
   ```powershell
   docker build -t code-lab-python:3.12 -f docker/Dockerfile.python .
   ```
3. *(Optional)* **Install `python-multipart` & Start Redis** for native Starlette form parsing and multi-process worker scaling:
   ```powershell
   pip install -r requirements.txt
   docker run -d --name code-lab-redis -p 6379:6379 redis:7-alpine
   ```
   *(If skipped, the built-in stdlib multipart parser, SQLite `data/codelab.db`, and in-memory queue fallback still work automatically.)*
4. **Firewall / LAN Port Allowance** if students connect from other lab PCs on `http://<HOST_LAN_IP>:8002/`.

---

## 6. 60-Burst Concurrency Notes & Test

### Architecture Behavior Under a 60-Student Burst
1. `POST /submissions` only validates input bounds (64 KB max) and enqueues a `SubmissionJob`, returning **HTTP `202`** in milliseconds rather than blocking web worker threads on Docker execution.
2. Each sandbox container enforces `--memory=128m --memory-swap=128m --cpus=0.5 --pids-limit=64 --network=none --read-only` and a strict timeout, protecting the host from infinite loops or memory bombs during a burst.
3. **Scaling workers safely:** With Redis running, launch 4–6 parallel `python -m backend.queue_worker` processes to drain 60 submissions quickly (~`512–768 MB` peak container RAM, ~`2–3` vCPUs). Keep `--uvicorn` workers decoupled from container execution so HTTP polling (`GET /submissions/{id}`) stays responsive.

### PowerShell 60-Burst Simulation Script
Run this against a live `uvicorn backend.app:app` server to enqueue 60 submissions concurrently:

```powershell
$jobs = 1..60 | ForEach-Object {
  $student = "student-$_"
  Start-Job -ScriptBlock {
    param($sid)
    $body = @{
      problem_id  = "sum-two-numbers"
      student_id  = $sid
      source_code = "a, b = map(int, input().split())`nprint(a + b)`n"
    } | ConvertTo-Json
    Invoke-RestMethod -Uri "http://127.0.0.1:8000/submissions" -Method Post -ContentType "application/json" -Body $body
  } -ArgumentList $student
}

$results = $jobs | Wait-Job | Receive-Job
$jobs | Remove-Job
Write-Host "Enqueued $($results.Count) submissions."

# Check faculty queue summary
(Invoke-RestMethod -Uri "http://127.0.0.1:8000/faculty/submissions?limit=100").submissions |
  Group-Object status | Select-Object Name, Count
```

---

## 7. 2-Minute Offline Demo Script

1. **0:00 – Start & Health Check:**
   - Start `uvicorn backend.app:app --reload` and open `http://127.0.0.1:8000/health` to confirm `{"status":"ok","queue_backend":"memory"}` (or `"redis"`).
2. **0:20 – Student Passing Run:**
   - Open `http://127.0.0.1:8000/`, set Student ID to `alice`, enter:
     ```python
     a, b = map(int, input().split())
     print(a + b)
     ```
   - Click **Run & Grade** and show status polling (`queued` → `completed`), `100% (4/4)` score, execution time in `ms`, and all 4 green test cards.
3. **0:50 – Hidden Case & Infinite Loop Protection:**
   - Change code to `print(999)` → show public cases display expected/actual live diff while `hidden_large_negatives` hides expected output.
   - Change code to `while True: pass` → show `FAIL (TLE)` with clean timeout diagnostics and zero hung containers.
4. **1:20 – Renamed Submission & Faculty Side-by-Side Diff:**
   - Set Student ID to `bob`, submit a variable-renamed version:
     ```python
     """Bob's sum solution."""
     x, y = map(int, input().split())
     total = x + y
     print(total)
     ```
   - Open `http://127.0.0.1:8000/teacher`, show `alice` and `bob` in **Live Student Submissions** and **Top Similarity Pairs** (`100.0%`), click **Compare Side-by-Side** to inspect the diff modal and point out the **faculty review disclaimer**.
