"""Single unified server: FastAPI (/health, /extract, /jobs, /outputs) + Web UI (/) on one port."""
import json
import logging
import secrets
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import anyio
import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles

from src.config import Settings, setup_logging
from src.pipeline import Pipeline
from src.ratelimit import RateLimiter

settings = Settings()
setup_logging(settings)
pipeline = Pipeline(settings)
log = logging.getLogger("api")
limiter = RateLimiter(
    settings.extract_rate_per_minute,
    settings.extract_max_concurrent_per_key,
    settings.extract_max_queued,
    settings.auth_max_attempts_per_minute_ip,
)

# Cached llama health: refreshed in one background thread so /health (and SSE)
# never hammer llama-server per request.
_STATUS: dict[str, bool] = {"ocr_server": False, "llm_server": False}
_STATUS_LOCK = threading.Lock()


def _refresh_status() -> dict:
    state = {
        "ocr_server": pipeline.manager.healthy(settings.ocr),
        "llm_server": pipeline.manager.healthy(settings.llm),
    }
    with _STATUS_LOCK:
        _STATUS.update(state)
    return state


def _status_loop() -> None:
    while True:
        _refresh_status()
        time.sleep(5)


_refresh_status()
threading.Thread(target=_status_loop, daemon=True).start()

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_INDEX = STATIC_DIR / "index.html"

app = FastAPI(title="Offline OCR API", docs_url=None, redoc_url=None)  # Disable CDN-hosted docs
app.add_middleware(GZipMiddleware, minimum_size=500)
if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials="*" not in settings.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )


class _RequestContextMiddleware:
    """Attach a per-request ID and expand AnyIO threadpool for sync endpoints."""

    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            if settings.sync_threadpool > 0:
                anyio.to_thread.current_default_thread_limiter().total_tokens = settings.sync_threadpool
            headers = dict(scope.get("headers") or [])
            raw_rid = headers.get(b"x-request-id", b"").decode("latin-1").strip()
            req_id = raw_rid or f"req_{uuid.uuid4().hex[:12]}"
            scope.setdefault("state", {})["request_id"] = req_id

            async def _send(message):
                if message["type"] == "http.response.start":
                    hdrs = list(message.get("headers") or [])
                    hdrs.append((b"x-request-id", req_id.encode("latin-1")))
                    message["headers"] = hdrs
                await send(message)

            await self.app(scope, receive, _send)
            return
        await self.app(scope, receive, send)


app.add_middleware(_RequestContextMiddleware)


class CachedStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        resp = await super().get_response(path, scope)
        if resp.status_code == 200 and path.replace("\\", "/").lstrip("/").startswith("vendor/"):
            resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return resp


app.mount("/static", CachedStaticFiles(directory=STATIC_DIR), name="static")
basic_auth = HTTPBasic(auto_error=False)

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
_START_LOCK = threading.Lock()


def _req_id(request: Request | None) -> str:
    if request is None:
        return f"req_{uuid.uuid4().hex[:12]}"
    return getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:12]}")


def api_ok(data: dict | None = None, message: str | None = None, request_id: str | None = None) -> dict:
    body: dict = {"success": True}
    if request_id:
        body["request_id"] = request_id
    if message is not None:
        body["message"] = message
    if data is not None:
        body["data"] = data
    return body


def api_err(
    message: str,
    code: str = "error",
    details=None,
    request_id: str | None = None,
    retryable: bool = False,
) -> dict:
    err: dict = {"code": code, "message": message, "retryable": retryable}
    if details is not None:
        err["details"] = details
    body: dict = {"success": False, "message": message, "error": err}
    if request_id:
        body["request_id"] = request_id
    return body


@app.exception_handler(HTTPException)
def http_exception_handler(request: Request, exc: HTTPException):
    code_map = {
        400: "BAD_REQUEST",
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        413: "FILE_TOO_LARGE",
        415: "UNSUPPORTED_MEDIA_TYPE",
        422: "UNPROCESSABLE_ENTITY",
        429: "RATE_LIMITED",
        503: "SERVICE_UNAVAILABLE",
        504: "PROCESSING_TIMEOUT",
    }
    return JSONResponse(
        status_code=exc.status_code,
        content=api_err(
            str(exc.detail),
            code=code_map.get(exc.status_code, f"HTTP_{exc.status_code}"),
            request_id=_req_id(request),
            retryable=exc.status_code in (429, 503, 504),
        ),
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=api_err("Validation error", code="VALIDATION_ERROR", details=exc.errors(), request_id=_req_id(request)),
    )


@app.exception_handler(Exception)
def unhandled_exception_handler(request: Request, exc: Exception):
    log.exception("unhandled error [%s]: %s", _req_id(request), exc)
    return JSONResponse(
        status_code=500,
        content=api_err("Internal server error", code="INTERNAL_ERROR", request_id=_req_id(request)),
    )


def auth(
    request: Request,
    credentials: HTTPBasicCredentials | None = Depends(basic_auth),
) -> str | None:
    """Authenticate API requests via HTTP Basic credentials (UI_USER / UI_PASSWORD)."""
    if not (settings.ui_user and settings.ui_password):
        return None
    if (
        credentials is not None
        and secrets.compare_digest(credentials.username.encode(), settings.ui_user.encode())
        and secrets.compare_digest(credentials.password.encode(), settings.ui_password.encode())
    ):
        return credentials.username
    ip = request.client.host if request.client else "unknown"
    allowed, retry_after = limiter.record_auth_failure(ip)
    if not allowed:
        raise HTTPException(
            429, "Too many failed authentication attempts", headers={"Retry-After": str(retry_after)}
        )
    raise HTTPException(
        401,
        "Invalid credentials",
        headers={"WWW-Authenticate": "Basic"},
    )


def check_ui_auth(credentials: HTTPBasicCredentials | None = Depends(basic_auth)) -> None:
    if not (settings.ui_user and settings.ui_password):
        return
    valid = (
        credentials is not None
        and secrets.compare_digest(credentials.username.encode(), settings.ui_user.encode())
        and secrets.compare_digest(credentials.password.encode(), settings.ui_password.encode())
    )
    if not valid:
        raise HTTPException(
            status_code=401,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Basic"},
        )


def _save_uploads(files: list[UploadFile], tmp_dir: Path, max_mb: int | None = None) -> list[Path]:
    limit_mb = max_mb if max_mb is not None else settings.max_file_mb
    paths, limit = [], limit_mb * 1024 * 1024
    for n, upload in enumerate(files):
        # Never trust client-supplied filenames as filesystem paths
        name = Path((upload.filename or "file").replace("\\", "/")).name
        folder = tmp_dir / str(n)
        folder.mkdir()
        target, size = folder / name, 0
        with open(target, "wb") as out:
            while block := upload.file.read(1 << 20):
                size += len(block)
                if size > limit:
                    raise HTTPException(413, f"{name}: file exceeds {limit_mb} MB limit")
                out.write(block)
        paths.append(target)
    return paths


def _serialize_result(result) -> dict:
    return {"answer": result.answer}


@app.get("/", response_class=HTMLResponse, dependencies=[Depends(check_ui_auth)])
def index():
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    with _STATUS_LOCK:
        state = dict(_STATUS)
    return api_ok({"status": "ok", **state})


@app.get("/health/live")
def health_live(request: Request):
    return api_ok({"status": "alive"}, request_id=_req_id(request))


@app.get("/health/ready")
def health_ready(request: Request):
    ocr_up = pipeline.manager.healthy(settings.ocr)
    if not ocr_up:
        raise HTTPException(503, "OCR model server is not ready")
    return api_ok({"status": "ready", "ocr_server": True}, request_id=_req_id(request))


@app.get("/health/stream", dependencies=[Depends(check_ui_auth)])
def health_stream(once: bool = False):
    def _events():
        last_state = None
        last_ping = time.monotonic()
        while True:
            with _STATUS_LOCK:
                state = dict(_STATUS)
            if state != last_state:
                last_state = state
                yield f"data: {json.dumps(state)}\n\n"
                last_ping = time.monotonic()
            elif time.monotonic() - last_ping >= 15:
                yield ": keepalive\n\n"
                last_ping = time.monotonic()
            if once:
                break
            time.sleep(2)

    return StreamingResponse(
        _events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/servers/start", dependencies=[Depends(check_ui_auth)])
def start_servers():
    ocr_up = pipeline.manager.healthy(settings.ocr)
    llm_up = settings.model_swap or pipeline.manager.healthy(settings.llm)
    if not (ocr_up and llm_up):
        def _boot():
            try:
                with _START_LOCK:
                    pipeline.manager.ensure(settings.ocr)
                    if not settings.model_swap:
                        pipeline.manager.ensure(settings.llm)
            except Exception:
                log.exception("failed to start llama-server")

        threading.Thread(target=_boot, daemon=True).start()
    return api_ok({
        "status": "ok" if (ocr_up and llm_up) else "starting",
        "ocr_server": ocr_up,
        "llm_server": pipeline.manager.healthy(settings.llm),
        "model_swap": settings.model_swap,
    })


@app.post("/extract")
def extract(
    request: Request,
    files: list[UploadFile] = File(...),
    prompt: str = Form(""),
    output_format: str = Form("auto"),
    ocr_mode: str = Form("auto"),
    visual: bool = Form(False),
    page_range: str = Form(""),
    identity: str | None = Depends(auth),
):
    ip = request.client.host if request.client else "unknown"
    who = identity or ip
    allowed, retry_after, remaining = limiter.admit(who)
    if not allowed:
        raise HTTPException(
            429,
            "Rate limit exceeded; retry later",
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Limit": str(limiter.per_minute),
                "X-RateLimit-Remaining": str(remaining),
            },
        )
    outputs_folder: Path | None = None
    try:
        # TemporaryDirectory removes the upload files/folders on exit, success or error.
        with tempfile.TemporaryDirectory(dir=settings.data_dir / "tmp") as tmp:
            paths = _save_uploads(files, Path(tmp))
            try:
                result = pipeline.run(paths, prompt, output_format, ocr_mode, visual, page_range=page_range)
            except ValueError as exc:
                raise HTTPException(400, str(exc))
            except Exception:
                log.exception("job failed")
                raise HTTPException(500, "Processing failed; check server logs")
            data = _serialize_result(result)  # answer is in memory before cleanup below
            if result.files:
                outputs_folder = result.files[0].parent
        return api_ok(data)
    finally:
        limiter.release(who)
        if outputs_folder is not None:
            shutil.rmtree(outputs_folder, ignore_errors=True)


@app.post("/jobs/extract", dependencies=[Depends(check_ui_auth), Depends(auth)])
def create_extract_job(
    files: list[UploadFile] = File(...),
    prompt: str = Form(""),
    output_format: str = Form("auto"),
    ocr_mode: str = Form("auto"),
    visual: bool = Form(False),
    page_range: str = Form(""),
):
    job_id = uuid.uuid4().hex[:12]
    tmp_dir = Path(tempfile.mkdtemp(dir=settings.data_dir / "tmp"))
    try:
        paths = _save_uploads(files, tmp_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    with JOBS_LOCK:
        if len(JOBS) > 50:
            for old in list(JOBS)[: len(JOBS) - 50]:
                JOBS.pop(old, None)
        JOBS[job_id] = {"status": "running", "stage": "Queued...", "result": None, "error": None}

    def _run():
        outputs_folder: Path | None = None
        try:
            def _progress(msg: str):
                with JOBS_LOCK:
                    if job_id in JOBS:
                        JOBS[job_id]["stage"] = msg

            result = pipeline.run(
                paths, prompt, output_format, ocr_mode, visual, page_range=page_range, progress=_progress
            )
            if result.files:
                outputs_folder = result.files[0].parent
            with JOBS_LOCK:
                JOBS[job_id] = {"status": "done", "stage": "Completed", "result": _serialize_result(result), "error": None}
        except Exception as exc:
            log.exception("background job %s failed", job_id)
            with JOBS_LOCK:
                JOBS[job_id] = {"status": "error", "stage": "Failed", "result": None, "error": str(exc)}
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            if outputs_folder is not None:
                shutil.rmtree(outputs_folder, ignore_errors=True)

    threading.Thread(target=_run, daemon=True).start()
    return api_ok({"job_id": job_id, "status": "running"})


@app.get("/jobs/{job_id}", dependencies=[Depends(check_ui_auth), Depends(auth)])
def get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return api_ok(job)


def main() -> None:
    if settings.host not in ("127.0.0.1", "localhost"):
        if not settings.api_key:
            raise SystemExit("APP_HOST is exposed on network: set API_KEY in .env")
        if not (settings.ui_user and settings.ui_password):
            raise SystemExit("APP_HOST is exposed on network: set UI_USER and UI_PASSWORD in .env")
    print(f"Server running at http://{settings.host}:{settings.api_port}", flush=True)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.api_port,
        access_log=settings.access_log,
        log_level=settings.console_log_level.lower(),
    )


if __name__ == "__main__":
    main()
