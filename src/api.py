"""Single unified server: FastAPI (/health, /extract, /outputs) + Web UI (/) on one port."""
import logging
import secrets
import tempfile
from pathlib import Path

import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles

from src.config import Settings, setup_logging
from src.pipeline import Pipeline

settings = Settings()
setup_logging(settings)
pipeline = Pipeline(settings)
log = logging.getLogger("api")

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_INDEX = STATIC_DIR / "index.html"
OUTPUTS_DIR = (settings.data_dir / "outputs").resolve()

app = FastAPI(title="Offline OCR API", docs_url=None, redoc_url=None)  # Disable CDN-hosted docs
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
basic_auth = HTTPBasic(auto_error=False)


def auth(x_api_key: str = Header(default="")) -> None:
    if settings.api_key and not secrets.compare_digest(x_api_key.encode(), settings.api_key.encode()):
        raise HTTPException(401, "Invalid API key")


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


@app.get("/", response_class=HTMLResponse, dependencies=[Depends(check_ui_auth)])
def index():
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/health")
def health():
    return {
        "status": "ok",
        "ocr_server": pipeline.manager.healthy(settings.ocr),
        "llm_server": pipeline.manager.healthy(settings.llm),
    }


@app.post("/servers/start", dependencies=[Depends(check_ui_auth)])
def start_servers():
    try:
        with pipeline.lock:
            pipeline.manager.ensure(settings.ocr)
            if not settings.model_swap:
                pipeline.manager.ensure(settings.llm)
    except Exception as exc:
        log.exception("failed to start llama-server")
        raise HTTPException(500, str(exc))
    return {
        "status": "ok",
        "ocr_server": pipeline.manager.healthy(settings.ocr),
        "llm_server": pipeline.manager.healthy(settings.llm),
        "model_swap": settings.model_swap,
    }


@app.post("/extract", dependencies=[Depends(auth)])
def extract(
    files: list[UploadFile] = File(...),
    prompt: str = Form(""),
    output_format: str = Form("auto"),
    ocr_mode: str = Form("auto"),
    visual: bool = Form(False),
):
    with tempfile.TemporaryDirectory(dir=settings.data_dir / "tmp") as tmp:
        paths, limit = [], settings.max_file_mb * 1024 * 1024
        for n, upload in enumerate(files):
            # Never trust client-supplied filenames as filesystem paths
            name = Path((upload.filename or "file").replace("\\", "/")).name
            folder = Path(tmp) / str(n)
            folder.mkdir()
            target, size = folder / name, 0
            with open(target, "wb") as out:
                while block := upload.file.read(1 << 20):
                    size += len(block)
                    if size > limit:
                        raise HTTPException(413, f"{name}: file exceeds {settings.max_file_mb} MB limit")
                    out.write(block)
            paths.append(target)
        try:
            result = pipeline.run(paths, prompt, output_format, ocr_mode, visual)
        except ValueError as exc:
            raise HTTPException(400, str(exc))
        except Exception:
            log.exception("job failed")
            raise HTTPException(500, "Processing failed; check server logs")
        return {
            "answer": result.answer,
            "extracted": result.extracted,
            "warnings": result.warnings,
            "files": [{"name": f.name, "url": f"/outputs/{f.parent.name}/{f.name}"} for f in result.files],
        }


@app.get("/outputs/{job_id}/{filename}", dependencies=[Depends(check_ui_auth)])
def download_output(job_id: str, filename: str):
    target = (OUTPUTS_DIR / job_id / filename).resolve()
    if not target.is_relative_to(OUTPUTS_DIR) or not target.is_file():
        raise HTTPException(404, "File not found")
    return FileResponse(target, filename=target.name)


def main() -> None:
    if settings.host not in ("127.0.0.1", "localhost"):
        if not settings.api_key:
            raise SystemExit("APP_HOST is exposed on network: set API_KEY in .env")
        if not (settings.ui_user and settings.ui_password):
            raise SystemExit("APP_HOST is exposed on network: set UI_USER and UI_PASSWORD in .env")
    uvicorn.run(app, host=settings.host, port=settings.api_port)


if __name__ == "__main__":
    main()
