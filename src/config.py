"""All settings loaded from .env. Platform (windows/linux) is resolved and validated here."""
import json
import logging
import os
import platform
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
RUNTIME_DIR = BASE_DIR / "src" / "runtime"
load_dotenv(BASE_DIR / ".env")


def _str(name: str, default: str = "") -> str:
    return (os.getenv(name) or "").strip() or default


def _int(name: str, default: int) -> int:
    return int(_str(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    return _str(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _path(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else BASE_DIR / p


def _platform() -> str:
    actual = "windows" if platform.system() == "Windows" else "linux"
    declared = _str("APP_PLATFORM", actual).lower()
    if declared not in {"windows", "linux"}:
        raise ValueError("APP_PLATFORM must be either 'windows' or 'linux'")
    if declared != actual:
        raise ValueError(f"APP_PLATFORM={declared}, but the host OS is '{actual}'. Fix .env.")
    return declared


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model: str
    mmproj: str
    port: int
    ctx: int
    max_tokens: int
    extra_args: str

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class Settings:
    def __init__(self) -> None:
        self.platform = _platform()
        default_bin = (
            "src/runtime/bin/llama/llama-server.exe"
            if self.platform == "windows"
            else "src/runtime/bin/llama/llama-server"
        )
        raw_bin = _str("LLAMA_SERVER_BIN", default_bin)
        self.server_bin = str(_path(raw_bin)) if ("/" in raw_bin or "\\" in raw_bin) else raw_bin
        self.autostart = _bool("LLAMA_AUTOSTART", True)
        self.model_swap = _bool("MODEL_SWAP", False)
        self.gpu_layers = _int("GPU_LAYERS", 99)
        self.start_timeout = _int("SERVER_START_TIMEOUT", 600)
        self.request_timeout = _int("REQUEST_TIMEOUT", 600)

        self.models_dir = _path(_str("MODELS_DIR", str(RUNTIME_DIR / "models")))
        manifest = self._manifest()
        self.ocr = self._spec("ocr", "OCR", manifest, 8081, 8192, 4096)
        self.llm = self._spec("llm", "LLM", manifest, 8082, 16384, 4096)
        self.ocr_prompt = _str("OCR_PROMPT", "Text Recognition:")

        self.max_file_mb = _int("MAX_FILE_MB", 100)
        self.max_pages = _int("MAX_PAGES", 200)
        self.max_pdf_pages = _int("MAX_PDF_PAGES", 10)  # PDFs: error (not truncate) above this
        self.max_prompt_chars = _int("MAX_PROMPT_CHARS", 4000)
        self.max_rows = _int("MAX_ROWS_PER_SHEET", 20000)
        self.max_visual_pages = _int("MAX_VISUAL_PAGES", 4)
        self.max_image_pixels = _int("MAX_IMAGE_PIXELS", 100_000_000)
        self.pdf_dpi = _int("PDF_DPI", 200)
        self.ocr_max_side = _int("OCR_MAX_SIDE", 2048)

        self.gpu_concurrency = _int("GPU_CONCURRENCY", 2)
        self.parser_version = _str("PARSER_VERSION", "1.1.0")
        self.production_mode = _bool("PRODUCTION_MODE", False)

        self.host = _str("APP_HOST", "127.0.0.1")
        self.api_port = _int("API_PORT", 8000)
        self.ui_user = _str("UI_USER")
        self.ui_password = _str("UI_PASSWORD")
        self.cors_origins = [o.strip() for o in _str("CORS_ORIGINS").split(",") if o.strip()]
        # Per-container safety rate limiting for /extract (not a global multi-container quota)
        self.extract_rate_per_minute = _int("EXTRACT_RATE_PER_MINUTE", 20)
        self.extract_max_concurrent_per_key = _int("EXTRACT_MAX_CONCURRENT_PER_KEY", 3)
        self.extract_max_queued = _int("EXTRACT_MAX_QUEUED", 100)
        self.auth_max_attempts_per_minute_ip = _int("AUTH_MAX_ATTEMPTS_PER_MINUTE_IP", 10)
        self.sync_threadpool = _int("SYNC_THREADPOOL", 256)
        self.log_max_bytes = _int("LOG_MAX_BYTES", 1_000_000)

        self.data_dir = _path(_str("DATA_DIR", str(RUNTIME_DIR / "data")))
        self.retention_hours = _int("RETENTION_HOURS", 168)  # 7 days; 0 disables expiry
        self.console_log_level = _str("CONSOLE_LOG_LEVEL", "WARNING").upper()
        self.access_log = _bool("ACCESS_LOG", False)
        self._validate()
        for sub in ("cache", "outputs", "logs", "tmp"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)

    def _validate(self) -> None:
        for name, val in (
            ("MAX_FILE_MB", self.max_file_mb),
            ("MAX_PAGES", self.max_pages),
            ("MAX_PDF_PAGES", self.max_pdf_pages),
            ("MAX_ROWS_PER_SHEET", self.max_rows),
            ("MAX_IMAGE_PIXELS", self.max_image_pixels),
            ("GPU_CONCURRENCY", self.gpu_concurrency),
        ):
            if val < 1:
                raise ValueError(f"{name} must be >= 1 (got {val})")
        if self.production_mode and not (self.ui_user and self.ui_password):
            raise ValueError("PRODUCTION_MODE=true requires UI_USER and UI_PASSWORD")

    def _manifest(self) -> dict:
        file = self.models_dir / "manifest.json"
        return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}

    def _spec(self, name, prefix, manifest, port, ctx, max_tokens) -> ModelSpec:
        entry = manifest.get(name, {})

        def resolve(key: str, env: str) -> str:
            value = _str(env) or entry.get(key, "")
            return str(_path(value)) if value else ""

        return ModelSpec(
            name=name,
            model=resolve("model", f"{prefix}_MODEL"),
            mmproj=resolve("mmproj", f"{prefix}_MMPROJ"),
            port=_int(f"{prefix}_PORT", port),
            ctx=_int(f"{prefix}_CTX", ctx),
            max_tokens=_int(f"{prefix}_MAX_TOKENS", max_tokens),
            extra_args=_str(f"{prefix}_EXTRA_ARGS"),
        )


class TruncatingFileHandler(RotatingFileHandler):
    """Single log file capped at maxBytes: rollover empties it instead of rotating backups."""

    def doRollover(self) -> None:
        if self.stream:
            self.stream.close()
            self.stream = None
        with open(self.baseFilename, "w", encoding=self.encoding or "utf-8"):
            pass  # truncate to empty; logging resumes into the fresh file
        self.mode = "a"
        if not self.delay:
            self.stream = self._open()


def setup_logging(settings: Settings) -> None:
    console = logging.StreamHandler()
    console.setLevel(settings.console_log_level)
    file_handler = TruncatingFileHandler(
        settings.data_dir / "logs" / "app.log",
        maxBytes=settings.log_max_bytes,
        backupCount=0,
        encoding="utf-8",
    )
    logging.basicConfig(
        level=_str("LOG_LEVEL", "INFO").upper(),
        handlers=[console, file_handler],
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
