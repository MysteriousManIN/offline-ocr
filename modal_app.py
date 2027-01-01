"""Modal live deployment: FastAPI + Web UI as a GPU web endpoint.

Deploy (first time):
    pip install modal
    modal setup                      # browser login, once
    modal secret create offline-ocr-secrets UI_USER=<user> UI_PASSWORD=<password>  # optional; skip for no auth
    modal deploy modal_app.py

Auth: /extract and /v1/extract accept X-API-Key, Authorization: Bearer <HMAC token>,
or explicit UI_USER/UI_PASSWORD Basic credentials (never Base64-derived keys).
Rate limiting in src/ratelimit.py is a per-container safety guard.
"""
import os
import threading
from pathlib import Path

import modal

APP_NAME = os.getenv("MODAL_APP_NAME", "offline-ocr")
GPU = os.getenv("MODAL_GPU", "T4")  # T4 (16 GB fits lite), L4/A10G (24 GB fits t4)
PROFILE = os.getenv("MODAL_PROFILE", "lite")
MINUTES = 60
MIN_CONTAINERS = int(os.getenv("MODAL_MIN_CONTAINERS", "0"))
MAX_CONTAINERS = int(os.getenv("MODAL_MAX_CONTAINERS", "1"))
SCALEDOWN_SECONDS = int(os.getenv("MODAL_SCALEDOWN_SECONDS", str(5 * MINUTES)))
MAX_CONCURRENT_INPUTS = int(os.getenv("MODAL_MAX_CONCURRENT_INPUTS", "16"))
GPU_CONCURRENCY = os.getenv("GPU_CONCURRENCY", "2")
WARMUP_LLM = os.getenv("MODAL_WARMUP_LLM", "false").lower() in {"1", "true", "yes"}
VOLUME_PATH = "/runtime"           # mounted Modal Volume: models/ + data/
CODE_PATH = "/workspace"
LLAMA_BIN = "/usr/local/bin/llama-server"

models_volume = modal.Volume.from_name("offline-ocr-runtime", create_if_missing=True)
# Optional HTTP Basic auth secret. Create it before deploying if auth is wanted:
#   modal secret create offline-ocr-secrets UI_USER=<user> UI_PASSWORD=<password>
# If the secret does not exist (never created, or deleted), it is not attached
# at all and the app deploys/runs without auth (no UI_USER/UI_PASSWORD is set
# in the container, so src/api.py skips its auth checks). Referencing a missing
# secret would make `modal deploy` fail, hence the existence check here.
SECRET_NAME = "offline-ocr-secrets"


def _resolve_secret():
    try:
        return modal.Secret.from_name(SECRET_NAME).hydrate()
    except modal.exception.NotFoundError:
        print(f"auth secret '{SECRET_NAME}' not found; deploying without auth")
        return None
    except Exception as exc:  # e.g. no credentials/network while importing in a build container
        print(f"warning: could not check auth secret '{SECRET_NAME}' ({exc}); deploying without it")
        return None


app_secret = _resolve_secret()
SECRETS = [app_secret] if app_secret is not None else []


# Fallback for the build container, which imports this file from /root without
# requirements.txt next to it. Keep in sync with requirements.txt.
_REQUIREMENTS_FALLBACK = [
    "PyMuPDF==2.3", "Pillow==13.0.0", "python-docx==1.2.0", "python-pptx==1.0.2",
    "openpyxl==3.1.5", "xlrd==2.0.2", "charset-normalizer==3.5.3", "httpx==0.29.0",
    "python-dotenv==1.2.5", "gradio==6.34.0", "fastapi==0.168.5", "uvicorn==0.58.0",
    "python-multipart==0.0.37", "huggingface_hub==2.8.0",
]


def _requirements() -> list[str]:
    path = Path(__file__).parent / "requirements.txt"
    if not path.is_file():
        return list(_REQUIREMENTS_FALLBACK)
    reqs = path.read_text(encoding="utf-8").splitlines()
    return [line.split("#")[0].strip() for line in reqs if line.split("#")[0].strip()]


# Same model selection as download_models.py.
OCR = ("ggml-org/GLM-OCR-GGUF", "*Q8_0.gguf", "mmproj*.gguf")
PROFILES = {
    "t4": {"ocr": OCR, "llm": ("unsloth/Qwen3.5-9B-GGUF", "*UD-Q4_K_XL.gguf", "mmproj-F16.gguf")},
    "lite": {"ocr": OCR, "llm": ("unsloth/Qwen3.5-4B-GGUF", "*Q4_K_M.gguf", "mmproj-F16.gguf")},
}


def _download_models(profile: str = PROFILE) -> None:
    """Image-build step: download GGUFs into the Volume once (skipped if present)."""
    import fnmatch
    import json
    import os

    from huggingface_hub import hf_hub_download, list_repo_files

    def pick(files, pattern, mmproj):
        matches = sorted(f for f in files if fnmatch.fnmatch(f.split("/")[-1], pattern)
                         and ("mmproj" in f.lower()) == mmproj)
        if not matches:
            raise SystemExit(f"No file matched '{pattern}'. Available: {files}")
        preferred = [m for m in matches if "q8" in m.lower() or "f16" in m.lower()]
        return (preferred if mmproj and preferred else matches)[0]

    root = Path(VOLUME_PATH) / "models"
    token = os.environ.get("HF_TOKEN") or None
    manifest = {}
    for role, (repo, model_pattern, mmproj_pattern) in PROFILES[profile].items():
        files = list_repo_files(repo, token=token)
        target = root / repo.split("/")[-1]
        entry = {}
        for key, pattern in (("model", model_pattern), ("mmproj", mmproj_pattern)):
            name = pick(files, pattern, key == "mmproj")
            dest = target / name
            if dest.is_file() and dest.stat().st_size > 0:
                print(f"Exists, skipping: {dest}")
            else:
                print(f"Downloading {repo}/{name} -> {dest}")
                hf_hub_download(repo, name, local_dir=target, token=token)
            entry[key] = str(dest)
        manifest[role] = entry
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Models ready:", manifest)


image = (
    modal.Image.from_registry(
        # full-cuda with a recent build: llama-server only accepts --mmproj
        # (multimodal) in newer builds; b4769's server rejected it.
        "ghcr.io/ggml-org/llama.cpp:full-cuda-b11206", add_python="3.12"
    )
    .entrypoint([])
    .apt_install("ca-certificates")
    .pip_install(*_requirements())
    .env({
        "APP_PLATFORM": "linux",
        "LLAMA_SERVER_BIN": LLAMA_BIN,
        "LLAMA_AUTOSTART": "true",
        "MODEL_SWAP": "false",
        "GPU_LAYERS": "99",
        "GPU_CONCURRENCY": GPU_CONCURRENCY,
        "MODELS_DIR": f"{VOLUME_PATH}/models",
        "DATA_DIR": f"{VOLUME_PATH}/data",
        "OCR_EXTRA_ARGS": "--flash-attn on",
        "LLM_EXTRA_ARGS": "--flash-attn on",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "PYTHONPATH": CODE_PATH,  # so `import src...` finds the copied project code
    })
    .add_local_dir(".", CODE_PATH, copy=True, ignore=[
        ".venv", ".git", ".env", "__pycache__", ".pytest_cache",
        "src/runtime", "modal_app.py",  # local Windows runtime/.env must never ship
    ])
    .run_commands(
        f"test -x /app/llama-server && ln -sf /app/llama-server {LLAMA_BIN} "
        f"|| find /app -name llama-server -type f -exec ln -sf {{}} {LLAMA_BIN} \\; "
        f"; test -x {LLAMA_BIN}"
    )
    .run_function(
        _download_models,
        volumes={VOLUME_PATH: models_volume},
        secrets=SECRETS,
        timeout=2 * 60 * MINUTES,
        cpu=8,
    )
)

app = modal.App(APP_NAME)


def _warmup() -> None:
    """Load OCR server (and optionally LLM server if MODAL_WARMUP_LLM=true) into VRAM."""
    from src.api import _START_LOCK, pipeline, settings

    try:
        with _START_LOCK:
            pipeline.manager.ensure(settings.ocr)
            if WARMUP_LLM and not settings.model_swap:
                pipeline.manager.ensure(settings.llm)
    except Exception:
        import logging
        logging.getLogger("modal").exception("warmup failed; first request will retry")


@app.function(
    image=image,
    gpu=GPU,
    secrets=SECRETS,
    volumes={VOLUME_PATH: models_volume},
    timeout=30 * MINUTES,
    scaledown_window=SCALEDOWN_SECONDS,
    min_containers=MIN_CONTAINERS,
    max_containers=MAX_CONTAINERS,
)
@modal.concurrent(max_inputs=MAX_CONCURRENT_INPUTS)
@modal.asgi_app()
def web():
    from src.api import app as fastapi_app

    threading.Thread(target=_warmup, daemon=True).start()
    return fastapi_app


@app.local_entrypoint()
def smoke(test_timeout: int = 10 * MINUTES):
    """modal run modal_app.py -- after deploy, poll /health/ready until OCR GPU is ready."""
    import json
    import time
    import urllib.request

    url = web.get_web_url()
    print(f"Live URL: {url}")
    deadline = time.monotonic() + test_timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health/ready", timeout=10) as r:
                body = json.load(r)
            print("ready:", json.dumps(body))
            if body.get("success") and body.get("data", {}).get("ocr_server"):
                print("OK: OCR llama-server ready")
                return
        except Exception as exc:
            print(f"waiting... ({exc})")
        time.sleep(10)
    raise SystemExit("Timed out waiting for /health/ready; check `modal app logs offline-ocr`")
