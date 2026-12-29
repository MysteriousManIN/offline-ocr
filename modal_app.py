"""Modal live deployment: FastAPI + Gradio-equivalent UI as one GPU web endpoint.

Deploy (first time):
    pip install modal
    modal setup                      # browser login, once
    modal secret create offline-ocr-secrets UI_USER=<user> UI_PASSWORD=<password>
    modal deploy modal_app.py

Auth: /extract requires X-API-Key (Base64 of "username:password", derived in
src/config.py) or HTTP Basic with the same credentials. In-memory rate limiting
is valid because max_containers=1 (single GPU container).

Architecture note: /jobs state and the extraction cache live in one container,
so max_containers=1 is deliberate (sticky single container, concurrent inputs).
"""
import threading
from pathlib import Path

import modal

APP_NAME = "offline-ocr"
GPU = "T4"            # 16 GB, fits PROFILE="lite". "L4"/"A10G" (24 GB) are faster
                      # but may have no capacity in some regions; "t4" profile needs 24 GB.
PROFILE = "lite"      # lite = Qwen3.5-4B (fits T4/L4), t4 = Qwen3.5-9B (use a 24 GB GPU)
MINUTES = 60
VOLUME_PATH = "/runtime"           # mounted Modal Volume: models/ + data/
CODE_PATH = "/workspace"
LLAMA_BIN = "/usr/local/bin/llama-server"

models_volume = modal.Volume.from_name("offline-ocr-runtime", create_if_missing=True)
# Create before deploying:
#   modal secret create offline-ocr-secrets UI_USER=<user> UI_PASSWORD=<password>
# API_KEY is derived as Base64("username:password") unless set explicitly.
app_secret = modal.Secret.from_name("offline-ocr-secrets")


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
        secrets=[app_secret],
        timeout=2 * 60 * MINUTES,
        cpu=8,
    )
)

app = modal.App(APP_NAME)


def _warmup() -> None:
    """Load both models into VRAM in the background while the user uploads."""
    from src.api import pipeline, settings

    try:
        with pipeline.lock:
            pipeline.manager.ensure(settings.ocr)
            if not settings.model_swap:
                pipeline.manager.ensure(settings.llm)
    except Exception:
        import logging
        logging.getLogger("modal").exception("warmup failed; first request will retry")


@app.function(
    image=image,
    gpu=GPU,
    secrets=[app_secret],
    volumes={VOLUME_PATH: models_volume},
    timeout=30 * MINUTES,        # max extraction time per request
    scaledown_window=10 * MINUTES,  # keep GPU warm 10 min after last request
    min_containers=0,            # 0 = pay-per-use (cold start on first visit)
    max_containers=1,            # single GPU; rate-limit/job state is in-memory here
)
@modal.concurrent(max_inputs=256)  # held sync /extract connections (threadpool matches)
@modal.asgi_app()
def web():
    from src.api import app as fastapi_app

    threading.Thread(target=_warmup, daemon=True).start()
    return fastapi_app


@app.local_entrypoint()
def smoke(test_timeout: int = 10 * MINUTES):
    """modal run modal_app.py -- after deploy, poll /health until the GPU is ready."""
    import json
    import time
    import urllib.request

    url = web.get_web_url()
    print(f"Live URL: {url}")
    deadline = time.monotonic() + test_timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=10) as r:
                body = json.load(r)
            print("health:", json.dumps(body))
            if body["data"]["ocr_server"] and body["data"]["llm_server"]:
                print("OK: both llama-servers ready")
                return
        except Exception as exc:
            print(f"waiting... ({exc})")
        time.sleep(10)
    raise SystemExit("Timed out waiting for /health; check `modal app logs offline-ocr`")
