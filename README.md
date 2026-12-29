# Offline OCR + Prompt Extraction

Fully offline document OCR and prompt-based data extraction powered by Python and `llama-server` (`llama.cpp`). Upload PDFs, images, Word, Excel, PowerPoint, or plain text files, provide an extraction prompt, and receive structured output (Markdown, text, JSON, CSV, and Excel `.xlsx`).

Internet access is required only during the initial setup to install Python dependencies, download `llama-server`, and fetch the GGUF models.

## Architecture

```text
Upload -> Extractor ----------------------------------> Extracted text --+
          | digital PDF / Office / text: direct read (fast, exact)       |
          | scan / photo / embedded image: GLM-OCR (llama-server :8081)  |
                                                                         v
Prompt ---------------------------------------------> Qwen3.5 (:8082) -> Output (md / json / csv / xlsx)
```

- **OCR model**: `ggml-org/GLM-OCR-GGUF` (`Q8_0` + `mmproj`)
- **Prompt model**:
  - `t4` profile (12-16 GB+ VRAM): `unsloth/Qwen3.5-9B-GGUF` (`UD-Q4_K_XL` + `mmproj-F16`)
  - `lite` profile (6-8 GB VRAM or CPU): `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M` + `mmproj-F16`)
- Set `MODEL_SWAP=true` in `.env` on 6-8 GB VRAM GPUs so only one model is loaded at a time.

## Project Structure

```text
ocr/
├── .env.example          # Environment configuration template
├── .gitignore
├── main.py               # Single unified server (FastAPI + Gradio UI on port 8000)
├── cli.py                # CLI entrypoint
├── download_models.py    # One-time Hugging Face model downloader -> models/
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py         # Settings loader & platform validation
│   ├── llama_manager.py  # llama-server process lifecycle & health checks
│   ├── llm_client.py     # OpenAI-compatible HTTP client & image preprocessing
│   ├── extractors.py     # PDF, image, Office, CSV, and text extractors
│   ├── pipeline.py       # Caching, chunking/merging, and export generation
│   ├── app.py            # Gradio UI builder
│   ├── api.py            # FastAPI (/health, /extract) + mounted Gradio UI (/)
│   └── runtime/          # Single runtime directory for binaries, models, and data
│       ├── bin/llama/    # Local llama-server binary & runtime libraries
│       ├── models/       # Local GGUF models & manifest.json
│       └── data/         # Runtime cache, outputs, logs, and temp uploads
├── scripts/
│   ├── setup.sh          # Unified Bash setup (Windows Git Bash & Linux)
│   ├── setup_windows.ps1 # PowerShell setup (Windows)
│   └── setup_linux.sh    # Linux source-build setup
└── tests/
    └── test_pipeline.py  # Offline test suite using a mock llama-server
```

## Supported Formats

- **Documents & Images**: `.pdf` (per-page hybrid: native text vs. OCR), `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`, `.gif`
- **Office & Spreadsheets**: `.docx`, `.pptx`, `.xlsx`, `.xlsm`, `.xls`, `.csv`, `.tsv`
- **Legacy Office (requires LibreOffice)**: `.doc`, `.odt`, `.rtf`, `.ppt`, `.odp`, `.ods`
- **Text & Markup**: `.txt`, `.md`, `.markdown`, `.log`, `.json`, `.xml`, `.yaml`, `.yml`

## Setup (Bash — Windows Git Bash & Linux)

Run from the project root:

```bash
# Linux (install nvcc if missing before CUDA builds):
command -v nvcc >/dev/null 2>&1 || sudo apt-get install -y nvidia-cuda-toolkit

# Profile: lite (6-8 GB VRAM / CPU) or t4 (12-16 GB+ VRAM)
# Backend: auto | cuda | cpu
bash scripts/setup.sh lite auto
```

This sets up `.venv`, installs `src/runtime/bin/llama/llama-server` (downloading prebuilt Windows binaries or building on Linux), creates `.env`, and downloads the selected models into `src/runtime/models/`.

### PowerShell Alternative (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 -Profile lite
```

## Running the Unified Server (API + UI)

Start the unified FastAPI + Web UI server on a single port (default `8000`):

- **Bash (Windows Git Bash & Linux)**:
  ```bash
  bash scripts/start.sh
  ```
- **Or directly**:
  ```bash
  # Windows (Git Bash)
  .venv/Scripts/python main.py

  # Linux
  .venv/bin/python main.py
  ```

Endpoints on `http://127.0.0.1:8000`:
- `GET /` — Web UI
- `GET /health` — Server and `llama-server` health status
- `GET /health/stream` — Server-Sent Events (SSE) live server status
- `POST /servers/start` — Start OCR and LLM `llama-server` processes
- `POST /extract` — Multipart form API (`files`, `prompt`, `page_range`, `output_format`, `ocr_mode`, `visual`)
- `POST /jobs/extract` & `GET /jobs/{job_id}` — Async extraction with status polling

### Google Colab (T4 GPU)

Select **Runtime → Change runtime type → T4 GPU**, then run:

1. **Setup** (terminal or `%%bash` cell):
   ```bash
   cd /content
   git clone https://github.com/MysteriousManIN/offline-ocr.git
   cd offline-ocr

   # Install nvcc if missing
   command -v nvcc >/dev/null 2>&1 || apt-get install -y nvidia-cuda-toolkit

   bash scripts/setup.sh lite cuda

   # Fast response settings (.env)
   sed -i \
     -e 's/^GPU_LAYERS=.*/GPU_LAYERS=99/' \
     -e 's/^MODEL_SWAP=.*/MODEL_SWAP=false/' \
     -e 's/^PDF_DPI=.*/PDF_DPI=120/' \
     -e 's/^OCR_MAX_SIDE=.*/OCR_MAX_SIDE=1024/' \
     -e 's/^OCR_CTX=.*/OCR_CTX=4096/' \
     -e 's/^LLM_CTX=.*/LLM_CTX=4096/' \
     -e 's/^OCR_MAX_TOKENS=.*/OCR_MAX_TOKENS=1024/' \
     -e 's/^LLM_MAX_TOKENS=.*/LLM_MAX_TOKENS=512/' \
     -e 's/^OCR_EXTRA_ARGS=.*/OCR_EXTRA_ARGS=--flash-attn on/' \
     -e 's/^LLM_EXTRA_ARGS=.*/LLM_EXTRA_ARGS=--flash-attn on/' \
     .env
   ```

2. **Server Start + Live URL** (Python cell):
   ```python
   import os, subprocess, time, re, urllib.request

   ROOT = "/content/offline-ocr"
   !pkill -f "main.py" || true
   !pkill -f "cloudflared" || true
   !pkill -f "llama-server" || true
   time.sleep(2)

   subprocess.Popen([f"{ROOT}/.venv/bin/python", "main.py"], cwd=ROOT)
   time.sleep(5)

   if not os.path.exists("/tmp/cloudflared"):
       urllib.request.urlretrieve(
           "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
           "/tmp/cloudflared",
       )
       !chmod +x /tmp/cloudflared

   tunnel = subprocess.Popen(
       ["/tmp/cloudflared", "tunnel", "--url", "http://127.0.0.1:8000"],
       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
   )
   for line in tunnel.stdout:
       m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
       if m:
           print("LIVE URL:", m.group(0))
           break
   ```

### Modal (live deploy)

Live deployment on a Modal GPU from `modal_app.py` at the project root. The FastAPI
app runs as a single-container ASGI web endpoint; a recent official CUDA `llama.cpp`
image (`full-cuda-b11206`, pinned in `modal_app.py`) supplies `llama-server` with
multimodal support, and the GGUF models are downloaded once into a Modal Volume
(`offline-ocr-runtime`) and reused by every later deploy. The local Windows `.env`
and `src/runtime/` (Windows binaries/models) are never shipped.

> **Auth is off by default:** no Modal Secret is attached, so no API key or UI
> username/password is needed. The live URL is therefore **public — anyone with the
> link can call `/extract` and burn your GPU credits.** Do not share the URL publicly.
> To enable auth later, create a secret and attach it in `modal_app.py` (see the
> comment there):
> `modal secret create offline-ocr-secrets API_KEY=<strong-random> UI_USER=<user> UI_PASSWORD=<strong-password>`

All commands run from the project root. On Windows use the project-local CLI:
`.venv\Scripts\modal ...` (on Linux/macOS: `.venv/bin/modal ...`).

#### 1. One-time setup

```bash
# Install the Modal CLI into this project's venv only (not globally)
.venv/Scripts/python -m pip install modal   # Windows; Linux: .venv/bin/python -m pip install modal

# Login once (opens browser)
modal setup
```

#### 2. Deploy (go live)

```bash
modal deploy modal_app.py
```

- First deploy builds the image and downloads ~6 GB of models into the Volume:
  expect 10-20 minutes. Later deploys reuse the cached image and Volume (seconds).
- On success Modal prints the live URL, e.g.
  `https://<workspace>--offline-ocr-web.<region>.modal.run`
- Open the URL in a browser. The first visit is a cold start: the container starts
  and both models load into VRAM (~30-60 seconds). The UI then opens directly (no
  login). Use **Start Servers** in the UI if the servers are not up yet.
- Quick health check:

  ```bash
  curl https://<workspace>--offline-ocr-web.<region>.modal.run/health
  # {"success":true,"data":{"status":"ok","ocr_server":true,"llm_server":true}}
  ```

#### 3. Run (temporary dev deployment + smoke test)

```bash
modal run modal_app.py
```

`modal run` creates a temporary **dev** deployment (`...-web-dev....modal.run`),
prints its URL, and the built-in smoke test polls `/health` until both
`llama-server` processes report ready. Press `Ctrl+C` to end the run — the dev
endpoint is torn down with it (the Volume/model cache persists). Use `modal run`
only for testing; use `modal deploy` (step 2) for the permanent live URL.

#### 4. Stop (pause billing — does NOT delete anything)

```bash
modal app list                    # find the app whose State is "deployed", note its ID
modal app stop <APP_ID> -y        # e.g. modal app stop ap-... -y
```

Stopping terminates the running container(s) immediately, so GPU billing stops.
Nothing is deleted: your code, the built image, and the Volume (models + extraction
cache) all remain, and the same URL can be brought back with step 5. Only minimal
storage for the retained image/Volume may accrue while stopped.

> Even without stopping, billing cannot run away forever: `min_containers=0`, so
> after the last request the container idles for `scaledown_window` (10 minutes)
> and then shuts down by itself. Stop explicitly when you want billing to end
> right away.

#### 5. Re-run (start again after stop)

```bash
modal deploy modal_app.py
```

Same command as step 2 — the app comes back at the **same URL**. Because the image
and Volume are cached, this takes under a minute; the first request pays a cold
start while the models reload into VRAM (~30-60 seconds), after which it is warm
for the next 10 minutes of activity.

#### Configuration

At the top of `modal_app.py`:

- `GPU = "T4"` (16 GB; fits the `lite` profile). `"L4"`/`"A10G"` (24 GB) are faster
  but capacity can be unavailable in some regions — if the container never starts,
  `modal app logs offline-ocr` shows `waiting to be scheduled on a GPU_<type> worker`;
  change `GPU` and redeploy.
- `PROFILE = "lite"` (Qwen3.5-4B; `"t4"` = 9B, needs a 24 GB GPU).
- Scaling is pinned to `max_containers=1` because `/jobs` state is in-memory;
  requests run concurrently but extraction itself is serialized by the pipeline lock.
- `min_containers=0` means pay-per-use with a cold start after idle. Set
  `min_containers=1` only if you accept 24/7 GPU billing for zero-latency starts.

#### Notes & troubleshooting

- Legacy Office formats (`.doc`, `.odt`, ...) are skipped on Modal (no LibreOffice
  in the image); all other formats work as locally.
- Extraction cache and outputs persist in the `offline-ocr-runtime` Volume
  (`/runtime/data`), with the existing 24 h retention cleanup.
- Logs: `modal app logs offline-ocr` (on Windows PowerShell, prefix with
  `$env:PYTHONIOENCODING="utf-8";` to avoid console encoding errors).
  `modal volume ls offline-ocr-runtime` lists cached models.
- If OCR/LLM servers stay down, check the logs first — `llama-server` must accept
  the `--mmproj` flag (needs a recent build; that is why `full-cuda-b11206` is pinned).

### API Example

```bash
curl -X POST http://127.0.0.1:8000/extract \
  -F "files=@invoice.pdf" \
  -F "prompt=Extract invoice number, date, and total" \
  -F "output_format=json"
```

If `API_KEY` is set in `.env`, pass `-H "X-API-Key: YOUR_KEY"`.

### CLI Usage

```bash
# Windows (Git Bash)
.venv/Scripts/python cli.py invoice.pdf -p "Extract total amount" -f json -o result

# Linux
.venv/bin/python cli.py invoice.pdf -p "Extract total amount" -f json -o result
```

## Running Tests

Tests run offline against an in-process mock `llama-server`:

```bash
# Windows (Git Bash)
.venv/Scripts/pytest -q

# Linux
.venv/bin/pytest -q
```

## Troubleshooting

- **Server fails to start**: Check `src/runtime/data/logs/llama-ocr.log` and `src/runtime/data/logs/llama-llm.log`.
- **Linux `CUDA Toolkit not found` / `Could not find nvcc`**: Run `sudo apt-get install -y nvidia-cuda-toolkit`, remove `src/runtime/bin/llama.cpp/build`, and re-run `bash scripts/setup.sh t4 cuda`.
- **CUDA out of memory**: Set `MODEL_SWAP=true`, lower `LLM_CTX=8192` and `LLM_MAX_TOKENS=2048`, or switch to the `lite` profile.
- **CPU-only mode**: Set `GPU_LAYERS=0` in `.env`.
- **Network exposure**: When `APP_HOST` is not `127.0.0.1`/`localhost`, both `API_KEY` and `UI_USER`/`UI_PASSWORD` must be set in `.env`.
