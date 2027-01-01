# Offline OCR + Prompt Extraction

Fully offline document OCR and prompt-based data extraction powered by Python and `llama-server` (`llama.cpp`). Upload PDFs, images, Word, Excel, PowerPoint, or plain text files, provide an extraction prompt, and receive structured output (Markdown, text, JSON, CSV, TOON, and Excel `.xlsx`).

Internet access is required only during the initial setup to install Python dependencies, download `llama-server`, and fetch the GGUF models.

## Architecture

```text
Upload -> Extractor ----------------------------------> Extracted text --+
          | digital PDF / Office / text: direct read (fast, exact)       |
          | scan / photo / embedded image: GLM-OCR (llama-server :8081)  |
                                                                         v
Prompt ---------------------------------------------> Qwen3.5 (:8082) -> Output (md / json / csv / toon / xlsx)
```

- **OCR model**: `ggml-org/GLM-OCR-GGUF` (`Q8_0` + `mmproj`)
- **Prompt model**:
  - `t4` profile (12-16 GB+ VRAM): `unsloth/Qwen3.5-9B-GGUF` (`UD-Q4_K_XL` + `mmproj-F16`)
  - `lite` profile (6-8 GB VRAM or CPU): `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M` + `mmproj-F16`)
- Set `MODEL_SWAP=true` in `.env` on 6-8 GB VRAM GPUs so only one model is loaded at a time.
- **PDF pages are hybrid per page**: native text is used when usable; otherwise the rendered page goes to GLM-OCR. Even on pages with a usable text layer, large embedded images (covering at least 5% of the page — scanned annexures, screenshots, photos of documents) are OCR'd individually, so text that exists only inside an image is not missed. Small logos, stamps, and photos are skipped, repeated images are OCR'd once, and nothing is double-OCR'd when the whole page was already OCR'd. If whole-page OCR returns empty text, the native text layer is kept as a fallback.
- **Visual mode keeps the text layer**: with `visual=true` the rendered page images are sent to the prompt model, and the page's extracted text is included as well (not dropped).

## Project Structure

```text
ocr/
├── .env.example          # Environment configuration template
├── .gitignore
├── main.py               # Single unified server (FastAPI API + static Web UI on port 8000)
├── cli.py                # CLI entrypoint
├── download_models.py    # One-time Hugging Face model downloader -> models/
├── modal_app.py          # Modal live deployment (GPU web endpoint: deploy/run/stop)
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py         # Settings loader, platform validation, 1 MB-truncate log handler
│   ├── llama_manager.py  # llama-server process lifecycle & health checks
│   ├── llm_client.py     # OpenAI-compatible HTTP client & image preprocessing
│   ├── extractors.py     # PDF, image, Office, CSV, and text extractors
│   ├── ratelimit.py      # Per-container in-memory rate limiter for /extract
│   ├── pipeline.py       # Bounded GPU semaphore, caching, chunking/merging, exports
│   ├── api.py            # FastAPI (/extract, /jobs, /health/*) + Web UI (/)
│   ├── static/           # Web UI served at /
│   │   ├── index.html    # Workspace + API Documentation (with Copy Doc .md)
│   │   └── vendor/       # Precompiled CSS & fonts (no CDN)
│   └── runtime/          # Single runtime directory for binaries, models, and data
│       ├── bin/llama/    # Local llama-server binary & runtime libraries
│       ├── models/       # Local GGUF models & manifest.json
│       └── data/         # Runtime cache, outputs, logs, and temp uploads
├── scripts/
│   ├── setup.sh          # Unified Bash setup (Windows Git Bash & Linux)
│   ├── setup_windows.ps1 # PowerShell setup (Windows)
│   ├── setup_linux.sh    # Linux source-build setup
│   └── start.sh          # Start the unified server
└── tests/
    └── test_pipeline.py  # Offline test suite using a mock llama-server
```

## Supported Formats

- **Documents & Images**: `.pdf` (per-page hybrid: native text vs. OCR, plus OCR of large embedded images; max 10 scanned pages per PDF — see below), `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`, `.gif`
- **Office & Spreadsheets**: `.docx`, `.pptx`, `.xlsx`, `.xlsm`, `.xls`, `.csv`, `.tsv`
- **Legacy Office (requires LibreOffice)**: `.doc`, `.odt`, `.rtf`, `.ppt`, `.odp`, `.ods`
- **Text & Markup**: `.txt`, `.md`, `.markdown`, `.log`, `.json`, `.xml`, `.yaml`, `.yml`

## PDF Page Limit, Extraction Cache & Retention

- **Maximum 10 PDF pages per scan (`MAX_PDF_PAGES`, default `10`)**: the pages to scan are those selected by `page_range`, or all pages when no range is given. Scanning more than the limit is a hard **error** (`400 BAD_REQUEST`), not a silent truncation. A large PDF is fine as long as `page_range` selects at most 10 pages (for example `page_range=90-95` on a 100-page PDF). Raise `MAX_PDF_PAGES` in `.env` (and restart) only if you really need bigger scans. `MAX_PAGES` (default `200`) still governs the other multi-page formats (PPTX slides, image frames).
- **Extraction cache** (`data/cache`, one hash-keyed `.json` per file + settings combination): only **non-empty** extractions are cached, so a failed or blank extraction is retried on the next run instead of replaying "no text extracted" forever. The cache key includes the file hash, `ocr_mode`, `page_range`, `PARSER_VERSION`, model/prompt settings, and the page limits — changing any of them produces a new cache file name. Visual runs never read the cache (they need freshly rendered page images), but they do write it when the extraction produced segments, so a later text-only run of the same file is served from cache.
- **Retention (`RETENTION_HOURS`, default `168` = 7 days)**: a background cleanup thread sweeps at startup and then **daily** for the life of the process, deleting `cache/` and `outputs/` items older than the window (so a file can live 7–8 days: it is removed at the first sweep after crossing the cutoff). The number of deleted items is logged as `expired cleanup: deleted N item(s) older than 168h`. Set `RETENTION_HOURS=0` to disable expiry entirely.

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
- `GET /` — Web UI (Workspace & API Documentation)
- `GET /health` — Cached OCR & LLM `llama-server` status
- `GET /health/live` — Liveness probe (`200 {"success":true,"data":{"status":"alive"}}`)
- `GET /health/ready` — Readiness probe (`200` when OCR server is ready, `503` otherwise)
- `GET /health/stream` — Server-Sent Events (SSE) live server status
- `POST /servers/start` — Start OCR and LLM `llama-server` processes
- `POST /extract` — Multipart form API (`files`, `prompt`, `page_range`, `output_format`, `ocr_mode`, `visual`)
- `POST /jobs/extract` & `GET /jobs/{job_id}` — Per-container async extraction with status polling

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

> **Auth is on:** Both the Web UI and `/extract` use HTTP Basic authentication
> (`UI_USER` and `UI_PASSWORD`). Clients pass credentials via
> `Authorization: Basic <base64(username:password)>` (or `curl -u username:password`,
> or Postman's "Basic Auth" tab). Create the Modal secret before deploying (step 1).

All commands run from the project root. On Windows use the project-local CLI:
`.venv\Scripts\modal ...` (on Linux/macOS: `.venv/bin/modal ...`).

#### 1. One-time setup

```bash
# Install the Modal CLI into this project's venv only (not globally)
.venv/Scripts/python -m pip install modal   # Windows; Linux: .venv/bin/python -m pip install modal

# Login once (opens browser)
modal setup

# Create the HTTP Basic auth secret
modal secret create offline-ocr-secrets UI_USER=<username> UI_PASSWORD=<password>
```

#### 2. Deploy (go live)

```bash
modal deploy modal_app.py
```

- First deploy builds the image and downloads ~6 GB of models into the Volume:
  expect 10-20 minutes. Later deploys reuse the cached image and Volume (seconds).
- On success Modal prints the live URL, e.g.
  `https://<workspace>--offline-ocr-web.<region>.modal.run`
- Open the URL in a browser and log in with the secret username/password. The
  first visit is a cold start: the container starts and both models load into
  VRAM (~30-60 seconds). Use **Start Servers** in the UI if the servers are not up yet.
- Quick readiness check:

  ```bash
  curl https://<workspace>--offline-ocr-web.<region>.modal.run/health/ready
  # {"success":true,"request_id":"req_...","data":{"status":"ready","ocr_server":true}}
  ```

#### 3. Run (temporary dev deployment + smoke test)

```bash
modal run modal_app.py
```

`modal run` creates a temporary **dev** deployment (`...-web-dev....modal.run`),
prints its URL, and the built-in smoke test polls `/health/ready` until the OCR
`llama-server` reports ready. Press `Ctrl+C` to end the run — the dev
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

#### Delete or rotate the HTTP Basic auth secret

Delete the secret created in step 1 (removes the username/password):

```bash
modal secret delete offline-ocr-secrets
```

> Warning: `modal_app.py` attaches this secret to both functions, so after deleting
> it the next `modal deploy` will fail until you either recreate the secret
> (step 1) or remove `app_secret`/`secrets=[app_secret]` from `modal_app.py`
> and redeploy to run without auth.

To only change the credentials (rotate), there is no need to delete first —
overwrite in place:

```bash
modal secret create offline-ocr-secrets --force UI_USER=<new-username> UI_PASSWORD=<new-password>
```

#### Configuration

Configured via environment variables in `modal_app.py`:

- `MODAL_GPU` (default `"T4"`, 16 GB, fits `lite`). `"L4"` / `"A10G"` (24 GB) are faster and fit `t4`.
- `MODAL_PROFILE` (default `"lite"` = Qwen3.5-4B; `"t4"` = Qwen3.5-9B).
- `MODAL_MIN_CONTAINERS` (default `0` = scale-to-zero; set `1` only if you want 24/7 warm GPU billing).
- `MODAL_MAX_CONTAINERS` (default `1` because `/jobs` and per-container rate limiting are in-memory).
- `MODAL_SCALEDOWN_SECONDS` (default `300`, 5 minutes).
- `MODAL_MAX_CONCURRENT_INPUTS` (default `16`) and `GPU_CONCURRENCY` (default `2`, bounded semaphore around GPU inference while native extractors run concurrently).
- `MODAL_WARMUP_LLM` (default `"false"` — warms up OCR server only; set `"true"` to also warm up LLM at startup).

#### Notes & troubleshooting

- Legacy Office formats (`.doc`, `.odt`, ...) are skipped on Modal (no LibreOffice
  in the image); all other formats work as locally.
- After every extraction (success **and** error) the uploaded temp files/folders
  and the generated outputs folder are deleted immediately; only the extraction
  cache (`data/cache`, hash-keyed) is retained, subject to `RETENTION_HOURS`
  (default 7 days — swept at container start and then daily). External clients
  must use the `answer` returned in the response — there is no later file download.
- `/extract` is rate limited per API-key identity / IP (in-memory, single
  container): `EXTRACT_RATE_PER_MINUTE`, `EXTRACT_MAX_CONCURRENT_PER_KEY`,
  `EXTRACT_MAX_QUEUED`, `AUTH_MAX_ATTEMPTS_PER_MINUTE_IP`. Over-limit requests
  get `429` with `Retry-After` and `X-RateLimit-*` headers.
- Log files are capped at `LOG_MAX_BYTES` (default 1 MB): once exceeded the file
  is emptied and logging continues (no rotated backup files).
- Logs: `modal app logs offline-ocr` (on Windows PowerShell, prefix with
  `$env:PYTHONIOENCODING="utf-8";` to avoid console encoding errors).
  `modal volume ls offline-ocr-runtime` lists cached models.
- If OCR/LLM servers stay down, check the logs first — `llama-server` must accept
  the `--mmproj` flag (needs a recent build; that is why `full-cuda-b11206` is pinned).
- Delete or rotate the auth secret: see *Delete or rotate the HTTP Basic auth
  secret* above.

### API Example

```bash
curl -X POST http://127.0.0.1:8000/extract \
  -u "username:password" \
  -F "files=@invoice.pdf" \
  -F "prompt=Extract invoice number, date, and total" \
  -F "output_format=json" \
  -F "page_range=1-2"
```

#### External applications (`/extract` contract)

`/extract` is synchronous: the same HTTP response returns the result on success
or the error otherwise. Set your HTTP client timeout well above the worst-case
extraction time (or use `/jobs/extract` + `/jobs/{job_id}` behind proxies with
short timeouts like Cloudflare's 100s limit).

Auth (when `UI_USER` and `UI_PASSWORD` are set): send HTTP Basic credentials:

```bash
curl -u username:password -X POST https://<workspace>--offline-ocr-web.<region>.modal.run/extract \
  -F "files=@invoice.pdf" \
  -F "prompt=Extract invoice number, date, and total" \
  -F "output_format=json"
```

| Status | Meaning |
|---|---|
| `200` | Success: `{"success":true,"data":{"answer":"..."}}` (`json` format returns minified JSON string) |
| `400` | `BAD_REQUEST` — Invalid input, spoofed file signature, PDF exceeding `MAX_PDF_PAGES` scanned pages, or processing error |
| `401` | `UNAUTHORIZED` — Missing or invalid Basic credentials |
| `413` | `FILE_TOO_LARGE` — File exceeds `MAX_FILE_MB` |
| `429` | `RATE_LIMITED` — Per-container rate limit exceeded; back off for `Retry-After` seconds |
| `500` | `INTERNAL_ERROR` — Processing failed on the server |
| `503` | `SERVICE_UNAVAILABLE` — Model server not ready |

Rate limiting is per-container (per username or IP) and also caps global
queued extractions; see `EXTRACT_*` and `AUTH_MAX_ATTEMPTS_PER_MINUTE_IP` in
`.env.example`. Uploads and generated output files are deleted immediately
after the response (success or error) — use `data.answer` in the response body.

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
- **Network exposure**: When `APP_HOST` is not `127.0.0.1`/`localhost`, `UI_USER` and `UI_PASSWORD` must be set in `.env`.
- **PDF rejected with "exceeds the maximum of 10 pages (MAX_PDF_PAGES)"**: select at most 10 pages with `page_range` (for example `page_range=1-10`), or raise `MAX_PDF_PAGES` in `.env` and restart.
- **No cache file appears after a run**: empty extractions (blank file, or OCR and the text layer both empty) are deliberately not cached and are retried next time. Note the file name is a hash of content + settings, so after changing settings (for example `PARSER_VERSION`) a differently named `.json` is expected. Visual runs also never read the cache.
- **Old cache/output files not expiring**: expiry runs at startup and then daily — check `app.log` for `expired cleanup: deleted N item(s)`. `RETENTION_HOURS=0` disables expiry entirely.
