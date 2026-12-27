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
# Linux (for NVIDIA CUDA GPU builds, install nvcc first if missing):
sudo apt-get install -y nvidia-cuda-toolkit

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

Start the unified FastAPI + Gradio server on a single port (default `8000`):

- **Windows (Git Bash)**:
  ```bash
  .venv/Scripts/python main.py
  ```
- **Linux**:
  ```bash
  .venv/bin/python main.py
  ```

Endpoints on `http://127.0.0.1:8000`:
- `GET /` — Gradio Web UI
- `GET /health` — Server and `llama-server` health status
- `POST /extract` — Multipart form API (`files`, `prompt`, `output_format`, `ocr_mode`, `visual`)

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
