"""Offline test suite using a mock HTTP llama-server. Run: pytest -q"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import docx
import openpyxl
import pptx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SEEN: list[str] = []


class FakeLlama(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self._send({"tokens": [0] * (len(body["content"]) // 4 + 1)})
        content = body["messages"][-1]["content"]
        text = content if isinstance(content, str) else " ".join(p.get("text", "") for p in content)
        SEEN.append(text)
        if "Text Recognition" in text:
            answer = "SCANNED INVOICE 42"
        elif "response_format" in body:
            answer = '{"total": 42}'
        else:
            answer = "| item | qty |\n|---|---|\n| =cmd | -5 |"
        self._send({"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]})


@pytest.fixture(scope="module")
def fake_server_env(tmp_path_factory):
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = str(server.server_port)
    data_dir = str(tmp_path_factory.mktemp("data"))
    with pytest.MonkeyPatch.context() as mp:
        for key, value in {
            "APP_PLATFORM": "windows" if os.name == "nt" else "linux",
            "UI_USER": "",  # isolate from the developer's local .env auth settings
            "UI_PASSWORD": "",
            "API_KEY": "",
            "LLAMA_AUTOSTART": "false",
            "OCR_PORT": port,
            "LLM_PORT": port,
            "OCR_CTX": "8192",
            "LLM_CTX": "16384",
            "LLM_MAX_TOKENS": "4096",
            "DATA_DIR": data_dir,
        }.items():
            mp.setenv(key, value)
        yield port, data_dir
    server.shutdown()


@pytest.fixture(scope="module")
def pipeline(fake_server_env):
    from src.config import Settings
    from src.pipeline import Pipeline

    return Pipeline(Settings())


def picture() -> Image.Image:
    image = Image.new("RGB", (600, 200), "white")
    ImageDraw.Draw(image).text((20, 20), "INVOICE 42", fill="black")
    return image


def test_image_goes_to_ocr(pipeline, tmp_path):
    picture().save(tmp_path / "scan.png")
    assert "SCANNED INVOICE 42" in pipeline.run([tmp_path / "scan.png"]).extracted


def test_blank_image_is_not_sent_to_model(pipeline, tmp_path):
    Image.new("RGB", (300, 300), "white").save(tmp_path / "blank.png")
    result = pipeline.run([tmp_path / "blank.png"])
    assert result.extracted == "" and result.warnings


def test_pdf_native_and_scanned_pages(pipeline, tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "This is a digital page with a real text layer 12345")
    picture().save(tmp_path / "p.png")
    doc.new_page().insert_image(pymupdf.Rect(0, 0, 500, 200), filename=str(tmp_path / "p.png"))
    doc.save(tmp_path / "mixed.pdf")
    text = pipeline.run([tmp_path / "mixed.pdf"]).extracted
    assert "real text layer 12345" in text and "SCANNED INVOICE 42" in text


def test_pdf_visual_mode_keeps_native_text_and_caches_segments(pipeline, tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Digital certificate text layer 98765")
    path = tmp_path / "cert.pdf"
    doc.save(path)
    cache_dir = pipeline.s.data_dir / "cache"
    before = {p.name for p in cache_dir.iterdir()}
    result = pipeline.run([path], visual=True)
    assert "98765" in result.extracted
    assert not any("no text extracted" in w for w in result.warnings)
    # A visual run with real segments still writes the cache (for later text-only
    # runs); only empty extractions are kept out of the cache
    new_files = {p.name for p in cache_dir.iterdir()} - before
    assert len(new_files) == 1
    cached = json.loads((cache_dir / new_files.pop()).read_text(encoding="utf-8"))
    assert any("98765" in s["text"] for s in cached["segments"])
    follow_up = pipeline.run([path])
    assert "98765" in follow_up.extracted and follow_up.cache_hit


def test_pdf_image_text_extracted_alongside_native_text(pipeline, tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    # Enough native text that auto mode would skip whole-page OCR entirely
    for line in range(8):
        page.insert_text((72, 40 + line * 14), "Native header text for the digital layer of this page")
    picture().save(tmp_path / "scan.png")
    page.insert_image(pymupdf.Rect(72, 120, 500, 420), filename=str(tmp_path / "scan.png"))
    path = tmp_path / "mixed-image.pdf"
    doc.save(path)
    text = pipeline.run([path]).extracted
    assert "digital layer" in text and "SCANNED INVOICE 42" in text


def test_pdf_small_logo_image_is_not_ocrd(pipeline, tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Certificate text with a small logo beside it")
    picture().save(tmp_path / "logo.png")
    page.insert_image(pymupdf.Rect(72, 100, 120, 150), filename=str(tmp_path / "logo.png"))
    path = tmp_path / "logo.pdf"
    doc.save(path)
    text = pipeline.run([path]).extracted
    assert "small logo beside it" in text and "SCANNED INVOICE 42" not in text


def test_retention_cleanup_deletes_only_expired_files(pipeline):
    cache_dir = pipeline.s.data_dir / "cache"
    old, fresh = cache_dir / "expired-old.json", cache_dir / "fresh-6d.json"
    now = time.time()
    for path, age_days in ((old, 8), (fresh, 6)):
        path.write_text("{}", encoding="utf-8")
        os.utime(path, (now - age_days * 86400, now - age_days * 86400))
    try:
        assert pipeline.cleanup_expired() >= 1
        assert not old.exists() and fresh.exists()  # 8d > 7d retention, 6d kept
        # Retention disabled (0) must never delete, however old the file is
        old.write_text("{}", encoding="utf-8")
        os.utime(old, (now - 30 * 86400, now - 30 * 86400))
        original, pipeline.s.retention_hours = pipeline.s.retention_hours, 0
        try:
            assert pipeline.cleanup_expired() == 0 and old.exists()
        finally:
            pipeline.s.retention_hours = original
    finally:
        fresh.unlink(missing_ok=True)
        old.unlink(missing_ok=True)


def test_blank_missing_json_becomes_null_others_empty():
    from src.pipeline import blank_missing

    # JSON: missing markers become null, recursively; real values untouched
    out = blank_missing('{"a": "Not Found", "b": ["NOTFOUND", 5], "c": {"d": "no_data"}, "e": "Delhi"}', True)
    assert json.loads(out) == {"a": None, "b": [None, 5], "c": {"d": None}, "e": "Delhi"}
    assert blank_missing("Not found", True) == "{}"
    # Text formats: missing values become empty, structure kept
    assert blank_missing("Not found", False) == ""
    assert blank_missing("Name: Not found\nCity: Delhi", False) == "Name: \nCity: Delhi"
    assert blank_missing("a,NOTFOUND,b", False) == "a,,b"
    table = blank_missing("| item | qty |\n|---|---|\n| Not found | 3 |", False)
    assert "Not found" not in table and "| | 3 |" in table
    # A mere mention inside a sentence is not a missing-value marker
    assert blank_missing("Status not found in register", False) == "Status not found in register"


def test_prompt_on_empty_extraction_returns_blank_not_not_found(pipeline, tmp_path):
    Image.new("RGB", (300, 300), "white").save(tmp_path / "blank3.png")
    as_json = pipeline.run([tmp_path / "blank3.png"], "Extract total", "json")
    assert as_json.answer == "{}"
    assert not any("valid JSON" in w for w in as_json.warnings)
    as_text = pipeline.run([tmp_path / "blank3.png"], "Extract total", "text")
    assert as_text.answer == ""


def test_empty_extraction_is_not_cached(pipeline, tmp_path):
    Image.new("RGB", (300, 300), "white").save(tmp_path / "blank2.png")
    cache_dir = pipeline.s.data_dir / "cache"
    before = {p.name for p in cache_dir.iterdir()}
    result = pipeline.run([tmp_path / "blank2.png"])
    assert result.extracted == "" and result.warnings
    assert {p.name for p in cache_dir.iterdir()} == before


def test_office_and_text_formats(pipeline, tmp_path):
    d = docx.Document()
    d.add_heading("Report", 1)
    d.add_table(rows=1, cols=2).rows[0].cells[0].text = "docx-cell"
    d.save(tmp_path / "a.docx")
    book = openpyxl.Workbook()
    book.active.append(["name", "amount"])
    book.active.append(["xlsx-row", 10])
    book.active.append(["total", "=SUM(B2:B2)"])
    book.save(tmp_path / "b.xlsx")
    deck = pptx.Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = "pptx-title"
    slide.notes_slide.notes_text_frame.text = "pptx-note"
    deck.save(tmp_path / "c.pptx")
    (tmp_path / "d.txt").write_text("caf\u00e9 \u0928\u092e\u0938\u094d\u0924\u0947", encoding="utf-8")
    (tmp_path / "e.md").write_text("# md-heading", encoding="utf-8")
    (tmp_path / "f.csv").write_text("a;b\n1;2\n", encoding="utf-8")
    text = pipeline.run(sorted(tmp_path.iterdir())).extracted
    for expected in (
        "# Report", "docx-cell", "xlsx-row", "=SUM(B2:B2)", "pptx-title", "pptx-note",
        "caf\u00e9 \u0928\u092e\u0938\u094d\u0924\u0947", "# md-heading", "| 1 | 2 |",
    ):
        assert expected in text


def test_prompt_json_output(pipeline, tmp_path):
    (tmp_path / "a.txt").write_text("Total: 42", encoding="utf-8")
    result = pipeline.run([tmp_path / "a.txt"], "Extract total", "json")
    assert result.answer == '{"total":42}'
    assert json.loads(result.answer) == {"total": 42}
    assert "answer.json" in [f.name for f in result.files]
    assert "Extract total" in SEEN[-1] and "Total: 42" in SEEN[-1]


def test_toon_output_format(pipeline, tmp_path):
    (tmp_path / "a.txt").write_text("items", encoding="utf-8")
    result = pipeline.run([tmp_path / "a.txt"], "Extract table", "toon")
    toon_file = next(f for f in result.files if f.name == "answer.toon")
    assert toon_file.read_text(encoding="utf-8") == result.answer
    assert "TOON format only" in SEEN[-1]


def test_table_export_blocks_formulas(pipeline, tmp_path):
    (tmp_path / "a.txt").write_text("items", encoding="utf-8")
    result = pipeline.run([tmp_path / "a.txt"], "Extract table")
    book = openpyxl.load_workbook(next(f for f in result.files if f.name == "answer.xlsx"))
    assert [c.value for c in book.active[2]] == ["'=cmd", "-5"]


def test_large_document_is_chunked(pipeline, tmp_path):
    rows = "name,value\n" + "".join(f"item{i},{i}\n" for i in range(6000))
    (tmp_path / "big.csv").write_text(rows, encoding="utf-8")
    SEEN.clear()
    result = pipeline.run([tmp_path / "big.csv"], "Extract all rows")
    parts = [s for s in SEEN if "This is part" in s]
    assert len(parts) > 1 and all("| name | value |" in p for p in parts)
    assert "item5999" in "".join(parts)
    assert any("parts" in w for w in result.warnings)


def test_bad_inputs(pipeline, tmp_path):
    (tmp_path / "x.exe").write_bytes(b"MZ")
    with pytest.raises(ValueError):
        pipeline.run([tmp_path / "x.exe"])
    with pytest.raises(ValueError):
        pipeline.run([])


def test_page_text_disables_table_detector_after_failure(pipeline):
    class FakePage:
        calls = 0

        def find_tables(self):
            FakePage.calls += 1
            return None  # PyMuPDF returns None when the ML detector fails (e.g. ONNX bad allocation)

        def get_text(self, *args, **kwargs):
            return "plain page text"

    extractor = pipeline.extractor
    extractor._tables_ok = True
    try:
        assert extractor._page_text(FakePage()) == "plain page text"
        assert extractor._page_text(FakePage()) == "plain page text"
        assert FakePage.calls == 1  # detector is not retried on later pages
    finally:
        extractor._tables_ok = True


def test_pdf_table_has_no_phantom_columns(pipeline, tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Stationery invoice for December with table below")
    for i, row in enumerate([("Item", "Price"), ("Pen", "10"), ("Book", "250")]):
        for j, value in enumerate(row):
            box = pymupdf.Rect(72 + j * 150, 100 + i * 24, 222 + j * 150, 124 + i * 24)
            page.draw_rect(box)
            page.insert_text((box.x0 + 5, box.y1 - 7), value)
    doc.save(tmp_path / "t.pdf")
    text = pipeline.run([tmp_path / "t.pdf"]).extracted
    assert "| Item | Price |" in text and "| Book | 250 |" in text


def test_unified_api_extract_and_health(fake_server_env, tmp_path):
    from src import api

    assert api.settings.server_bin.endswith(("llama-server.exe", "llama-server"))
    assert ("src", "runtime", "bin") == Path(api.settings.server_bin).parts[-5:-2]
    assert ("src", "runtime", "models") == api.settings.models_dir.parts[-3:]

    client = TestClient(api.app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "success": True,
        "data": {"status": "ok", "ocr_server": True, "llm_server": True},
    }

    sse = client.get("/health/stream?once=true")
    assert sse.status_code == 200
    assert "text/event-stream" in sse.headers["content-type"]
    assert '"ocr_server": true' in sse.text

    start = client.post("/servers/start")
    assert start.status_code == 200
    start_body = start.json()
    assert start_body["success"] is True
    assert start_body["data"]["ocr_server"] is True and start_body["data"]["llm_server"] is True

    resp = client.post(
        "/extract",
        files=[("files", ("invoice.txt", b"Total: 42", "text/plain"))],
        data={"prompt": "Extract total", "output_format": "json"},
    )
    assert resp.status_code == 200
    resp_body = resp.json()
    assert resp_body["success"] is True
    body = resp_body["data"]
    assert list(body.keys()) == ["answer"]
    assert body["answer"] == '{"total":42}'

    assert client.get("/outputs/nonexistent/answer.json").status_code == 404

    job_resp = client.post(
        "/jobs/extract",
        files=[("files", ("invoice.txt", b"Total: 42", "text/plain"))],
        data={"prompt": "Extract total", "output_format": "json"},
    )
    assert job_resp.status_code == 200
    job_payload = job_resp.json()
    assert job_payload["success"] is True
    job_id = job_payload["data"]["job_id"]
    for _ in range(50):
        poll = client.get(f"/jobs/{job_id}").json()
        assert poll["success"] is True
        if poll["data"]["status"] != "running":
            break
        time.sleep(0.1)
    assert poll["data"]["status"] == "done"
    assert list(poll["data"]["result"].keys()) == ["answer"]
    assert json.loads(poll["data"]["result"]["answer"]) == {"total": 42}

    missing_job = client.get("/jobs/nonexistent")
    assert missing_job.status_code == 404
    err_body = missing_job.json()
    assert err_body["success"] is False and "error" in err_body and "data" not in err_body

    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "Use Via API" in ui_resp.text and "curl -X POST" in ui_resp.text
    assert "Prompt-Based Extraction (Multi-File)" in ui_resp.text and "Copy Doc" in ui_resp.text
    assert "/v1/extract" not in ui_resp.text
    assert "page_range" in ui_resp.text
    assert "Settings" not in ui_resp.text
    assert "Downloads" not in ui_resp.text
    assert "Async Jobs, Capabilities" not in ui_resp.text
    assert "X-API-Key" not in ui_resp.text
    assert client.get("/static/vendor/fonts.css").status_code == 200
    app_css = client.get("/static/vendor/app.css")
    assert app_css.status_code == 200
    assert "immutable" in app_css.headers.get("cache-control", "")


def test_pdf_page_range_and_max_prompt_chars(pipeline, tmp_path):
    doc = pymupdf.open()
    for i in range(1, 5):
        doc.new_page().insert_text((72, 72), f"Digital content on page {i} for range testing")
    pdf_path = tmp_path / "four_pages.pdf"
    doc.save(pdf_path)

    res = pipeline.run([pdf_path], page_range="2, 4")
    assert "page 2" in res.extracted and "page 4" in res.extracted
    assert "page 1" not in res.extracted and "page 3" not in res.extracted

    with pytest.raises(ValueError):
        pipeline.run([pdf_path], page_range="3-1")

    old_limit = pipeline.s.max_prompt_chars
    pipeline.s.max_prompt_chars = 10
    try:
        with pytest.raises(ValueError, match="MAX_PROMPT_CHARS"):
            pipeline.run([pdf_path], prompt="This prompt is definitely longer than 10 chars")
    finally:
        pipeline.s.max_prompt_chars = old_limit


def test_pdf_over_max_pages_errors(pipeline, tmp_path):
    doc = pymupdf.open()
    for i in range(1, 13):
        doc.new_page().insert_text((72, 72), f"Content of page number {i} is here")
    path = tmp_path / "twelve.pdf"
    doc.save(path)
    # 12 pages with no range exceeds MAX_PDF_PAGES (10): error, not silent truncation
    with pytest.raises(ValueError, match="MAX_PDF_PAGES"):
        pipeline.run([path])
    # Selecting exactly 10 pages via page_range is allowed
    res = pipeline.run([path], page_range="3-12")
    assert len(res.segments) == 10
    assert "page number 3 is here" in res.extracted and "page number 12 is here" in res.extracted
    # Selecting 11 pages is an error too
    with pytest.raises(ValueError, match="MAX_PDF_PAGES"):
        pipeline.run([path], page_range="1-11")


def test_ui_credentials_and_production_mode(tmp_path, monkeypatch):
    from src.config import Settings

    monkeypatch.setenv("APP_PLATFORM", "windows" if os.name == "nt" else "linux")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("UI_USER", raising=False)
    monkeypatch.delenv("UI_PASSWORD", raising=False)
    monkeypatch.setenv("PRODUCTION_MODE", "true")
    with pytest.raises(ValueError, match="PRODUCTION_MODE"):
        Settings()

    monkeypatch.setenv("UI_USER", "alice")
    monkeypatch.setenv("UI_PASSWORD", "wonder")
    settings = Settings()
    assert settings.ui_user == "alice" and settings.ui_password == "wonder"


def test_magic_bytes_validation_on_extract(fake_server_env):
    from src import api

    client = TestClient(api.app)
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    assert client.post("/v1/extract").status_code == 404
    assert client.get("/v1/capabilities").status_code == 404

    spoofed = client.post(
        "/extract",
        files=[("files", ("fake.pdf", b"MZ\x90\x00not-a-pdf", "application/pdf"))],
        data={"prompt": "Extract total"},
    )
    assert spoofed.status_code == 400
    assert spoofed.json()["error"]["code"] == "BAD_REQUEST"


def test_log_handler_truncates_at_max_bytes(tmp_path):
    import logging

    from src.config import TruncatingFileHandler

    target = tmp_path / "app.log"
    handler = TruncatingFileHandler(target, maxBytes=300, backupCount=0, encoding="utf-8")
    logger = logging.getLogger("test-truncate")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        for i in range(50):
            logger.info("line-%03d-%s", i, "x" * 40)
        handler.flush()
    finally:
        logger.removeHandler(handler)
        handler.close()
    assert target.stat().st_size <= 400  # rollover emptied it; only tail records remain
    assert "line-049" in target.read_text(encoding="utf-8")
    assert [p.name for p in tmp_path.iterdir()] == ["app.log"]  # no rotated backups


def test_extract_auth_rate_limit_and_cleanup(fake_server_env, monkeypatch):
    import base64

    from src import api
    from src.ratelimit import RateLimiter

    key = base64.b64encode(b"alice:wonder").decode()
    monkeypatch.setattr(api.settings, "ui_user", "alice")
    monkeypatch.setattr(api.settings, "ui_password", "wonder")
    monkeypatch.setattr(
        api, "limiter", RateLimiter(per_minute=2, max_concurrent_per_key=3, max_queued=100, auth_per_minute_ip=10)
    )
    client = TestClient(api.app)
    data_dir = api.settings.data_dir

    def snapshot():
        return (
            {p.name for p in (data_dir / "outputs").iterdir()},
            {p.name for p in (data_dir / "tmp").iterdir()},
        )

    def post(**kwargs):
        return client.post(
            "/extract",
            files=[("files", ("invoice.txt", b"Total: 42", "text/plain"))],
            data={"prompt": "Extract total", "output_format": "json"},
            **kwargs,
        )

    before = snapshot()
    assert post().status_code == 401  # no credentials
    wrong_key = base64.b64encode(b"alice:wrongpass").decode()
    assert post(headers={"Authorization": f"Basic {wrong_key}"}).status_code == 401
    assert post(headers={"X-API-Key": key}).status_code == 401  # old header no longer accepted
    assert snapshot() == before

    ok = post(headers={"Authorization": f"Basic {key}"})
    assert ok.status_code == 200 and ok.json()["data"]["answer"] == '{"total":42}'
    assert snapshot() == before  # uploads temp + outputs folder removed after success

    basic = post(auth=("alice", "wonder"))
    assert basic.status_code == 200
    assert snapshot() == before

    limited = post(headers={"Authorization": f"Basic {key}"})  # 3rd admission within the minute
    assert limited.status_code == 429
    assert limited.headers.get("retry-after")
    assert limited.headers.get("x-ratelimit-limit") == "2"
    assert snapshot() == before

    # Error path also cleans up (unsupported file -> 400, nothing left behind)
    monkeypatch.setattr(
        api, "limiter", RateLimiter(per_minute=60, max_concurrent_per_key=3, max_queued=100, auth_per_minute_ip=10)
    )
    bad = client.post(
        "/extract",
        files=[("files", ("x.exe", b"MZ", "application/octet-stream"))],
        data={},
        headers={"Authorization": f"Basic {key}"},
    )
    assert bad.status_code == 400
    assert snapshot() == before


def test_external_app_integration_contract(fake_server_env, monkeypatch):
    """Simulate an external app (Node/Python/PHP/SPA) calling POST /extract."""
    from src import api
    from src.ratelimit import RateLimiter

    monkeypatch.setattr(api.settings, "ui_user", "ext-client")
    monkeypatch.setattr(api.settings, "ui_password", "s3cr3t-pass")
    monkeypatch.setattr(
        api, "limiter", RateLimiter(per_minute=20, max_concurrent_per_key=3, max_queued=100, auth_per_minute_ip=10)
    )
    client = TestClient(api.app)

    # 1. Missing auth -> standard error envelope + request_id
    unauth = client.post(
        "/extract",
        files=[("files", ("doc.txt", b"Total: 42", "text/plain"))],
        headers={"X-Request-ID": "ext-req-001"},
    )
    assert unauth.status_code == 401
    assert unauth.headers.get("x-request-id") == "ext-req-001"
    err = unauth.json()
    assert err["success"] is False
    assert err["error"]["code"] == "UNAUTHORIZED"
    assert err["request_id"] == "ext-req-001"

    # 2. Multi-file upload + page_range + minified JSON + X-Request-ID echo
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Page 1 skipped text")
    doc.new_page().insert_text((72, 72), "Invoice Total: 42")
    ok = client.post(
        "/extract",
        auth=("ext-client", "s3cr3t-pass"),
        headers={"X-Request-ID": "ext-req-002"},
        files=[
            ("files", ("inv.pdf", doc.tobytes(), "application/pdf")),
            ("files", ("notes.txt", b"Currency: INR", "text/plain")),
        ],
        data={
            "prompt": "Extract total",
            "output_format": "json",
            "ocr_mode": "auto",
            "visual": "false",
            "page_range": "2",
        },
    )
    assert ok.status_code == 200
    assert ok.headers.get("x-request-id") == "ext-req-002"
    assert ok.json() == {"success": True, "data": {"answer": '{"total":42}'}}

    # 3. Missing required 'files' -> 422 VALIDATION_ERROR envelope
    missing_files = client.post("/extract", auth=("ext-client", "s3cr3t-pass"), data={"prompt": "hi"})
    assert missing_files.status_code == 422
    assert missing_files.json()["error"]["code"] == "VALIDATION_ERROR"
