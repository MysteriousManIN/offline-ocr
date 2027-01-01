"""Extract text and visual pages from PDF, image, Word, Excel, PowerPoint, and text files."""
import csv
import datetime as dt
import io
import logging
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import openpyxl
import pymupdf
import xlrd
from charset_normalizer import from_bytes
from docx import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table as DocxTable
from PIL import Image, ImageSequence
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from src.config import Settings

log = logging.getLogger("extract")

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
TEXT_EXT = {".txt", ".md", ".markdown", ".log", ".json", ".xml", ".yaml", ".yml"}
LEGACY = {".doc": "docx", ".odt": "docx", ".rtf": "docx", ".ppt": "pptx", ".odp": "pptx", ".ods": "xlsx"}
SUPPORTED = IMAGE_EXT | TEXT_EXT | set(LEGACY) | {
    ".pdf", ".docx", ".pptx", ".xlsx", ".xlsm", ".xls", ".csv", ".tsv"}

Image.MAX_IMAGE_PIXELS = 100_000_000  # Decompression bomb guard
MAX_UNZIPPED = 600 * 1024 * 1024
OcrFn = Callable[[Image.Image], tuple[str, str]]


@dataclass
class Segment:
    label: str
    text: str
    method: str = "native"  # native_pdf | native_docx | native_xlsx | native_pptx | native_text | glm_ocr
    page_number: int = 1


@dataclass
class Extraction:
    segments: list[Segment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    images: list[tuple[str, Image.Image]] = field(default_factory=list)  # Visual mode
    mime_type: str = "application/octet-stream"
    page_count: int = 0

    def add(self, label: str, text: str, method: str = "native", page_number: int = 1) -> None:
        if text and text.strip():
            self.segments.append(Segment(label, text.strip(), method, page_number))


class Extractor:
    def __init__(self, settings: Settings, ocr: OcrFn) -> None:
        self.s = settings
        self.ocr = ocr
        self._tables_ok = True  # Flipped off permanently if the ML table detector fails

    def extract(
        self,
        path: Path,
        ocr_mode: str = "auto",
        keep_images: bool = False,
        page_range: str = "",
    ) -> Extraction:
        """Extract content from a file. ocr_mode: auto | force | off."""
        path = Path(path)
        ext = path.suffix.lower()
        if ext not in SUPPORTED:
            raise ValueError(f"Unsupported file type: {ext or '(no extension)'}")
        if path.stat().st_size > self.s.max_file_mb * 1024 * 1024:
            raise ValueError(f"File exceeds {self.s.max_file_mb} MB limit")
        Image.MAX_IMAGE_PIXELS = self.s.max_image_pixels
        out = Extraction()
        out.mime_type = sniff_mime_and_validate(path, ext)
        self._dispatch(path, ext, out, ocr_mode, keep_images, page_range)
        if not out.segments:
            out.warnings.append(f"{path.name}: no text extracted")
        return out

    def _dispatch(self, path, ext, out, mode, keep, page_range="") -> None:
        if ext in LEGACY:
            with tempfile.TemporaryDirectory(dir=self.s.data_dir / "tmp") as tmp:
                converted = self._convert(path, LEGACY[ext], Path(tmp))
                self._dispatch(converted, converted.suffix, out, mode, keep, page_range)
        elif ext == ".pdf":
            self._pdf(path, out, mode, keep, page_range)
        elif ext in IMAGE_EXT:
            self._image(path, out, mode, keep)
        elif ext in {".docx", ".pptx", ".xlsx", ".xlsm"}:
            self._check_zip(path)
            {".docx": self._docx, ".pptx": self._pptx}.get(ext, self._xlsx)(path, out, mode)
        elif ext == ".xls":
            self._xls(path, out)
        elif ext in {".csv", ".tsv"}:
            text = read_text(path)
            rows = csv.reader(io.StringIO(text), delimiter="\t" if ext == ".tsv" else sniff(text))
            out.page_count = max(out.page_count, 1)
            out.add("table", self._table(rows, out, path.name), "native_text", 1)
        else:
            out.page_count = max(out.page_count, 1)
            out.add("text", read_text(path), "native_text", 1)

    # ---------- helpers ----------
    def _table(self, rows, out: Extraction, name: str) -> str:
        data = []
        for row in rows:
            cells = [cell_str(c) for c in row]
            if any(cells):
                data.append(cells)
            if len(data) > self.s.max_rows:
                out.warnings.append(f"{name}: truncated to first {self.s.max_rows} rows")
                data = data[: self.s.max_rows]
                break
        return markdown_table(data)

    def _page_text(self, page) -> str:
        """Native page text with tables; plain-text fallback if table detection fails."""
        if not self._tables_ok:
            return page.get_text("text", sort=True)
        try:
            return page_text(page)
        except Exception as exc:  # Table detection is optional; never lose plain text
            # e.g. ONNX "bad allocation" under memory pressure: fail once, don't retry per page
            self._tables_ok = False
            log.warning("table detection failed (%s: %s); using plain text", type(exc).__name__, exc)
            return page.get_text("text", sort=True)

    def _run_ocr(self, image: Image.Image, label: str, out: Extraction, page_number: int = 1) -> None:
        text, warning = self.ocr(image)
        out.add(label, text, "glm_ocr", page_number)
        if warning:
            out.warnings.append(f"{label}: {warning}")

    def _embedded(self, blob: bytes, label: str, out: Extraction, mode: str,
                  page_number: int = 1) -> None:
        if mode == "off":
            return
        try:
            with Image.open(io.BytesIO(blob)) as image:
                if image.width < 100 or image.height < 40:  # Skip small icons / bullets
                    return
                image.load()
                self._run_ocr(image, label, out, page_number)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            out.warnings.append(f"{label}: failed to read image ({type(exc).__name__})")

    def _keep(self, image: Image.Image, label: str, out: Extraction) -> None:
        if len(out.images) < self.s.max_visual_pages:
            copy = image.convert("RGB")
            copy.thumbnail((1280, 1280))
            out.images.append((label, copy))

    def _check_zip(self, path: Path) -> None:
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED:
                raise ValueError("Office archive uncompressed size exceeds limit (possible zip bomb)")

    def _convert(self, path: Path, target: str, tmp: Path) -> Path:
        soffice = shutil.which("soffice") or shutil.which("libreoffice")
        if not soffice and self.s.platform == "windows":
            for candidate in (r"C:\Program Files\LibreOffice\program\soffice.exe",
                              r"C:\Program Files (x86)\LibreOffice\program\soffice.exe"):
                if Path(candidate).exists():
                    soffice = candidate
        if not soffice:
            raise RuntimeError(f"Install LibreOffice to process {path.suffix} files")
        profile = (tmp / "profile").resolve().as_uri()
        subprocess.run([soffice, f"-env:UserInstallation={profile}", "--headless",
                        "--convert-to", target, "--outdir", str(tmp), str(path.resolve())],
                       check=True, capture_output=True, timeout=180)
        result = tmp / f"{path.stem}.{target}"
        if not result.exists():
            raise RuntimeError(f"LibreOffice conversion failed: {path.name}")
        return result

    # ---------- formats ----------
    def _pdf(self, path, out, mode, keep, page_range: str = "") -> None:
        with pymupdf.open(path) as doc:
            if doc.needs_pass:
                raise ValueError("PDF is password protected")
            out.page_count = doc.page_count
            if page_range.strip():
                indices = parse_page_range(page_range, doc.page_count)
            else:
                indices = list(range(doc.page_count))
            if len(indices) > self.s.max_pdf_pages:
                raise ValueError(
                    f"{path.name}: {len(indices)} PDF pages to scan exceeds the maximum of "
                    f"{self.s.max_pdf_pages} pages (MAX_PDF_PAGES). "
                    "Use page_range to select up to that many pages.")
            seen_xrefs: set[int] = set()
            embedded_count = 0
            for i in indices:
                page, label = doc[i], f"page {i + 1}"
                native = page.get_text("text").strip()
                use_ocr = mode == "force" or (mode == "auto" and needs_ocr(page, native))
                page_ocrd = False
                if use_ocr or keep:
                    image = render(page, self.s.pdf_dpi)
                    if keep:
                        self._keep(image, label, out)
                    if use_ocr:
                        before = len(out.segments)
                        self._run_ocr(image, label, out, i + 1)
                        page_ocrd = len(out.segments) > before
                        if not page_ocrd and native:
                            # OCR came back empty; keep the page's own text layer
                            out.add(label, self._page_text(page), "native_pdf", i + 1)
                if not use_ocr:
                    out.add(label, self._page_text(page), "native_pdf", i + 1)
                if mode != "off" and not page_ocrd and embedded_count < self.s.max_pages:
                    # Text may live inside an embedded image even when the page
                    # has a usable text layer (scanned annexure, photo, screenshot)
                    embedded_count += self._pdf_embedded_images(doc, page, label, out, i + 1, seen_xrefs)

    def _pdf_embedded_images(self, doc, page, label, out, page_number, seen_xrefs) -> int:
        """OCR large embedded images on a natively-read page; returns how many were sent to OCR."""
        area = abs(page.rect)
        if not area:
            return 0
        sent = 0
        # xrefs=True: info["xref"] is the document xref ("number" is just a list ordinal)
        for n, info in enumerate(page.get_image_info(xrefs=True), 1):
            xref = info["xref"]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            if sent >= self.s.max_pages:
                break
            # Logos, stamps and photos cover a tiny fraction of the page; a
            # scanned document/screenshot stands out by covering a real area
            if abs(pymupdf.Rect(info["bbox"]) & page.rect) / area < 0.05:
                continue
            try:
                blob = doc.extract_image(xref)["image"]
            except (KeyError, RuntimeError, ValueError):  # e.g. soft-mask xrefs are listed as images
                log.warning("embedded image extract failed", exc_info=True)
                continue
            sent += 1
            self._embedded(blob, f"{label} image {n}", out, "auto", page_number)
        return sent

    def _image(self, path, out, mode, keep) -> None:
        with Image.open(path) as image:
            frames = 0
            for i, frame in enumerate(ImageSequence.Iterator(image)):
                if i >= self.s.max_pages or (i and path.suffix.lower() == ".gif"):
                    break
                frames += 1
                label = f"image {i + 1}"
                if keep:
                    self._keep(frame, label, out)
                if mode == "off":
                    out.warnings.append("OCR is off; skipped text extraction from image")
                    break
                self._run_ocr(frame.copy(), label, out, i + 1)
            out.page_count = max(out.page_count, frames or 1)

    def _docx(self, path, out, mode) -> None:
        doc = DocxDocument(path)
        parts: list[str] = []
        for block in doc.iter_inner_content():
            if isinstance(block, DocxTable):
                rows = []
                for row in block.rows:
                    seen, cells = set(), []
                    for cell in row.cells:  # Deduplicate merged cells
                        if cell._tc not in seen:
                            seen.add(cell._tc)
                            cells.append(cell.text)
                    rows.append(cells)
                parts.append(self._table(rows, out, path.name))
            elif block.text.strip():
                style = block.style.name if block.style else ""
                level = style.removeprefix("Heading ")
                prefix = "#" * int(level) + " " if level.isdigit() else ""
                parts.append(prefix + block.text)
        out.page_count = max(out.page_count, 1)
        out.add("body", "\n".join(parts), "native_docx", 1)

        boxes = []
        for box in doc.element.body.iter(qn("w:txbxContent")):
            text = "".join(t.text or "" for t in box.iter(qn("w:t")))
            if text and text not in boxes:
                boxes.append(text)
        out.add("text boxes", "\n".join(boxes))

        margins = []
        for section in doc.sections:
            for part in (section.header, section.footer):
                text = "\n".join(p.text for p in part.paragraphs if p.text.strip())
                if text and text not in margins:
                    margins.append(text)
        out.add("header/footer", "\n".join(margins))

        images = [r.target_part for r in doc.part.rels.values()
                  if "image" in r.reltype and not r.is_external]
        for n, part in enumerate(images[: self.s.max_pages], 1):
            self._embedded(part.blob, f"embedded image {n}", out, mode)

    def _pptx(self, path, out, mode) -> None:
        slides = Presentation(path).slides
        if len(slides) > self.s.max_pages:
            out.warnings.append(f"{path.name}: truncated to first {self.s.max_pages} slides")
        for n, slide in enumerate(list(slides)[: self.s.max_pages], 1):
            label, parts, pictures = f"slide {n}", [], []

            def walk(shapes):
                for sh in sorted(shapes, key=lambda x: (x.top or 0, x.left or 0)):
                    if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
                        walk(sh.shapes)
                    elif sh.has_text_frame:
                        parts.append(sh.text_frame.text)
                    elif getattr(sh, "has_table", False):
                        parts.append(self._table(
                            [[c.text for c in r.cells] for r in sh.table.rows], out, path.name))
                    elif getattr(sh, "has_chart", False):
                        parts.append(chart_text(sh.chart))
                    if hasattr(sh, "image"):
                        try:
                            pictures.append(sh.image.blob)
                        except (ValueError, KeyError):
                            out.warnings.append(f"{label}: skipped linked/empty picture")

            walk(slide.shapes)
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text
                if notes.strip():
                    parts.append("Speaker notes: " + notes)
            out.add(label, "\n".join(p for p in parts if p.strip()), "native_pptx", n)
            for i, blob in enumerate(pictures, 1):
                self._embedded(blob, f"{label} picture {i}", out, mode)
        out.page_count = max(out.page_count, len(slides))

    def _xlsx(self, path, out, mode) -> None:
        values = openpyxl.load_workbook(path, read_only=True, data_only=True)
        formulas = openpyxl.load_workbook(path, read_only=True, data_only=False)
        try:
            for sheet in values.worksheets:
                pairs = zip(sheet.iter_rows(values_only=True),
                            formulas[sheet.title].iter_rows(values_only=True))
                # Fall back to formula text when cached value is missing
                rows = ([f if v is None else v for v, f in zip(vr, fr)] for vr, fr in pairs)
                out.add(f"sheet {sheet.title}", self._table(rows, out, sheet.title), "native_xlsx", 1)
        finally:
            values.close()
            formulas.close()
        out.page_count = max(out.page_count, 1)

    def _xls(self, path, out) -> None:
        book = xlrd.open_workbook(path)
        for sheet in book.sheets():
            def convert(c):
                if c.ctype == xlrd.XL_CELL_DATE:
                    return xlrd.xldate_as_datetime(c.value, book.datemode)
                if c.ctype == xlrd.XL_CELL_BOOLEAN:
                    return bool(c.value)
                return c.value

            rows = ([convert(c) for c in sheet.row(i)] for i in range(sheet.nrows))
            out.add(f"sheet {sheet.name}", self._table(rows, out, sheet.name), "native_xls", 1)
        out.page_count = max(out.page_count, 1)


_MIME_MAP = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".webp": "image/webp",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xlsm": "application/vnd.ms-excel.sheet.macroEnabled.12",
    ".xls": "application/vnd.ms-excel",
    ".csv": "text/csv",
    ".tsv": "text/tab-separated-values",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


def sniff_mime_and_validate(path: Path, ext: str) -> str:
    """Verify file magic bytes match the declared extension to block spoofed uploads."""
    with open(path, "rb") as f:
        head = f.read(16)
    if ext == ".pdf" and not head.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF signature")
    if ext in {".docx", ".pptx", ".xlsx", ".xlsm"} and not head.startswith(b"PK\x03\x04"):
        raise ValueError(f"Invalid Office archive signature for {ext}")
    if ext == ".png" and not head.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG signature")
    if ext in {".jpg", ".jpeg"} and not head.startswith(b"\xff\xd8\xff"):
        raise ValueError("Invalid JPEG signature")
    if ext == ".gif" and not head.startswith((b"GIF87a", b"GIF89a")):
        raise ValueError("Invalid GIF signature")
    if ext == ".bmp" and not head.startswith(b"BM"):
        raise ValueError("Invalid BMP signature")
    if ext in {".tif", ".tiff"} and not head.startswith((b"II*\x00", b"MM\x00*")):
        raise ValueError("Invalid TIFF signature")
    if ext == ".webp" and not (head.startswith(b"RIFF") and head[8:12] == b"WEBP"):
        raise ValueError("Invalid WEBP signature")
    return _MIME_MAP.get(ext, "application/octet-stream")


def parse_page_range(spec: str, total_pages: int) -> list[int]:
    """Parse 1-indexed page numbers/ranges like '1, 3-5' into sorted unique 0-indexed page numbers."""
    pages: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            bounds = token.split("-", 1)
            if not (bounds[0].strip().isdigit() and bounds[1].strip().isdigit()):
                raise ValueError(f"Invalid page range: '{token}'")
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range: '{token}'")
            pages.update(p - 1 for p in range(start, min(end, total_pages) + 1))
        else:
            if not token.isdigit() or int(token) < 1:
                raise ValueError(f"Invalid page number: '{token}'")
            p = int(token)
            if p <= total_pages:
                pages.add(p - 1)
    if not pages:
        raise ValueError(f"No matching pages in range '{spec}' (PDF has {total_pages} pages)")
    return sorted(pages)


def needs_ocr(page, native: str) -> bool:
    if len(native) < 30:
        return True
    bad = sum(c == "\ufffd" or (ord(c) < 32 and c not in "\n\r\t") for c in native)
    if bad / len(native) > 0.05:  # Broken font encoding
        return True
    area = abs(page.rect)
    covered = sum(abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in page.get_image_info())
    return len(native) < 500 and area > 0 and covered / area > 0.3


def render(page, dpi: int) -> Image.Image:
    longest_inches = max(page.rect.width, page.rect.height) / 72
    dpi = max(36, min(dpi, int(4000 / max(longest_inches, 0.1))))
    pix = page.get_pixmap(dpi=dpi, alpha=False, colorspace=pymupdf.csRGB)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def page_text(page) -> str:
    """Extract native text and convert detected tables to Markdown without duplication.

    Raises RuntimeError when the ML table detector fails internally — PyMuPDF
    reports e.g. an ONNX bad-allocation by returning None, not by raising.
    """
    found = page.find_tables()
    if found is None:
        raise RuntimeError("find_tables returned None")
    tables = found.tables
    if not tables:
        return page.get_text("text", sort=True)
    boxes = [pymupdf.Rect(t.bbox) for t in tables]
    items = [(b.y0, b.x0, table_markdown(t.extract())) for t, b in zip(tables, boxes)]
    for x0, y0, x1, y1, text, *_, kind in page.get_text("blocks"):
        center = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if kind == 0 and not any(center in b for b in boxes):
            items.append((y0, x0, text))
    return "\n".join(t.strip() for _, _, t in sorted(items, key=lambda i: i[:2]))


def table_markdown(raw: list[list]) -> str:
    rows = [[cell_str(c) for c in row] for row in raw]
    rows = [r for r in rows if any(r)]
    keep = [i for i in range(len(rows[0]) if rows else 0) if any(r[i] for r in rows)]
    return markdown_table([[r[i] for i in keep] for r in rows])


def chart_text(chart) -> str:
    try:
        cats = [str(c) for c in chart.plots[0].categories]
        rows = [["series", *cats]] + [[s.name, *s.values] for p in chart.plots for s in p.series]
        return "Chart data:\n" + markdown_table([[cell_str(c) for c in r] for r in rows])
    except Exception:
        log.warning("chart data read failed", exc_info=True)
        return ""


def cell_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, dt.datetime) and value.time() == dt.time():
        value = value.date()
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).replace("\r", "").replace("\n", " ").replace("|", "\\|").strip()


def markdown_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(map(len, rows))
    lines = ["| " + " | ".join(r + [""] * (width - len(r))) + " |" for r in rows]
    lines.insert(1, "|" + "---|" * width)
    return "\n".join(lines)


def sniff(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def read_text(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        best = from_bytes(data).best()
        return str(best) if best else data.decode("latin-1")
