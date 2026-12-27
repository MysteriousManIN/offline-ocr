"""CLI entrypoint: python cli.py invoice.pdf -p "What is the total amount?" -f json"""
import argparse
import shutil
import sys
from pathlib import Path

from src.config import Settings, setup_logging
from src.pipeline import FORMATS, Pipeline


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline OCR + prompt extraction")
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("-p", "--prompt", default="")
    ap.add_argument("-f", "--format", choices=list(FORMATS), default="auto")
    ap.add_argument("--ocr", choices=["auto", "force", "off"], default="auto")
    ap.add_argument("--pages", default="", help="PDF page number or range, e.g. '1, 3-5'")
    ap.add_argument("--visual", action="store_true")
    ap.add_argument("-o", "--out", type=Path, help="Copy output files into this directory")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):  # Ensure UTF-8 output on Windows consoles
        stream.reconfigure(encoding="utf-8", errors="replace")
    settings = Settings()
    setup_logging(settings)
    try:
        result = Pipeline(settings).run(args.files, args.prompt, args.format, args.ocr, args.visual, page_range=args.pages)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(result.answer)
    for w in result.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for f in result.files:
            shutil.copy2(f, args.out / f.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
