"""One-time model downloader (requires internet): python download_models.py --profile t4"""
import argparse
import fnmatch
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

from src.config import BASE_DIR, Settings

OCR = ("ggml-org/GLM-OCR-GGUF", "*Q8_0.gguf", "mmproj*.gguf")
PROFILES = {
    # 12-16 GB+ VRAM (e.g. Colab T4)
    "t4": {"ocr": OCR, "llm": ("unsloth/Qwen3.5-9B-GGUF", "*UD-Q4_K_XL.gguf", "mmproj-F16.gguf")},
    # 6-8 GB VRAM or CPU-only
    "lite": {"ocr": OCR, "llm": ("unsloth/Qwen3.5-4B-GGUF", "*Q4_K_M.gguf", "mmproj-F16.gguf")},
}


def pick(files: list[str], pattern: str, mmproj: bool) -> str:
    matches = sorted(f for f in files if fnmatch.fnmatch(f.split("/")[-1], pattern)
                     and ("mmproj" in f.lower()) == mmproj)
    if not matches:
        raise SystemExit(f"No file matched '{pattern}'. Available: {files}")
    preferred = [m for m in matches if "q8" in m.lower() or "f16" in m.lower()]
    return (preferred if mmproj and preferred else matches)[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(PROFILES), default="t4")
    profile = PROFILES[ap.parse_args().profile]
    settings = Settings()
    manifest = {}
    for role, (repo, model_pattern, mmproj_pattern) in profile.items():
        files = list_repo_files(repo)
        target = settings.models_dir / repo.split("/")[-1]
        entry = {"repo": repo}
        for key, pattern in (("model", model_pattern), ("mmproj", mmproj_pattern)):
            name = pick(files, pattern, key == "mmproj")
            print(f"Downloading {repo}/{name}")
            path = hf_hub_download(repo, name, local_dir=target)
            file = Path(path).resolve()
            entry[key] = file.relative_to(BASE_DIR).as_posix() if file.is_relative_to(BASE_DIR) else str(file)
        manifest[role] = entry
    (settings.models_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Done. The app can now run completely offline.")


if __name__ == "__main__":
    main()
