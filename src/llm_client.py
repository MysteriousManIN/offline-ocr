"""Lightweight client for llama-server's OpenAI-compatible API."""
import base64
import io
import logging
import time

import httpx
from PIL import Image, ImageOps, ImageStat

from src.config import ModelSpec, Settings
from src.llama_manager import LlamaManager

log = logging.getLogger("client")


def prepare_image(image: Image.Image, max_side: int) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.split()[-1])
    else:
        image = image.convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


def is_blank(image: Image.Image) -> bool:
    low, high = ImageStat.Stat(image.convert("L")).extrema[0]
    return high - low < 16


def data_uri(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class LlamaClient:
    def __init__(self, settings: Settings, manager: LlamaManager) -> None:
        self.s = settings
        self.manager = manager
        self.http = httpx.Client(timeout=settings.request_timeout, trust_env=False)

    def _post(self, spec: ModelSpec, path: str, payload: dict) -> dict:
        error: Exception | None = None
        for attempt in range(3):
            self.manager.ensure(spec)  # Restart server if it crashed
            try:
                r = self.http.post(f"{spec.url}{path}", json=payload)
                if r.status_code >= 500:
                    raise httpx.HTTPError(f"HTTP {r.status_code}: {r.text[:500]}")
                if r.status_code >= 400:
                    raise RuntimeError(f"llama-server HTTP {r.status_code}: {r.text[:500]}")
                return r.json()
            except httpx.HTTPError as exc:
                error = exc
                log.warning("%s request failed (attempt %d): %s", spec.name, attempt + 1, exc)
                time.sleep(2 ** attempt)
        raise RuntimeError(f"No response from {spec.name} server: {error}")

    def chat(self, spec: ModelSpec, content, system: str = "", **params) -> tuple[str, str]:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": content})
        payload = {"messages": messages, "temperature": 0.0, "max_tokens": spec.max_tokens, **params}
        choice = self._post(spec, "/v1/chat/completions", payload)["choices"][0]
        return (choice["message"].get("content") or "").strip(), choice.get("finish_reason", "")

    def count_tokens(self, text: str) -> int:
        return len(self._post(self.s.llm, "/tokenize", {"content": text})["tokens"])

    def ocr(self, image: Image.Image) -> tuple[str, str]:
        """Run OCR on a single image -> (text, warning)."""
        image = prepare_image(image, self.s.ocr_max_side)
        if min(image.size) < 8 or is_blank(image):
            return "", ""
        content = [{"type": "image_url", "image_url": {"url": data_uri(image)}},
                   {"type": "text", "text": self.s.ocr_prompt}]
        text, finish = self.chat(self.s.ocr, content)
        if finish == "length":  # Often caused by a repetition loop; retry once with repeat_penalty
            text, finish = self.chat(self.s.ocr, content, repeat_penalty=1.15)
        return text, "OCR output truncated at token limit" if finish == "length" else ""
