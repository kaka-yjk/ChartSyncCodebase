"""Full-image OCR contract shared by GT extraction and evaluation."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)
OCR_MODEL = "gpt-5.4"
OCR_TEMPERATURE = 0.0


class OCRFailure(ValueError):
    """An OCR response cannot be used for scoring."""


def build_full_ocr_prompt() -> str:
    return (
        "You are an OCR engine for chart/document images.\n"
        "Extract ALL visible text in the full image and provide each text with one normalized bbox.\n"
        "Return ONLY a valid JSON object with this schema:\n"
        "{\n"
        '  "items": [\n'
        '    {"text": "<detected text>", "bbox": [xmin, ymin, xmax, ymax]}\n'
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- bbox is normalized to [0,1000].\n"
        "- xmin < xmax, ymin < ymax.\n"
        "- No markdown, no explanation.\n"
    )


def _item(entry: Any) -> dict:
    # Preserve the legacy string and text-only formats. Never drop numeric zero.
    if isinstance(entry, str):
        entry = {"text": entry}
    if not isinstance(entry, dict):
        raise OCRFailure("invalid OCR item")
    text = next((entry[k] for k in ("text", "ocr_text", "value") if k in entry), None)
    if (type(text) not in (str, int, float) or not str(text).strip()
            or (isinstance(text, float) and not math.isfinite(text))):
        raise OCRFailure("missing or invalid OCR text")
    box = next((entry[k] for k in ("bbox", "box", "normalized_bbox") if k in entry),
               [0, 0, 1000, 1000])
    if not isinstance(box, list) or len(box) != 4:
        raise OCRFailure("invalid OCR bounding box")
    try:
        x1, y1, x2, y2 = [round(float(n)) for n in box]
    except (ValueError, OverflowError, TypeError) as exc:
        raise OCRFailure("invalid OCR coordinates") from exc
    if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
        raise OCRFailure("invalid OCR bounding box")
    return {"text": str(text).strip(), "bbox": [x1, y1, x2, y2]}


def parse_ocr_response(raw: str, *, ground_truth: bool = False) -> dict:
    """Only a recognized empty list can indicate a genuinely blank prediction."""
    if not isinstance(raw, str) or not raw.strip():
        raise OCRFailure("missing OCR response")
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw.strip(), re.I | re.S)
    try:
        parsed = json.loads(fence.group(1) if fence else raw)
    except json.JSONDecodeError as exc:
        raise OCRFailure("invalid OCR JSON") from exc
    entries = parsed
    if isinstance(parsed, dict):
        if parsed.get("error") or parsed.get("status") in ("error", "failed") or parsed.get("success") is False:
            raise OCRFailure("OCR provider reported an error")
        for key in ("items", "results", "ocr", "text_blocks"):
            if key in parsed:
                entries = parsed[key]
                break
        else:
            if "text" in parsed:
                entries = [parsed]
    if not isinstance(entries, list):
        raise OCRFailure("unrecognized OCR schema")
    items = [_item(entry) for entry in entries]
    if ground_truth and not items:
        raise OCRFailure("empty ground-truth transcription")
    items.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    return {"items": items, "joined_text": "\n".join(i["text"] for i in items), "raw": parsed}


def lookup_gt_ocr_cache(cache: dict, image_id: str, gt_path: Path,
                        model: str = OCR_MODEL, temperature: float = OCR_TEMPERATURE) -> dict | None:
    """Reuse validated ID/path entries. Old GT caches used the paper OCR defaults."""
    entry = cache.get(image_id)
    if entry is None:
        entry = cache.get(str(gt_path.resolve()))
    if entry is None:
        suffix = f"/edited_images/{image_id}.png"
        entry = next((v for k, v in cache.items() if k.replace("\\", "/").endswith(suffix)), None)
    if entry is None:
        return None
    if isinstance(entry, dict) and (
        entry.get("ocr_model", OCR_MODEL) == model
        and entry.get("ocr_temperature", OCR_TEMPERATURE) == temperature
        and isinstance(entry.get("items"), list) and entry["items"]
    ):
        try:
            items = [_item(i) for i in entry["items"]]
            if "\n".join(i["text"] for i in items) == entry.get("joined_text"):
                return entry
        except OCRFailure:
            pass
    LOGGER.warning("Ignoring invalid or incompatible GT OCR cache entry for %s", image_id)
    return None
