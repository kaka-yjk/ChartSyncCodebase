#!/usr/bin/env python3
"""
Extract full-image OCR for GT images and cache results to JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai_api_client import FlushOpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger("extract_gt_full_ocr")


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


def _coerce_bbox(value: Any) -> Optional[List[int]]:
	if not isinstance(value, (list, tuple)) or len(value) != 4:
		return None
	try:
		box = [int(round(float(v))) for v in value]
	except Exception:
		return None
	x1, y1, x2, y2 = box
	if x2 <= x1 or y2 <= y1:
		return None
	return [max(0, min(1000, x1)), max(0, min(1000, y1)), max(0, min(1000, x2)), max(0, min(1000, y2))]


def _parse_ocr_items(raw: Any) -> List[Dict[str, Any]]:
	items: List[Dict[str, Any]] = []

	def add_item(text: Any, bbox: Any) -> None:
		txt = str(text or "").strip()
		box = _coerce_bbox(bbox)
		if not txt:
			return
		if not box:
			box = [0, 0, 1000, 1000]
		items.append({"text": txt, "bbox": box})

	candidates: List[Any] = []
	if isinstance(raw, dict):
		if isinstance(raw.get("items"), list):
			candidates = raw["items"]
		elif isinstance(raw.get("results"), list):
			candidates = raw["results"]
		elif isinstance(raw.get("ocr"), list):
			candidates = raw["ocr"]
		elif isinstance(raw.get("text_blocks"), list):
			candidates = raw["text_blocks"]
		elif isinstance(raw.get("text"), str):
			add_item(raw.get("text"), [0, 0, 1000, 1000])
			return items
	elif isinstance(raw, list):
		candidates = raw

	for c in candidates:
		if isinstance(c, dict):
			add_item(
				c.get("text") or c.get("ocr_text") or c.get("value"),
				c.get("bbox") or c.get("box") or c.get("normalized_bbox"),
			)
		elif isinstance(c, str):
			add_item(c, [0, 0, 1000, 1000])

	return items


class GPT54VLMClient:
	def __init__(self, model: str = "gpt-5.4", temperature: float = 0.0):
		self.model = model
		self.temperature = temperature
		self.client = FlushOpenAI(model=model, temperature=temperature)
		self._initialized = False

	async def _ensure_init(self) -> None:
		await self.client.get_client()
		self._initialized = True

	def extract_json(self, text: str) -> Optional[dict]:
		if not isinstance(text, str):
			text = str(text)
		try:
			match = re.search(r"\{.*\}", text, re.DOTALL)
			if match:
				return json.loads(match.group(0))
			return json.loads(text)
		except Exception as e:
			LOGGER.error("JSON extract failed: %s. Raw: %s", e, text[:200])
		return None

	async def chat_multimodal_async(self, text_prompt: str, image_paths: List[Path]) -> str:
		await self._ensure_init()
		try:
			content = []
			for img_p in image_paths:
				b64 = self.client.encode_image(str(img_p))
				content.append({
					"type": "image_url",
					"image_url": {"url": f"data:image/png;base64,{b64}"}
				})
			content.append({"type": "text", "text": text_prompt})
			messages = [{"role": "user", "content": content}]
			return await self.client.ainvoke(messages=messages)
		finally:
			await self.client.close()

	def chat_multimodal(self, text_prompt: str, image_paths: List[Path]) -> str:
		return asyncio.run(self.chat_multimodal_async(text_prompt, image_paths))


def run_full_ocr(client: GPT54VLMClient, image_path: Path) -> Dict[str, Any]:
	prompt = build_full_ocr_prompt()
	raw = client.chat_multimodal(
		text_prompt=prompt,
		image_paths=[image_path],
	)
	parsed = client.extract_json(raw)

	if not parsed:
		LOGGER.warning("VLM returned invalid JSON for OCR. Using empty list. Raw response: %s", raw)
		return {
			"items": [],
			"joined_text": "",
			"raw": raw,
		}

	items = _parse_ocr_items(parsed)
	items.sort(key=lambda x: (x["bbox"][1], x["bbox"][0]))
	joined_text = "\n".join([x["text"] for x in items])

	return {
		"items": items,
		"joined_text": joined_text,
		"raw": parsed,
	}


def _resolve_gt_path(task: Dict[str, Any], benchmark_json: Path) -> Optional[Path]:
	benchmark_dir = benchmark_json.parent.parent
	gt_path = benchmark_dir / task.get("edited_image_path", "")
	if gt_path.exists():
		return gt_path
	fallback = Path(task.get("edited_image_path", ""))
	return fallback if fallback.exists() else None


def _find_cached_ocr(cache: Dict[str, Any], image_id: str, gt_path: Path) -> Optional[Dict[str, Any]]:
	"""Support portable image-id keys and the legacy absolute-path cache keys."""
	value = cache.get(image_id)
	if isinstance(value, dict):
		return value

	absolute_key = str(gt_path.resolve())
	value = cache.get(absolute_key)
	if isinstance(value, dict):
		return value

	legacy_suffix = f"/edited_images/{image_id}.png"
	for key, value in cache.items():
		if isinstance(value, dict) and str(key).replace("\\", "/").endswith(legacy_suffix):
			return value
	return None


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("--benchmark", type=Path, default=Path("../ChartSync/chartsync_benchmark.json"))
	parser.add_argument("--output", type=Path, default=Path("outputs/gt_full_ocr_cache.json"))
	args = parser.parse_args()

	with open(args.benchmark, "r", encoding="utf-8") as f:
		tasks = json.load(f)

	cache: Dict[str, Any] = {}
	if args.output.exists():
		try:
			with open(args.output, "r", encoding="utf-8") as f:
				data = json.load(f)
			if isinstance(data, dict):
				cache = data
		except Exception as e:
			LOGGER.warning("Failed to load existing cache %s: %s", args.output, e)

	client = GPT54VLMClient()

	for i, task in enumerate(tasks):
		image_id = str(task.get("image_id", "")).strip()
		if not image_id:
			LOGGER.warning("[%d/%d] skipping record without image_id", i + 1, len(tasks))
			continue
		gt_path = _resolve_gt_path(task, args.benchmark)
		if not gt_path:
			LOGGER.warning("[%d/%d] missing GT path for %s", i + 1, len(tasks), task.get("image_id"))
			continue

		if _find_cached_ocr(cache, image_id, gt_path) is not None:
			continue

		LOGGER.info("[%d/%d] OCR GT: %s", i + 1, len(tasks), image_id)
		# Image IDs are portable across machines. The evaluator still accepts the
		# absolute-path keys used by the original released cache.
		cache[image_id] = run_full_ocr(client, gt_path)

		args.output.parent.mkdir(parents=True, exist_ok=True)
		with open(args.output, "w", encoding="utf-8") as f:
			json.dump(cache, f, indent=2, ensure_ascii=False)

	LOGGER.info("GT OCR extraction complete. Cache size: %d", len(cache))


if __name__ == "__main__":
	main()
