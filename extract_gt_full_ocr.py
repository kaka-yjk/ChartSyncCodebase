#!/usr/bin/env python3
"""
Extract full-image OCR for GT images and cache results to JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import APIConnectionError, InternalServerError

from openai_api_client import FlushOpenAI
from ocr_utils import (
    OCR_MODEL, OCR_TEMPERATURE, OCRFailure, build_full_ocr_prompt,
    lookup_gt_ocr_cache as _find_cached_ocr, parse_ocr_response,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger("extract_gt_full_ocr")


class GPT54VLMClient:
	def __init__(self, model: str = OCR_MODEL, temperature: float = OCR_TEMPERATURE):
		self.model = model
		self.temperature = temperature
		self.client = FlushOpenAI(model=model, temperature=temperature)
		self._initialized = False

	async def _ensure_init(self) -> None:
		await self.client.get_client()
		self._initialized = True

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
	result = parse_ocr_response(raw, ground_truth=True)
	result.update(ocr_model=client.model, ocr_temperature=client.temperature)
	return result


def _resolve_gt_path(task: Dict[str, Any], benchmark_json: Path) -> Optional[Path]:
	benchmark_dir = benchmark_json.parent.parent
	gt_path = benchmark_dir / task.get("edited_image_path", "")
	if gt_path.exists():
		return gt_path
	fallback = Path(task.get("edited_image_path", ""))
	return fallback if fallback.exists() else None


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
	failed = 0

	for i, task in enumerate(tasks):
		image_id = str(task.get("image_id", "")).strip()
		if not image_id:
			LOGGER.warning("[%d/%d] skipping record without image_id", i + 1, len(tasks))
			failed += 1
			continue
		gt_path = _resolve_gt_path(task, args.benchmark)
		if not gt_path:
			LOGGER.warning("[%d/%d] missing GT path for %s", i + 1, len(tasks), task.get("image_id"))
			failed += 1
			continue

		if _find_cached_ocr(cache, image_id, gt_path) is not None:
			continue

		LOGGER.info("[%d/%d] OCR GT: %s", i + 1, len(tasks), image_id)
		# Image IDs are portable across machines. The evaluator still accepts the
		# absolute-path keys used by the original released cache.
		try:
			cache[image_id] = run_full_ocr(client, gt_path)
		except (OCRFailure, OSError, APIConnectionError, InternalServerError) as exc:
			LOGGER.error("GT OCR failed for %s: %s", image_id, exc)
			failed += 1
			continue

		args.output.parent.mkdir(parents=True, exist_ok=True)
		with open(args.output, "w", encoding="utf-8") as f:
			json.dump(cache, f, indent=2, ensure_ascii=False)

	if failed:
		raise SystemExit(f"{failed} GT OCR entries unavailable. Fix the errors and rerun to resume.")
	LOGGER.info("GT OCR extraction complete. Cache size: %d", len(cache))


if __name__ == "__main__":
	main()
