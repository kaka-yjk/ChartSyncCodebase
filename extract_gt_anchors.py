import json
import argparse
import asyncio
import logging
import re
from pathlib import Path
from typing import List, Dict, Any

from openai_api_client import FlushOpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger("extract_gt_anchors")

SYSTEM_PROMPT = """You are an expert in chart image analysis and OCR.
Your task is to identify all text instances that were edited according to the given instruction by comparing a Source image and a Ground Truth (GT) image.

Rules:
1. Identify only the text instances that were actually changed, added, or moved as a result of the instruction.
2. For each identified instance, provide the final text content as it appears in the GT image.
3. Provide the precise normalized bounding box (xmin, ymin, xmax, ymax) of each instance in the GT image (normalized to [0, 1000]).
    - The box must tightly and exactly cover the target text glyphs only.
    - The text must be fully inside the box with minimal padding.
4. If the same target text appears in multiple locations (e.g., both in a legend and on a bar), list all of them.
5. Ignore any text that was NOT part of the requested edit, even if it matches the target string.

Output must be a valid JSON array of objects with the following schema:
[
  {
    "text": "final text content in GT",
    "instance_count": integer,
    "bboxes_in_gt": [[xmin, ymin, xmax, ymax], ...]
  }
]
"""

class AnchorExtractor:
    def __init__(self, model="gpt-5.4"):
        self.flush_client = FlushOpenAI(model=model, temperature=0.0)

    async def _ensure_init(self):
        await self.flush_client.get_client()

    async def extract(self, source_path: Path, gt_path: Path, instruction: str) -> List[Dict[str, Any]]:
        await self._ensure_init()
        prompt = f"Instruction: {instruction}\nCompare the Source image and GT image and extract the edited text anchors as JSON."
        
        b64_source = self.flush_client.encode_image(str(source_path))
        b64_gt = self.flush_client.encode_image(str(gt_path))

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_source}"}},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_gt}"}},
                ]
            }
        ]
        
        try:
            raw_response = await self.flush_client.ainvoke(messages=messages)
            if not raw_response or "error:" in str(raw_response):
                LOGGER.error(f"VLM error: {raw_response}")
                return []
            
            # Find JSON block
            match = re.search(r"\[.*\]", str(raw_response), re.DOTALL)
            if match:
                data = json.loads(match.group(0))
            else:
                data = json.loads(raw_response)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "description" in item:
                        item.pop("description", None)
            return data
        except Exception as e:
            LOGGER.error(f"Failed to extract anchors: {e}")
            return []

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=Path("../ChartSync/chartsync_benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/gt_anchors_cache.json"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    with open(args.benchmark, "r") as f:
        tasks = json.load(f)

    if args.limit > 0:
        tasks = tasks[:args.limit]

    cache = {}
    if args.output.exists():
        with open(args.output, "r") as f:
            try:
                cache = json.load(f)
            except:
                cache = {}

    extractor = AnchorExtractor()
    base_dir = Path(".") # Relative to workspace root

    for i, task in enumerate(tasks):
        img_id = task["image_id"]
        if img_id in cache:
            continue
            
        LOGGER.info(f"[{i+1}/{len(tasks)}] Extracting anchors for {img_id}")
        
        # Path resolution: relative to the benchmark file's parent or CWD
        benchmark_dir = args.benchmark.parent.parent
        source_path = benchmark_dir / task["original_image_path"]
        gt_path = benchmark_dir / task["edited_image_path"]
        
        # Fallback to CWD if relative fails
        if not source_path.exists():
            source_path = Path(task["original_image_path"])
        if not gt_path.exists():
            gt_path = Path(task["edited_image_path"])
            
        if not source_path.exists() or not gt_path.exists():
            LOGGER.warning(f"Paths missing for {img_id}: source_ok={source_path.exists()}, gt_ok={gt_path.exists()}")
            LOGGER.warning(f"  Attempted source: {source_path}")
            continue
            
        anchors = await extractor.extract(source_path, gt_path, task["instruction"])
        if anchors:
            cache[img_id] = anchors
            # Save incrementally
            with open(args.output, "w") as f:
                json.dump(cache, f, indent=2)
    
    await extractor.flush_client.close()
        
    LOGGER.info("Extraction complete.")

if __name__ == "__main__":
    asyncio.run(main())
