#!/usr/bin/env python3
"""Evaluate ChartSync predictions with the paper's reporting protocol.

Reported metrics are OCR F1, SSIM, TESR, VLCS, BFS, VLM Avg, and Overall.
Target-layout IoU is retained only as an unreported per-sample diagnostic. The
summary is a metric-level macro average and uses percentage units, matching the
paper's quantitative table.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import re
import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from openai_api_client import FlushOpenAI
from gemini_api_client import GeminiVLMClient

LOGGER = logging.getLogger("evaluate_chartsync_metrics")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


GEOMETRY_EDIT_CATEGORIES = {
    "single_text_geometry_coupled",
    "multi_text_geometry_coupled",
}

TEXT_EDIT_CATEGORIES = {
    "single_text_only",
    "multi_text_only",
}

VALID_EDIT_CATEGORIES = TEXT_EDIT_CATEGORIES | GEOMETRY_EDIT_CATEGORIES
REQUIRED_BENCHMARK_FIELDS = {
    "image_id",
    "original_image_path",
    "original_code_path",
    "edited_image_path",
    "edited_code_path",
    "instruction",
    "object_category",
    "edit_category",
}

PAPER_METRIC_KEYS = ("OCR F1", "SSIM", "TESR", "VLCS", "BFS", "VLM Avg", "Overall")


def _dedup_paths(paths: List[Path]) -> List[Path]:
    seen = set()
    out: List[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(rp)
    return out


def resolve_existing_path(raw_path: str, dataset_json: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p

    roots = _dedup_paths(
        [
            Path.cwd(),
            dataset_json.parent,
            dataset_json.parent.parent,
            Path(__file__).resolve().parent,
            Path(__file__).resolve().parent.parent,
        ]
    )

    for root in roots:
        candidate = (root / p).resolve()
        if candidate.exists():
            return candidate

    return p if p.is_absolute() else (Path.cwd() / p)


def _load_pred_mapping(path: Optional[Path], dataset_json: Path) -> Dict[str, Path]:
    if not path:
        return {}

    mapping_path = resolve_existing_path(str(path), dataset_json)
    if not mapping_path.exists():
        raise FileNotFoundError(f"pred mapping json not found: {mapping_path}")

    with open(mapping_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    out: Dict[str, Path] = {}
    if isinstance(data, dict):
        for k, v in data.items():
            out[str(k)] = resolve_existing_path(str(v), dataset_json)
    elif isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            image_id = str(item.get("image_id", "")).strip()
            if not image_id:
                continue
            pred_raw = (
                item.get("pred_path")
                or item.get("prediction_path")
                or item.get("model_output")
                or item.get("output_image")
                or item.get("image_path")
            )
            if pred_raw:
                out[image_id] = resolve_existing_path(str(pred_raw), dataset_json)
    else:
        raise ValueError("pred mapping json must be dict or list")

    return out


def resolve_prediction_path(
    image_id: str,
    dataset_json: Path,
    pred_mapping: Dict[str, Path],
    pred_images_dir: Optional[Path],
    pred_suffix: str,
) -> Tuple[Optional[Path], str, Dict[str, Any]]:
    meta: Dict[str, Any] = {}

    if image_id in pred_mapping:
        p = pred_mapping[image_id]
        if p.exists():
            return p, "mapping", meta
        return None, "mapping_missing", {"mapped_path": str(p)}

    if pred_images_dir:
        pred_dir = resolve_existing_path(str(pred_images_dir), dataset_json)
        candidate = pred_dir / f"{image_id}{pred_suffix}"
        if candidate.exists():
            return candidate, "pred_images_dir", meta

    return None, "no_prediction_source", meta


def encode_image(image_path: Path) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return float(sum(values) / len(values))


def normalize_text(s: str) -> str:
    return "".join((s or "").split()).lower()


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

class GPT54VLMClient:
    def __init__(self, model="gpt-5.4", temperature=0.1):
        self.model = model
        self.temperature = temperature
        self.client = FlushOpenAI(model=model, temperature=temperature)
        self._initialized = False

    async def _ensure_init(self):
        await self.client.get_client()
        self._initialized = True

    def extract_json(self, text: str) -> dict:
        if not isinstance(text, str):
            text = str(text)
        try:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            return json.loads(text)
        except Exception as e:
            LOGGER.error(f"JSON extract failed: {e}. Raw: {text[:200]}")
        return None

    async def chat_multimodal_async(self, text_prompt: str, image_paths: List[Path], temperature: float = None) -> str:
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
            
            old_temp = self.client.temperature
            if temperature is not None:
                self.client.temperature = temperature
            
            try:
                return await self.client.ainvoke(messages=messages)
            finally:
                self.client.temperature = old_temp
        finally:
            await self.client.close()

    def chat_multimodal(self, text_prompt: str, image_paths: List[Path], temperature: float = 0.0) -> str:
        return asyncio.run(self.chat_multimodal_async(text_prompt, image_paths, temperature))

    def call_vlm_multi_images_raw(self, base64_imgs, prompt, temperature, model):
        async def run():
            await self._ensure_init()
            try:
                content = []
                labels = ["Source Image", "GroundTruth Image", "ModelOutput Image"]
                for i, b64 in enumerate(base64_imgs):
                    if i < len(labels):
                        content.append({"type": "text", "text": f"{labels[i]}:"})
                    if b64.startswith("data:"):
                        url = re.sub(r"data:image/\w+;base64,", "data:image/png;base64,", b64)
                    else:
                        url = f"data:image/png;base64,{b64}"
                    content.append({"type": "image_url", "image_url": {"url": url}})
                content.append({"type": "text", "text": prompt})
                messages = [{"role": "user", "content": content}]
                
                old_temp = self.client.temperature
                self.client.temperature = temperature
                try:
                    return await self.client.ainvoke(messages=messages)
                finally:
                    self.client.temperature = old_temp
            finally:
                await self.client.close()

        return asyncio.run(run())


def run_full_ocr(client: GPT54VLMClient, image_path: Path, temperature: float) -> Dict[str, Any]:
    prompt = build_full_ocr_prompt()
    raw = client.chat_multimodal(
        text_prompt=prompt,
        image_paths=[image_path],
        temperature=temperature,
    )
    parsed = client.extract_json(raw)
    
    if not parsed:
        LOGGER.warning(f"VLM returned invalid JSON for OCR. Using empty list. Raw response: {raw}")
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


def lcs_length(a: str, b: str) -> int:
    if not a or not b:
        return 0
    if len(b) > len(a):
        a, b = b, a
    dp = [0] * (len(b) + 1)
    for ca in a:
        prev = 0
        for j, cb in enumerate(b, start=1):
            tmp = dp[j]
            if ca == cb:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    return dp[-1]


def compute_ocr_f1(gt_text: str, pred_text: str) -> Dict[str, float]:
    gt_norm = normalize_text(gt_text)
    pred_norm = normalize_text(pred_text)
    
    gt_len = len(gt_norm)
    pred_len = len(pred_norm)
    
    if gt_len == 0 and pred_len == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "matched_chars": 0.0, "gt_chars": 0.0, "pred_chars": 0.0}
    elif gt_len == 0 or pred_len == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "matched_chars": 0.0, "gt_chars": float(gt_len), "pred_chars": float(pred_len)}
        
    matched = float(lcs_length(gt_norm, pred_norm))
    precision = matched / pred_len
    recall = matched / gt_len
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1), "matched_chars": matched, "gt_chars": float(gt_len), "pred_chars": float(pred_len)}

def _text_match_ratio(a: str, b: str) -> float:
    a_n, b_n = normalize_text(a), normalize_text(b)
    if not a_n and not b_n: return 1.0
    if not a_n or not b_n: return 0.0
    common = lcs_length(a_n, b_n)
    return float(common / max(len(a_n), len(b_n), 1))


def find_target_boxes(ocr_items: List[Dict[str, Any]], target_phrase: str) -> List[List[int]]:
    target_norm = normalize_text(target_phrase)
    if not target_norm: return []
    boxes: List[List[int]] = []
    for item in ocr_items:
        txt_norm = normalize_text(str(item.get("text", "")))
        if not txt_norm: continue
        if target_norm in txt_norm or txt_norm in target_norm or _text_match_ratio(txt_norm, target_norm) >= 0.7:
            boxes.append(item["bbox"])
    return boxes


def iou(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1, inter_y1, inter_x2, inter_y2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0 else 0.0


def compute_multi_target_layout_metric(gt_anchors: List[Dict[str, Any]], pred_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not gt_anchors: return {"score": 0.0, "details": [], "status": "no_anchors"}
    total_instances = sum(len(a.get("bboxes_in_gt", [])) for a in gt_anchors)
    if total_instances == 0: return {"score": 1.0, "details": [], "status": "no_instances"}
    all_instance_ious = []
    details = []
    for anchor in gt_anchors:
        target_text = anchor["text"]
        gt_boxes = anchor.get("bboxes_in_gt", [])
        pred_boxes = find_target_boxes(pred_items, target_text)
        anchor_ious = []
        used_pred_indices = set()
        for g_box in gt_boxes:
            best_iou, best_idx = 0.0, -1
            for i, p_box in enumerate(pred_boxes):
                if i in used_pred_indices: continue
                overlap = iou(g_box, p_box)
                if overlap > best_iou: best_iou, best_idx = overlap, i
            if best_idx != -1: used_pred_indices.add(best_idx)
            anchor_ious.append(best_iou)
            all_instance_ious.append(best_iou)
        details.append({"text": target_text, "gt_count": len(gt_boxes), "pred_count": len(pred_boxes), "matched_count": len(used_pred_indices), "avg_iou": mean(anchor_ious) or 0.0})
    final_score = mean(all_instance_ious) or 0.0
    total_pred_found = sum(d["pred_count"] for d in details)
    count_penalty = min(1.0, total_instances / total_pred_found) if total_pred_found > total_instances else 1.0
    return {"score": float(final_score * count_penalty), "count_penalty": float(count_penalty), "details": details, "status": "ok"}


def compute_mse_ssim(gt_path: Path, pred_path: Path) -> Dict[str, Optional[float]]:
    with Image.open(gt_path) as im_gt, Image.open(pred_path) as im_pred:
        gt, pred = im_gt.convert("RGB"), im_pred.convert("RGB")
        if gt.size != pred.size:
            return {
                "mse": None,
                "ssim": None,
                "resolution_match": 0.0,
                "gt_width": float(gt.width),
                "gt_height": float(gt.height),
                "pred_width": float(pred.width),
                "pred_height": float(pred.height),
            }
        gt_arr, pred_arr = np.asarray(gt, dtype=np.float32), np.asarray(pred, dtype=np.float32)
    diff = gt_arr - pred_arr
    mse = float(np.mean(diff * diff))
    ssim = float(structural_similarity(gt_arr, pred_arr, channel_axis=2, data_range=255.0))
    return {
        "mse": mse,
        "ssim": max(-1.0, min(1.0, ssim)),
        "resolution_match": 1.0,
        "gt_width": float(gt_arr.shape[1]),
        "gt_height": float(gt_arr.shape[0]),
        "pred_width": float(pred_arr.shape[1]),
        "pred_height": float(pred_arr.shape[0]),
    }


def _category_bucket(edit_category: str) -> str:
    if "geometry_coupled" in edit_category:
        return "Geometry_Coupled"
    return "Text_Only"


def _percent(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value) * 100.0, 4)


def _complete_mean(records: List[Dict[str, Any]], metric_name: str) -> Optional[float]:
    if not records:
        return None
    values = [record.get("metrics", {}).get(metric_name) for record in records]
    if any(value is None for value in values):
        return None
    return round(float(sum(float(value) for value in values) / len(values)), 4)


def _paper_metric_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate exactly as Section 3.4.2: metric-level macro averages."""
    geometry_records = [
        record
        for record in records
        if str(record.get("edit_category", "")) in GEOMETRY_EDIT_CATEGORIES
    ]
    ocr_f1 = _complete_mean(records, "OCR F1")
    ssim = _complete_mean(records, "SSIM")
    tesr = _complete_mean(records, "TESR")
    bfs = _complete_mean(records, "BFS")
    vlcs = _complete_mean(geometry_records, "VLCS")

    vlm_avg = None
    if tesr is not None and vlcs is not None and bfs is not None:
        vlm_avg = round((tesr + vlcs + bfs) / 3.0, 4)

    overall = None
    if all(value is not None for value in (ocr_f1, ssim, tesr, vlcs, bfs)):
        overall = round((ocr_f1 + ssim + tesr + vlcs + bfs) / 5.0, 4)

    return {
        "Count": len(records),
        "OCR F1": ocr_f1,
        "SSIM": ssim,
        "TESR": tesr,
        "VLCS": vlcs,
        "BFS": bfs,
        "VLM Avg": vlm_avg,
        "Overall": overall,
    }


def aggregate_records(records: List[Dict[str, Any]], expected_count: int) -> Dict[str, Any]:
    successful = [record for record in records if record.get("status") == "success"]
    text_only = [record for record in successful if _category_bucket(str(record.get("edit_category", ""))) == "Text_Only"]
    geometry = [record for record in successful if _category_bucket(str(record.get("edit_category", ""))) == "Geometry_Coupled"]

    return {
        "Metric Schema": "ChartSync paper, Section 3.4 (percentage scores in [0, 100])",
        "Coverage": {
            "Expected Samples": expected_count,
            "Scored Samples": len(successful),
            "Unscored Samples": expected_count - len(successful),
            "Text-Only Samples": len(text_only),
            "VLCE Samples": len(geometry),
        },
        "Full Dataset": _paper_metric_summary(successful),
        "Text Only": _paper_metric_summary(text_only),
        "Geometry Coupled": _paper_metric_summary(geometry),
    }


def validate_benchmark(tasks: Any) -> List[Dict[str, Any]]:
    if not isinstance(tasks, list):
        raise ValueError("The benchmark JSON must contain a list of records.")

    image_ids = set()
    errors: List[str] = []
    for index, task in enumerate(tasks):
        if not isinstance(task, dict):
            errors.append(f"record {index}: expected an object")
            continue
        missing = sorted(field for field in REQUIRED_BENCHMARK_FIELDS if not str(task.get(field, "")).strip())
        if missing:
            errors.append(f"record {index}: missing {', '.join(missing)}")
        image_id = str(task.get("image_id", "")).strip()
        if image_id:
            if image_id in image_ids:
                errors.append(f"record {index}: duplicate image_id {image_id}")
            image_ids.add(image_id)
        edit_category = str(task.get("edit_category", "")).strip()
        if edit_category and edit_category not in VALID_EDIT_CATEGORIES:
            errors.append(f"record {index}: unsupported edit_category {edit_category}")

    if errors:
        joined = "\n- ".join(errors[:20])
        suffix = "\n..." if len(errors) > 20 else ""
        raise ValueError(f"Invalid ChartSync benchmark:\n- {joined}{suffix}")
    return tasks


def _lookup_gt_ocr_cache(cache: Dict[str, Any], image_id: str, gt_path: Path) -> Optional[Dict[str, Any]]:
    """Read current image-id caches and legacy absolute-path caches."""
    direct = cache.get(image_id)
    if isinstance(direct, dict):
        return direct

    absolute = cache.get(str(gt_path.resolve()))
    if isinstance(absolute, dict):
        return absolute

    legacy_suffix = f"/edited_images/{image_id}.png"
    for key, value in cache.items():
        if isinstance(value, dict) and str(key).replace("\\", "/").endswith(legacy_suffix):
            return value
    return None


def _build_vlm_client(model: str, temperature: float):
    if "gemini" in model.lower():
        return GeminiVLMClient(model=model, temperature=temperature)
    return GPT54VLMClient(model=model, temperature=temperature)


def _score_is_allowed(value: Any, allowed: Tuple[float, ...]) -> bool:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return False
    return any(abs(score - candidate) < 1e-9 for candidate in allowed)


def extract_paper_judge_scores(vlm_eval: Any, include_logic: bool) -> Tuple[Optional[Dict[str, Optional[float]]], Optional[str]]:
    if not isinstance(vlm_eval, dict):
        return None, "judge did not return a JSON object"

    fields = {
        "TESR": ("Textual_Edit_Success", (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)),
        "BFS": ("Background_Fidelity", (0.0, 0.25, 0.5, 0.75, 1.0)),
    }
    if include_logic:
        fields["VLCS"] = ("Visuo_Logical_Consistency", (0.0, 0.25, 0.5, 1.0))

    scores: Dict[str, Optional[float]] = {"TESR": None, "VLCS": None, "BFS": None}
    for metric_name, (judge_name, allowed) in fields.items():
        raw_score = vlm_eval.get(judge_name, {}).get("score") if isinstance(vlm_eval.get(judge_name), dict) else None
        if not _score_is_allowed(raw_score, allowed):
            return None, f"invalid {judge_name} score: {raw_score!r}"
        scores[metric_name] = _percent(float(raw_score))
    return scores, None


def make_failure_record(task: Dict[str, Any], reason: str, **details: Any) -> Dict[str, Any]:
    return {
        "image_id": str(task.get("image_id", "")),
        "status": "failed",
        "reason": reason,
        "edit_category": str(task.get("edit_category", "")),
        "instruction": str(task.get("instruction", "")),
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dataset", type=Path, required=True)
    parser.add_argument(
        "--model_id",
        type=str,
        default=None,
        help="Model identifier (gpt-image-2 or gemini_3_pro_image). Automatically sets prediction and result paths.",
    )
    parser.add_argument("--pred_mapping_json", type=Path, default=None)
    parser.add_argument("--pred_images_dir", type=Path, default=None)
    parser.add_argument("--pred_suffix", type=str, default=".png")
    parser.add_argument("--output_file", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--judge_model", type=str, default="gpt-5.4", help="Model to use as VLM judge (for example, gpt-5.4).")
    parser.add_argument("--judge_temperature", type=float, default=0.1)
    parser.add_argument("--ocr_model", type=str, default="gpt-5.4", help="OCR model used by the paper protocol.")
    parser.add_argument("--vlm_model", type=str, default="gpt-5.4", help="Deprecated, use --judge_model")
    parser.add_argument("--vlm_temperature", type=float, default=0.1, help="Deprecated, use --judge_temperature")
    parser.add_argument("--disable_vlm_judge", action="store_true")
    parser.add_argument("--ocr_temperature", type=float, default=0.0)
    parser.add_argument("--gt_anchors_cache", type=Path, default=Path("../ChartSync/gt_anchors_cache.json"))
    parser.add_argument("--gt_ocr_cache", type=Path, default=Path("../ChartSync/gt_full_ocr_cache.json"))
    parser.add_argument("--skip_existing", action="store_true", help="Skip already evaluated samples in output_file.")
    parser.add_argument(
        "--require_complete",
        action="store_true",
        help="Exit with an error unless every requested benchmark sample receives a complete paper-metric record.",
    )
    args = parser.parse_args()

    # --- Smart Path Resolution based on model_id ---
    if args.model_id:
        # Standardize directories
        base_pred_dir = Path("leaderboard/predictions")
        if args.pred_images_dir is None:
            # Map common IDs to directory names
            id_to_dir = {
                "gpt-image-2": "gpt-image-2",
                "gemini_3_pro_image": "gemini_3_pro_image",
            }
            target_dir = id_to_dir.get(args.model_id, args.model_id)
            args.pred_images_dir = base_pred_dir / target_dir
            LOGGER.info("Auto-set pred_images_dir to: %s", args.pred_images_dir)

        if args.output_file is None:
            args.output_file = Path(f"outputs/main_results_{args.model_id}.json")
            LOGGER.info("Auto-set output_file to: %s", args.output_file)
    
    if args.output_file is None:
        args.output_file = Path("outputs/chartsync_metric_eval.json")
    # -----------------------------------------------

    with open(args.eval_dataset, "r", encoding="utf-8") as f:
        tasks = validate_benchmark(json.load(f))
    if args.limit > 0:
        tasks = tasks[:args.limit]

    gt_anchors_cache: Dict[str, Any] = {}
    if args.gt_anchors_cache.exists():
        with open(args.gt_anchors_cache, "r", encoding="utf-8") as f:
            loaded_anchors = json.load(f)
        if isinstance(loaded_anchors, dict):
            gt_anchors_cache = loaded_anchors
        else:
            LOGGER.warning("Ignoring non-object anchor cache: %s", args.gt_anchors_cache)

    gt_ocr_cache: Dict[str, Any] = {}
    if args.gt_ocr_cache.exists():
        try:
            with open(args.gt_ocr_cache, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                gt_ocr_cache = data
        except Exception as e:
            LOGGER.warning("Failed to load GT OCR cache %s: %s", args.gt_ocr_cache, e)
    
    pred_mapping = _load_pred_mapping(args.pred_mapping_json, args.eval_dataset)
    
    enable_vlm_judge = not args.disable_vlm_judge
    ocr_client = _build_vlm_client(args.ocr_model, args.ocr_temperature)
    judge_client = _build_vlm_client(args.judge_model, args.judge_temperature) if enable_vlm_judge else None
    ocr_cache: Dict[str, Dict[str, Any]] = {}
    records_by_id: Dict[str, Dict[str, Any]] = {}

    if args.skip_existing and args.output_file.exists():
        try:
            with open(args.output_file, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            for record in existing_data.get("records", []):
                image_id = str(record.get("image_id", "")).strip()
                if image_id:
                    records_by_id[image_id] = record
            LOGGER.info("Loaded %d existing records from %s", len(records_by_id), args.output_file)
        except Exception as e:
            LOGGER.error("Failed to load existing records: %s", e)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    def ordered_records() -> List[Dict[str, Any]]:
        return [
            records_by_id[str(task["image_id"])]
            for task in tasks
            if str(task["image_id"]) in records_by_id
        ]

    def flush_results() -> None:
        records = ordered_records()
        payload = {
            "summary": aggregate_records(records, expected_count=len(tasks)),
            "records": records,
        }
        with open(args.output_file, "w", encoding="utf-8") as output_file:
            json.dump(payload, output_file, indent=2, ensure_ascii=False)

    for idx, task in enumerate(tasks, start=1):
        image_id = str(task.get("image_id", "")).strip()
        existing_record = records_by_id.get(image_id)
        if (
            args.skip_existing
            and existing_record is not None
            and existing_record.get("status") == "success"
            and "OCR F1" in existing_record.get("metrics", {})
        ):
            LOGGER.info("[%d/%d] skipping %s (already exists)", idx, len(tasks), image_id)
            continue

        source_path = resolve_existing_path(str(task.get("original_image_path")), args.eval_dataset)
        gt_path = resolve_existing_path(str(task.get("edited_image_path")), args.eval_dataset)
        pred_path, pred_mode, pred_meta = resolve_prediction_path(
            image_id,
            args.eval_dataset,
            pred_mapping,
            args.pred_images_dir,
            args.pred_suffix,
        )
        if not source_path.exists():
            records_by_id[image_id] = make_failure_record(task, "source_image_missing", path=str(source_path))
            flush_results()
            continue
        if not gt_path.exists():
            records_by_id[image_id] = make_failure_record(task, "ground_truth_image_missing", path=str(gt_path))
            flush_results()
            continue
        if not pred_path or not pred_path.exists():
            records_by_id[image_id] = make_failure_record(
                task,
                "prediction_missing",
                resolution_mode=pred_mode,
                prediction_metadata=pred_meta,
            )
            flush_results()
            continue

        LOGGER.info("[%d/%d] evaluating %s", idx, len(tasks), image_id)
        try:
            gt_key, pred_key = str(gt_path.resolve()), str(pred_path.resolve())
            cached_gt_ocr = _lookup_gt_ocr_cache(gt_ocr_cache, image_id, gt_path)
            if cached_gt_ocr is not None:
                ocr_cache[gt_key] = cached_gt_ocr
            if gt_key not in ocr_cache:
                ocr_cache[gt_key] = run_full_ocr(ocr_client, gt_path, args.ocr_temperature)

            if pred_key not in ocr_cache:
                ocr_cache[pred_key] = run_full_ocr(ocr_client, pred_path, args.ocr_temperature)

            gt_ocr, pred_ocr = ocr_cache[gt_key], ocr_cache[pred_key]
            ocr_full = compute_ocr_f1(gt_ocr["joined_text"], pred_ocr["joined_text"])
            gt_anchors = gt_anchors_cache.get(image_id, [])
            target_layout = compute_multi_target_layout_metric(gt_anchors, pred_ocr["items"])
            pixel = compute_mse_ssim(gt_path, pred_path)
            if pixel["ssim"] is None:
                records_by_id[image_id] = make_failure_record(
                    task,
                    "prediction_resolution_mismatch",
                    pixel=pixel,
                    prediction_path=str(pred_path),
                )
                flush_results()
                continue

            vlm_eval = None
            include_logic = task.get("edit_category", "") in GEOMETRY_EDIT_CATEGORIES
            if enable_vlm_judge:
                judge_prompt = (
                    f"You are an expert and impartial judge evaluating chart image editing tasks.\n"
                    f"You will receive 3 images: [Source, GroundTruth, ModelOutput].\n"
                    f"Instruction: \"{task.get('instruction','')}\"\n\n"
                    f"Task: Evaluate the ModelOutput based on its visual fidelity to GroundTruth and adherence to the Instruction. "
                    f"You MUST evaluate three STRICTLY DECOUPLED dimensions:\n\n"
                    f"1. Textual_Edit_Success (Score: 0.0, 0.2, 0.4, 0.6, 0.8, or 1.0):\n"
                    f"   - STRICTLY evaluate ONLY the target TEXT mentioned in the Instruction.\n"
                    f"   - Use Source vs GroundTruth to infer the REQUIRED text edit, then check ModelOutput vs GroundTruth.\n"
                    f"   - Consider BOTH the text content (OCR-level correctness) AND its spatial properties (geometric center, alignment, scale/size) compared to the GroundTruth.\n"
                    f"   - Ignore any unrelated geometric or background changes.\n"
                    f"   - Rubric:\n"
                    f"     - 1.0: Perfect. All target text content is correct AND perfectly placed/sized to match the GroundTruth.\n"
                    f"     - 0.8: Minor flaws. Text content is correct, but there are slight, minor deviations in position or size.\n"
                    f"     - 0.6: Noticeable spatial errors or minor content omission. Text content is correct but noticeably misaligned/rescaled, OR (in multi-target edits) most targets are perfect but a minor one is missed.\n"
                    f"     - 0.4: Major spatial errors or half content success. Text content is correct but placed in entirely wrong regions, OR only about half of the text targets are edited correctly.\n"
                    f"     - 0.2: Severe failure. Barely any text was edited correctly, or the edited text is severely truncated/distorted making it almost illegible.\n"
                    f"     - 0.0: Complete failure. No requested text edits were performed, or the text was completely erased/hallucinated.\n\n"
                    f"2. Background_Fidelity (Score: 0.0, 0.25, 0.5, 0.75, or 1.0):\n"
                    f"   - STRICTLY evaluate ONLY the UNTARGETED, background, and irrelevant parts of the chart, including rendering of non-target text.\n"
                    f"   - Completely IGNORE the edited target text and its directly coupled geometric regions (e.g., the specific bar or pie slice being edited).\n"
                    f"   - All other non-target structures should align with the GroundTruth (e.g., axes, gridlines, legends, non-target marks).\n"
                    f"   - Rubric:\n"
                    f"     - 1.0: Perfect fidelity; untargeted regions match the GroundTruth exactly.\n"
                    f"     - 0.75: Minor unnoticeable artifacts (e.g., anti-aliasing differences) or slight color shifts in untargeted areas.\n"
                    f"     - 0.5: Localized obvious issues, but the overall chart structure remains clearly recognizable.\n"
                    f"     - 0.25: Structural collapse or large-area errors in untargeted regions.\n"
                    f"     - 0.0: Unrecognizable chart layout or complete hallucination."
                )
                if include_logic:
                    judge_prompt += (
                        f"\n\n3. Visuo_Logical_Consistency (Score: 0.0, 0.25, 0.5, or 1.0):\n"
                        f"   - STRICTLY evaluate ONLY the NON-TEXT geometric elements representing the data values.\n"
                        f"   - Target Geometry: This includes bar/box height or length, line series position/shape, pie slice angle/area, error-bar length, radar point positions and filled area shape, scatter point positions.\n"
                        f"   - This dimension measures the 'Data-to-Graphic' mapping. Do NOT score the text characters here (Dimension 1 already covers text content and its spatial properties).\n"
                        f"   - **Delta Audit**: Compare Source vs GroundTruth to identify the required geometric change (e.g., bar height increase). Then check if ModelOutput performed this change.\n"
                        f"   - **STRICT NO-CHANGE PENALTY**: Look extremely closely at the pixels. If the geometric shape/size/position in ModelOutput is EXACTLY THE SAME as the Source Image (i.e., the model only updated the text but failed to adjust the graphics), you MUST score 0.0. A score of 0.0 is mandatory if the geometry is identical to the Source, even if the text was correctly edited.\n"
                        f"   - Rubric:\n"
                        f"     - 1.0: PERFECT. All target geometries changed in the correct direction AND strictly match the GroundTruth magnitude/shape.\n"
                        f"     - 0.5: PARTIAL. In multi-target edits, some targets are perfectly correct while others fail. (If single-target, use this score if it is a partial shape match).\n"
                        f"     - 0.25: IMPRECISE. The target(s) changed in the correct direction compared to Source, but clearly FAIL to match the exact GroundTruth magnitude/shape.\n"
                        f"     - 0.0: FAILURE. No geometric change from Source (identical pixels), changed in wrong direction, or geometry vanished."
                    )
                
                judge_prompt += (
                    f"\n\nReturn STRICTLY a JSON object with this schema (Choose scores ONLY from the allowed sets):\n"
                    f"{{\"Textual_Edit_Success\": {{\"score\": <0.0 or 0.2 or 0.4 or 0.6 or 0.8 or 1.0>, \"reasoning\": \"<Brief text>\"}}, "
                    f"\"Background_Fidelity\": {{\"score\": <0.0 or 0.25 or 0.5 or 0.75 or 1.0>, \"reasoning\": \"<Brief text>\"}}"
                )
                if include_logic:
                    judge_prompt += ", \"Visuo_Logical_Consistency\": {\"score\": <0.0 or 0.25 or 0.5 or 1.0>, \"reasoning\": \"<Brief text>\"}"
                judge_prompt += ", \"Overall_Assessment\": \"<1 sentence summary>\"}"
                
                raw = judge_client.call_vlm_multi_images_raw(
                    [encode_image(source_path), encode_image(gt_path), encode_image(pred_path)],
                    judge_prompt,
                    args.judge_temperature,
                    args.judge_model,
                )
                vlm_eval = judge_client.extract_json(raw)
                judge_scores, judge_error = extract_paper_judge_scores(vlm_eval, include_logic)
                if judge_error:
                    records_by_id[image_id] = make_failure_record(
                        task,
                        "invalid_vlm_judge_response",
                        judge_error=judge_error,
                        raw_judge_response=raw,
                    )
                    flush_results()
                    continue
                status = "success"
            else:
                # Objective-only runs are useful for diagnostics but cannot
                # produce the paper's VLM Avg or Overall metrics.
                judge_scores = {"TESR": None, "VLCS": None, "BFS": None}
                status = "objective_only"

            records_by_id[image_id] = {
                "image_id": image_id,
                "status": status,
                "edit_category": task.get("edit_category", ""),
                "instruction": task.get("instruction", ""),
                "metrics": {
                    "OCR F1": _percent(ocr_full["f1"]),
                    "SSIM": _percent(max(0.0, min(1.0, float(pixel["ssim"])))),
                    "TESR": judge_scores["TESR"],
                    "VLCS": judge_scores["VLCS"],
                    "BFS": judge_scores["BFS"],
                },
                "diagnostics": {
                    "OCR": ocr_full,
                    "SSIM": pixel,
                    "Target Layout IoU (not reported in paper)": target_layout,
                    "VLM Judge": vlm_eval,
                    "prediction_path": str(pred_path),
                },
            }
            flush_results()
        except Exception as e:
            LOGGER.exception("[%s] exception during evaluation", image_id)
            records_by_id[image_id] = make_failure_record(task, "evaluation_exception", error=str(e))
            flush_results()

    records = ordered_records()
    summary = aggregate_records(records, expected_count=len(tasks))
    flush_results()
    full = summary["Full Dataset"]
    LOGGER.info(
        "Finished. Coverage %d/%d; OCR F1=%s, SSIM=%s, TESR=%s, VLCS=%s, BFS=%s, VLM Avg=%s, Overall=%s",
        summary["Coverage"]["Scored Samples"],
        summary["Coverage"]["Expected Samples"],
        full["OCR F1"],
        full["SSIM"],
        full["TESR"],
        full["VLCS"],
        full["BFS"],
        full["VLM Avg"],
        full["Overall"],
    )
    if args.require_complete and (
        summary["Coverage"]["Scored Samples"] != len(tasks) or full["Overall"] is None
    ):
        raise SystemExit("Incomplete evaluation: inspect failed records before reporting paper metrics.")

if __name__ == "__main__": main()
