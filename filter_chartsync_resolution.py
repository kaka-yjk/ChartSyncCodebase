#!/usr/bin/env python3
"""
Filter ChartSync samples by image resolution consistency.

Keeps samples where original and edited image sizes match.
Writes filtered records to a new JSON file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image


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


def _load_json(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("input json must be a list of records")
    return data


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_json",
        type=Path,
        default=Path("outputs/phase2_chartmimic_gpt.json"),
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=Path("outputs/phase3_chartmimic_gpt_resolution.json"),
    )
    args = parser.parse_args()

    records = _load_json(args.input_json)

    kept: List[Dict[str, Any]] = []
    dropped_mismatch = 0
    dropped_missing = 0

    for item in records:
        orig_raw = str(item.get("original_image_path", ""))
        edit_raw = str(item.get("edited_image_path", ""))
        orig_path = resolve_existing_path(orig_raw, args.input_json)
        edit_path = resolve_existing_path(edit_raw, args.input_json)

        if not orig_path.exists() or not edit_path.exists():
            dropped_missing += 1
            continue

        orig_size = _image_size(orig_path)
        edit_size = _image_size(edit_path)

        if orig_size == edit_size:
            kept.append(item)
        else:
            dropped_mismatch += 1

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=True, indent=2)

    print(
        "Filtered records written to {}. Total: {}, kept: {}, dropped_mismatch: {}, dropped_missing: {}".format(
            args.output_json,
            len(records),
            len(kept),
            dropped_mismatch,
            dropped_missing,
        )
    )


if __name__ == "__main__":
    main()
