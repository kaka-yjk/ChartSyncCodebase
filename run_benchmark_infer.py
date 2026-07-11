#!/usr/bin/env python3
"""Run the two public ChartSync image-editing baselines on a benchmark JSON."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
from pathlib import Path

from tqdm import tqdm


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
LOGGER = logging.getLogger("run_benchmark_infer")


def _extract_instruction(task: dict) -> str:
    if isinstance(task.get("instruction"), str):
        return task["instruction"]
    if isinstance(task.get("edit_instruction"), dict):
        instruction = task["edit_instruction"].get("instruction")
        if isinstance(instruction, str):
            return instruction
    return ""


def _resolve_source_path(raw_path: str, dataset_json: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path

    for root in (dataset_json.parent.parent, Path.cwd(), dataset_json.parent):
        candidate = (root / path).resolve()
        if candidate.exists():
            return candidate
    return (dataset_json.parent.parent / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a ChartSync image-editing baseline.")
    parser.add_argument("--eval_dataset", type=Path, default=Path("../ChartSync/chartsync_benchmark.json"))
    parser.add_argument(
        "--model",
        choices=["gpt-image-2", "gemini_3_pro_image"],
        required=True,
        help="Public image-editing model ID.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Prediction directory. Defaults to leaderboard/predictions/<model>.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Evaluate the first N samples when N > 0.")
    parser.add_argument("--skip_existing", action="store_true", help="Resume without replacing existing PNGs.")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Concurrent API requests; use 1 unless the provider quota supports more.",
    )
    return parser.parse_args()


def get_editor(model: str):
    if model == "gpt-image-2":
        from test_model.gpt_image_2_editor import GPTImage2Editor

        # Table 2 reports the July 2026 snapshot, while the CLI model ID stays
        # stable for prediction-directory and result-file naming.
        return GPTImage2Editor(model_path="gpt-image-2-2026-04-21")
    if model == "gemini_3_pro_image":
        from test_model.gemini_3_pro_image_editor import Gemini3ProImageEditor

        return Gemini3ProImageEditor(model_path="gemini-3-pro-image")
    raise ValueError(f"Unsupported model: {model}")


def main() -> None:
    args = parse_args()
    with open(args.eval_dataset, "r", encoding="utf-8") as input_file:
        tasks = json.load(input_file)
    if not isinstance(tasks, list):
        raise ValueError("--eval_dataset must contain a JSON list.")
    if args.limit > 0:
        tasks = tasks[: args.limit]

    output_dir = args.output_dir or Path("leaderboard") / "predictions" / args.model
    output_dir.mkdir(parents=True, exist_ok=True)

    editor = get_editor(args.model)
    editor.load()
    LOGGER.info("Running %s on %d samples; writing to %s", args.model, len(tasks), output_dir)

    def process_task(task: dict) -> bool:
        image_id = str(task.get("image_id", "")).strip()
        source_raw = task.get("original_image_path") or task.get("image_path")
        instruction = _extract_instruction(task)
        if not image_id or not source_raw or not instruction:
            LOGGER.error("Invalid benchmark record: %s", task)
            return False

        source_path = _resolve_source_path(str(source_raw), args.eval_dataset)
        output_path = output_dir / f"{image_id}.png"
        if args.skip_existing and output_path.exists():
            return True
        if not source_path.exists():
            LOGGER.error("Source image not found for %s: %s", image_id, source_path)
            return False

        return editor.edit_image(str(source_path), instruction, str(output_path))

    try:
        if args.num_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                results = list(tqdm(executor.map(process_task, tasks), total=len(tasks), desc="Generating"))
        else:
            results = [process_task(task) for task in tqdm(tasks, desc="Generating")]
    finally:
        editor.unload()

    success_count = sum(bool(result) for result in results)
    LOGGER.info("Batch generation completed: %d/%d images saved to %s", success_count, len(tasks), output_dir)


if __name__ == "__main__":
    main()
