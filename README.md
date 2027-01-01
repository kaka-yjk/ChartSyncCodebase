<h1 align="center">ChartSync</h1>

<div align="center">

### A Benchmark for Visuo-Logical Cascading Chart Editing

[![Paper on arXiv](https://img.shields.io/badge/Paper-arXiv-E44332?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2607.10301)
[![Dataset on Hugging Face](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/JiakangYu/ChartSync)
[![Apache 2.0 License](https://img.shields.io/badge/License-Apache%202.0-35A653)](LICENSE)

[简体中文](README_zh.md) &nbsp;·&nbsp;
Preprint: [ChartSync (arXiv:2607.10301)](https://arxiv.org/abs/2607.10301) &nbsp;·&nbsp;
Dataset: [Hugging Face](https://huggingface.co/datasets/JiakangYu/ChartSync)

[![ChartSync overview showing the dataset, a Q2 bar chart edit from 40 to 50, and the evaluation metrics](assets/overview.png)](assets/overview.pdf)

</div>

ChartSync evaluates chart image editing under both text-only edits and visuo-logical cascading edits (VLCE), where a textual value change must be synchronized with the corresponding chart geometry. The released benchmark contains 870 expert-validated triplets across nine chart families: 635 text-only samples and 235 VLCE samples.

This repository provides the public construction, inference, OCR, and evaluation pipeline. It uses the official OpenAI and Google SDKs.

## What this repository does

```text
ChartMimic image + code pairs
  -> Phase 1: synthesize and validate a new ChartSync instruction
  -> Phase 2: edit the plotting code, validate it, and render GT
  -> Phase 3: reject source/GT resolution mismatches
  -> external expert QA and benchmark manifest curation
  -> ChartSync benchmark JSON + images
  -> baseline inference
  -> OCR / VLM judge / paper-metric aggregation
```

The human QA stage is intentionally explicit: it determines whether a candidate is unambiguous and assigns the final `edit_category`. It cannot be inferred reliably from the automated Phase 1/2 output.

## Installation

Python 3.10+ is recommended.

```bash
git clone https://github.com/kaka-yjk/ChartSyncCodebase.git ChartSyncCodebase
cd ChartSyncCodebase

python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

All commands below assume the current directory is `ChartSyncCodebase/`.

## Directory layout

Keep data next to the repository, not inside it.

```text
parent-directory/
|-- ChartSyncCodebase/       # this repository
|-- ChartMimicPrepared/      # user-preprocessed source data for construction
|   |-- images/
|   `-- py/
`-- ChartSync/               # released benchmark data for inference/evaluation
    |-- chartsync_benchmark.json
    |-- images/
    |-- py/
    |-- edited_images/
    `-- edited_py/
```

The release JSON uses paths such as `ChartSync/images/<image_id>.png`; the sibling layout makes these paths work across Windows, macOS, and Linux.

Download the released benchmark data from [Hugging Face](https://huggingface.co/datasets/JiakangYu/ChartSync), extract it as the sibling `ChartSync/` directory shown above, and do not rename the top-level directory.

## API keys

The scripts request a provider key once with a hidden terminal prompt if the relevant environment variable is absent. For non-interactive jobs, set:

```bash
# macOS / Linux
export OPENAI_API_KEY="..."
export GEMINI_API_KEY="..."

# Windows PowerShell
$env:OPENAI_API_KEY = "..."
$env:GEMINI_API_KEY = "..."
```

Default evaluation requires both `OPENAI_API_KEY` for GPT-5.4 OCR and `GEMINI_API_KEY` for Gemini 3.1 Pro judging. The OpenAI key is also used for Phase 1, Phase 2, GT OCR/anchor generation, GPT Image 2 inference, and optional OpenAI judging. The Gemini baseline uses the Gemini key. Provider requests may incur charges.

## A. Construct a ChartSync-style dataset

### A1. Prepare ChartMimic source pairs

Download [ChartMimic `dataset-iclr.tar.gz`](https://huggingface.co/datasets/ChartMimic/ChartMimic/blob/main/dataset-iclr.tar.gz). Its raw archive is **not** directly compatible with this pipeline. Before construction, users must extract and preprocess the data into `../ChartMimicPrepared/`.

For each selected ChartMimic sample, take its original `InputFigure` and matched `InputFigureCode` (normally `direct_600/<image_id>.png` and `direct_600/<image_id>.py`) and flatten them without changing the shared stem:

```text
ChartMimicPrepared/
|-- images/
|   |-- bar_5.png
|   |-- pie_12.png
|   `-- ...
`-- py/
    |-- bar_5.py
    |-- pie_12.py
    `-- ...
```

Requirements:

- `images/<image_id>.*` and `py/<image_id>.py` must have exactly the same `image_id`.
- Do not leave files in nested ChartMimic folders: Phase 1 scans `images/` non-recursively.
- Use `InputFigure` and `InputFigureCode`, not `GroundTruthFigure`, `GroundTruthFigureCode`, or ChartMimic's original instruction.
- Each Python script must run in an empty working directory and write at least one PNG. Phase 2 executes edited scripts in a temporary directory and selects the newest PNG.
- Ensure the chart program's Python dependencies are installed. Add source-specific packages to your environment when a selected ChartMimic program needs them.

### A2. Phase 1 - synthesize instructions

```bash
python phase1_chart_gpt.py \
  --dataset ../ChartMimicPrepared \
  --output outputs/phase1_chartmimic_gpt.json \
  --skip_existing
```

Phase 1 writes one record per accepted sample. It contains an `edit_instruction` object (`old_value`, `new_value`, `key`, and `instruction`), not the final public benchmark schema.

### A3. Phase 2 - generate code-grounded GT

```bash
python phase2_code_edit_gpt.py \
  --dataset_root ../ChartMimicPrepared \
  --input_json outputs/phase1_chartmimic_gpt.json \
  --outputs_root outputs \
  --output_name phase2_chartmimic_gpt.json \
  --skip_existing
```

Phase 2 writes edited source code to `../ChartMimicPrepared/edited_py/`, rendered GT images to `../ChartMimicPrepared/edited_images/`, and persists per-sample prompts, raw responses, validators, and execution failures under `outputs/runs/`. Use `--dry_run_only_edit` to generate code without running it.

### A4. Phase 3 - resolution filter

```bash
python filter_chartsync_resolution.py \
  --input_json outputs/phase2_chartmimic_gpt.json \
  --output_json outputs/phase3_chartmimic_gpt_resolution.json
```

This is only the automated part of Phase 3. It keeps records whose source and GT have identical dimensions. It does not replace expert inspection.

### A5. Expert QA and final benchmark manifest

For every retained candidate, experts must inspect source image, GT image, source code, edited code, and instruction. They must reject ambiguous or defective samples; correct approved samples; then stage the selected assets in the final `ChartSync/{images,py,edited_images,edited_py}` folders.

The final `chartsync_benchmark.json` must be a JSON list with these fields for every record:

```json
{
  "image_id": "bar_5",
  "original_image_path": "ChartSync/images/bar_5.png",
  "original_code_path": "ChartSync/py/bar_5.py",
  "edited_image_path": "ChartSync/edited_images/bar_5.png",
  "edited_code_path": "ChartSync/edited_py/bar_5.py",
  "instruction": "Change ...",
  "object_category": "data_label",
  "edit_category": "single_text_geometry_coupled"
}
```

`edit_category` must be exactly one of:

- `single_text_only`
- `multi_text_only`
- `single_text_geometry_coupled`
- `multi_text_geometry_coupled`

The construction scripts do not automatically flatten `edit_instruction.instruction` into `instruction` or assign this category; those are expert-curation decisions. The evaluator validates this final schema, unique `image_id`s, and category vocabulary before it makes any API call.

## B. Generate GT OCR and anchor caches

Generate both caches locally before evaluation. They are derived artifacts and are deliberately not included in the released dataset. The following commands write them under `outputs/`:

```bash
# Edited-text anchors, used only as an unreported diagnostic
python extract_gt_anchors.py \
  --benchmark ../ChartSync/chartsync_benchmark.json \
  --output outputs/gt_anchors_cache.json

# Full-image GT OCR, used by OCR F1
python extract_gt_full_ocr.py \
  --benchmark ../ChartSync/chartsync_benchmark.json \
  --output outputs/gt_full_ocr_cache.json
```

New full-OCR caches use `image_id` keys and are portable across machines. Extraction skips invalid responses and exits with an error if any GT entries are missing. Rerun the command to retry missing or invalid entries.

## C. Run baseline inference

Each prediction must be saved as `<image_id>.png`. The adapters normalize generated images back to the source resolution; this is required for strict SSIM evaluation.

```bash
# GPT Image 2
python run_benchmark_infer.py \
  --model gpt-image-2 \
  --eval_dataset ../ChartSync/chartsync_benchmark.json \
  --output_dir leaderboard/predictions/gpt-image-2 \
  --skip_existing

# Gemini 3 Pro Image
python run_benchmark_infer.py \
  --model gemini_3_pro_image \
  --eval_dataset ../ChartSync/chartsync_benchmark.json \
  --output_dir leaderboard/predictions/gemini_3_pro_image \
  --skip_existing
```

Use `--num_workers N` only if the API quota supports concurrent requests.

## D. Evaluate with the paper protocol

```bash
python evaluate_chartsync_metrics.py \
  --eval_dataset ../ChartSync/chartsync_benchmark.json \
  --model_id gpt-image-2 \
  --gt_anchors_cache outputs/gt_anchors_cache.json \
  --gt_ocr_cache outputs/gt_full_ocr_cache.json \
  --ocr_model gpt-5.4 \
  --judge_model gemini-3.1-pro-preview \
  --skip_existing \
  --require_complete
```

Predictions are read from `leaderboard/predictions/gpt-image-2/`; results are saved to `outputs/main_results_gpt-image-2.json`. Use `--pred_images_dir` or `--pred_mapping_json` for an external model. Use `--output_file` to choose another result JSON.

The output has a `summary["Full Dataset"]` object with exactly the paper's reported metric fields, in percentage units `[0, 100]`:

```json
{
  "OCR F1": 83.88,
  "SSIM": 81.34,
  "TESR": 88.90,
  "VLCS": 74.47,
  "BFS": 80.29,
  "VLM Avg": 81.22,
  "Overall": 81.78
}
```

The evaluator implements the paper's aggregation exactly:

- `OCR F1` and `SSIM` average over all scored samples.
- `TESR` and `BFS` average over all scored samples.
- `VLCS` averages only over geometry-coupled VLCE samples.
- `VLM Avg = mean(TESR, VLCS, BFS)`.
- `Overall = mean(OCR F1, SSIM, TESR, VLCS, BFS)`.

The target-layout IoU calculation remains in each record's `diagnostics` for debugging only; it is **not** included in `VLM Avg`, `Overall`, or any paper-result field. The evaluator records missing source/GT/prediction files, resolution mismatches, and malformed judge outputs as failures instead of silently dropping them. A result can be reported as a paper score only when `Coverage` shows all requested samples scored (for the full release: 870 total and 235 VLCE samples).

An OCR request failure, malformed response, or empty GT transcription leaves the sample unscored and the full dataset's `Overall` value at `null`. A valid empty prediction (`{"items":[]}`) scores zero for OCR F1 against a nonempty GT.

`--skip_existing` retries failed samples. Use a new `--output_file` for results created before OCR validation or when changing judge or OCR settings.

`--disable_vlm_judge` produces objective-only diagnostics, not paper-comparable `VLM Avg` or `Overall` values.

## Reproducibility settings

Construction prompts are in `phase1_chart_prompts.py` and `phase2_code_edit_prompts.py`. The shared full-image OCR prompt is in `ocr_utils.py`. The anchor and VLM judge prompts remain in their respective scripts.

| Component | Model | Settings |
| --- | --- | --- |
| Phase 1 proposer/evaluator | `gpt-5.4` | temperature `1`; at most 3 attempts |
| Phase 2 planner | `gpt-5.4` | temperature `0.2`; at most 2 rounds |
| Phase 2 validator | `gpt-5.4` | temperature `0.1`; repair temperature `0.0`; historical `--max_tokens 2048` |
| GT anchor extraction and OCR | `gpt-5.4` | temperature `0.0` |
| Evaluation judge | `gemini-3.1-pro-preview` | temperature `0.1` |
| GPT Image 2 baseline | `gpt-image-2-2026-04-21` | Table 2 snapshot |
| Gemini 3 Pro Image baseline | `gemini-3-pro-image` | temperature `1`, `max_output_tokens=32768`, `top_p=0.95`, image and text response modalities, four safety thresholds `OFF` |

Provider-side aliases and model versions can change. Use the listed snapshots/model IDs and preserve the result JSON, prompt traces, locally generated caches, and API dates when comparing against the paper.

## Citation

```bibtex
@article{yu2026chartsync,
  title={ChartSync: A Benchmark for Visuo-Logical Cascading Chart Editing},
  author={Yu, Jiakang and Chai, Yixuan and Wang, Tianci and Jin, Rihui and Xu, Guangkai and Deng, Hongtao and Zhu, Xun and Gao, Wang and Guo, Xinrun and Wu, Haipang},
  journal={arXiv preprint arXiv:2607.10301},
  url={https://arxiv.org/abs/2607.10301},
  year={2026}
}
```

## License

The source code in this repository is released under the [Apache License 2.0](LICENSE).
