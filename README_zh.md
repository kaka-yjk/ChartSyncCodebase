<h1 align="center">ChartSync</h1>

<div align="center">

### A Benchmark for Visuo-Logical Cascading Chart Editing

[![arXiv 论文](https://img.shields.io/badge/Paper-arXiv-E44332?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2607.10301)
[![Hugging Face 数据集](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/JiakangYu/ChartSync)
[![Apache 2.0 许可证](https://img.shields.io/badge/License-Apache%202.0-35A653)](LICENSE)

[English](README.md) &nbsp;·&nbsp;
预印本：[ChartSync（arXiv:2607.10301）](https://arxiv.org/abs/2607.10301) &nbsp;·&nbsp;
数据集：[Hugging Face](https://huggingface.co/datasets/JiakangYu/ChartSync)

[![ChartSync 总览图，展示数据集、将第二季度数值由 40 改为 50 并同步调整柱高的任务，以及评测指标](assets/overview.png)](assets/overview.pdf)

</div>

ChartSync 用于评测图表图像编辑：既覆盖仅修改文本的编辑，也覆盖视觉—逻辑级联编辑（VLCE）。后者要求在修改文本数值时，同步修改相应图表的几何形状。发布的基准集包含 870 个经专家验证的三元组，覆盖九类图表：635 个纯文本样本和 235 个 VLCE 样本。

本仓库提供公开的数据构建、推理、OCR 和评测流程，并使用 OpenAI 与 Google 的官方 SDK。

## 仓库提供的流程

```text
ChartMimic 图像 + 代码配对
  -> 阶段 1：生成并验证新的 ChartSync 编辑指令
  -> 阶段 2：编辑绘图代码、验证代码并渲染 GT
  -> 阶段 3：剔除原图与 GT 分辨率不一致的样本
  -> 外部专家质检与基准清单整理
  -> ChartSync 基准 JSON + 图像
  -> 基线模型推理
  -> OCR / VLM 判分 / 论文指标聚合
```

人工质检是流程中明确、必要的一步：它决定候选样本是否无歧义，并为其赋予最终的 `edit_category`。这一判断无法由阶段 1/2 的自动化输出可靠地替代。

## 安装

建议使用 Python 3.10 或更高版本。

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

下文所有命令均假定当前目录为 `ChartSyncCodebase/`。

## 目录布局

请将数据放在仓库旁边，而不是放进仓库内部。

```text
parent-directory/
|-- ChartSyncCodebase/       # 本仓库
|-- ChartMimicPrepared/      # 用户预处理后的构建源数据
|   |-- images/
|   `-- py/
`-- ChartSync/               # 用于推理和评测的发布基准数据
    |-- chartsync_benchmark.json
    |-- images/
    |-- py/
    |-- edited_images/
    `-- edited_py/
```

发布 JSON 使用 `ChartSync/images/<image_id>.png` 形式的路径。上述同级目录布局可让这些路径在 Windows、macOS 与 Linux 上正常工作。

请从 [Hugging Face](https://huggingface.co/datasets/JiakangYu/ChartSync) 下载发布的基准数据，将其解压为上图所示、与代码仓库同级的 `ChartSync/` 目录；不要修改该顶层目录名称。

## API 密钥

若相应环境变量不存在，脚本会在终端中以隐藏输入的方式请求一次服务商密钥。非交互式任务可设置：

```bash
# macOS / Linux
export OPENAI_API_KEY="..."
export GEMINI_API_KEY="..."

# Windows PowerShell
$env:OPENAI_API_KEY = "..."
$env:GEMINI_API_KEY = "..."
```

默认评测需要同时配置 `OPENAI_API_KEY` 和 `GEMINI_API_KEY`，分别用于 GPT-5.4 OCR 和 Gemini 3.1 Pro 判分。阶段 1、阶段 2、GT OCR/锚点生成、GPT Image 2 推理和可选的 OpenAI 判分也需要 OpenAI 密钥。Gemini 基线使用 Gemini 密钥。服务商请求可能产生费用。

## A. 构建 ChartSync 风格的数据集

### A1. 准备 ChartMimic 源数据配对

下载 [ChartMimic `dataset-iclr.tar.gz`](https://huggingface.co/datasets/ChartMimic/ChartMimic/blob/main/dataset-iclr.tar.gz)。原始压缩包**不能**直接用于本流程；构建前，用户必须先解压并预处理为 `../ChartMimicPrepared/`。

对每个选定的 ChartMimic 样本，取其原始 `InputFigure` 与匹配的 `InputFigureCode`（通常为 `direct_600/<image_id>.png` 和 `direct_600/<image_id>.py`），然后在不改变共享文件名主干的情况下平铺文件：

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

要求：

- `images/<image_id>.*` 和 `py/<image_id>.py` 必须具有完全相同的 `image_id`。
- 不要保留嵌套的 ChartMimic 目录：阶段 1 只会非递归扫描 `images/`。
- 使用 `InputFigure` 和 `InputFigureCode`，不要使用 `GroundTruthFigure`、`GroundTruthFigureCode` 或 ChartMimic 原有指令。
- 每个 Python 脚本都必须能在空工作目录中执行，并至少输出一张 PNG。阶段 2 会在临时目录执行编辑后的脚本，并选择最新生成的 PNG。
- 请保证图表程序的 Python 依赖已经安装；如果某个选定 ChartMimic 程序需要额外库，请在环境中安装该库。

### A2. 阶段 1：生成编辑指令

```bash
python phase1_chart_gpt.py \
  --dataset ../ChartMimicPrepared \
  --output outputs/phase1_chartmimic_gpt.json \
  --skip_existing
```

阶段 1 会为每个通过的样本写入一条记录。其中含有 `edit_instruction` 对象（`old_value`、`new_value`、`key` 和 `instruction`），但它还不是最终公开基准的数据格式。

### A3. 阶段 2：生成与代码对应的 GT

```bash
python phase2_code_edit_gpt.py \
  --dataset_root ../ChartMimicPrepared \
  --input_json outputs/phase1_chartmimic_gpt.json \
  --outputs_root outputs \
  --output_name phase2_chartmimic_gpt.json \
  --skip_existing
```

阶段 2 会将编辑后的源代码写到 `../ChartMimicPrepared/edited_py/`，将渲染的 GT 图像写到 `../ChartMimicPrepared/edited_images/`，并将每个样本的提示词、原始响应、验证结果和执行失败记录保存在 `outputs/runs/`。使用 `--dry_run_only_edit` 可只生成代码、不运行代码。

### A4. 阶段 3：分辨率筛选

```bash
python filter_chartsync_resolution.py \
  --input_json outputs/phase2_chartmimic_gpt.json \
  --output_json outputs/phase3_chartmimic_gpt_resolution.json
```

这只是阶段 3 的自动化部分：它保留原图和 GT 尺寸相同的记录，不能替代专家检查。

### A5. 专家质检与最终基准清单

对于每一个保留候选，专家必须检查原图、GT 图像、原代码、编辑后代码和指令；剔除有歧义或有缺陷的样本，修正通过的样本，再将选定资源整理到最终的 `ChartSync/{images,py,edited_images,edited_py}` 文件夹。

最终 `chartsync_benchmark.json` 必须是 JSON 列表，其中每一条记录都含有以下字段：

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

`edit_category` 必须严格属于以下四类之一：

- `single_text_only`
- `multi_text_only`
- `single_text_geometry_coupled`
- `multi_text_geometry_coupled`

构建脚本不会自动将 `edit_instruction.instruction` 展平为 `instruction`，也不会分配该类别；这些是专家整理环节的决定。评测器会在发起任何 API 调用前检查最终 JSON 的结构、`image_id` 唯一性和类别词表。

## B. 生成 GT OCR 与锚点缓存

评测前请在本地生成两份缓存。它们是派生文件，因此不会包含在发布数据集中。以下命令会把它们写入 `outputs/`：

```bash
# 已编辑文本的锚点，仅用于不在论文中报告的诊断
python extract_gt_anchors.py \
  --benchmark ../ChartSync/chartsync_benchmark.json \
  --output outputs/gt_anchors_cache.json

# 全图 GT OCR，用于 OCR F1
python extract_gt_full_ocr.py \
  --benchmark ../ChartSync/chartsync_benchmark.json \
  --output outputs/gt_full_ocr_cache.json
```

新的全图 OCR 缓存以 `image_id` 作为键，因此可跨机器使用。提取脚本会跳过无效响应，若仍有 GT 条目缺失则以错误状态退出。再次运行即可重试缺失或无效的条目。

## C. 运行基线模型推理

每张预测图必须保存为 `<image_id>.png`。适配器会将生成图恢复为与原图相同的分辨率；这是严格 SSIM 评测的必要条件。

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

只有在 API 配额支持并发请求时才使用 `--num_workers N`。

## D. 按论文协议评测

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

预测图从 `leaderboard/predictions/gpt-image-2/` 读取；结果保存为 `outputs/main_results_gpt-image-2.json`。外部模型可用 `--pred_images_dir` 或 `--pred_mapping_json`；可用 `--output_file` 指定其他结果 JSON。

输出的 `summary["Full Dataset"]` 对象使用与论文一致的指标字段，单位均为百分比 `[0, 100]`：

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

评测器严格按论文的聚合方式实现：

- `OCR F1` 和 `SSIM` 在全部已评分样本上取平均。
- `TESR` 和 `BFS` 在全部已评分样本上取平均。
- `VLCS` 仅在几何耦合的 VLCE 样本上取平均。
- `VLM Avg = mean(TESR, VLCS, BFS)`。
- `Overall = mean(OCR F1, SSIM, TESR, VLCS, BFS)`。

目标布局 IoU 只作为每条记录 `diagnostics` 中的调试信息；**不**计入 `VLM Avg`、`Overall` 或任何论文结果字段。评测器会把缺少的原图/GT/预测图、分辨率不一致和格式错误的判分响应记录为失败，而不会静默跳过。只有当 `Coverage` 表明全部请求样本均已评分时，结果才可作为论文分数报告（完整发布集：总计 870 个样本、其中 235 个 VLCE 样本）。

若 OCR 请求失败、响应格式错误或 GT 识别文本为空，该样本不计分，全数据集的 `Overall` 为 `null`。当 GT 含有文字且预测图的 OCR 返回有效空列表（`{"items":[]}`）时，该样本的 OCR F1 为 0。

`--skip_existing` 会重试失败的样本。若旧结果生成于引入 OCR 校验之前，或更改了判分模型或 OCR 配置，请使用新的 `--output_file`。

`--disable_vlm_judge` 只产生客观指标诊断，不能给出可与论文比较的 `VLM Avg` 或 `Overall`。

## 可复现性设置

构建数据集的提示词位于 `phase1_chart_prompts.py` 和 `phase2_code_edit_prompts.py`。全图 OCR 共用的提示词位于 `ocr_utils.py`，锚点和 VLM 判分提示词保留在各自脚本中。

| 组件 | 模型 | 设置 |
| --- | --- | --- |
| 阶段 1 生成器/评估器 | `gpt-5.4` | temperature `1`；最多 3 次尝试 |
| 阶段 2 规划器 | `gpt-5.4` | temperature `0.2`；最多 2 轮 |
| 阶段 2 验证器 | `gpt-5.4` | temperature `0.1`；修复 temperature `0.0`；历史 `--max_tokens 2048` |
| GT 锚点提取和 OCR | `gpt-5.4` | temperature `0.0` |
| 评测判分器 | `gemini-3.1-pro-preview` | temperature `0.1` |
| GPT Image 2 基线 | `gpt-image-2-2026-04-21` | Table 2 的模型快照 |
| Gemini 3 Pro Image 基线 | `gemini-3-pro-image` | temperature `1`、`max_output_tokens=32768`、`top_p=0.95`、图像与文本响应模态、四项安全阈值均为 `OFF` |

服务商侧的别名和模型版本可能变化。与论文比较时，请使用上表模型快照/ID，并保留结果 JSON、提示词轨迹、本地生成的缓存和 API 调用日期。

## 引用

```bibtex
@article{yu2026chartsync,
  title={ChartSync: A Benchmark for Visuo-Logical Cascading Chart Editing},
  author={Yu, Jiakang and Chai, Yixuan and Wang, Tianci and Jin, Rihui and Xu, Guangkai and Deng, Hongtao and Zhu, Xun and Gao, Wang and Guo, Xinrun and Wu, Haipang},
  journal={arXiv preprint arXiv:2607.10301},
  url={https://arxiv.org/abs/2607.10301},
  year={2026}
}
```

## 许可

本仓库中的源代码采用 [Apache License 2.0](LICENSE) 发布。
