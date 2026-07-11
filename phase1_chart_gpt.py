import argparse
import asyncio
import base64
import json
import logging
import os
import re
from PIL import Image
from tqdm import tqdm

from openai_api_client import FlushOpenAI
from phase1_chart_prompts import get_proposer_prompt, get_evaluator_prompt

VLM_MODEL = "gpt-5.4"


class O3ApiClient:
    def __init__(self, model: str = "gpt-5.4", temperature: float = 0.2):
        self.model = model
        self.temperature = temperature

    def extract_json(self, text) -> dict:
        try:
            if isinstance(text, dict):
                if "content" in text:
                    text = text["content"]
                else:
                    text = json.dumps(text, ensure_ascii=False)
            elif text is None:
                return None

            match = re.search(r"\{.*\}", str(text), re.DOTALL)
            if match:
                return json.loads(match.group(0))
        except Exception:
            return None
        return None

    async def _ainvoke(self, messages, model: str, temperature: float):
        client = FlushOpenAI(model=model, temperature=temperature)
        await client.get_client()
        response = await client.ainvoke(messages=messages, logger=logging.getLogger(__name__))

        # o3 on this gateway may reject non-default temperatures. Retry once with 1.
        if isinstance(response, str) and response.startswith("error:") and temperature != 1:
            client.temperature = 1
            response = await client.ainvoke(messages=messages, logger=logging.getLogger(__name__))

        return response

    def call_vlm_raw(
        self,
        base64_img: str,
        prompt: str,
        model: str = None,
        temperature: float = None,
    ):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_img}"
                        }
                    },
                    {"type": "text", "text": prompt}
                ]
            }
        ]

        request_model = model or self.model
        request_temperature = self.temperature if temperature is None else temperature
        return asyncio.run(self._ainvoke(messages, request_model, request_temperature))

    def call_vlm(
        self,
        base64_img: str,
        prompt: str,
        model: str = None,
        temperature: float = None,
    ) -> dict:
        output_text = self.call_vlm_raw(
            base64_img=base64_img,
            prompt=prompt,
            model=model,
            temperature=temperature,
        )
        return self.extract_json(output_text)


def is_image_valid(img_path):
    """验证图片是否有效：检查路径是否存在以及文件头是否损坏"""
    if not os.path.exists(img_path):
        return False, "文件不存在"
    try:
        with Image.open(img_path) as img:
            img.verify()
        return True, "有效"
    except Exception as e:
        return False, str(e)


def encode_image(path):
    """将图片转换为 Base64 编码"""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 1: Generates Edit Instructions using API VLM")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset path or name in workspace")
    parser.add_argument("--output", type=str, required=True, help="Output JSON path")
    parser.add_argument(
        "--image_id",
        type=str,
        default="",
        help="Optional image id filter (without extension). If set, process this sample only.",
    )
    parser.add_argument(
        "--code_dir",
        type=str,
        default="",
        help="Optional source code directory. Default resolves to <dataset>/py when available.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip processing samples that already exist in the output JSON.",
    )
    return parser.parse_args()


def run_phase1(dataset_arg, output_json, code_dir_arg="", image_id_filter="", skip_existing=False):
    if os.path.isabs(dataset_arg):
        dataset_path = os.path.abspath(dataset_arg)
    else:
        dataset_path = os.path.abspath(os.path.join(os.getcwd(), dataset_arg))
    dataset_name = os.path.basename(os.path.normpath(dataset_path))

    if os.path.isdir(os.path.join(dataset_path, "images")):
        INPUT_IMG_DIR = os.path.join(dataset_path, "images")
    else:
        INPUT_IMG_DIR = dataset_path

    if code_dir_arg:
        if os.path.isabs(code_dir_arg):
            SOURCE_CODE_DIR = code_dir_arg
        else:
            SOURCE_CODE_DIR = os.path.abspath(os.path.join(os.getcwd(), code_dir_arg))
    else:
        candidate_code_dir = os.path.join(dataset_path, "py")
        sibling_code_dir = os.path.join(os.path.dirname(INPUT_IMG_DIR), "py")
        if os.path.isdir(candidate_code_dir):
            SOURCE_CODE_DIR = candidate_code_dir
        elif os.path.isdir(sibling_code_dir):
            SOURCE_CODE_DIR = sibling_code_dir
        else:
            SOURCE_CODE_DIR = candidate_code_dir

    output_parent = os.path.dirname(os.path.abspath(output_json))
    if output_parent:
        os.makedirs(output_parent, exist_ok=True)
    LOG_FILE = output_json.replace(".json", ".log")

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', handlers=[logging.FileHandler(LOG_FILE, mode='a'), logging.StreamHandler()])
    logger = logging.getLogger(__name__)

    o3_client = O3ApiClient(model=VLM_MODEL)

    if not os.path.exists(INPUT_IMG_DIR):
        logger.error(f"Image directory not found: {INPUT_IMG_DIR}")
        return

    if not os.path.exists(SOURCE_CODE_DIR):
        logger.error(f"Source code directory not found: {SOURCE_CODE_DIR}")
        return

    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    image_files = sorted([f for f in os.listdir(INPUT_IMG_DIR) if f.lower().endswith(valid_extensions)])

    if image_id_filter:
        image_files = [f for f in image_files if os.path.splitext(f)[0] == image_id_filter]

    if not image_files:
        logger.warning(f"No valid images found in {INPUT_IMG_DIR}")
        return

    results = []
    processed_image_ids = set()
    if os.path.exists(output_json):
        try:
            with open(output_json, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                if skip_existing:
                    results = loaded
                    processed_image_ids = {
                        str(item.get("image_id"))
                        for item in loaded
                        if isinstance(item, dict) and item.get("image_id")
                    }
                    logger.info(
                        f"Resuming from existing output: {len(processed_image_ids)} samples already processed."
                    )
                else:
                    logger.info(f"Output file {output_json} exists but --skip_existing is False. Overwriting.")
            else:
                logger.warning(f"Existing output is not a list: {output_json}. Starting fresh.")
        except Exception as e:
            logger.warning(f"Failed to load existing output ({output_json}): {e}. Starting fresh.")

    MAX_ATTEMPTS = 3

    for filename in tqdm(image_files, desc=f"🚀 Phase 1: {dataset_name} - Instruction Generation"):
        img_path = os.path.join(INPUT_IMG_DIR, filename)

        valid, reason = is_image_valid(img_path)
        if not valid:
            logger.warning(f"Skipping corrupted image: {filename} | reason: {reason}")
            continue

        img_id = os.path.splitext(filename)[0]
        if skip_existing and img_id in processed_image_ids:
            logger.info(f"[{img_id}] Already processed, skipping.")
            continue
        
        base64_img = encode_image(img_path)
        source_code_path = os.path.join(SOURCE_CODE_DIR, f"{img_id}.py")

        if not os.path.exists(source_code_path):
            logger.warning(f"[{img_id}] Source code not found: {source_code_path}")
            continue

        try:
            with open(source_code_path, "r", encoding="utf-8") as sf:
                source_code = sf.read()
        except Exception as e:
            logger.warning(f"[{img_id}] Failed to read source code: {e}")
            continue

        final_parsed_json = None
        previous_proposal = None
        previous_evaluation = None
        feedback = None

        for attempt in range(1, MAX_ATTEMPTS + 1):
            logger.info(f"[{img_id}] Attempt {attempt}/{MAX_ATTEMPTS} - Calling Proposer...")

            prompt = get_proposer_prompt(
                source_code=source_code,
                previous_proposal=previous_proposal,
                previous_evaluation=previous_evaluation,
            )
            proposer_temperature = 1
            try:
                proposed_json = o3_client.call_vlm(
                    base64_img,
                    prompt,
                    model=VLM_MODEL,
                    temperature=proposer_temperature,
                )
            except Exception as e:
                feedback = f"Proposer API call failed: {e}"
                previous_proposal = None
                previous_evaluation = {
                    "status": "fail",
                    "failure_type": "other",
                    "feedback": feedback,
                }
                logger.warning(f"[{img_id}] Attempt {attempt} - Proposer API error: {e}")
                continue

            if not proposed_json:
                feedback = "Failed to parse JSON from output. Please ensure you strictly return purely valid JSON format."
                previous_proposal = None
                previous_evaluation = {
                    "status": "fail",
                    "failure_type": "other",
                    "feedback": feedback,
                }
                logger.warning(f"[{img_id}] Attempt {attempt} - Proposer JSON extract fail.")
                continue

            logger.info(f"[{img_id}] Calling Evaluator...")
            eval_prompt = get_evaluator_prompt(json.dumps(proposed_json, ensure_ascii=False, indent=2))
            try:
                eval_result = o3_client.call_vlm(
                    base64_img,
                    eval_prompt,
                    model=VLM_MODEL,
                    temperature=1,
                )
            except Exception as e:
                feedback = f"Evaluator API call failed: {e}"
                previous_proposal = proposed_json
                previous_evaluation = {
                    "status": "fail",
                    "failure_type": "other",
                    "feedback": feedback,
                }
                logger.warning(f"[{img_id}] Attempt {attempt} - Evaluator API error: {e}")
                continue

            if not eval_result:
                feedback = "Evaluator response was poorly formatted."
                previous_proposal = proposed_json
                previous_evaluation = {
                    "status": "fail",
                    "failure_type": "other",
                    "feedback": feedback,
                }
                logger.warning(f"[{img_id}] Attempt {attempt} - Eval JSON extract fail.")
                continue

            status = str(eval_result.get("status", "fail")).lower()
            failure_type = eval_result.get("failure_type", "other")

            if status == "pass":
                logger.info(f"[{img_id}] Passed evaluation on attempt {attempt}.")
                final_parsed_json = proposed_json
                break
            else:
                feedback = eval_result.get(
                    "feedback",
                    "General critique failure. Please rethink the proposal logic.",
                )
                previous_proposal = proposed_json
                previous_evaluation = eval_result
                logger.warning(
                    f"[{img_id}] Attempt {attempt} failed evaluation ({failure_type}): {feedback}"
                )

        if not final_parsed_json:
            logger.error(f"[{img_id}] Failed after {MAX_ATTEMPTS} attempts.")
            continue

        def to_relative_path(abs_path: str) -> str:
            # Dataset paths are written relative to the codebase's parent so a
            # sibling ``../ChartSync`` dataset keeps the portable ChartSync/... form.
            try:
                return os.path.relpath(abs_path, os.path.dirname(os.getcwd()))
            except ValueError:
                return abs_path

        final_record = {
            "image_id": img_id,
            "original_image_path": to_relative_path(img_path),
            "original_code_path": to_relative_path(source_code_path),
            "object_category": final_parsed_json.get("category", "data_label"),
            "edit_instruction": {
                "old_value": final_parsed_json.get("old_value", ""),
                "key": final_parsed_json.get("key", ""),
                "new_value": final_parsed_json.get("new_value", ""),
                "instruction": final_parsed_json.get("instruction", ""),
            },
        }
        results.append(final_record)
        processed_image_ids.add(img_id)

        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)

    logger.info(f"✅ Phase 1 completed! Processed {len(results)}/{len(image_files)} samples.")
    logger.info(f"💾 Saved to: {output_json}")


if __name__ == "__main__":
    args = parse_args()
    run_phase1(args.dataset, args.output, args.code_dir, args.image_id, args.skip_existing)
