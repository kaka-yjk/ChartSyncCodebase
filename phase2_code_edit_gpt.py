#!/usr/bin/env python3
"""Dataset construction pipeline for code-based chart editing.

This script consumes Phase1 JSON records and edits source plotting code files
using a planner-validator LLM loop (text-only), then optionally executes the
edited code to generate edited chart images.

Prompt text is intentionally decoupled into phase2_code_edit_prompts.py.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from phase2_code_edit_prompts import (
    build_code_planner_prompt,
    build_code_validator_prompt,
    build_json_repair_prompt,
)
from openai_api_client import FlushOpenAI

LOGGER = logging.getLogger("dataset_construct")

PLANNER_SCHEMA: Dict[str, Any] = {
    "thought": "",
    "edited_code": "",
}

VALIDATOR_SCHEMA: Dict[str, Any] = {
    "status": "fail",
    "failure_type": "other",
    "evidence": [],
    "checks": {
        "instruction_alignment": False,
        "single_location_edit": False,
        "old_to_new_realized": False,
        "python_syntax_likely_valid": False,
        "logic_consistency": False,
    },
    "suggested_fix": "",
}

@dataclass
class DatasetSpec:
    dataset_name: str
    phase1_json: Path
    py_dir: Path
    images_dir: Path
    edited_py_dir: Path
    edited_images_dir: Path

class OpenAITextClient:
    """Text-only OpenAI client used by the Phase 2 planner-validator loop."""

    def __init__(self, default_model: str) -> None:
        self.default_model = default_model

    async def _ainvoke(self, messages: List[Dict[str, Any]], model: str, temperature: float) -> Any:
        client = FlushOpenAI(model=model, temperature=temperature)
        try:
            await client.get_client()
            response = await client.ainvoke(messages=messages, logger=LOGGER)

            # ``FlushOpenAI`` retains the original one-time fallback for models
            # that reject a non-default temperature.
            if isinstance(response, str) and response.startswith("error:") and temperature != 1:
                client.temperature = 1
                response = await client.ainvoke(messages=messages, logger=LOGGER)

            return response
        finally:
            await client.close()

    def complete(
        self,
        *,
        prompt: str,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        # FlushOpenAI does not expose max_tokens in this wrapper. Keep arg for compatibility.
        _ = max_tokens

        messages: List[Dict[str, Any]] = [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}],
            }
        ]

        response = asyncio.run(self._ainvoke(messages, model or self.default_model, temperature))
        
        # If API returned a hard error string, don't return it as normal content
        if isinstance(response, str) and response.startswith("error:"):
            LOGGER.error("API Error encountered: %s", response)
            return "API_ERROR_ABORT"

        content: Any = response
        if isinstance(content, dict):
            if "content" in content:
                content = content["content"]
            else:
                content = json.dumps(content, ensure_ascii=False)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        chunks.append(text)
                elif isinstance(item, str):
                    chunks.append(item)
            return "\n".join(chunks)
        return str(content)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset construction pipeline (code edit).")

    parser.add_argument("--dataset_root", type=Path, required=True, help="Single-dataset root directory.")
    parser.add_argument(
        "--input_json",
        type=Path,
        required=True,
        help="Single-dataset phase1 JSON path.",
    )
    parser.add_argument("--py_subdir", type=str, default="py")
    parser.add_argument("--images_subdir", type=str, default="images")
    parser.add_argument("--edited_py_subdir", type=str, default="edited_py")
    parser.add_argument("--edited_images_subdir", type=str, default="edited_images")

    parser.add_argument(
        "--outputs_root",
        type=Path,
        required=True,
        help="Root dir for traces and summaries.",
    )
    parser.add_argument("--output_name", type=str, default="", help="Final JSON filename (e.g. phase2_test.json). If empty, derived from run_tag.")
    parser.add_argument("--run_tag", type=str, default="", help="Optional run tag.")
    parser.add_argument("--max_rounds", type=int, default=2)

    parser.add_argument("--planner_model", type=str, default="gpt-5.4")
    parser.add_argument("--validator_model", type=str, default="gpt-5.4")
    parser.add_argument("--planner_temperature", type=float, default=0.2)
    parser.add_argument("--validator_temperature", type=float, default=0.1)
    parser.add_argument("--repair_temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=2048)

    parser.add_argument("--timeout_sec", type=int, default=120)
    parser.add_argument("--limit", type=int, default=0, help="Process at most N samples per dataset; 0 means all.")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--dry_run_only_edit", action="store_true", help="Do not execute edited code.")

    return parser.parse_args()

def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")

def setup_logging(outputs_root: Path) -> None:
    outputs_root.mkdir(parents=True, exist_ok=True)
    log_path = outputs_root / "dataset_construct.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_path, mode="a"), logging.StreamHandler()],
    )

def resolve_path(path_like: Path, base_dir: Path) -> Path:
    if path_like.is_absolute():
        return path_like
    return (base_dir / path_like).resolve()

def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=4)

def dump_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

def balanced_brace_extract(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    return None

def extract_json(text: str) -> Optional[Dict[str, Any]]:
    stripped = text.strip()

    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_\-]*\n", "", stripped)
        stripped = re.sub(r"\n```$", "", stripped)

    for candidate in (stripped, balanced_brace_extract(stripped) or ""):
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except Exception:
            continue

    return None

def ensure_dict_schema(parsed: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(schema)
    for key, default_value in schema.items():
        if key not in parsed:
            continue
        if isinstance(default_value, dict) and isinstance(parsed[key], dict):
            sub = copy.deepcopy(default_value)
            for sub_key, sub_default in default_value.items():
                if sub_key in parsed[key]:
                    sub[sub_key] = parsed[key][sub_key]
                else:
                    sub[sub_key] = sub_default
            merged[key] = sub
        else:
            merged[key] = parsed[key]
    return merged

def parse_or_repair_json(
    *,
    raw_text: str,
    schema: Dict[str, Any],
    role_name: str,
    client: OpenAITextClient,
    model: str,
    repair_temperature: float,
    max_tokens: int,
    sample_dir: Path,
    round_id: int,
) -> Tuple[Dict[str, Any], bool]:
    parsed = extract_json(raw_text)
    if parsed is not None:
        return ensure_dict_schema(parsed, schema), False

    repair_prompt = build_json_repair_prompt(raw_text=raw_text, schema=schema, role_name=role_name)
    dump_text(sample_dir / f"round_{round_id}_{role_name}_repair_prompt.txt", repair_prompt)

    repaired_raw = client.complete(
        prompt=repair_prompt,
        model=model,
        temperature=repair_temperature,
        max_tokens=max_tokens,
    )
    dump_text(sample_dir / f"round_{round_id}_{role_name}_repair_raw.txt", repaired_raw)

    repaired = extract_json(repaired_raw)
    if repaired is not None:
        return ensure_dict_schema(repaired, schema), True

    LOGGER.warning("JSON parse still failed after repair (%s).", role_name)
    return copy.deepcopy(schema), True

def normalize_status(value: Any) -> str:
    status = str(value or "").strip().lower()
    if status == "pass":
        return "pass"
    return "fail"

def evidence_to_feedback(value: Any) -> str:
    if isinstance(value, list):
        parts = [str(item).strip() for item in value if str(item).strip()]
        return "; ".join(parts)
    if isinstance(value, str):
        return value.strip()
    return ""

def changed_line_count(source_code: str, edited_code: str) -> int:
    src_lines = source_code.splitlines()
    edt_lines = edited_code.splitlines()
    max_len = max(len(src_lines), len(edt_lines))
    count = 0
    for i in range(max_len):
        src = src_lines[i] if i < len(src_lines) else ""
        edt = edt_lines[i] if i < len(edt_lines) else ""
        if src != edt:
            count += 1
    return count

def apply_planner_edit(
    source_code: str,
    planner_result: Dict[str, Any],
) -> Tuple[bool, str, Dict[str, Any]]:
    edited_code = planner_result.get("edited_code")

    if not isinstance(edited_code, str) or not edited_code.strip():
        return False, source_code, {"reason": "missing_edited_code"}

    if "```" in edited_code:
        return False, source_code, {"reason": "edited_code_contains_markdown_fence"}

    if edited_code == source_code:
        return False, source_code, {"reason": "replace_did_not_change_code"}

    line_delta = changed_line_count(source_code, edited_code)
    if line_delta > 200:
        return False, source_code, {"reason": "too_many_changed_lines", "changed_lines": line_delta}

    return True, edited_code, {"reason": "ok", "changed_lines": line_delta}

def local_guard(
    source_code: str,
    edited_code: str,
    old_value: str,
    new_value: str,
) -> Tuple[bool, str, Dict[str, Any]]:
    if source_code == edited_code:
        return False, "code_not_changed", {}

    source_old = source_code.count(old_value) if old_value else 0
    edited_old = edited_code.count(old_value) if old_value else 0
    source_new = source_code.count(new_value) if new_value else 0
    edited_new = edited_code.count(new_value) if new_value else 0

    metrics = {
        "source_old_count": source_old,
        "edited_old_count": edited_old,
        "source_new_count": source_new,
        "edited_new_count": edited_new,
    }

    if old_value and source_old > 0 and edited_old >= source_old:
        return False, "old_value_not_reduced", metrics

    if new_value and edited_new < source_new:
        return False, "new_value_not_increased", metrics

    return True, "ok", metrics

def syntax_guard(code: str, file_name: str) -> Tuple[bool, str]:
    try:
        compile(code, file_name, "exec")
        return True, "ok"
    except SyntaxError as err:
        return False, f"syntax_error:{err.msg}@line{err.lineno}"
    except Exception as err:
        return False, f"compile_error:{err}"

def run_edited_code_and_collect_png(
    *,
    edited_py_path: Path,
    image_id: str,
    output_png_path: Path,
    timeout_sec: int,
) -> Tuple[bool, Dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix=f"edit_run_{image_id}_") as td:
        run_dir = Path(td)
        temp_script = run_dir / edited_py_path.name
        shutil.copy2(edited_py_path, temp_script)

        cmd = [sys.executable, str(temp_script)]
        try:
            result = subprocess.run(
                cmd,
                cwd=run_dir,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, {"reason": "execute_timeout", "timeout_sec": timeout_sec}

        payload: Dict[str, Any] = {
            "return_code": int(result.returncode),
            "stdout_tail": (result.stdout or "")[-3000:],
            "stderr_tail": (result.stderr or "")[-3000:],
        }

        if result.returncode != 0:
            payload["reason"] = "execute_failed"
            return False, payload

        png_candidates = sorted(
            run_dir.rglob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        if not png_candidates:
            payload["reason"] = "no_png_generated"
            return False, payload

        preferred_name = f"{image_id}.png"
        selected = next((p for p in png_candidates if p.name == preferred_name), png_candidates[0])

        output_png_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(selected, output_png_path)
        payload["reason"] = "ok"
        payload["selected_png"] = str(selected)
        payload["saved_png"] = str(output_png_path)
        return True, payload

def get_nested(record: Dict[str, Any], path: Iterable[str]) -> Any:
    cur: Any = record
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur

def resolve_source_py_path(spec: DatasetSpec, record: Dict[str, Any], image_id: str) -> Path:
    source_code_path = str(record.get("original_code_path") or "").strip()
    if source_code_path:
        source_path = Path(source_code_path)
        if source_path.is_absolute():
            return source_path
        
        # Phase 1 writes portable paths relative to the codebase's parent, e.g.
        # ``ChartMimicPrepared/py/bar_1.py``. Support both that sibling layout
        # and paths relative to the selected dataset root.
        for root in (spec.py_dir.parent, spec.py_dir.parent.parent, Path.cwd()):
            potential = (root / source_path).resolve()
            if potential.exists():
                return potential

        return (Path.cwd() / source_path).resolve()
    
    return spec.py_dir / f"{image_id}.py"

def get_edited_py_target_path(spec: DatasetSpec, source_py_path: Path, image_id: str) -> Path:
    if source_py_path.suffix == ".py":
        # Prefer sibling mapping: .../py/foo.py -> .../edited_py/foo.py
        if source_py_path.parent.name == "py":
            return source_py_path.parent.parent / "edited_py" / source_py_path.name
        return spec.edited_py_dir / source_py_path.name
    return spec.edited_py_dir / f"{image_id}.py"

def get_edited_image_target_path(spec: DatasetSpec, source_py_path: Path, image_id: str) -> Path:
    # Smart sibling mapping for images: .../py/foo.py -> .../edited_images/foo.png
    if source_py_path.parent.name == "py":
        return source_py_path.parent.parent / "edited_images" / f"{source_py_path.stem}.png"
    return spec.edited_images_dir / f"{image_id}.png"

def validate_phase1_record(record: Dict[str, Any]) -> Tuple[bool, str]:
    required = [
        ("image_id",),
        ("original_image_path",),
        ("edit_instruction", "old_value"),
        ("edit_instruction", "new_value"),
        ("edit_instruction", "instruction"),
    ]

    for key_path in required:
        value = get_nested(record, key_path)
        if value is None:
            return False, f"missing:{'.'.join(key_path)}"
        if not isinstance(value, str) or not value.strip():
            return False, f"empty:{'.'.join(key_path)}"

    return True, "ok"

def build_dataset_specs(args: argparse.Namespace, cwd: Path) -> List[DatasetSpec]:
    dataset_root = resolve_path(args.dataset_root, cwd)
    dataset_name = dataset_root.name
    phase1_json = resolve_path(args.input_json, cwd)
    spec = DatasetSpec(
        dataset_name=dataset_name,
        phase1_json=phase1_json,
        py_dir=(dataset_root / args.py_subdir).resolve(),
        images_dir=(dataset_root / args.images_subdir).resolve(),
        edited_py_dir=(dataset_root / args.edited_py_subdir).resolve(),
        edited_images_dir=(dataset_root / args.edited_images_subdir).resolve(),
    )
    return [spec]

def to_relative_path(path_str: str) -> str:
    if not path_str:
        return ""

    try:
        raw_path = Path(path_str)
        if raw_path.is_absolute():
            abs_p = raw_path.resolve()
        else:
            # Phase 1 stores portable paths relative to the codebase's parent
            # (for example, ChartMimicPrepared/images/bar_5.png). Prefer an
            # existing sibling path before interpreting it relative to CWD.
            sibling_candidate = (Path.cwd().parent / raw_path).resolve()
            cwd_candidate = (Path.cwd() / raw_path).resolve()
            abs_p = sibling_candidate if sibling_candidate.exists() else cwd_candidate
        return str(abs_p.relative_to(Path.cwd().parent.resolve()))
    except ValueError:
        return str(Path(path_str))
    except Exception:
        return path_str

def run_single_sample(
    *,
    spec: DatasetSpec,
    record: Dict[str, Any],
    sample_dir: Path,
    client: OpenAITextClient,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    image_id = str(record["image_id"])
    image_path = str(record.get("original_image_path") or "")
    edit_instruction = record["edit_instruction"]

    old_value = str(edit_instruction.get("old_value", ""))
    new_value = str(edit_instruction.get("new_value", ""))
    instruction = str(edit_instruction.get("instruction", ""))
    key = str(edit_instruction.get("key", ""))

    source_py_path = resolve_source_py_path(spec, record, image_id)
    if not source_py_path.exists():
        return {
            "image_id": image_id,
            "status": "fail",
            "reason": "source_py_not_found",
            "source_py_path": str(source_py_path),
        }

    source_code = source_py_path.read_text(encoding="utf-8")
    dump_text(sample_dir / "source.py", source_code)
    dump_json(sample_dir / "phase1_record.json", record)

    previous_plan: Optional[Dict[str, Any]] = None
    previous_validation: Optional[Dict[str, Any]] = None
    feedback: Optional[str] = None

    for round_id in range(1, args.max_rounds + 1):
        planner_prompt = build_code_planner_prompt(
            old_value=old_value,
            new_value=new_value,
            instruction=instruction,
            key=key,
            source_code=source_code,
            current_round=round_id,
            max_rounds=args.max_rounds,
            previous_plan=previous_plan,
            previous_validation=previous_validation,
            feedback=feedback,
        )
        dump_text(sample_dir / f"round_{round_id}_planner_prompt.txt", planner_prompt)

        planner_raw = client.complete(
            prompt=planner_prompt,
            model=args.planner_model,
            temperature=args.planner_temperature,
            max_tokens=args.max_tokens,
        )
        dump_text(sample_dir / f"round_{round_id}_planner_raw.txt", planner_raw)
        
        if planner_raw == "API_ERROR_ABORT":
             return {"image_id": image_id, "status": "fail", "reason": "api_connection_error"}

        planner_result, planner_repaired = parse_or_repair_json(
            raw_text=planner_raw,
            schema=PLANNER_SCHEMA,
            role_name="planner",
            client=client,
            model=args.planner_model,
            repair_temperature=args.repair_temperature,
            max_tokens=args.max_tokens,
            sample_dir=sample_dir,
            round_id=round_id,
        )
        dump_json(sample_dir / f"round_{round_id}_planner.json", planner_result)

        applied, edited_code, apply_meta = apply_planner_edit(source_code, planner_result)
        if not applied:
            previous_plan = planner_result
            previous_validation = {
                "status": "fail",
                "failure_type": "apply_failed",
                "evidence": [f"apply_planner_edit failed: {apply_meta}"],
            }
            feedback = evidence_to_feedback(previous_validation.get("evidence"))
            dump_json(
                sample_dir / f"round_{round_id}_validator.json",
                {
                    **VALIDATOR_SCHEMA,
                    "status": "fail",
                    "failure_type": "other",
                    "evidence": [feedback] if feedback else [],
                    "checks": VALIDATOR_SCHEMA["checks"],
                },
            )
            continue

        local_ok, local_reason, local_metrics = local_guard(source_code, edited_code, old_value, new_value)
        syntax_ok, syntax_reason = syntax_guard(edited_code, str(source_py_path))

        dump_text(sample_dir / f"round_{round_id}_edited_candidate.py", edited_code)

        validator_prompt = build_code_validator_prompt(
            old_value=old_value,
            new_value=new_value,
            instruction=instruction,
            source_code=source_code,
            edited_code=edited_code,
            planner_result=planner_result,
            current_round=round_id,
            max_rounds=args.max_rounds,
        )
        dump_text(sample_dir / f"round_{round_id}_validator_prompt.txt", validator_prompt)

        validator_raw = client.complete(
            prompt=validator_prompt,
            model=args.validator_model,
            temperature=args.validator_temperature,
            max_tokens=args.max_tokens,
        )
        dump_text(sample_dir / f"round_{round_id}_validator_raw.txt", validator_raw)
        
        if validator_raw == "API_ERROR_ABORT":
             return {"image_id": image_id, "status": "fail", "reason": "api_connection_error"}

        validator_result, validator_repaired = parse_or_repair_json(
            raw_text=validator_raw,
            schema=VALIDATOR_SCHEMA,
            role_name="validator",
            client=client,
            model=args.validator_model,
            repair_temperature=args.repair_temperature,
            max_tokens=args.max_tokens,
            sample_dir=sample_dir,
            round_id=round_id,
        )

        checks = dict(validator_result.get("checks") or {})
        checks["python_syntax_likely_valid"] = bool(checks.get("python_syntax_likely_valid", True) and syntax_ok)
        validator_result["checks"] = checks

        if not local_ok:
            validator_result["status"] = "fail"
            validator_result["failure_type"] = "target_not_modified"
            validator_result["evidence"] = [f"local_guard failed: {local_reason}; metrics={local_metrics}"]

        if not syntax_ok:
            validator_result["status"] = "fail"
            validator_result["failure_type"] = "syntax_risk"
            validator_result["evidence"] = [f"syntax_guard failed: {syntax_reason}"]

        validator_result["status"] = normalize_status(validator_result.get("status"))
        dump_json(sample_dir / f"round_{round_id}_validator.json", validator_result)

        trace_entry = {
            "round": round_id,
            "planner_repaired": planner_repaired,
            "validator_repaired": validator_repaired,
            "apply_meta": apply_meta,
            "local_guard": {"ok": local_ok, "reason": local_reason, "metrics": local_metrics},
            "syntax_guard": {"ok": syntax_ok, "reason": syntax_reason},
            "validator_result": validator_result,
        }
        with open(sample_dir / "sample_trace.jsonl", "a", encoding="utf-8") as tf:
            tf.write(json.dumps(trace_entry, ensure_ascii=False) + "\n")

        if validator_result["status"] != "pass":
            previous_plan = planner_result
            previous_validation = validator_result
            feedback = (
                evidence_to_feedback(validator_result.get("evidence"))
                or str(validator_result.get("suggested_fix") or "validator failed")
            )
            continue

        edited_py_path = get_edited_py_target_path(spec, source_py_path, image_id)
        edited_py_path.parent.mkdir(parents=True, exist_ok=True)
        edited_py_path.write_text(edited_code, encoding="utf-8")

        run_meta: Dict[str, Any] = {"reason": "execution_skipped"}
        edited_png_path = get_edited_image_target_path(spec, source_py_path, image_id)

        if not args.dry_run_only_edit:
            run_ok, run_meta = run_edited_code_and_collect_png(
                edited_py_path=edited_py_path,
                image_id=image_id,
                output_png_path=edited_png_path,
                timeout_sec=args.timeout_sec,
            )
            if not run_ok:
                previous_plan = planner_result
                previous_validation = {
                    "status": "fail",
                    "failure_type": "execution_failed",
                    "evidence": [json.dumps(run_meta, ensure_ascii=False)],
                }
                feedback = evidence_to_feedback(previous_validation.get("evidence"))
                dump_json(sample_dir / f"round_{round_id}_execution_failure.json", run_meta)
                continue

        obj_cat = record.get("object_category") or record.get("target_element_info", {}).get("category")
        
        result = {
            "image_id": image_id,
            "original_image_path": to_relative_path(str(record.get("original_image_path") or "")),
            "original_code_path": to_relative_path(str(source_py_path)),
            "object_category": obj_cat,
            "edit_instruction": edit_instruction,
            "edited_code_path": to_relative_path(str(edited_py_path)),
            "edited_image_path": to_relative_path(str(edited_png_path)) if not args.dry_run_only_edit else "",
            "status": "pass" # Internal helper
        }
        dump_json(sample_dir / "final_result.json", result)
        return result

    return {"image_id": image_id, "status": "fail"}

def run_dataset(
    *,
    spec: DatasetSpec,
    args: argparse.Namespace,
    client: OpenAITextClient,
    outputs_root: Path,
) -> Dict[str, Any]:
    if not spec.phase1_json.exists():
        raise FileNotFoundError(f"phase1_json not found: {spec.phase1_json}")

    records = load_json(spec.phase1_json)
    if not isinstance(records, list):
        raise ValueError(f"phase1_json must be a list: {spec.phase1_json}")

    # Determine final output path and load existing results
    output_filename = args.output_name or f"phase2_{args.run_tag or now_tag()}.json"
    final_json_path = outputs_root / output_filename

    existing_results: Dict[str, Dict[str, Any]] = {}
    if final_json_path.exists():
        try:
            loaded_existing = load_json(final_json_path)
            if isinstance(loaded_existing, list):
                for r in loaded_existing:
                    if "image_id" in r:
                        existing_results[str(r["image_id"])] = r
                LOGGER.info("Resumed with %d existing results from %s", len(existing_results), final_json_path)
        except Exception as e:
            LOGGER.error("Failed to load existing output file: %s", e)

    summary: Dict[str, Any] = {
        "dataset_name": spec.dataset_name,
        "total_records": len(records),
        "processed": 0,
        "passed": 0,
        "failed": 0,
        "skipped": 0,
    }

    # Persist prompts, raw generations, validators, and execution traces so a
    # released construction run can be audited and resumed by other users.
    run_name = f"construct_{spec.dataset_name}_{args.run_tag or now_tag()}"
    samples_dir = outputs_root / "runs" / run_name / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    for idx, record in enumerate(records):
        if args.limit > 0 and summary["processed"] >= args.limit:
            break

        image_id = str(record.get("image_id") or f"idx_{idx}")

        if args.skip_existing and image_id in existing_results:
            summary["skipped"] += 1
            continue

        valid, reason = validate_phase1_record(record)
        if not valid:
            summary["skipped"] += 1
            LOGGER.warning("Skipping invalid Phase 1 record %s: %s", image_id, reason)
            continue

        summary["processed"] += 1
        LOGGER.info("[%s] processing sample %s", spec.dataset_name, image_id)

        sample_dir = samples_dir / image_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        result = run_single_sample(
            spec=spec,
            record=record,
            sample_dir=sample_dir,
            client=client,
            args=args,
        )

        if result.get("status") == "pass":
            summary["passed"] += 1
            # The output remains the Phase 2 schema; expert QA later assigns
            # the final ChartSync edit category during Phase 3.
            target_fields = [
                'image_id', 'original_image_path', 'original_code_path',
                'object_category', 'edit_instruction', 'edited_code_path', 'edited_image_path'
            ]
            final_record = {}
            for field in target_fields:
                if field in result:
                    final_record[field] = result[field]
            existing_results[image_id] = final_record
        else:
            summary["failed"] += 1
            dump_json(sample_dir / "failure.json", result)

        # Sync to JSON after every sample.
        dump_json(final_json_path, list(existing_results.values()))

    dump_json(final_json_path, list(existing_results.values()))
    LOGGER.info("Exported final JSON with %d total records to %s", len(existing_results), final_json_path)

    return summary

def main() -> None:
    args = parse_args()

    cwd = Path.cwd()
    outputs_root = resolve_path(args.outputs_root, cwd)
    setup_logging(outputs_root)

    dataset_specs = build_dataset_specs(args, cwd)

    LOGGER.info("Loaded %d dataset specs", len(dataset_specs))
    for spec in dataset_specs:
        LOGGER.info(
            "Dataset spec: name=%s phase1_json=%s py_dir=%s images_dir=%s edited_py_dir=%s edited_images_dir=%s",
            spec.dataset_name,
            spec.phase1_json,
            spec.py_dir,
            spec.images_dir,
            spec.edited_py_dir,
            spec.edited_images_dir,
        )

    client = OpenAITextClient(default_model=args.planner_model)

    all_summaries: List[Dict[str, Any]] = []
    for spec in dataset_specs:
        summary = run_dataset(spec=spec, args=args, client=client, outputs_root=outputs_root)
        all_summaries.append(summary)

    aggregate = {
        "run_at": datetime.now().isoformat(),
        "dataset_count": len(all_summaries),
        "processed": sum(x.get("processed", 0) for x in all_summaries),
        "passed": sum(x.get("passed", 0) for x in all_summaries),
        "failed": sum(x.get("failed", 0) for x in all_summaries),
        "skipped": sum(x.get("skipped", 0) for x in all_summaries),
        "datasets": all_summaries,
    }
    aggregate["pass_rate"] = (
        float(aggregate["passed"]) / float(aggregate["processed"]) if aggregate["processed"] > 0 else 0.0
    )

    dump_json(outputs_root / f"aggregate_summary_{now_tag()}.json", aggregate)

    LOGGER.info(
        "All done. processed=%s passed=%s failed=%s skipped=%s pass_rate=%.4f",
        aggregate["processed"],
        aggregate["passed"],
        aggregate["failed"],
        aggregate["skipped"],
        aggregate["pass_rate"],
    )

if __name__ == "__main__":
    main()
