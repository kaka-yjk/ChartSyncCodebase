"""Prompt builders for dataset construction pipeline.

This module intentionally contains prompt text only.
Runtime orchestration and file I/O should stay in phase2_code_edit.py.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional


def build_code_planner_prompt(
    *,
    old_value: str,
    new_value: str,
    instruction: str,
    key: str,
    source_code: str,
    current_round: int,
    max_rounds: int,
    previous_plan: Optional[Dict[str, Any]] = None,
    previous_validation: Optional[Dict[str, Any]] = None,
    feedback: Optional[str] = None,
) -> str:
    """Build planner prompt for code-only cascade-aware edit planning."""
    prompt = f"""
You are a senior Python code editing planner for chart dataset construction.

[Goal]
Edit the given Python plotting code so that the edit instruction is realized in code.
Use minimal necessary edits, but include all causally related updates required to keep chart semantics consistent.

[Task Metadata]
- round: {current_round}/{max_rounds}
- key: {key}
- old_value: {old_value}
- new_value: {new_value}
- instruction: {instruction}

[Chart Families]
- bar
- box
- errorbar
- errorpoint
- graph
- multidiff
- pie
- radar
- tree
- PIP

[Target Categories]
- chart_title
- subplot_title
- axis_title
- tick_label
- legend_label
- data_label
- node_label
- edge_label

[Hard Constraints]
1. First identify the PRIMARY target required by the instruction.
2. Then build a REQUIRED PROPAGATION SET: all code locations that must be updated to preserve semantic consistency.
3. Keep edits minimal, but do not leave causal inconsistencies unresolved.
4. Do not refactor unrelated code.
5. Preserve executable Python syntax.

[Propagation Workflow]
1. Locate the primary target.
2. Find all same-entity/same-source references that must stay consistent.
3. Apply only required propagation edits.
4. Re-check value relationships and chart geometry consistency.

[Cascade Detection Rules: Target Category]
- chart_title/subplot_title: if shared title text or shared title variable is reused across subplots, update all same-source occurrences.
- axis_title: if x/y or multi-panel plots share same title variable/text convention, propagate to all same-source axis titles.
- tick_label: if x and y axes use symmetric or mirrored tick labels, or shared tick arrays/formatters, propagate across linked axes.
- legend_label: when legend item text changes, also update in-plot text/annotations/labels that refer to the same entity.
- data_label: update both displayed label text and underlying data values/arrays needed to realize the label change.
- node_label/edge_label: keep graph labels consistent with node/edge data structures and any edge weight text.

[Cascade Detection Rules: Chart Family]
- bar: keep label text, bar value arrays, grouping order, and legend mapping aligned.
- box: keep category labels aligned with grouped data and positions/order.
- errorbar/errorpoint: keep central values, error ranges, and displayed labels consistent.
- graph: keep edge/node labels consistent with graph data and weight annotations.
- pie: when one slice data_label/percentage is changed, satisfy instruction and appropriately scale one or more other slices so totals remain coherent (usually near 100% for percentages).
- radar: keep category labels, value arrays, and polygon geometry consistent.
- tree: keep hierarchical labels, proportions/areas, and parent-child totals consistent.
- multidiff/PIP: keep main panel and linked inset/secondary panel values, labels, and linked annotations consistent.

[Output JSON Schema]
Return ONLY raw JSON with these fields:
{{
    "thought": "why this edit is chosen",
    "edited_code": "the full edited Python code as a JSON string"
}}

[Critical Output Rules]
1. "edited_code" MUST be the complete final Python code after editing (not a diff, not a snippet).
2. "edited_code" MUST be a valid JSON string with proper escaping for newlines and quotes.
3. Do NOT output markdown code fences.
4. Do NOT wrap code in triple quotes.

[Source Code]
{source_code}
""".strip()

    if previous_plan is not None:
        prompt += (
            "\n\n[Previous Failed Plan]\n"
            f"{json.dumps(previous_plan, ensure_ascii=False, indent=2)}"
        )

    if previous_validation is not None:
        prompt += (
            "\n\n[Previous Validation Result]\n"
            f"{json.dumps(previous_validation, ensure_ascii=False, indent=2)}"
        )

    if feedback:
        prompt += f"\n\n[Feedback]\n{feedback}"

    prompt += "\n\nReturn JSON only. No markdown."
    return prompt


def build_code_validator_prompt(
    *,
    old_value: str,
    new_value: str,
    instruction: str,
    source_code: str,
    edited_code: str,
    planner_result: Dict[str, Any],
    current_round: int,
    max_rounds: int,
) -> str:
    """Build validator prompt for instruction fidelity and logic consistency checks."""
    return f"""
You are a strict code-edit validator for chart dataset construction.

[Goal]
Evaluate whether the code edit is valid for the instruction and logically consistent.
This is code-only validation. Do not require OCR/layout checks.

[Task Metadata]
- round: {current_round}/{max_rounds}
- old_value: {old_value}
- new_value: {new_value}
- instruction: {instruction}

[Planner Output]
{json.dumps({"edited_code": planner_result.get("edited_code", "")}, ensure_ascii=False, indent=2)}

[Checks]
1. Instruction alignment: edit matches the requested semantic target.
2. Propagation-scope discipline: edits can span multiple locations, but only required propagation locations should be changed (no unrelated broad edits).
3. Old->new realization: replacement is actually reflected in code semantics, not only literal text.
4. Semantic propagation consistency for target categories (chart_title/subplot_title/axis_title/tick_label/legend_label/data_label/node_label/edge_label).
5. Numeric and structural consistency:
    - sum/total/percentage relationships remain coherent,
    - chart geometry-driving data is synchronized with updated labels,
    - linked panels (multidiff/PIP) remain mutually consistent.
6. Python safety: code appears syntactically valid and runnable.
7. Logic consistency: no obvious internal contradiction after all propagated edits.

[Evidence Guidance]
When failing, provide concrete evidence snippets such as:
- before/after sum or percentage relationships,
- mismatches between label text and value arrays,
- missing propagation locations for shared axis titles, ticks, or legends.

[Failure Types]
- instruction_mismatch
- target_not_modified
- over_edit
- syntax_risk
- logic_inconsistency
- other

[Output JSON Schema]
Return ONLY raw JSON:
{{
  "status": "pass" or "fail",
  "failure_type": "instruction_mismatch|target_not_modified|over_edit|syntax_risk|logic_inconsistency|other|none",
    "evidence": ["evidence A", "evidence B"],
  "checks": {{
    "instruction_alignment": true or false,
    "single_location_edit": true or false,
    "old_to_new_realized": true or false,
    "python_syntax_likely_valid": true or false,
    "logic_consistency": true or false
  }},
  "suggested_fix": "specific suggestion for next round"
}}

Interpretation note:
- In the schema, `single_location_edit` means propagation-scope discipline.
- Set it to true when edits are limited to the required propagation set (even if multiple code locations are edited).

[Source Code Before]
{source_code}

[Edited Code Candidate]
{edited_code}
""".strip()


def build_json_repair_prompt(
    *,
    raw_text: str,
    schema: Dict[str, Any],
    role_name: str,
) -> str:
    """Build a strict JSON repair prompt for malformed LLM outputs."""
    return f"""
You are a JSON repair assistant.
Convert the malformed {role_name} output into strict JSON.

Requirements:
1. Output JSON only.
2. No markdown code fence.
3. Fill missing fields based on schema with reasonable defaults.

Schema:
{json.dumps(schema, ensure_ascii=False, indent=2)}

Malformed output:
{raw_text}
""".strip()


def build_final_judge_prompt(
    *,
    image_id: str,
    instruction: str,
    old_value: str,
    new_value: str,
    candidate_summaries_json: str,
) -> str:
    """Optional final judge prompt when all rounds fail.

    Kept for extensibility. Current pipeline may choose to skip this stage.
    """
    return f"""
You are the final judge for code edit candidates.
Pick the best candidate that most faithfully satisfies the instruction.

Task:
- image_id: {image_id}
- instruction: {instruction}
- old_value: {old_value}
- new_value: {new_value}

Candidates:
{candidate_summaries_json}

Return JSON only:
{{
  "thought": "short reasoning",
  "selected_round": 1,
  "task_result": "pass" or "fail"
}}
""".strip()
