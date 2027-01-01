"""Offline tests of the OCR, cache, judge and completeness contracts."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import evaluate_chartsync_metrics as metrics
import extract_gt_full_ocr as extract
from ocr_utils import OCRFailure, lookup_gt_ocr_cache, parse_ocr_response


VALID = '{"items":[{"text":"New","bbox":[1,2,40,50]}]}'
EMPTY = '{"items":[]}'
JUDGMENT = {
    "Textual_Edit_Success": {"score": 1},
    "Background_Fidelity": {"score": 1},
    "Visuo_Logical_Consistency": {"score": 0.5},
}


class OCRTests(unittest.TestCase):
    def test_bad_responses_are_not_transcriptions(self):
        for raw in (None, "", "not JSON", "{}", '{"items":null}', '{"items":[{}]}',
                    '{"error":"busy"}', '{"error":"busy","items":[]}', '{"items":[{"text":false}]}',
                    '{"items":[{"text":NaN}]}', '{"items":[{"text":1e1000}]}',
                    '{"items":[{"text":"a"},{"text":"b","bbox":[1,2,1,2]}]}'):
            with self.subTest(raw=raw), self.assertRaises(OCRFailure):
                parse_ocr_response(raw)

    def test_empty_prediction_not_empty_gt(self):
        self.assertEqual(parse_ocr_response(EMPTY)["joined_text"], "")
        with self.assertRaises(OCRFailure):
            parse_ocr_response(EMPTY, ground_truth=True)
        with self.assertRaises(OCRFailure):
            metrics.compute_ocr_f1("", "")
        self.assertEqual(metrics.compute_ocr_f1("label", "")["f1"], 0)

    def test_sorting_normalization_and_zero(self):
        raw = '{"items":[{"text":"A","bbox":[9,5,10,9]},{"text":0,"bbox":[1,5,4,9]}]}'
        entry = parse_ocr_response("```json\n" + raw + "\n```")
        self.assertEqual(entry["joined_text"], "0\nA")
        self.assertEqual(metrics.compute_ocr_f1(entry["joined_text"], " 0 a")["f1"], 1)

    def test_cache_rejects_corruption_and_mismatched_settings(self):
        gt = Path("edited_images/sample.png")
        valid = parse_ocr_response(VALID)
        for key in ("sample", str(gt.resolve()), "old/edited_images/sample.png"):
            self.assertEqual(lookup_gt_ocr_cache({key: valid}, "sample", gt), valid)
        for bad in (parse_ocr_response(EMPTY), {**valid, "joined_text": "wrong"},
                    {**valid, "ocr_model": "other"}, {**valid, "ocr_temperature": 1}):
            self.assertIsNone(lookup_gt_ocr_cache({"sample": bad}, "sample", gt))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dataset = self.root / "tasks.json"
        self.output = self.root / "results.json"
        self.cache = self.root / "cache.json"
        self.task = dict(
            image_id="bar_1", object_category="data_label", instruction="Change 5 to 6",
            original_image_path=str(self.root / "original.png"), original_code_path="source.py",
            edited_image_path=str(self.root / "gt.png"), edited_code_path="gt.py",
            edit_category="single_text_geometry_coupled",
        )
        self.dataset.write_text(json.dumps([self.task]), encoding="utf-8")
        for name in ("original", "gt", "bar_1"):
            Image.new("RGB", (12, 12), "white").save(self.root / (name + ".png"))

    def evaluate(self, responses, *args):
        argv = ["evaluate", "--eval_dataset", str(self.dataset), "--output_file", str(self.output),
                "--gt_anchors_cache", str(self.root / "unused"), "--gt_ocr_cache", str(self.cache),
                "--pred_images_dir", str(self.root), *args]
        self.ocr = Mock()
        self.ocr.chat_multimodal.side_effect = responses
        self.judge = Mock()
        self.judge.extract_json.return_value = JUDGMENT
        with patch.object(sys, "argv", argv), patch.object(
            metrics, "_build_vlm_client", side_effect=[self.ocr, self.judge]
        ) as build:
            self.build = build
            metrics.main()
        return self.output_data()

    def output_data(self):
        return json.loads(self.output.read_text(encoding="utf-8"))

    def test_paper_defaults_and_success(self):
        result = self.evaluate([VALID, VALID], "--require_complete")
        self.assertEqual([c.args for c in self.build.call_args_list],
                         [("gpt-5.4", 0.0), ("gemini-3.1-pro-preview", 0.1)])
        self.assertEqual(result["summary"]["Full Dataset"]["Overall"], 90)
        self.assertEqual(result["run_config"]["judge_model"], "gemini-3.1-pro-preview")
        self.assertIsInstance(metrics._build_vlm_client("gemini-3.1-pro-preview", 0.1),
                              metrics.GeminiVLMClient)

    def test_invalid_ocr_on_either_side_excludes_sample(self):
        for responses, role in ((["bad"], "ground_truth"), ([EMPTY], "ground_truth"),
                                ([VALID, "bad"], "prediction"), ([VALID, TimeoutError()], "prediction")):
            with self.subTest(role=role), self.assertRaisesRegex(SystemExit, "Incomplete"):
                self.evaluate(responses, "--require_complete")
            self.judge.call_vlm_multi_images_raw.assert_not_called()
            data = self.output_data()
            self.assertEqual(data["records"][0]["details"]["role"], role)
            self.assertEqual(data["summary"]["Coverage"]["Invalid OCR Responses"], 1)
            self.assertIsNone(data["summary"]["Full Dataset"]["OCR F1"])
            self.assertIsNone(data["summary"]["Full Dataset"]["Overall"])

    def test_malformed_cache_is_regenerated_and_blank_prediction_scores_zero(self):
        self.cache.write_text(json.dumps({"bar_1": parse_ocr_response(EMPTY)}), encoding="utf-8")
        data = self.evaluate([VALID, EMPTY])
        self.assertEqual(self.ocr.chat_multimodal.call_count, 2)
        self.assertEqual(data["records"][0]["metrics"]["OCR F1"], 0)
        self.assertEqual(data["summary"]["Coverage"]["Blank Predictions (OCR)"], 1)

    def test_ocr_failure_does_not_inflate_overall(self):
        self.dataset.write_text(json.dumps([self.task, {**self.task, "image_id": "bar_2"}]))
        Image.new("RGB", (12, 12), "white").save(self.root / "bar_2.png")
        data = self.evaluate([VALID, VALID, "bad"])
        self.assertEqual(data["summary"]["Coverage"]["Scored Samples"], 1)
        self.assertEqual(data["records"][1]["reason"], "invalid_ocr_response")
        self.assertIsNone(data["summary"]["Full Dataset"]["Overall"])

    def test_resume_retries_failed_records_but_never_mixes_judges(self):
        self.evaluate([VALID, "bad"])
        self.evaluate([VALID, VALID], "--skip_existing", "--require_complete")
        self.evaluate([], "--skip_existing")
        self.ocr.chat_multimodal.assert_not_called()
        previous = self.output.read_bytes()
        with self.assertRaisesRegex(SystemExit, "run_config"):
            self.evaluate([], "--skip_existing", "--judge_model", "gpt-5.4")
        self.assertEqual(self.output.read_bytes(), previous)
        self.output.write_text('{"records":[]}', encoding="utf-8")
        with self.assertRaisesRegex(SystemExit, "run_config"):
            self.evaluate([], "--skip_existing")

    def test_explicit_judge_override(self):
        result = self.evaluate([VALID, VALID], "--judge_model", "gpt-5.4", "--judge_temperature", "0.2")
        self.assertEqual(result["run_config"]["judge_model"], "gpt-5.4")
        self.assertEqual(result["run_config"]["judge_temperature"], 0.2)

    def test_gt_extraction_never_caches_a_parse_failure(self):
        argv = ["extract", "--benchmark", str(self.dataset), "--output", str(self.cache)]
        with patch.object(sys, "argv", argv), patch.object(
            extract.GPT54VLMClient, "chat_multimodal", side_effect=["bad", VALID]
        ) as chat:
            with self.assertRaisesRegex(SystemExit, "unavailable"):
                extract.main()
            self.assertFalse(self.cache.exists())
            extract.main()
            extract.main()
            self.assertEqual(chat.call_count, 2)
            self.assertEqual(json.loads(self.cache.read_text())["bar_1"]["joined_text"], "New")

    def test_gt_timeout_preserves_other_entries_and_allows_retry(self):
        self.dataset.write_text(json.dumps([self.task, {**self.task, "image_id": "bar_2"}]))
        argv = ["extract", "--benchmark", str(self.dataset), "--output", str(self.cache)]
        with patch.object(sys, "argv", argv), patch.object(
            extract.GPT54VLMClient, "chat_multimodal", side_effect=[TimeoutError(), VALID, VALID]
        ) as chat:
            with self.assertRaisesRegex(SystemExit, "1 GT OCR"):
                extract.main()
            self.assertEqual(set(json.loads(self.cache.read_text())), {"bar_2"})
            extract.main()
            self.assertEqual(set(json.loads(self.cache.read_text())), {"bar_1", "bar_2"})
            self.assertEqual(chat.call_count, 3)
