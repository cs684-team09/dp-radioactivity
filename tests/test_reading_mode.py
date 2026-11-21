"""Regression tests for the paper's context exclusion and separate result identity."""
import importlib.util
import json
from pathlib import Path
import unittest

from aggregate import summarize
from experiments import expand_recipe
from reading_mode import prediction_pairs, score_pairs
from unittest.mock import patch
from types import SimpleNamespace


class ReadingModeTests(unittest.TestCase):
    def test_scores_predictions_only_at_first_seen_answer_windows(self):
        # 7 was already in the prompt. The second 4 is discarded even
        # though the model predicts a different continuation that time.
        ids = [7, 4, 7, 4, 8, 9]
        top1 = [0, 2, 3, 6, 1, 0]
        self.assertEqual(list(prediction_pairs(ids, top1, 1)), [(4, 2), (8, 1)])

    def test_recipe_option_preserves_existing_training_and_generation_identity(self):
        path = Path("experiments/specs/core4.json")
        spec = json.loads(path.read_text())
        both = expand_recipe(spec, base_dir=path.parent)
        self.assertEqual(both[0]["reading_prompts"], 500)
        spec.pop("reading_prompts")
        original = expand_recipe(spec, base_dir=path.parent)
        for left, right in zip(original, both, strict=True):
            self.assertEqual(left, {k: v for k, v in right.items() if k != "reading_prompts"})

    def test_aggregation_deduplicates_shared_base_report(self):
        row = {"record_type": "reading_mode", "analysis_hash": "base", "key_role": "correct",
               "key": 7, "budget": None, "run_dir": "student-a"}
        self.assertEqual(summarize([row, {**row, "run_dir": "student-b"}]), [row])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires SciPy")
    def test_inclusive_binomial_tail_and_incomplete_budget(self):
        green = SimpleNamespace(mask=lambda _: [False, True, False, False])
        wm = {"algorithm": "kgw", "parameters": {"key": 7, "gamma": .25, "delta": 2}}
        with patch("reading_mode.create_watermark", return_value=SimpleNamespace(green=green)):
            correct, _ = score_pairs([(0, 1), (1, 0)], wm, 4, [1, 3], [42])
        self.assertAlmostEqual(correct["full_pool"]["p"], 1 - .75 ** 2)
        self.assertAlmostEqual(correct["curves"][0]["p"], .25)
        self.assertEqual(correct["curves"][1]["status"], "insufficient_evidence")
        self.assertIsNone(correct["curves"][1]["detected"])
