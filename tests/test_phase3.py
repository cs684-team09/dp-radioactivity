"""Offline Phase 3 evidence, reuse, aggregation, and publication checks."""
import copy
import csv
import fcntl
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments import canonical_hash
import hf_data


HAS_ML = all(importlib.util.find_spec(p) for p in ("torch", "transformers", "peft", "scipy", "opacus", "tokenizers"))


def answer(qid, ids):
    return {"question_id": qid, "question": f"Question {qid}", "token_ids": ids,
            "answer": "a complete answer", "num_answer_tokens": len(ids), "finished_with_eos": True}


@unittest.skipUnless(HAS_ML, "ML dependencies unavailable")
class EvidenceTests(unittest.TestCase):
    def test_exact_counts_repeats_filtering_and_full_answer_cost(self):
        from detect import budget_curves
        from watermarks import create_watermark
        wm = create_watermark({"algorithm": "kgw", "parameters": {"key": 7, "gamma": .25, "delta": 2}}, 32)
        rows = [answer(0, [9]), answer(1, [1, 2, 1, 2, 3]), answer(2, [2, 3, 4])]
        curves = budget_curves(rows, wm, [1, 2, 3, 4, 5], min_tokens=1)
        self.assertEqual([r["eligible_events"] for r in curves], [1, 2, 3, 4, 4])
        self.assertEqual([r["raw_tokens_consumed"] for r in curves], [3, 4, 6, 9, 9])
        self.assertEqual([r["raw_tokens_collected"] for r in curves], [6, 6, 6, 9, 9])
        self.assertEqual([r["partial_last_answer"] for r in curves], [True, True, False, False, False])
        self.assertEqual(curves[2]["answers_fully_consumed"], 2)
        self.assertEqual(curves[0]["answers_filtered"], 1)
        self.assertEqual(curves[-1]["status"], "insufficient_evidence")
        self.assertIsNone(curves[-1]["detected"])
        expected = sum(bool(wm.green.mask(a)[b]) for a, b in {(1, 2), (2, 1), (2, 3), (3, 4)})
        self.assertEqual(curves[-1]["n_green"], expected)
        self.assertNotIn((9, 1), set().union(*(set(wm.events(r["token_ids"])) for r in rows)))

    def test_keys_orderings_and_diagnostics_are_deterministic(self):
        from detect import detection_report
        from evaluate import answer_diagnostics, capability_evaluation
        rows = [answer(2, [2, 3, 4]), answer(1, [1, 2, 3, 2, 3])]
        original = copy.deepcopy(rows)
        spec = {"algorithm": "kgw", "parameters": {"key": 7, "gamma": .25, "delta": 2}}
        options = dict(budgets=[1, 3, 100], min_tokens=1, wrong_keys=[8], order_seeds=[0, 1, 2])
        a = detection_report(rows, spec, 32, **options)
        self.assertEqual(a, detection_report(list(reversed(rows)), spec, 32, **options))
        self.assertEqual(rows, original)
        self.assertEqual([k["key_role"] for k in a["keys"]], ["correct", "wrong"])
        self.assertEqual(answer_diagnostics(rows)["raw_generated_tokens"], 8)
        self.assertEqual(capability_evaluation()["status"], "unconfigured")
        with self.assertRaisesRegex(ValueError, "wrong keys"):
            detection_report(rows, spec, 32, wrong_keys=[7])
        self.assertIn("correlated", a["uncertainty"])


@unittest.skipUnless(HAS_ML, "ML dependencies unavailable")
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_phase2
        import evaluate
        from student.train import main as train
        test_phase2.TrainingTests.setUpClass.__func__(cls)
        cls.evaluation.write_text("".join(json.dumps({"question_id": 200 + i,
            "question": f"Evaluation question {200 + i}"}) + "\n" for i in range(4)))
        fixture = SimpleNamespace(data_dir=cls.data_dir, model_dir=cls.model_dir, val=cls.val, evaluation=cls.evaluation)
        cls.run_dir = cls.root / "trained"
        train(test_phase2.TrainingTests.arguments(fixture, cls.run_dir))
        cls.eval_args = ["--train-run", str(cls.run_dir), "--snapshots", "epoch-0.5", "final", "--n-prompts", "3",
                         "--max-new-tokens", "8", "--batch-size", "2", "--min-tokens", "1",
                         "--min-answer-tokens", "0", "--budgets", "1", "3", "1000", "--order-seeds", "0", "1"]
        cls.summaries = evaluate.main(cls.eval_args)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_base_final_snapshot_nll_and_scientific_gate(self):
        self.assertEqual([s["checkpoint"]["label"] for s in self.summaries], ["base", "epoch-0.5", "final"])
        for summary in self.summaries:
            self.assertTrue(summary["utility"]["clean_reference_nll"] > 0)
            self.assertEqual(summary["utility"]["diagnostics"]["n_answers"], 3)
            self.assertEqual(summary["scientific_utility_gate"], "unconfigured")
            self.assertEqual(summary["evidence"]["keys"][0]["curves"][-1]["status"], "insufficient_evidence")
        self.assertEqual(self.summaries[-1]["utility"]["nll_origin"], "snapshot")
        self.assertIsNone(self.summaries[0]["training_seed"])

    def test_extension_resume_and_identity_guard(self):
        from student import generate
        output = self.root / "extension"
        flags = ["--train-run", str(self.run_dir), "--out-dir", str(output), "--max-new-tokens", "8",
                 "--batch-size", "2"]
        generate.main(flags + ["--n-prompts", "1"])
        original = (output / "generations.jsonl").read_bytes()
        with (output / "generations.jsonl").open("ab") as f:
            f.write(b'{"torn":')
        generate.main(flags + ["--n-prompts", "3"])
        self.assertTrue((output / "generations.jsonl").read_bytes().startswith(original))
        _, resumed = hf_data.complete_generations(output)
        other = self.root / "uninterrupted"
        flags[3] = str(other)
        generate.main(flags + ["--n-prompts", "3"])
        self.assertEqual(resumed, hf_data.complete_generations(other)[1])
        with patch.object(generate, "load_target_model", side_effect=AssertionError("must reuse")):
            generate.main(flags + ["--n-prompts", "3"])
        with self.assertRaisesRegex(ValueError, "identity differs"):
            generate.main(flags + ["--n-prompts", "3", "--temperature", "0.9"])

    def test_new_budget_and_controls_reuse_generations_and_nll(self):
        import evaluate
        from student import generate
        base = self.summaries[0]["generation_dir"]
        final = Path(self.summaries[-1]["generation_dir"]) / "generations.jsonl"
        original = final.read_bytes()
        with patch.object(generate, "load_target_model", side_effect=AssertionError("must reuse")):
            summaries = evaluate.main(self.eval_args + ["--skip-generation", "--budgets", "1", "2", "1000",
                                                        "--clean-control", base, base])
        self.assertEqual(final.read_bytes(), original)
        self.assertEqual(len(summaries[-1]["clean_controls"]), 1)
        self.assertEqual(summaries[-1]["empirical_false_positives"][0]["n_control_collections"], 1)
        self.assertEqual(summaries[0]["utility"]["nll_origin"], "previous_evaluation")
        wrong = copy.deepcopy(hf_data.complete_generations(base)[0])
        wrong["target"]["model_role"] = "watermarked_or_mixed"
        with self.assertRaisesRegex(ValueError, "control is not"):
            evaluate.compatible_control(wrong, wrong)
        clean = copy.deepcopy(wrong)
        clean["target"]["model_role"] = "clean"
        evaluate.compatible_control(wrong, clean)
        clean["generation_input"]["sampling"]["seed"] += 1
        with self.assertRaisesRegex(ValueError, "same prompt"):
            evaluate.compatible_control(wrong, clean)

    def test_corrupt_checkpoint_and_completion_refused(self):
        from student import generate
        with tempfile.TemporaryDirectory() as directory:
            import shutil
            folder = Path(directory) / "adapter"
            shutil.copytree(self.run_dir / "adapter", folder)
            with (folder / "adapter_model.safetensors").open("ab") as f:
                f.write(b"corruption")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                hf_data.verify_adapter(folder)
            gen = Path(directory) / "gen"
            shutil.copytree(self.summaries[-1]["generation_dir"], gen)
            with (gen / "generations.jsonl").open("ab") as f:
                f.write(b" ")
            with self.assertRaises(ValueError):
                hf_data.complete_generations(gen)
            import upload
            copied = Path(directory) / "copied"
            shutil.copytree(self.run_dir, copied)
            index = json.loads((copied / "evaluation_index.json").read_text())
            index["evaluations"][0]["generation_dir"] = str(gen)
            (copied / "evaluation_index.json").write_text(json.dumps(index))
            with self.assertRaises(ValueError):
                upload.upload_plan(copied, "team/test")
        with self.assertRaises(ValueError):
            generate.target_info(self.run_dir, "../bad")

    def test_aggregate_csv_and_missing_run(self):
        import aggregate
        import evaluate
        import test_phase2
        from student.train import main as train
        second = self.root / "seed1"
        fixture = SimpleNamespace(data_dir=self.data_dir, model_dir=self.model_dir, val=self.val, evaluation=self.evaluation)
        train(test_phase2.TrainingTests.arguments(fixture, second, extra=["--seed", "1"]))
        flags = self.eval_args.copy()
        flags[1] = str(second)
        evaluate.main(flags)
        output = self.root / "summary.csv"
        missing = self.root / "missing-evaluation"
        missing.mkdir(exist_ok=True)
        (missing / "config.json").write_bytes((self.run_dir / "config.json").read_bytes())
        rows = aggregate.main([str(self.run_dir), str(second), str(missing), "--out", str(output)])
        self.assertTrue(any(r["status"] == "missing_evaluation" for r in rows))
        self.assertTrue(any(r["model_role"] == "base" for r in rows if "model_role" in r))
        self.assertFalse(any(r["record_type"] == "training_seed_summary" and r["model_role"] == "base" for r in rows))
        self.assertTrue(any(r.get("n_training_seeds") == 2 for r in rows))
        base_rows = [r for r in rows if r.get("model_role") == "base"]
        self.assertEqual(len(base_rows), 6)  # 2 keys x 3 budgets, reused across both trained models.
        with output.open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), len(rows))

    def test_upload_allowlist_mocked_private_receipt_and_idempotency(self):
        import upload
        (self.run_dir / "adapter" / "optimizer.pt").write_bytes(b"must never upload")
        (self.run_dir / "adapter" / "unfinished.tmp").write_bytes(b"must never upload")
        with patch.object(upload, "HfApi", side_effect=AssertionError("dry run network")):
            files = upload.main([str(self.run_dir), "--repo", "team/test", "--dry-run"])
        self.assertIn("adapter/metadata.json", files)
        self.assertIn("snapshots/epoch-0.5/adapter_model.safetensors", files)
        self.assertTrue(any(p.endswith("/summary.json") for p in files))
        self.assertIn("training_metrics.jsonl", files)
        self.assertFalse(any("ckpt" in p or "optimizer" in p or ".lock" in p or p.endswith(".tmp") for p in files))
        published = json.loads(files["evaluation_index.json"])
        self.assertTrue(all(not Path(e["generation_dir"]).is_absolute() for e in published["evaluations"]))
        with patch.object(upload, "HfApi") as factory:
            api = factory.return_value
            api.repo_info.return_value = SimpleNamespace(private=True, sha="before")
            api.create_commit.return_value = SimpleNamespace(oid="committed", commit_url="https://example.test/commit")
            receipt = upload.main([str(self.run_dir), "--repo", "team/test"])
            self.assertEqual(receipt["commit_oid"], "committed")
            self.assertTrue(api.create_repo.call_args.kwargs["private"])
            api.repo_info.return_value.sha = "committed"
            upload.main([str(self.run_dir), "--repo", "team/test"])
            self.assertEqual(api.create_commit.call_count, 1)
            api.repo_info.return_value.private = False
            with self.assertRaisesRegex(ValueError, "public"):
                upload.main([str(self.run_dir), "--repo", "team/test"])
        with (self.run_dir / ".evaluation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(ValueError, "writer is active"):
                upload.main([str(self.run_dir), "--repo", "team/test", "--dry-run"])


class SeedAggregationTests(unittest.TestCase):
    def test_missing_directory_is_reported_in_csv(self):
        import aggregate
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rows = aggregate.main([str(path / "missing"), "--out", str(path / "summary.csv")])
            self.assertEqual(rows[0]["status"], "missing_input")

    def test_seed_sd_deduplication_and_duplicate_seed_error(self):
        import aggregate
        row = {"record_type": "individual", "status": "complete", "checkpoint_hash": "a", "generation_hash": "g",
               "group_hash": "same", "_collection_sha": "answers", "model_role": "watermarked_or_mixed",
               "training_seed": 1, "mode": "dp", "checkpoint": "final", "key_role": "correct", "key": 7,
               "budget": 1000, "threshold": 4, "detected": False, "z": 1, "clean_reference_nll": 2,
               "actual_epsilon": 3, "raw_tokens_collected": 4000, "truncation_rate": 0, "repetition_rate": 0}
        second = {**row, "checkpoint_hash": "b", "generation_hash": "h", "training_seed": 2, "z": 3}
        results = aggregate.summarize([row, copy.deepcopy(row), second])
        summary = next(r for r in results if r["record_type"] == "training_seed_summary")
        self.assertEqual(summary["n_training_seeds"], 2)
        self.assertEqual(summary["z_mean"], 2)
        self.assertAlmostEqual(summary["z_sd"], math.sqrt(2))
        self.assertEqual(len([r for r in results if r["record_type"] == "individual"]), 2)
        results = aggregate.summarize([row, {**second, "training_seed": 1}])
        self.assertTrue(any(r["status"] == "duplicate_training_seed" for r in results))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            aggregate.summarize([row, {**row, "_collection_sha": "different"}])


if __name__ == "__main__":
    unittest.main()
