"""Scientific invariants for Phase 1. No model weights or network required."""
import argparse
import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
import experiments
import hf_data
import watermarks


ROOT = Path(__file__).resolve().parents[1]
# Synthetic commit IDs are fixtures only. No fixture contacts an HF repository.
SHA = "a" * 40


def recipe(ready=False):
    spec = json.loads((ROOT / "tests/fixtures/specs/core.json").read_text())
    spec["output_repo"] = None  # Scientific identity tests choose publication separately.
    if ready:
        def pin(value):
            if isinstance(value, dict):
                return {k: SHA if k == "revision" else pin(v) for k, v in value.items()}
            return [pin(x) for x in value] if isinstance(value, list) else value
        spec = pin(spec)
    return spec


class ExperimentTests(unittest.TestCase):
    def test_dynamic_matrix_and_selection(self):
        spec = recipe()
        runs = experiments.expand_recipe(spec)
        self.assertEqual(len(runs), 24)
        self.assertEqual(sum(r["training"]["seed"] == 0 for r in runs), 8)
        self.assertEqual(len({r["run_id"] for r in runs}), 24)
        self.assertEqual(runs, experiments.expand_recipe(spec))
        spec["training"].append({"mode": "dp", "epsilon": 4})
        self.assertEqual(len(experiments.expand_recipe(spec)), 30)
        spec["seeds"] = [0]
        self.assertEqual(len(experiments.expand_recipe(spec)), 10)

    def test_identity_boundaries(self):
        baseline = experiments.expand_recipe(recipe())
        for key, value in [("detection", {"budgets": [1000, 100000]}),
                           ("snapshot_epochs", [0.5]), ("output_repo_prefix", "team/other")]:
            spec = recipe()
            spec[key] = value
            changed = experiments.expand_recipe(spec)
            self.assertEqual([r["training_hash"] for r in baseline], [r["training_hash"] for r in changed])
            self.assertEqual([r["generation_hash"] for r in baseline], [r["generation_hash"] for r in changed])
        spec = recipe()
        spec["detection"]["budgets"].append(100000)
        self.assertNotEqual(baseline[0]["detection_hash"], experiments.expand_recipe(spec)[0]["detection_hash"])
        spec = recipe()
        spec["generation"]["temperature"] = 0.8
        changed = experiments.expand_recipe(spec)
        self.assertEqual(baseline[0]["training_hash"], changed[0]["training_hash"])
        self.assertNotEqual(baseline[0]["generation_hash"], changed[0]["generation_hash"])

    def test_scientific_changes_affect_training(self):
        spec = recipe(ready=True)
        first = experiments.expand_recipe(spec)[0]
        for mutation in (lambda s: s["student"].update(revision="b" * 40),
                         lambda s: s["datasets"][0]["data"].update(revision="b" * 40),
                         lambda s: s["training_defaults"].update(lr=0.001),
                         lambda s: s["training_defaults"].update(lora_r=8)):
            changed = copy.deepcopy(spec)
            mutation(changed)
            self.assertNotEqual(first["training_hash"], experiments.expand_recipe(changed)[0]["training_hash"])
        spec["training"][3]["epsilon"] = 0.5
        self.assertNotEqual(first["training_hash"], experiments.expand_recipe(spec)[0]["training_hash"])

    def test_duplicate_configs_and_unknown_fields_rejected(self):
        spec = recipe()
        spec["training"].append({"mode": "standard"})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            experiments.expand_recipe(spec)
        spec = recipe()
        spec["training_defaults"] = {"epohs": 10}
        with self.assertRaisesRegex(ValueError, "training_defaults"):
            experiments.expand_recipe(spec)
        for value in [0, -1, True, float("nan")]:
            spec = recipe()
            spec["training"][1]["epsilon"] = value
            with self.assertRaises(ValueError):
                experiments.expand_recipe(spec)

    def test_example_recipes_and_cross_recipe_reuse(self):
        core = experiments.expand_recipe(recipe())
        mechanisms = experiments.expand_recipe(json.loads((ROOT / "tests/fixtures/specs/mechanisms.json").read_text()))
        mixtures = experiments.expand_recipe(json.loads((ROOT / "tests/fixtures/specs/mixtures.json").read_text()))
        self.assertEqual(len(mechanisms), 12)
        self.assertEqual(len(mixtures), 24)
        endpoint = next(r for r in mechanisms if r["label"] == "kgw-d2__dp-eps3__seed0")
        original = next(r for r in core if r["label"] == endpoint["label"])
        self.assertEqual(endpoint["run_id"], original["run_id"])

    def test_placeholder_gate_and_cli(self):
        with self.assertRaisesRegex(ValueError, "full 40-character"):
            experiments.expand_recipe(recipe(), ready=True)
        experiments.expand_recipe(recipe(ready=True), ready=True)
        result = subprocess.run([sys.executable, str(ROOT / "experiments.py"), "expand",
                                 str(ROOT / "tests/fixtures/specs/core.json"), "--seed", "0"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("8 training runs", result.stdout)
        result = subprocess.run([sys.executable, str(ROOT / "experiments.py"), "expand",
                                 str(ROOT / "tests/fixtures/specs/core.json"), "--validate-inputs"],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("full 40-character", result.stderr)

    def test_saved_identity_collision_and_detector_extension(self):
        spec = recipe(ready=True)
        runs = experiments.expand_recipe(spec, ready=True)
        with tempfile.TemporaryDirectory() as directory:
            experiments.write_manifests(runs, directory, code={"git_commit": "first"})
            path = Path(directory) / runs[0]["run_id"] / "training.json"
            saved = path.read_bytes()
            experiments.write_manifests(runs, directory, code={"git_commit": "second"})
            self.assertEqual(saved, path.read_bytes())
            spec["detection"]["budgets"].append(100000)
            experiments.write_manifests(experiments.expand_recipe(spec), directory)
            self.assertEqual(saved, path.read_bytes())
            tampered = copy.deepcopy(runs[:1])
            tampered[0]["training"]["lr"] = 9
            with self.assertRaisesRegex(ValueError, "invalid identity"):
                experiments.write_manifests(tampered, directory)
            path.write_text(json.dumps({"training": {"tampered": True}}))
            with self.assertRaisesRegex(ValueError, "collision"):
                experiments.write_manifests(runs, directory)

    def test_direct_writer_refuses_placeholders(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "full 40-character"):
                experiments.write_manifests(experiments.expand_recipe(recipe()), directory)

    def test_equivalent_numeric_inputs_have_same_identity(self):
        spec = recipe()
        first = experiments.expand_recipe(spec)
        spec["training_defaults"]["epochs"] = 3.0
        spec["training"][1]["epsilon"] = 8.0
        self.assertEqual(first, experiments.expand_recipe(spec))

    def test_local_content_and_relative_recipe_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text('{"question_id":1,"question":"Why?"}\n')
            spec = recipe(ready=True)
            spec["datasets"][0]["data"] = {"path": "train.jsonl"}
            a = experiments.expand_recipe(spec, base_dir=directory)
            path.write_text('{"question_id":2,"question":"What?"}\n')
            b = experiments.expand_recipe(spec, base_dir=directory)
            self.assertNotEqual(a[0]["training_hash"], b[0]["training_hash"])
            self.assertEqual(a[0]["training"]["data"]["path"], str(path.resolve()))


class DataTests(unittest.TestCase):
    def test_exact_revision_and_safe_filename(self):
        for revision in [None, "main", "v1", "abc123", "REPLACE_COMMIT"]:
            with self.assertRaises(ValueError):
                hf_data.reference("org/repo", "train.jsonl", revision)
        self.assertEqual(hf_data.exact_revision("A" * 40), SHA)
        for name in ["../secret", "/etc/passwd", "nested/../../secret", "foo\\bar"]:
            with self.assertRaises(ValueError):
                hf_data.validate_reference({"repo_id": "org/repo", "revision": SHA, "filename": name})

    def test_local_loader_metadata_and_reference_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.jsonl"
            path.write_text('\n{"question_id":1,"question":"Why is the sky blue?"}\n')
            source = Path(directory) / "source.json"
            source.write_text(json.dumps({"path": "questions.jsonl"}))
            ref = hf_data.reference(source)
            rows, metadata = hf_data.load_jsonl(ref)
            self.assertEqual(len(rows), 1)
            self.assertEqual(metadata["sha256"], hf_data.file_metadata(ref, path)["sha256"])
            self.assertEqual(hf_data.sibling(ref, "config.json"),
                             {"path": str(Path(directory).resolve() / "config.json")})
            with self.assertRaisesRegex(ValueError, "conflicts"):
                hf_data.reference(source, revision=SHA)

    def test_invalid_rows_and_duplicates(self):
        bad_rows = ['{"question_id":1}', '{"question_id":[],"question":"Why?"}',
                    '{"question_id":1,"question":" "}', '{invalid}',
                    '{"question_id":1,"question":"Why?"}\n{"question_id":1,"question":"Again?"}']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            for row in bad_rows:
                path.write_text(row)
                with self.assertRaises(ValueError):
                    hf_data.read_jsonl(path)
            path.write_text(json.dumps({"question_id": 1, "question": "Why?", "answer": "Because.",
                                        "token_ids": [1, 2], "finished_with_eos": True, "num_answer_tokens": 3}))
            with self.assertRaisesRegex(ValueError, "token count"):
                hf_data.read_jsonl(path, hf_data.ANSWER_FIELDS)

    @unittest.skipUnless(importlib.util.find_spec("huggingface_hub"), "HF dependency not installed")
    def test_actual_offline_cache_and_missing_exact_revision(self):
        from huggingface_hub import constants
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "datasets--org--repo" / "snapshots" / SHA
            snapshot.mkdir(parents=True)
            path = snapshot / "questions.jsonl"
            path.write_text('{"question_id":1,"question":"Why?"}\n')
            ref = {"repo_id": "org/repo", "revision": SHA, "filename": "questions.jsonl"}
            with patch.object(constants, "HF_HUB_CACHE", directory), patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
                rows, metadata = hf_data.load_jsonl(ref)
                self.assertEqual(rows[0]["question_id"], 1)
                self.assertEqual(metadata["reference"]["revision"], SHA)
                with self.assertRaisesRegex(ValueError, "exact revision"):
                    hf_data.load_jsonl({**ref, "revision": "b" * 40})

    @unittest.skipUnless(importlib.util.find_spec("huggingface_hub"), "HF dependency not installed")
    def test_same_revision_for_training_and_teacher_metadata(self):
        ref = {"repo_id": "org/repo", "revision": SHA, "filename": "nested/train.jsonl"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "file"
            path.write_text("{}")
            with patch("huggingface_hub.hf_hub_download", return_value=str(path)) as download:
                hf_data.resolve_file(ref, offline=True)
                hf_data.resolve_file(hf_data.sibling(ref, "config.json"), offline=True)
                self.assertEqual([c.kwargs["revision"] for c in download.call_args_list], [SHA, SHA])
                self.assertEqual(download.call_args_list[1].kwargs["filename"], "config.json")
                self.assertTrue(all(c.kwargs["local_files_only"] for c in download.call_args_list))


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "torch/Transformers not installed")
class KGWTests(unittest.TestCase):
    def test_green_masks_and_processor_reference(self):
        import torch
        from kgw import GreenList
        green = GreenList(config.KEY, config.GAMMA, 64)
        for prev in [0, 1, 7, 63]:
            generator = torch.Generator().manual_seed((config.KEY * 1_000_003 + prev) % 2**63)
            expected = torch.zeros(64, dtype=torch.bool)
            expected[torch.randperm(64, generator=generator)[:16]] = True
            self.assertTrue(torch.equal(green.mask(prev), expected))
        for delta in [0, 1, 2, 4]:
            wm = watermarks.create_watermark(watermarks.kgw_config(delta), 64)
            ids = torch.tensor([[1, 7], [2, 63]])
            logits = torch.arange(128, dtype=torch.float32).reshape(2, 64)
            expected = logits.clone()
            for j, prev in enumerate([7, 63]):
                expected[j, green.mask(prev)] += delta
            self.assertTrue(torch.equal(wm.generation_processors()[0](ids, logits.clone()), expected))

    def test_sequence_and_pooled_reference(self):
        sequences = [[1, 2, 3, 1, 2, 3, 5], [1, 2, 7, 8], [9]]
        wm = watermarks.create_watermark(watermarks.kgw_config(2), 64)
        for ids in sequences[:2]:
            pairs = set(zip(ids[:-1], ids[1:]))
            n, hits = len(pairs), sum(bool(wm.green.mask(p)[t]) for p, t in pairs)
            z = (hits - 0.25 * n) / math.sqrt(n * 0.25 * 0.75)
            self.assertEqual(wm.score(ids), {"n_scored": n, "n_green": hits, "z": z,
                                             "p": 0.5 * math.erfc(z / math.sqrt(2))})
        pairs = set(pair for ids in sequences for pair in wm.events(ids))
        result = wm.score_events(pairs)
        hits = sum(bool(wm.green.mask(p)[t]) for p, t in pairs)
        self.assertEqual(result["n_pairs"], len(pairs))
        self.assertEqual(result["n_green"], hits)
        self.assertEqual(result["z"], (hits - 0.25 * len(pairs)) / math.sqrt(len(pairs) * 0.25 * 0.75))
        self.assertTrue(math.isnan(wm.score([1])["z"]))
        self.assertTrue(math.isnan(wm.score_events([])["z"]))

    def test_detector_run_uses_same_scoring(self):
        from detect import score_run
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cfg = {"delta": 2, "key": config.KEY, "gamma": config.GAMMA, "vocab_size": 64}
            path.joinpath("config.json").write_text(json.dumps(cfg))
            rows = [{"question_id": j, "token_ids": ids} for j, ids in enumerate([[1, 2, 3, 1, 2], [2, 3, 4]])]
            path.joinpath("generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            args = argparse.Namespace(key=None, gamma=None, min_tokens=1, min_answer_tokens=0)
            _, scored, pooled = score_run(path, args)
            wm = watermarks.create_watermark(watermarks.kgw_config(2), 64)
            self.assertEqual(scored[0]["z"], wm.score(rows[0]["token_ids"])["z"])
            self.assertEqual(pooled, wm.score_events(pair for r in rows for pair in wm.events(r["token_ids"])))


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in ("torch", "transformers", "peft")),
                     "entry-point dependencies not installed")
class EntryPointTests(unittest.TestCase):
    def test_teacher_and_student_prompt_loaders_share_validation(self):
        from teacher.generate import load_prompts as teacher_prompts
        from student.generate import load_prompts as student_prompts
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.jsonl"
            path.write_text('{"question_id":1,"question":"Why?"}\n{"question_id":2,"question":"How?"}\n')
            source = Path(directory) / "ref.json"
            source.write_text(json.dumps({"path": "questions.jsonl"}))
            expected = [(1, "Why?"), (2, "How?")]
            self.assertEqual(teacher_prompts(source, 2), expected)
            self.assertEqual(student_prompts(source, None), expected)
            with self.assertRaises(SystemExit):
                teacher_prompts(source, 3)
            path.write_text('{"question_id":1,"question":"Why?"}\n{"question_id":1,"question":"How?"}\n')
            for loader in [teacher_prompts, student_prompts]:
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    loader(source, 2)

    def test_training_loader_keeps_token_ids_and_answer_boundary(self):
        from student.train import load_examples
        class Tokenizer:
            eos_token_id = 9
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return "prompt"
            def __call__(self, text, **kwargs):
                return argparse.Namespace(input_ids=[1, 2])
        tok = Tokenizer()
        row = {"question_id": 1, "question": "Why?", "answer": "Because.", "token_ids": [3, 4],
               "finished_with_eos": True, "num_answer_tokens": 2}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(json.dumps(row) + "\n")
            self.assertEqual(load_examples(path, tok, 5), [([1, 2, 3, 4, 9], 2)])
            self.assertEqual(tok.messages, config.build_messages("Why?"))
            with self.assertRaisesRegex(SystemExit, "truncating"):
                load_examples(path, tok, 4)

    def test_training_fetch_pins_both_files_and_preserves_local_dirs(self):
        from student.train import fetch
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "train.jsonl").write_text("{}")
            (path / "config.json").write_text("{}")
            self.assertEqual(fetch(path, "train.jsonl"), path / "train.jsonl")
            self.assertEqual(fetch(path, "config.json"), path / "config.json")
            with self.assertRaisesRegex(ValueError, "full 40-character"):
                fetch("org/repo", "train.jsonl")
            with patch("huggingface_hub.hf_hub_download", return_value=str(path / "config.json")) as download:
                fetch("org/repo", "train.jsonl", SHA)
                fetch("org/repo", "config.json", SHA)
                self.assertEqual([c.kwargs["revision"] for c in download.call_args_list], [SHA, SHA])


class InterfaceTests(unittest.TestCase):
    def test_unknown_algorithm_and_invalid_parameters(self):
        for spec in [{"algorithm": "unknown", "parameters": {}},
                     watermarks.kgw_config(gamma=0), watermarks.kgw_config(delta=-1)]:
            with self.assertRaises(ValueError):
                watermarks.validate_watermark(spec)

    def test_prompt_tokenizer_checks_preserved(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return json.dumps(messages)
            def get_vocab(self):
                return {"hello": 0}
        config.check_tokenizers(Tokenizer(), Tokenizer())
        altered = Tokenizer()
        altered.get_vocab = lambda: {"other": 0}
        with self.assertRaises(SystemExit):
            config.check_tokenizers(Tokenizer(), altered)


if __name__ == "__main__":
    unittest.main()
