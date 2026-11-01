"""Tiny offline numerical and end-to-end Phase 2 tests; no pretrained downloads."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import hf_data
import mix_data


def row(i, marked=False):
    return {"question_id": i, "question": f"Explain question number {i}",
            "answer": "answer text", "token_ids": [5, 7 if marked else 6],
            "num_answer_tokens": 2, "finished_with_eos": True}


class MixtureTests(unittest.TestCase):
    def test_constant_size_nested_selection_rounding_and_provenance(self):
        clean = [row(i) for i in range(12)]
        marked = [row(i, True) for i in reversed(range(12))]
        excluded = {"validation": [row(10)], "evaluation": [row(11)]}
        a = mix_data.build_mixtures(clean, marked, size=6, fractions=[0, .25, .5, 1], seed=42, excluded=excluded)
        self.assertEqual(a, mix_data.build_mixtures(clean, marked, size=6, fractions=[0, .25, .5, 1],
                                                   seed=42, excluded=excluded))
        ids, previous = None, set()
        for fraction, (rows, stats) in a.items():
            self.assertEqual(len(rows), 6)
            current_ids = [r["question_id"] for r in rows]
            self.assertEqual(ids or current_ids, current_ids)
            ids = current_ids
            selected = {r["question_id"] for r in rows if r["source"] == "watermarked"}
            self.assertTrue(previous <= selected)
            self.assertEqual(len(selected), stats["watermarked_count"])
            self.assertEqual(stats["actual_fraction"], len(selected) / 6)
            self.assertFalse({10, 11} & set(ids))
            self.assertTrue(all("source_row_sha256" in r for r in rows))
            previous = selected
        self.assertEqual(a[.25][1]["watermarked_count"], 2)  # 1.5 -> 2, explicit half-up

    def test_mixture_rejects_mismatched_questions_and_insufficient_pairs(self):
        clean, marked = [row(1)], [row(1, True)]
        marked[0]["question"] = "Something else"
        with self.assertRaisesRegex(ValueError, "text differs"):
            mix_data.build_mixtures(clean, marked, size=1, fractions=[0, 1], seed=0, excluded={})
        with self.assertRaisesRegex(ValueError, "eligible"):
            mix_data.build_mixtures(clean, [row(2, True)], size=1, fractions=[0], seed=0, excluded={})

    def test_disjoint_ids_and_normalized_question_text(self):
        with self.assertRaisesRegex(ValueError, "question_id"):
            hf_data.check_disjoint({"training": [row(1)], "validation": [row(1)]})
        changed = row(2)
        changed["question"] = row(1)["question"].upper() + "?"
        with self.assertRaisesRegex(ValueError, "question text"):
            hf_data.check_disjoint({"training": [row(1)], "evaluation": [changed]})

    def test_mixture_atomic_immutable_output(self):
        rows, stats = mix_data.build_mixtures([row(1)], [row(1, True)], size=1,
                                              fractions=[1], seed=0, excluded={})[1.0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixture"
            mix_data.write_mixture(path, rows, stats, {"model": "fixture"})
            original = (path / "train.jsonl").read_bytes()
            mix_data.write_mixture(path, rows, stats, {"model": "fixture"})
            self.assertEqual(original, (path / "train.jsonl").read_bytes())
            with self.assertRaisesRegex(ValueError, "different"):
                mix_data.write_mixture(path, rows, {**stats, "seed": 9}, {"model": "fixture"})


HAS_ML = all(importlib.util.find_spec(p) for p in ("torch", "transformers", "peft", "opacus"))


@unittest.skipUnless(HAS_ML, "Phase 2 ML dependencies are not installed")
class MechanismTests(unittest.TestCase):
    def test_gradient_transforms_and_matched_noise(self):
        import torch
        from student.mechanisms import GradientAccumulator
        grads = torch.tensor([[3., 4.], [0., 2.]])
        for mode in ("standard", "clip_only", "noise_only", "dp"):
            p = torch.nn.Parameter(torch.zeros(2))
            generator = torch.Generator().manual_seed(12)
            accumulator = GradientAccumulator([p], mode, 4, 1., .7, generator)
            if mode in {"clip_only", "dp"}:
                p.grad_sample = grads.clone()
                factor = (1. / (grads.norm(dim=1) + 1e-6)).clamp(max=1)
                expected = (grads * factor[:, None]).sum(0)
            else:
                p.grad = grads.sum(0)
                expected = grads.sum(0)
            accumulator.accumulate(2)
            if mode in {"noise_only", "dp"}:
                expected += torch.randn(2, generator=torch.Generator().manual_seed(12)) * .7
            optimizer = torch.optim.SGD([p], lr=1.)  # Numerical probe only; real trainer uses AdamW.
            accumulator.finish(optimizer)
            torch.testing.assert_close(p, -expected / 4)

    def test_global_clipping_is_explicit_and_standard_only(self):
        import torch
        from student.mechanisms import GradientAccumulator
        p = torch.nn.Parameter(torch.zeros(2))
        with self.assertRaisesRegex(ValueError, "global clipping"):
            GradientAccumulator([p], "noise_only", 2, 1., global_max_grad_norm=1.)
        a = GradientAccumulator([p], "standard", 1, 1., global_max_grad_norm=1.)
        p.grad = torch.tensor([3., 4.])
        a.accumulate(1)
        a.finish(torch.optim.SGD([p], lr=1.))
        self.assertAlmostEqual(p.norm().item(), 1., places=5)

    def test_empty_private_batch_still_noises(self):
        import torch
        from student.mechanisms import GradientAccumulator
        p = torch.nn.Parameter(torch.zeros(2))
        a = GradientAccumulator([p], "dp", 2, 1., .5, torch.Generator().manual_seed(12))
        a.finish(torch.optim.SGD([p], lr=1.))
        expected = -torch.randn(2, generator=torch.Generator().manual_seed(12)) * .5 / 2
        torch.testing.assert_close(p, expected)

    def test_microbatch_clipping_equals_whole_logical_batch(self):
        import torch
        from student.mechanisms import GradientAccumulator, wrap_for_grad_samples
        torch.manual_seed(4)
        base = torch.nn.Linear(2, 1, bias=False)
        x, target = torch.randn(5, 2), torch.randn(5, 1)
        reference = []
        for xi, yi in zip(x, target):
            reference.append(torch.autograd.grad(((base(xi) - yi) ** 2).sum(), base.weight)[0])
        gradients = torch.stack(reference)
        factors = (1. / (gradients.flatten(1).norm(dim=1) + 1e-6)).clamp(max=1)
        expected = torch.einsum("n,n...->...", factors, gradients) / 5
        original = base.weight.detach().clone()
        wrapped = wrap_for_grad_samples(base, "clip_only")
        accum = GradientAccumulator(base.parameters(), "clip_only", 5, 1.)
        for start in (0, 2, 4):
            ((wrapped(x[start:start + 2]) - target[start:start + 2]) ** 2).sum().backward()
            accum.accumulate(len(x[start:start + 2]))
        accum.finish(torch.optim.SGD(base.parameters(), lr=1.))
        torch.testing.assert_close(base.weight, original - expected)
        wrapped.remove_hooks()

    def test_matches_opacus_clipped_update_across_parameters(self):
        import torch
        from opacus.optimizers import DPOptimizer
        from student.mechanisms import GradientAccumulator, wrap_for_grad_samples
        torch.manual_seed(21)
        model = torch.nn.Linear(3, 1, bias=True)
        other = copy.deepcopy(model)
        x, target = torch.randn(4, 3), torch.randn(4, 1)
        wrapped = wrap_for_grad_samples(model, "clip_only")
        reference = wrap_for_grad_samples(other, "clip_only")
        accum = GradientAccumulator(model.parameters(), "clip_only", 4, .3)
        ((wrapped(x) - target) ** 2).sum().backward()
        accum.accumulate(4)
        accum.finish(torch.optim.SGD(model.parameters(), lr=.5))
        ((reference(x) - target) ** 2).sum().backward()
        opt = DPOptimizer(torch.optim.SGD(other.parameters(), lr=.5), noise_multiplier=0.,
                          max_grad_norm=.3, expected_batch_size=4, loss_reduction="mean")
        opt.step()
        for a, b in zip(model.parameters(), other.parameters()):
            torch.testing.assert_close(a, b)
        wrapped.remove_hooks()
        reference.remove_hooks()


@unittest.skipUnless(HAS_ML, "Phase 2 ML dependencies are not installed")
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.model_dir = cls.root / "base"
        vocab = {token: i for i, token in enumerate(["<pad>", "<unk>", "<bos>", "<eos>", "assistant",
                 "answer", "clean", "marked", "text", "system", "user", "Explain", "question", "number"])}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        tokenizer.pre_tokenizer = Whitespace()
        fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>",
                                      bos_token="<bos>", eos_token="<eos>")
        fast.chat_template = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
        fast.save_pretrained(cls.model_dir)
        torch.manual_seed(5)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                                max_position_embeddings=256, pad_token_id=0, eos_token_id=3, bos_token_id=2))
        model.save_pretrained(cls.model_dir)
        cls.data_dir = cls.root / "teacher"
        cls.data_dir.mkdir()
        (cls.data_dir / "train.jsonl").write_text("".join(json.dumps(row(i, True)) + "\n" for i in range(8)))
        (cls.data_dir / "config.json").write_text(json.dumps({"model": str(cls.model_dir), "vocab_size": len(vocab),
                                                            "delta": 2, "gamma": .25, "key": 15485863}))
        cls.val = cls.root / "validation.jsonl"
        cls.val.write_text("".join(json.dumps({"question_id": i, "question": f"Validation question {i}",
                                            "answer": "answer clean text"}) + "\n" for i in range(100, 102)))
        cls.evaluation = cls.root / "eval.jsonl"
        cls.evaluation.write_text(json.dumps({"question_id": 200, "question": "Evaluation question 200"}) + "\n")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def arguments(self, run, mode="standard", extra=()):
        argv = ["--run-dir", str(run), "--data", str(self.data_dir), "--model", str(self.model_dir),
                "--mode", mode, "--validation", str(self.val), "--eval-prompts", str(self.evaluation),
                "--epochs", "1", "--batch-size", "2", "--micro-batch-size", "2", "--lora-r", "2",
                "--lora-alpha", "4", "--lora-dropout", "0.2", "--max-len", "128", "--log-every", "1",
                "--snapshot-epochs", "0.5", "1"]
        if mode == "dp":
            argv += ["--epsilon", "3"]
        if mode in {"clip_only", "noise_only"}:
            argv += ["--matched-epsilon", "3"]
        return argv + list(extra)

    def test_all_modes_complete_and_snapshot_adapters_load(self):
        from peft import PeftModel
        from student.train import main
        from transformers import AutoModelForCausalLM
        configurations = {}
        for mode in ("standard", "clip_only", "noise_only", "dp"):
            run = self.root / f"modes-{mode}"
            main(self.arguments(run, mode))
            done = json.loads((run / "DONE").read_text())
            cfg = json.loads((run / "config.json").read_text())
            configurations[mode] = cfg
            self.assertEqual(done["steps"], 4)
            self.assertEqual(done["privacy_accounted"], mode == "dp")
            self.assertEqual(done["epsilon"] is None, mode != "dp")
            if mode == "dp":
                self.assertLessEqual(abs(done["epsilon"] - 3), .011)
            epsilons = []
            for snapshot in ("epoch-0.5", "epoch-1"):
                path = run / "snapshots" / snapshot
                metadata = json.loads((path / "metadata.json").read_text())
                self.assertTrue(metadata["validation_nll"] > 0)
                self.assertEqual(metadata["training_hash"], cfg["training_hash"])
                if metadata["epsilon"] is not None:
                    epsilons.append(metadata["epsilon"])
                PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(self.model_dir), path)
            self.assertEqual(epsilons, sorted(epsilons))
        self.assertEqual(configurations["dp"]["noise_std_on_sum"], configurations["noise_only"]["noise_std_on_sum"])
        self.assertEqual(configurations["clip_only"]["noise_multiplier"], 0.)
        self.assertEqual(configurations["clip_only"]["reference_noise_multiplier"], configurations["dp"]["noise_multiplier"])

    def test_interruption_resume_matches_full_private_run(self):
        import torch
        from student.train import main
        full, resumed = self.root / "full-private", self.root / "resumed-private"
        main(self.arguments(full, "dp"))
        main(self.arguments(resumed, "dp", ["--stop-after-step", "2"]))
        self.assertFalse((resumed / "DONE").exists())
        mid = torch.load(resumed / "ckpt.pt", weights_only=False)
        self.assertEqual(mid["step"], 2)
        self.assertTrue(mid["accountant"]["history"])
        main(self.arguments(resumed, "dp"))
        a, b = [torch.load(p / "ckpt.pt", weights_only=False) for p in (full, resumed)]
        self.assertEqual(a["accountant"], b["accountant"])
        self.assertEqual(a["scheduler"], b["scheduler"])
        self.assertTrue(torch.equal(a["noise_rng"], b["noise_rng"]))
        self.assertTrue(torch.equal(a["rng"]["cpu"], b["rng"]["cpu"]))
        for key in a["optimizer"]["state"]:
            for field, value in a["optimizer"]["state"][key].items():
                torch.testing.assert_close(value, b["optimizer"]["state"][key][field], rtol=0, atol=0)
        for key in a["lora"]:
            torch.testing.assert_close(a["lora"][key], b["lora"][key], rtol=0, atol=0)
        metrics = [json.loads(line) for line in (resumed / "training_metrics.jsonl").read_text().splitlines()]
        self.assertEqual([m["step"] for m in metrics], [1, 2, 3, 4])

    def test_validation_preserves_rng_training_and_mode(self):
        import random
        import numpy as np
        import torch
        from student.train import encode_examples, validation_nll
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model = AutoModelForCausalLM.from_pretrained(self.model_dir)
        tok = AutoTokenizer.from_pretrained(self.model_dir)
        examples = encode_examples(hf_data.read_jsonl(self.val, ("question_id", "question", "answer")), tok, 128, True)
        model.train()
        before = torch.get_rng_state().clone(), random.getstate(), np.random.get_state()
        forward = model.forward
        def noisy_validation(*args, **kwargs):
            torch.rand(1)
            random.random()
            np.random.rand()
            return forward(*args, **kwargs)
        with patch.object(model, "forward", side_effect=noisy_validation):
            value = validation_nll(model, examples, tok.pad_token_id, "cpu", 1)
        self.assertTrue(value > 0)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(before[0], torch.get_rng_state()))
        self.assertEqual(before[1], random.getstate())
        np.testing.assert_array_equal(before[2][1], np.random.get_state()[1])

    def test_snapshot_frequency_does_not_change_private_trajectory(self):
        import torch
        from student.train import main
        a, b = self.root / "frequent-validation", self.root / "final-only-validation"
        main(self.arguments(a, "dp"))
        main(self.arguments(b, "dp", ["--snapshot-epochs"]))
        first, second = [torch.load(p / "ckpt.pt", weights_only=False) for p in (a, b)]
        self.assertEqual(first["training_hash"], second["training_hash"])
        for key in first["lora"]:
            torch.testing.assert_close(first["lora"][key], second["lora"][key], rtol=0, atol=0)

    def test_bad_batch_settings_and_dp_alias(self):
        from student.train import main, parse_args
        args = self.arguments(self.root / "alias", "standard")
        mode_index = args.index("--mode")
        del args[mode_index:mode_index + 2]
        with self.assertWarns(FutureWarning):
            parsed = parse_args(args + ["--dp"])
        self.assertEqual(parsed.mode, "dp")
        with self.assertRaises(SystemExit):
            parse_args(self.arguments(self.root / "conflict", "standard") + ["--dp"])
        with self.assertRaisesRegex(ValueError, "batch size"):
            main(self.arguments(self.root / "badbatch", "standard", ["--batch-size", "99"]))
        with self.assertRaises(SystemExit):
            parse_args(self.arguments(self.root / "badmicro", "standard", ["--micro-batch-size", "0"]))

    def test_configuration_mismatch_rejected(self):
        from student.train import main
        run = self.root / "mismatch"
        main(self.arguments(run, "standard", ["--stop-after-step", "2"]))
        with self.assertRaisesRegex(SystemExit, "configuration differs"):
            main(self.arguments(run, "standard", ["--lr", "0.001"]))

    def test_metrics_partial_rows_and_snapshot_immutability(self):
        import torch
        from student.train import main, save_snapshot
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
        run = self.root / "immutable"
        main(self.arguments(run, "standard", ["--stop-after-step", "2"]))
        with (run / "training_metrics.jsonl").open("a") as f:
            f.write('{"step":3}\n{"partial":')
        main(self.arguments(run, "standard"))
        steps = [json.loads(line)["step"] for line in (run / "training_metrics.jsonl").read_text().splitlines()]
        self.assertEqual(steps, [1, 2, 3, 4])
        path = run / "snapshots" / "epoch-0.5"
        metadata = json.loads((path / "metadata.json").read_text())
        model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(self.model_dir), path,
                                          is_trainable=True)
        with torch.no_grad():
            next(p for p in model.parameters() if p.requires_grad).add_(1)
        with self.assertRaisesRegex(ValueError, "immutable snapshot"):
            save_snapshot(model, path, metadata)

    def test_fallback_checkpoint_and_split_overlap(self):
        from student.train import main
        run = self.root / "fallback"
        main(self.arguments(run, "standard", ["--stop-after-step", "3"]))
        (run / "ckpt.pt").write_bytes(b"corrupt checkpoint")
        main(self.arguments(run, "standard"))
        self.assertTrue((run / "DONE").exists())
        with self.assertRaisesRegex(ValueError, "overlaps"):
            main(self.arguments(self.root / "overlap", "standard", ["--eval-prompts", str(self.val)]))

    def test_pre_step_signal_checkpoint_preserves_empty_accountant(self):
        import torch
        from peft import LoraConfig, get_peft_model
        from student.train import encode_examples, load_examples, parse_args, train_loop
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = self.root / "before-first-step"
        args = parse_args(self.arguments(path, "dp"))
        tok = AutoTokenizer.from_pretrained(self.model_dir)
        model = get_peft_model(AutoModelForCausalLM.from_pretrained(self.model_dir),
                               LoraConfig(r=2, target_modules=["q_proj"], task_type="CAUSAL_LM"))
        examples = load_examples(self.data_dir / "train.jsonl", tok, 128)
        validation = encode_examples(hf_data.read_jsonl(self.val, ("question_id", "question", "answer")),
                                      tok, 128, True)
        cfg = {"training_hash": "fixture", "execution_hash": "fixture", "sources": {},
               "validation_hash": "fixture", "code": {}}
        self.assertFalse(train_loop(model, tok, examples, validation, args, path, dict(cfg), stop=[True]))
        ck = torch.load(path / "ckpt.pt", weights_only=False)
        self.assertEqual(ck["step"], 0)
        self.assertIsNotNone(ck["accountant"])
        self.assertEqual(ck["accountant"]["history"], [])
        self.assertTrue(train_loop(model, tok, examples, validation, args, path, dict(cfg)))

    def test_empty_batches_are_accounted_without_inventing_loss(self):
        import torch
        from student.train import main
        path = self.root / "all-empty-batches"
        with patch("student.train.batch_indices", return_value=[]):
            main(self.arguments(path, "dp"))
        done = json.loads((path / "DONE").read_text())
        self.assertLessEqual(abs(done["epsilon"] - 3.), .011)
        metrics = [json.loads(line) for line in (path / "training_metrics.jsonl").read_text().splitlines()]
        self.assertTrue(all(m["batch_size"] == 0 and m["training_loss"] is None for m in metrics))
        ck = torch.load(path / "ckpt.pt", weights_only=False)
        self.assertEqual(sum(h[2] for h in ck["accountant"]["history"]), 4)

    def test_manifest_defaults_and_override_rejection(self):
        from experiments import canonical_hash, TRAIN_DEFAULTS
        from student.train import parse_args
        train = {**TRAIN_DEFAULTS, "data": {"path": str(self.data_dir / "train.jsonl")}, "seed": 0,
                 "mode": "dp", "epsilon": 3., "model": {"repo_id": "org/student", "revision": "a" * 40},
                 "teacher": {"repo_id": "org/teacher", "revision": "b" * 40}}
        manifest = {"training": train, "training_hash": canonical_hash(train),
                    "validation": {"path": str(self.val)}, "generation": {"prompts": {"path": str(self.evaluation)}},
                    "snapshot_epochs": [1, 2]}
        path = self.root / "plan.json"
        path.write_text(json.dumps(manifest))
        args = parse_args(["--run-dir", str(self.root / "manifest"), "--manifest", str(path)])
        self.assertEqual(args.mode, "dp")
        self.assertEqual(args.model_revision, "a" * 40)
        self.assertEqual(args.validation, manifest["validation"])
        with self.assertRaises(SystemExit):
            parse_args(["--run-dir", str(self.root / "manifest"), "--manifest", str(path), "--lr", "0.001"])

    def test_local_manifest_execution_and_mixture_fraction_check(self):
        from experiments import canonical_hash, TRAIN_DEFAULTS
        from student.train import main
        # Local model references are an offline trainer fixture; real recipes pin HF model commits.
        train = {**TRAIN_DEFAULTS, "epochs": 1., "batch_size": 2, "micro_batch_size": 2, "max_len": 128,
                 "lora_r": 2, "lora_alpha": 4, "mode": "standard", "seed": 0,
                 "data": {"path": str(self.data_dir / "train.jsonl")},
                 "model": {"repo_id": str(self.model_dir), "revision": None},
                 "teacher": {"repo_id": str(self.model_dir), "revision": None}}
        manifest = {"training": train, "training_hash": canonical_hash(train),
                    "validation": {"path": str(self.val)},
                    "generation": {"prompts": {"path": str(self.evaluation)}}, "snapshot_epochs": [.5, 1.]}
        path = self.root / "local-plan.json"
        path.write_text(json.dumps(manifest))
        out = self.root / "local-manifest"
        main(["--run-dir", str(out), "--manifest", str(path)])
        self.assertEqual(json.loads((out / "config.json").read_text())["training_hash"], manifest["training_hash"])
        manifest["training"] = {**train, "watermarked_fraction": .25}
        manifest["training_hash"] = canonical_hash(manifest["training"])
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "mixture fraction"):
            main(["--run-dir", str(self.root / "wrong-mixture-plan"), "--manifest", str(path)])

    def test_full_mixture_cli_and_tokenizer_mismatch(self):
        clean = self.root / "clean"
        clean.mkdir()
        cfg = json.loads((self.data_dir / "config.json").read_text())
        (clean / "config.json").write_text(json.dumps({**cfg, "delta": 0}))
        (clean / "train.jsonl").write_text("".join(json.dumps(row(i)) + "\n" for i in range(8)))
        out = self.root / "mixed"
        argv = ["--clean", str(clean), "--watermarked", str(self.data_dir), "--size", "8", "--seed", "5",
                "--validation", str(self.val), "--eval-prompts", str(self.evaluation), "--out-dir", str(out)]
        mix_data.main(argv)
        mix_data.main(argv)
        self.assertTrue((out / "wm-25pct" / "DONE").exists())
        manifest = json.loads((out / "wm-25pct" / "mixture_manifest.json").read_text())
        self.assertEqual(manifest["watermarked_count"], 2)
        self.assertIn("config", manifest["sources"]["clean"])
        with self.assertRaisesRegex(ValueError, "vocabulary sizes"):
            mix_data.check_tokenizers({**cfg, "vocab_size": 999}, cfg)
        from upload import card
        text = card(out / "wm-25pct", json.loads((out / "wm-25pct" / "config.json").read_text()), "finished")
        self.assertIn("data_files: train.jsonl", text)
        self.assertIn("mixture_manifest.json", text)


if __name__ == "__main__":
    unittest.main()
