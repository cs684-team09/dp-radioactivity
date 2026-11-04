"""Download/expand are login-safe; filtering/tokenization run only in the worker."""
import copy
import importlib.util
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import config
import experiments
import hf_data
import pipeline
import prepare_data

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 40  # Synthetic offline fixtures only.


def fixture(root):
    spec = json.loads((ROOT / "tests/fixtures/specs/core.json").read_text())
    for name in ("student", "teacher"):
        spec[name]["revision"] = SHA
    spec.update(name="paired-fixture", seeds=[0], snapshot_epochs=[], output_repo_prefix=None, output_repo=None)
    spec["training_defaults"].update(batch_size=4, micro_batch_size=1, epochs=1, max_len=384)
    sources = {}
    for name, delta in (("clean", 0), ("watermarked", 2)):
        folder = root / "raw" / name
        folder.mkdir(parents=True)
        cfg = {"model": config.TEACHER, "model_revision": SHA, "delta": delta, "gamma": .25,
               "key": config.KEY, "vocab_size": 14, "n_prompts": 30}
        pipeline.atomic_json(folder / "config.json", cfg)
        rows = []
        for i in range(30):
            rows.append({"question_id": i, "question": f"Explain question number {i}",
                         "answer": ("clean " if delta == 0 else "marked ") + " ".join(f"word{j}" for j in range(199)),
                         "token_ids": [6 if delta == 0 else 7] + [1] * 199,
                         "finished_with_eos": True, "num_answer_tokens": 200})
        (folder / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        cfg_ref = {"path": str(folder / "config.json")}
        sources[name] = {"data": {"path": str(folder / "generations.jsonl")}, "config": cfg_ref,
                         "config_sha256": hf_data.file_metadata(cfg_ref, folder / "config.json")["sha256"]}
    for dataset, name in zip(spec["datasets"], ("clean", "watermarked")):
        dataset["data"] = {"path": f"prepared/{name}/train.jsonl"}
    spec["validation"] = {"path": "prepared/validation.jsonl"}
    spec["generation"].update(prompts={"path": "prepared/evaluation.jsonl"}, max_new_tokens=64, batch_size=2, n_prompts=8)
    spec["detection"].update(budgets=[8, 16, 32, 64], min_tokens=1, min_answer_tokens=0)
    spec["preparation"] = {"kind": prepare_data.KIND, "sources": sources, "output_dir": "prepared",
                           "train_size": 16, "validation_size": 4, "evaluation_size": 8, "seed": 42}
    return spec


def remote_recipe(root):
    spec = fixture(root)
    spec["student"]["revision"] = "main"
    spec["teacher"]["revision"] = "source"
    for name, item in spec["preparation"]["sources"].items():
        item.pop("config_sha256")
        for key, filename in (("data", "generations.jsonl"), ("config", "config.json")):
            item[key] = {"repo_id": "fixture/" + name, "revision": "main", "filename": filename}
    source = root / "source.json"
    pipeline.atomic_json(source, spec)
    return source


class ExpansionTests(unittest.TestCase):
    def test_team_recipes_are_pinned_share_preparation_and_reuse_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            studies = {}
            for name, count in (("core", 24), ("mechanisms", 12), ("mixtures", 24), ("paired", 8)):
                spec = pipeline.read_json(ROOT / "experiments/specs" / (name + ".json"))
                self.assertNotIn("REPLACE_", json.dumps(spec))
                spec = prepare_data.relocate(spec, ROOT / "experiments/specs", root / name)
                with patch.object(hf_data, "read_jsonl", side_effect=AssertionError("preview must not scan corpora")):
                    plans = experiments.expand_recipe(spec, base_dir=root / name, ready=True)
                self.assertEqual(len(plans), count)
                studies[name] = plans
            core = studies["core"][0]["preparation"]
            self.assertEqual([core[k] for k in ("train_size", "validation_size", "evaluation_size")], [8000, 1000, 1000])
            self.assertLessEqual(8000 + 1000 + 1000, 10642)
            for name in ("mechanisms", "mixtures"):
                self.assertEqual(studies[name][0]["preparation"], core)
                self.assertEqual(studies[name][0]["generation"]["intermediate_prompts"], 1000)
            by_label = {p["label"]: p for p in studies["core"]}
            for plan in studies["mechanisms"]:
                if plan["label"] in by_label:
                    self.assertEqual(plan["training_hash"], by_label[plan["label"]]["training_hash"])
            self.assertEqual(len(pipeline.preparations({"entries": experiments.assigned_entries(
                studies["core"] + studies["mechanisms"] + studies["mixtures"])})), 1)

    def test_preview_does_not_read_future_outputs_and_identities_stay_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = fixture(root)
            with patch.object(experiments, "file_metadata", side_effect=AssertionError("must not hash future datasets")), \
                    patch.object(hf_data, "read_jsonl", side_effect=AssertionError("must not parse corpus")):
                before = experiments.expand_recipe(spec, base_dir=root, ready=True)
                for path in prepare_data.deferred_paths(before[0]["preparation"]):
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
                    Path(path).write_text("deliberately not JSONL\n")
                after = experiments.expand_recipe(spec, base_dir=root, ready=True)
            self.assertEqual(len(before), 8)
            self.assertEqual(before, after)
            self.assertEqual(len(pipeline.preparations({"entries": experiments.assigned_entries(before)})), 1)
            changed = copy.deepcopy(spec)
            changed["preparation"]["seed"] += 1
            newer = experiments.expand_recipe(changed, base_dir=root, ready=True)
            self.assertNotEqual(before[0]["training_hash"], newer[0]["training_hash"])

    def test_only_declared_outputs_can_be_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = fixture(root)
            spec["datasets"][0]["data"] = {"path": "some-other-missing-file.jsonl"}
            with self.assertRaises(ValueError):
                experiments.expand_recipe(spec, base_dir=root, ready=True)

    def test_cli_preparation_refuses_login_node(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit):
                prepare_data.main(["--manifest", "not-read-on-login.json"])

    def test_cli_download_refuses_compute_allocation(self):
        with patch.dict(os.environ, SLURM_JOB_ID="fixture-job"):
            with self.assertRaises(SystemExit):
                experiments.main(["load", "not-read-on-compute.json"])

    def test_status_does_not_parse_or_revalidate_corpora(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "workers/test"
            entry = {"run_id": "student-test", "training_hash": "hash"}
            pipeline.atomic_json(path / "worklist.json", {"sources": [], "assignment_hash": "a" * 64, "entries": [entry]})
            pipeline.atomic_json(path / "status.json", {"state": "compute_complete", "runs": {"hash": {"state": "compute_complete"}}})
            with patch.object(pipeline, "training_complete", side_effect=AssertionError("login validation")), \
                    patch.object(pipeline, "evaluation_complete", side_effect=AssertionError("login validation")), \
                    redirect_stdout(io.StringIO()) as output:
                experiments.status_work(SimpleNamespace(specs=[], runs_root=str(root), slurm=False))
            self.assertIn("recorded_state=compute_complete", output.getvalue())

    def test_worker_freezes_input_digests_on_first_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            first = [{"reference": {"path": "fixture"}, "sha256": "first"}]
            work = {"entries": [], "inputs": None}
            with patch.object(pipeline, "cached_inputs", return_value=first):
                self.assertEqual(pipeline.validate_worker_inputs(work, directory), first)
                self.assertEqual(pipeline.validate_worker_inputs(work, directory), first)
            with patch.object(pipeline, "cached_inputs", return_value=[{"sha256": "changed"}]):
                with self.assertRaisesRegex(ValueError, "differ"):
                    pipeline.validate_worker_inputs(work, directory)

    def test_no_publication_requested_finishes_as_compute_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = fixture(root)
            entries = experiments.assigned_entries(experiments.expand_recipe(spec, base_dir=root, ready=True))
            work = {"entries": entries, "runs_root": str(root / "students"), "repo_root": str(ROOT)}
            with patch.object(pipeline, "training_complete", return_value=True), \
                    patch.object(pipeline, "evaluation_complete", return_value=True):
                state = pipeline.run_pipeline(work, root / "worker/worklist.json", pipeline.Stop(),
                                              runner=lambda *a, **k: self.fail("completed work must be reused"))
            self.assertEqual(state["state"], "compute_complete")
            self.assertTrue(all(r["publication"] == "not_requested" for r in state["runs"].values()))

    def test_main_orders_preparation_validation_execution_and_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = fixture(root)
            entries = experiments.assigned_entries(experiments.expand_recipe(spec, base_dir=root, ready=True))
            work = {"entries": entries, "runs_root": str(root / "students"), "repo_root": str(ROOT), "inputs": None}
            calls = []
            def aggregate(command, *args, **kwargs):
                calls.append("aggregate")
                Path(command[-1]).write_text("record_type,status\n")
            with patch.object(pipeline, "load_worklist", return_value=work), \
                    patch.object(pipeline, "prepare_worklist", side_effect=lambda *a, **k: calls.append("prepare")), \
                    patch.object(pipeline, "validate_worker_inputs", side_effect=lambda *a, **k: calls.append("validate")), \
                    patch.object(pipeline, "run_pipeline", side_effect=lambda *a, **k: calls.append("run") or {"state": "compute_complete", "runs": {}}), \
                    patch.object(pipeline, "run_child", side_effect=aggregate):
                result = pipeline.main(["--work-list", str(root / "worker/worklist.json"), "--local"])
            self.assertEqual(result, 0)
            self.assertEqual(calls, ["prepare", "validate", "run", "aggregate"])
            self.assertTrue(Path(pipeline.read_json(root / "worker/status.json")["summary_path"]).is_file())


@unittest.skipUnless(importlib.util.find_spec("huggingface_hub"), "HF Hub unavailable")
class DownloadTests(unittest.TestCase):
    def test_existing_data_recipe_can_omit_preparation_and_validation(self):
        ref = {"repo_id": "fixture/data", "revision": "main", "filename": "train.jsonl"}
        spec = {"student": {"repo_id": "fixture/student", "revision": "main"},
                "teacher": {"repo_id": "fixture/teacher", "revision": "main"},
                "datasets": [{"data": ref}], "generation": {"prompts": dict(ref, filename="questions.jsonl")}}
        with patch("huggingface_hub.HfApi") as factory:
            factory.return_value.repo_info.return_value.sha = SHA
            resolved = prepare_data.resolve_recipe(spec)
        self.assertNotIn("validation", resolved)
        refs = prepare_data.source_refs(resolved, ROOT)
        self.assertEqual({r["filename"] for r in refs}, {"train.jsonl", "config.json", "questions.jsonl"})
        self.assertTrue(all(r["revision"] == SHA for r in refs))

    def test_arbitrary_recipe_models_strength_and_cli_values_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = remote_recipe(root)
            spec = pipeline.read_json(source)
            spec["student"]["repo_id"] = "another/student"
            spec["teacher"]["repo_id"] = "another/teacher"
            spec["datasets"][1]["watermark"]["parameters"]["delta"] = 4
            for name in ("clean", "watermarked"):
                path = root / "raw" / name / "config.json"
                cfg = pipeline.read_json(path)
                cfg["model"] = "another/teacher"
                if name == "watermarked":
                    cfg["delta"] = 4
                pipeline.atomic_json(path, cfg)
            pipeline.atomic_json(source, spec)
            original = source.read_bytes()
            def fetched(repo_id, filename, **kwargs):
                return str(root / "raw" / repo_id.split("/")[-1] / filename)
            with patch("huggingface_hub.HfApi") as factory, \
                    patch("huggingface_hub.hf_hub_download", side_effect=fetched), \
                    patch("huggingface_hub.snapshot_download"):
                api = factory.return_value
                api.repo_info.side_effect = lambda repo, repo_type=None, revision=None: SimpleNamespace(sha="d" * 40 if repo_type == "dataset" else "b" * 40)
                target = root / "result/spec.json"
                args = ["load", str(source), "--out", str(target),
                        "--set", 'training=[{"mode":"dp","epsilon":5}]', "--set", "seeds=[3,7]",
                        "--set", "preparation.train_size=12", "--set", "preparation.evaluation_size=4",
                        "--set", "generation.n_prompts=4", "--set", "preparation.selection=shortest",
                        "--set", "preparation.filters.repetition=false"]
                loaded = experiments.main(args)
                self.assertEqual(loaded["student"]["repo_id"], "another/student")
                self.assertEqual(loaded["teacher"]["revision"], SHA)
                self.assertEqual(loaded["preparation"]["selection"], "shortest")
                self.assertFalse(loaded["preparation"]["filters"]["repetition"])
                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(Path(loaded["datasets"][0]["data"]["path"]), (target.parent / "prepared/clean/train.jsonl").resolve())
                runs = experiments.expand_recipe(loaded, base_dir=target.parent, ready=True)
                self.assertEqual(len(runs), 4)
                self.assertEqual({r["training"]["epsilon"] for r in runs}, {5})
                api.repo_info.reset_mock()
                with self.assertRaises(SystemExit):
                    experiments.main(args + ["--set", "preparation.train_size=16"])
                api.repo_info.assert_not_called()

    def test_unrecorded_source_teacher_requires_explicit_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = remote_recipe(root)
            spec = pipeline.read_json(source)
            for name in ("clean", "watermarked"):
                cfg_path = root / "raw" / name / "config.json"
                cfg = pipeline.read_json(cfg_path)
                cfg.pop("model_revision")
                pipeline.atomic_json(cfg_path, cfg)
                spec["preparation"]["sources"][name] = {
                    "data": {"path": str(root / "raw" / name / "generations.jsonl")},
                    "config": {"path": str(cfg_path)}}
            spec["student"]["revision"] = SHA
            with patch("huggingface_hub.HfApi"), self.assertRaisesRegex(ValueError, "unrecorded"):
                prepare_data.resolve_recipe(spec)

    def test_interrupted_first_download_retains_pins_for_retry(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = remote_recipe(root)
            path = root / "experiment/spec.json"
            def fetched(repo_id, filename, **kwargs):
                return str(root / "raw" / ("clean" if repo_id.endswith("/clean") else "watermarked") / filename)
            with patch("huggingface_hub.HfApi") as factory, \
                    patch("huggingface_hub.hf_hub_download", side_effect=fetched), \
                    patch("huggingface_hub.snapshot_download", side_effect=OSError("interrupted")) as snapshots:
                api = factory.return_value
                api.repo_info.side_effect = lambda repo, repo_type=None, revision=None: SimpleNamespace(sha="d" * 40 if repo_type == "dataset" else "b" * 40)
                with self.assertRaises(SystemExit):
                    experiments.main(["load", str(source), "--out", str(path)])
                original = path.read_bytes()
                api.repo_info.reset_mock()
                snapshots.side_effect = None
                experiments.main(["load", str(source), "--out", str(path)])
                self.assertEqual(original, path.read_bytes())
                api.repo_info.assert_not_called()

    def test_load_downloads_and_pins_without_parsing_or_loading_tokenizers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = remote_recipe(root)
            def fetched(repo_id, filename, **kwargs):
                name = "clean" if repo_id.endswith("/clean") else "watermarked"
                return str(root / "raw" / name / filename)
            with patch("huggingface_hub.HfApi") as factory, \
                    patch("huggingface_hub.hf_hub_download", side_effect=fetched), \
                    patch("huggingface_hub.snapshot_download") as snapshots, \
                    patch.object(hf_data, "read_jsonl", side_effect=AssertionError("login node parsed corpus")), \
                    patch.dict("sys.modules", {"transformers": None}), redirect_stdout(io.StringIO()):
                api = factory.return_value
                api.repo_info.side_effect = lambda repo, repo_type=None, revision=None: SimpleNamespace(sha="d" * 40 if repo_type == "dataset" else "b" * 40)
                path = root / "experiment/spec.json"
                spec = experiments.main(["load", str(source), "--out", str(path)])
                self.assertTrue(path.is_file())
                self.assertFalse((path.parent / "prepared").exists())
                self.assertEqual(snapshots.call_count, 2)
                api.repo_info.reset_mock()
                again = experiments.main(["load", str(source), "--out", str(path)])
                self.assertEqual(spec, again)
                api.repo_info.assert_not_called()  # Never silently move to a newer dataset head.
            self.assertEqual(len(experiments.expand_recipe(spec, base_dir=path.parent, ready=True)), 8)

    def test_submission_cache_checks_only_presence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = fixture(root)
            entries = experiments.assigned_entries(experiments.expand_recipe(spec, base_dir=root, ready=True))
            model = root / "model"
            model.mkdir()
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
                (model / name).write_text("fixture")
            with patch("huggingface_hub.snapshot_download", return_value=str(model)), \
                    patch.object(pipeline.importlib.util, "find_spec", return_value=True), \
                    patch.object(pipeline, "load_jsonl", side_effect=AssertionError("login corpus parse")), \
                    patch.object(pipeline, "file_metadata", side_effect=AssertionError("login corpus hash")):
                pipeline.check_cache_presence(entries)
            self.assertFalse((root / "prepared").exists())


HAS_ML = all(importlib.util.find_spec(p) for p in ("torch", "transformers", "tokenizers", "peft", "opacus"))


@unittest.skipUnless(HAS_ML, "ML fixture dependencies unavailable")
class PreparationTests(unittest.TestCase):
    def setUp(self):
        import torch
        from cluster.smoke import fixture as tiny_model
        from transformers import AutoTokenizer
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        tiny_model(self.root / "tiny")
        self.tok = AutoTokenizer.from_pretrained(self.root / "tiny/base")
        self.spec = fixture(self.root)
        self.plans = experiments.expand_recipe(self.spec, base_dir=self.root, ready=True)
        self.description = self.plans[0]["preparation"]
        self.loader = patch("transformers.AutoTokenizer.from_pretrained", return_value=self.tok)
        self.loader.start()

    def tearDown(self):
        self.loader.stop()
        self.temp.cleanup()

    def test_real_preparation_is_disjoint_atomic_reusable_and_preserves_answers(self):
        output = prepare_data.prepare(self.description)
        self.assertTrue(prepare_data.verify_prepared(self.description))
        manifest = pipeline.read_json(output / "data_manifest.json")
        ids = [set(manifest[k]) for k in ("training_ids", "validation_ids", "evaluation_ids")]
        self.assertEqual([len(v) for v in ids], [16, 4, 8])
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
        from student.train import encode_examples
        for name in ("clean", "watermarked"):
            rows = hf_data.read_jsonl(output / name / "train.jsonl", hf_data.ANSWER_FIELDS)
            self.assertTrue(all(len(r["token_ids"]) == 200 for r in rows))
            self.assertEqual(len(encode_examples(rows, self.tok, 384)), 16)
        with patch.object(prepare_data, "load_jsonl", side_effect=AssertionError("must reuse prepared inputs")):
            self.assertEqual(prepare_data.prepare(self.description), output)
        after = experiments.expand_recipe(self.spec, base_dir=self.root, ready=True)
        self.assertEqual(self.plans, after)

    def test_shared_raw_preparation_builds_nested_mixtures_and_trains_one(self):
        from transformers import AutoModelForCausalLM
        from student import train
        spec = copy.deepcopy(self.spec)
        spec["preparation"].update(watermarks=self.description["watermarks"], mixture_fractions=[0, .25, .5, 1])
        core = experiments.expand_recipe(spec, base_dir=self.root, ready=True)
        mechanism = copy.deepcopy(spec)
        mechanism["datasets"] = mechanism["datasets"][1:]
        self.assertEqual(experiments.expand_recipe(mechanism, base_dir=self.root, ready=True)[0]["preparation"],
                         core[0]["preparation"])
        mixed = copy.deepcopy(spec)
        mixed["training"] = [{"mode": "standard"}]
        mixed["datasets"] = [{"name": f"wm-{f * 100:g}pct", "fraction": f,
                              "data": {"path": f"prepared/{prepare_data.mixture_folder(f)}/train.jsonl"},
                              "watermark": self.description["watermarks"]["watermarked"]}
                             for f in (0, .25, .5, 1)]
        plans = experiments.expand_recipe(mixed, base_dir=self.root, ready=True)
        self.assertEqual(plans[0]["preparation"], core[0]["preparation"])
        description = core[0]["preparation"]
        output = prepare_data.prepare(description)
        self.assertTrue(prepare_data.verify_prepared(description))
        original = pipeline.read_json(output / "data_manifest.json")
        all_ids = set(original["training_ids"])
        previous = set()
        for fraction, count in ((0, 0), (.25, 4), (.5, 8), (1, 16)):
            folder = output / prepare_data.mixture_folder(fraction)
            rows = hf_data.read_jsonl(folder / "train.jsonl", hf_data.ANSWER_FIELDS)
            meta = pipeline.read_json(folder / "mixture_manifest.json")
            self.assertEqual({r["question_id"] for r in rows}, all_ids)
            marked = {r["question_id"] for r in rows if r["source"] == "watermarked"}
            self.assertEqual(len(marked), count)
            self.assertTrue(previous <= marked)
            previous = marked
            self.assertEqual(meta["actual_fraction"], fraction)
            self.assertEqual(meta["sources"]["clean"]["data"]["sha256"], original["sources"]["clean"]["data"]["sha256"])
        with patch.object(prepare_data, "load_jsonl", side_effect=AssertionError("must reuse shared preparation")):
            prepare_data.prepare(plans[0]["preparation"])
        plan = next(p for p in plans if p["training"]["watermarked_fraction"] == .5)
        manifest = self.root / "mixed-plan.json"
        pipeline.atomic_json(manifest, plan)
        model = AutoModelForCausalLM.from_pretrained(self.root / "tiny/base")
        run = self.root / "mixed-student"
        with patch.object(train.AutoModelForCausalLM, "from_pretrained", return_value=model):
            train.main(["--manifest", str(manifest), "--run-dir", str(run)])
        self.assertTrue((run / "DONE").is_file())
        path = Path(plan["training"]["data"]["path"])
        path.write_text(path.read_text() + "corruption\n")
        with patch.object(train.AutoModelForCausalLM, "from_pretrained", side_effect=AssertionError("validate before load")):
            with self.assertRaisesRegex(ValueError, "corrupt"):
                train.main(["--manifest", str(manifest), "--run-dir", str(self.root / "refused-mixture")])

    def test_corrupt_or_mismatched_preparation_is_not_overwritten(self):
        output = prepare_data.prepare(self.description)
        changed = {**self.description, "seed": 123}
        with self.assertRaisesRegex(ValueError, "different"):
            prepare_data.prepare(changed)
        with (output / "clean/train.jsonl").open("a") as handle:
            handle.write("corruption\n")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            prepare_data.verify_prepared(self.description)

    def test_interrupted_commit_leaves_no_completed_output_and_retries_cleanly(self):
        with patch.object(prepare_data.os, "rename", side_effect=pipeline.Interrupted()):
            with self.assertRaises(pipeline.Interrupted):
                prepare_data.prepare(self.description)
        self.assertFalse(Path(self.description["output_dir"]).exists())
        self.assertTrue(prepare_data.verify_prepared(self.description) is False)
        prepare_data.prepare(self.description)
        self.assertTrue(prepare_data.verify_prepared(self.description))

    def test_shared_preparation_runs_once_before_training(self):
        work = {"entries": experiments.assigned_entries(self.plans), "repo_root": str(ROOT),
                "runs_root": str(self.root / "students")}
        before = pipeline.progress_digest(work)
        calls = []
        def runner(command, stop, **kwargs):
            calls.append(command)
            prepare_data.main(["--manifest", command[3], "--local"])
        path = self.root / "worker/worklist.json"
        pipeline.prepare_worklist(work, path, pipeline.Stop(), runner=runner, local=True)
        pipeline.prepare_worklist(work, path, pipeline.Stop(), runner=runner, local=True)
        self.assertEqual(len(calls), 1)
        self.assertNotEqual(before, pipeline.progress_digest(work))

    def test_source_metadata_changes_are_detected(self):
        path = Path(self.description["sources"]["clean"]["config"]["path"])
        cfg = pipeline.read_json(path)
        cfg["delta"] = 3
        pipeline.atomic_json(path, cfg)
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            prepare_data.prepare(self.description)

    def test_selection_and_filters_are_recipe_controlled(self):
        random_output = prepare_data.prepare(self.description)
        random_manifest = pipeline.read_json(random_output / "data_manifest.json")
        spec = copy.deepcopy(self.spec)
        spec["preparation"].update(selection="shortest", output_dir="shortest")
        for dataset, name in zip(spec["datasets"], ("clean", "watermarked")):
            dataset["data"] = {"path": f"shortest/{name}/train.jsonl"}
        spec["validation"] = {"path": "shortest/validation.jsonl"}
        spec["generation"]["prompts"] = {"path": "shortest/evaluation.jsonl"}
        description = prepare_data.describe(spec, self.root, ready=True)
        output = prepare_data.prepare(description)
        shortest = pipeline.read_json(output / "data_manifest.json")
        self.assertNotEqual(random_manifest["training_ids"], shortest["training_ids"])
        self.assertEqual(shortest["selection_bias"], "length-based selection")
        spec["preparation"]["filters"] = {"min_answer_tokens": 201}
        blocked = prepare_data.describe(spec, self.root, ready=True)
        blocked["output_dir"] = str(self.root / "blocked")
        with self.assertRaisesRegex(ValueError, "found 0"):
            prepare_data.prepare(blocked)

    def test_prepared_manifest_trains_a_real_tiny_student_and_keeps_provenance(self):
        from transformers import AutoModelForCausalLM
        from student import train
        prepare_data.prepare(self.description)
        plan = self.plans[0]
        manifest = self.root / "plan.json"
        pipeline.atomic_json(manifest, plan)
        model = AutoModelForCausalLM.from_pretrained(self.root / "tiny/base")
        run = self.root / "trained"
        with patch.object(train.AutoModelForCausalLM, "from_pretrained", return_value=model):
            train.main(["--manifest", str(manifest), "--run-dir", str(run)])
        cfg = pipeline.read_json(run / "config.json")
        self.assertEqual(cfg["preparation"], self.description)
        self.assertEqual(cfg["scientific_config"]["preparation_hash"], experiments.canonical_hash(self.description))
        self.assertTrue((run / "DONE").is_file())
        path = Path(plan["training"]["data"]["path"])
        path.write_text(path.read_text() + "corruption\n")
        with patch.object(train.AutoModelForCausalLM, "from_pretrained", side_effect=AssertionError("validate before model load")):
            with self.assertRaisesRegex(ValueError, "corrupt"):
                train.main(["--manifest", str(manifest), "--run-dir", str(self.root / "refused")])


if __name__ == "__main__":
    unittest.main()
