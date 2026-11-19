"""Local/mocked worker checks. No Slurm command or HF network call is executed."""
import copy
import hashlib
import importlib.util
import io
import json
import os
import signal
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import getpass
from types import SimpleNamespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import experiments
import pipeline


ROOT = Path(__file__).resolve().parents[1]


def core_spec():
    spec = json.loads((ROOT / "tests/fixtures/specs/core.json").read_text())
    spec["output_repo"] = None
    return spec


def core():
    spec = core_spec()
    # These worker tests exercise the retained, explicit per-run upload mode.
    spec["output_repo_prefix"] = "fixture/student"
    return experiments.expand_recipe(spec)


def work(entries, root):
    return {"repo_root": str(ROOT), "runs_root": str(root / "runs"), "entries": entries,
            "assignment_hash": "f" * 64, "continuation": "dependent"}


class AssignmentTests(unittest.TestCase):
    def test_proof_is_tied_to_mode_account_source_and_cluster(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proof.json"
            proof = {"state": "passed", "continuation": "requeue", "owner": getpass.getuser(),
                     "code_files": pipeline.code_files(), "cluster": "cook-test", "cuda": "test-only",
                     "signal_observed": True, "checkpoint_resume_verified": True, "continuation_observed": True,
                     "duplicate_prevention_verified": True}
            pipeline.atomic_json(path, proof)
            with patch.object(experiments, "slurm_cluster", return_value="cook-test"):
                self.assertEqual(experiments.check_proof(path, "requeue"), proof)
                with self.assertRaisesRegex(ValueError, "requires"):
                    experiments.check_proof(path, "dependent")
            with patch.object(experiments, "slurm_cluster", return_value="other-cluster"):
                with self.assertRaisesRegex(ValueError, "different Slurm cluster"):
                    experiments.check_proof(path, "requeue")

    def test_smoke_dry_run_is_opt_in_and_short(self):
        from cluster import smoke
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                patch.object(subprocess, "check_output", side_effect=AssertionError("must not submit")):
            command = smoke.main(["submit", "--directory", directory, "--continuation", "requeue", "--dry-run"])
            self.assertIn("--time=00:05:00", command)
            self.assertIn("--signal=B:USR1@120", command)
            self.assertIn("--requeue", command)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_balanced_sorted_round_robin_and_dynamic_size(self):
        plans = core()
        shards = [experiments.assigned_entries(plans, i, 4) for i in range(4)]
        self.assertEqual([len(s) for s in shards], [6, 6, 6, 6])
        ids = [e["training_hash"] for shard in shards for e in shard]
        self.assertEqual(len(set(ids)), 24)
        ordered = experiments.assigned_entries(plans)
        self.assertEqual(shards[1], ordered[1::4])
        self.assertEqual(experiments.assigned_entries(plans + plans), ordered)
        changed = copy.deepcopy(plans[0])
        changed["detection"]["budgets"] = [123]
        entries = experiments.assigned_entries(plans + [changed])
        self.assertEqual(len(entries), 24)
        self.assertEqual(sum(len(e["plans"]) for e in entries), 25)
        with self.assertRaises(ValueError):
            experiments.assigned_entries(plans, 4, 4)

    def test_dry_run_has_no_side_effects_and_one_allocation(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(subprocess, "check_output", side_effect=AssertionError("Slurm/network")):
            output = io.StringIO()
            source = Path(directory) / "fixture.json"
            pipeline.atomic_json(source, core_spec())
            runs = Path(directory) / "runs"
            with redirect_stdout(output):
                result = experiments.main(["submit", str(source), "--runs-root", str(runs),
                                           "--shard-index", "1", "--num-shards", "4", "--dry-run"])
            self.assertEqual(len(result["entries"]), 6)
            self.assertFalse(runs.exists())
            command = output.getvalue()
            self.assertIn("--nodes=1 --gres=gpu:1 --ntasks=1", command)
            self.assertNotIn("--array", command)
            self.assertIn("--signal=B:USR1@600", command)

    def test_frozen_worklist_ignores_recipe_edits_and_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = root / "spec.json"
            pipeline.atomic_json(spec, core_spec())
            value = experiments.make_worklist([spec], root, shard_index=1, num_shards=4)
            value["inputs"] = []
            value["worklist_hash"] = experiments.canonical_hash(value)
            path = root / "worklist.json"
            pipeline.atomic_json(path, value)
            spec.write_text("{}")
            self.assertEqual(pipeline.load_worklist(path), value)
            value["entries"].pop()
            pipeline.atomic_json(path, value)
            with self.assertRaisesRegex(ValueError, "modified"):
                pipeline.load_worklist(path)

    def test_submission_records_acceptance_prevents_duplicate_and_requires_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recipe = core_spec()
            def pin(value):
                if isinstance(value, dict):
                    return {k: "a" * 40 if k == "revision" else pin(v) for k, v in value.items()}
                return [pin(v) for v in value] if isinstance(value, list) else value
            path = root / "recipe.json"
            path.write_text(json.dumps(pin(recipe)))
            args = ["submit", str(path), "--runs-root", str(root), "--seed", "0", "--continuation", "none"]
            with patch.object(pipeline, "check_cache_presence"), patch.object(experiments, "check_storage"), \
                    patch.object(experiments, "PERSON_SUBMIT_LOCK", root / "person.lock"), \
                    patch.object(experiments.shutil, "which", return_value="/mock/slurm"), \
                    patch.object(experiments, "slurm_jobs", return_value=[]), \
                    patch.object(subprocess, "check_output", return_value="123;cluster\n") as execute, redirect_stdout(io.StringIO()):
                receipt = experiments.main(args)
                self.assertEqual(receipt["job_id"], "123")
                self.assertEqual(len(list((root / "workers").glob("*/worklist.json"))), 1)
                self.assertIn("--no-requeue", execute.call_args.args[0])
                with patch.object(experiments, "slurm_jobs", return_value=[["123", "dpw-test", "RUNNING"]]):
                    with self.assertRaises(SystemExit):
                        experiments.main(args)
                with self.assertRaises(SystemExit):
                    experiments.main(args[:-1] + ["requeue"])
                # --max-active-jobs lets one person run several workers (one per shard) at the same time.
                with patch.object(experiments, "slurm_jobs", return_value=[["123", "dpw-test", "RUNNING"]]):
                    receipt = experiments.main(args + ["--wave", "second", "--max-active-jobs", "2"])
                    self.assertEqual(receipt["state"], "accepted")
                    with self.assertRaises(SystemExit):
                        experiments.main(args + ["--wave", "third", "--max-active-jobs", "1"])
                self.assertEqual(len(list((root / "workers").glob("*/worklist.json"))), 2)


class ContinuationTests(unittest.TestCase):
    def test_batch_shell_waits_after_warning_and_preserves_child_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = root / "child.py"
            child.write_text("import signal,time,pathlib,sys\n"
                f"root=pathlib.Path({str(root)!r})\n"
                "stop=[]\nsignal.signal(signal.SIGUSR1,lambda *_: stop.append(True))\n"
                "(root/'ready').touch()\nwhile not stop: time.sleep(.01)\n"
                "time.sleep(.2)\n(root/'exited').touch()\nsys.exit(7)\n")
            executable = root / "python"
            executable.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(child))}\n")
            executable.chmod(0o755)
            shell = root / "worker.sh"
            tail = (ROOT / "cluster/pipeline.sbatch").read_text().split('PID=""', 1)[1]
            shell.write_text('#!/bin/bash\nset -eo pipefail\nPID=""' + tail)
            process = subprocess.Popen(["bash", str(shell)], env={**os.environ, "PATH": str(root) + os.pathsep + os.environ["PATH"]})
            for _ in range(200):
                if (root / "ready").exists():
                    break
                time.sleep(.01)
            process.send_signal(signal.SIGUSR1)
            self.assertEqual(process.wait(timeout=5), 7)
            self.assertTrue((root / "exited").exists())

    def test_single_dependent_successor_waits_for_predecessor(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, SLURM_JOB_ID="123", SLURM_RESTART_COUNT="0"):
            path = Path(directory) / "worklist.json"
            value = work([], Path(directory))
            calls = []
            def execute(command, **_):
                calls.append(command)
                return "124\n"
            receipt = pipeline.arrange_continuation(value, path, execute=execute)
            self.assertEqual(receipt["successor"], "124")
            self.assertIn("--dependency=afterany:123", calls[0])
            self.assertEqual(pipeline.arrange_continuation(value, path, execute=execute), receipt)
            self.assertEqual(len(calls), 1)

    def test_requeue_same_id_each_restart_and_no_blind_retry(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, SLURM_JOB_ID="123", SLURM_RESTART_COUNT="0"):
            path = Path(directory) / "worklist.json"
            value = {**work([], Path(directory)), "continuation": "requeue"}
            calls = []
            def execute(command, **_):
                calls.append(command)
                return ""
            pipeline.arrange_continuation(value, path, execute=execute)
            self.assertEqual(calls, [["scontrol", "requeue", "123"]])
            self.assertIn("--requeue", pipeline.sbatch_command(value, path))
            with patch.dict(os.environ, SLURM_RESTART_COUNT="1"):
                def disconnected(*args, **kwargs):
                    raise subprocess.CalledProcessError(1, args[0])
                with self.assertRaises(subprocess.CalledProcessError):
                    pipeline.arrange_continuation(value, path, execute=disconnected)
                with self.assertRaisesRegex(ValueError, "ambiguous"):
                    pipeline.arrange_continuation(value, path, execute=execute)
            self.assertEqual(len(calls), 1)

    def test_signal_child_releases_lock_before_continuation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "child.py"
            script.write_text("import fcntl,signal,time,pathlib,sys\n"
                "p=pathlib.Path(sys.argv[1]); f=(p/'lock').open('a'); fcntl.flock(f,fcntl.LOCK_EX)\n"
                "signal.signal(signal.SIGTERM,lambda *_: sys.exit(0))\n"
                "(p/'ready').touch()\nwhile True: time.sleep(.01)\n")
            stop = pipeline.Stop()
            def warn():
                for _ in range(200):
                    if (root / "ready").exists():
                        stop.receive(signal.SIGUSR1, None)
                        return
                    time.sleep(.01)
            thread = threading.Thread(target=warn)
            thread.start()
            with self.assertRaises(pipeline.Interrupted):
                pipeline.run_child([sys.executable, str(script), str(root)], stop, grace=2)
            thread.join()
            with pipeline.locked(root / "lock"):
                pass


class WorkerTests(unittest.TestCase):
    def test_manual_term_never_arranges_continuation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = {**work([], root), "inputs": []}
            fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1))
            def interrupted(value, path, stop, **kwargs):
                stop.receive(signal.SIGTERM, None)
                raise pipeline.Interrupted()
            with patch.object(pipeline, "load_worklist", return_value=value), \
                    patch.object(pipeline, "cached_inputs", return_value=[]), \
                    patch.object(pipeline, "run_pipeline", side_effect=interrupted), \
                    patch.object(pipeline, "arrange_continuation", side_effect=AssertionError("canceled job must not restart")), \
                    patch.dict(os.environ, SLURM_JOB_ID="123"), patch.dict(sys.modules, {"torch": fake_torch}):
                self.assertEqual(pipeline.main(["--work-list", str(root / "worklist.json")]), 75)

    def simulate(self, failure=None, interrupt=False):
        entries = experiments.assigned_entries(core())[:2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value, completed, calls = work(entries, root), set(), []
            path = root / "worklist.json"
            def trained(run, entry):
                return (entry["run_id"], "train") in completed
            def evaluated(run, plan, snapshots):
                return (plan["run_id"], "evaluate") in completed
            def uploaded(run, repo):
                return (Path(run).name, "upload") in completed
            def runner(command, stop, **_):
                name = Path(command[command.index("--run-dir") + 1]).name if "--run-dir" in command else \
                    Path(command[command.index("--train-run") + 1]).name if "--train-run" in command else Path(command[2]).name
                stage = "train" if "--run-dir" in command else "evaluate" if "--train-run" in command else "upload"
                calls.append((name, stage))
                if failure == stage and name == entries[0]["run_id"]:
                    raise RuntimeError("simulated unexpected error")
                completed.add((name, stage))
                if interrupt and len(calls) == 1:
                    raise pipeline.Interrupted()
            with patch.object(pipeline, "training_complete", side_effect=trained), \
                    patch.object(pipeline, "evaluation_complete", side_effect=evaluated), \
                    patch.object(pipeline, "upload_complete", side_effect=uploaded):
                if interrupt:
                    with self.assertRaises(pipeline.Interrupted):
                        pipeline.run_pipeline(value, path, pipeline.Stop(), runner=runner)
                result = pipeline.run_pipeline(value, path, pipeline.Stop(), runner=runner)
                before = list(calls)
                pipeline.run_pipeline(value, path, pipeline.Stop(), runner=runner)
                self.assertEqual(calls, before)  # Failed stages and completed compute are not retried.
                if failure == "train":
                    pipeline.run_pipeline(value, path, pipeline.Stop(), runner=runner, retry_failed=True)
                    self.assertEqual(len(calls), len(before) + 1)
                return entries, result, calls

    def test_resume_skips_completed_training_and_finishes_list(self):
        entries, result, calls = self.simulate(interrupt=True)
        self.assertEqual(calls.count((entries[0]["run_id"], "train")), 1)
        self.assertEqual(result["state"], "fully_complete")

    def test_failure_continues_independent_work_without_automatic_retry(self):
        entries, result, calls = self.simulate(failure="train")
        self.assertEqual(result["state"], "failed")
        self.assertIn((entries[1]["run_id"], "evaluate"), calls)

    def test_upload_failure_preserves_compute_and_reports_pending(self):
        # Pending uploads are attempted once per explicit invocation, never in an endless loop.
        entries = experiments.assigned_entries(core())[:1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "worklist.json"
            calls = []
            with patch.object(pipeline, "training_complete", return_value=True), \
                    patch.object(pipeline, "evaluation_complete", return_value=True), \
                    patch.object(pipeline, "upload_complete", return_value=False):
                def offline(command, *_args, **_kwargs):
                    calls.append(command)
                    raise RuntimeError("network unavailable")
                result = pipeline.run_pipeline(work(entries, root), path, pipeline.Stop(), runner=offline)
            self.assertEqual(result["state"], "upload_pending")
            self.assertEqual(len(calls), 1)
            item = result["runs"][entries[0]["training_hash"]]
            self.assertIn("python upload.py", item["pending_uploads"][0])

    def test_worker_lock_and_uploads_only_prevent_duplicate_compute(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with pipeline.locked(root / "lock"):
                with self.assertRaisesRegex(ValueError, "another worker"):
                    with pipeline.locked(root / "lock"):
                        pass
            entries = experiments.assigned_entries(core())[:1]
            with patch.object(pipeline, "training_complete", return_value=False):
                result = pipeline.run_pipeline(work(entries, root), root / "worklist.json", pipeline.Stop(), uploads_only=True,
                                               runner=lambda *a, **k: self.fail("compute must not run"))
            self.assertEqual(result["state"], "failed")

    def test_progress_digest_ignores_checkpoint_rewrite_at_same_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = experiments.assigned_entries(core())[:1]
            value = work(entries, root)
            run = Path(value["runs_root"]) / entries[0]["run_id"]
            before = pipeline.progress_digest(value)
            pipeline.atomic_json(run / "checkpoint_info.json", {"step": 1, "epsilon": 1.2})
            after = pipeline.progress_digest(value)
            self.assertNotEqual(before, after)
            pipeline.atomic_json(run / "checkpoint_info.json", {"step": 1, "epsilon": 1.2})
            self.assertEqual(after, pipeline.progress_digest(value))


HAS_ML = all(importlib.util.find_spec(p) for p in ("torch", "transformers", "peft", "opacus", "scipy"))


@unittest.skipUnless(HAS_ML, "ML dependencies unavailable")
class LocalSmokeTests(unittest.TestCase):
    def test_artifact_pipeline_interrupt_resume_and_mocked_publication(self):
        from cluster import smoke
        from hf_data import file_metadata
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            smoke.fixture(root)
            training = {**experiments.TRAIN_DEFAULTS, "epochs": 1., "batch_size": 2, "micro_batch_size": 2,
                        "lora_r": 2, "lora_alpha": 4, "lora_dropout": .2, "max_len": 128,
                        "mode": "dp", "epsilon": 3., "seed": 0, "data": {"path": str(root / "teacher/train.jsonl")},
                        "model": {"repo_id": str(root / "base"), "revision": None},
                        "teacher": {"repo_id": str(root / "base"), "revision": None}}
            th = experiments.canonical_hash(training)
            generation = {**experiments.GEN_DEFAULTS, "batch_size": 1, "max_new_tokens": 8,
                          "prompts": {"path": str(root / "evaluation.jsonl")}}
            detection = {**experiments.DETECT_DEFAULTS, "budgets": [1, 3], "min_tokens": 1, "min_answer_tokens": 0,
                         "watermark": {"algorithm": "kgw", "parameters": {"delta": 2, "gamma": .25, "key": 15485863}}}
            plan = {"training": training, "training_hash": th, "generation": generation,
                    "generation_hash": experiments.canonical_hash(generation), "detection": detection,
                    "detection_hash": experiments.canonical_hash(detection), "snapshot_epochs": [.5, 1],
                    "validation": {"path": str(root / "validation.jsonl")}, "run_id": "tiny", "output_repo": "team/test"}
            entry = {"run_id": "tiny", "training_hash": th, "plans": [plan], "snapshot_epochs": [.5, 1]}
            value = work([entry], root)
            inputs = pipeline.cached_inputs([entry])
            self.assertTrue(inputs)
            worker = root / "worker/worklist.json"
            calls, interrupted = [], []
            def runner(command, stop, **kwargs):
                calls.append(command)
                if command[1] == "upload.py":
                    from upload import upload_plan
                    _, files = upload_plan(command[2], "team/test")
                    digest = experiments.canonical_hash({k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())})
                    pipeline.atomic_json(Path(command[2]) / "upload_receipt.json", {
                        "repo": "team/test", "private": True, "commit_oid": "mock-commit", "artifact_hash": digest})
                    return
                if "student.train" in command and not interrupted:
                    interrupted.append(True)
                    pipeline.run_child(command + ["--stop-after-step", "2"], stop, **kwargs)
                    raise pipeline.Interrupted()
                pipeline.run_child(command, stop, **kwargs)
            with self.assertRaises(pipeline.Interrupted):
                pipeline.run_pipeline(value, worker, pipeline.Stop(), runner=runner)
            result = pipeline.run_pipeline(value, worker, pipeline.Stop(), runner=runner)
            self.assertEqual(result["state"], "fully_complete")
            self.assertTrue(pipeline.upload_complete(root / "runs/tiny", "team/test"))
            before = len(calls)
            pipeline.run_pipeline(value, worker, pipeline.Stop(), runner=runner)
            self.assertEqual(before, len(calls))
            self.assertEqual(len([c for c in calls if "student.train" in c]), 2)
            with patch.object(pipeline.importlib.util, "find_spec", return_value=None):
                with self.assertRaisesRegex(ValueError, "missing packages"):
                    pipeline.cached_inputs([entry])
            (root / "base/tokenizer.json").unlink()
            with self.assertRaisesRegex(ValueError, "cache missing"):
                pipeline.cached_inputs([entry])

    def test_real_signal_private_checkpoint_resume_and_evaluation_artifacts(self):
        from cluster import smoke
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stop = pipeline.Stop()
            def warn():
                for _ in range(1500):
                    if (root / "signal-ready.json").exists():
                        stop.receive(signal.SIGUSR1, None)
                        return
                    time.sleep(.02)
            thread = threading.Thread(target=warn)
            thread.start()
            command = [sys.executable, "-m", "cluster.smoke", "child", "--directory", str(root), "--hold"]
            with self.assertRaises(pipeline.Interrupted):
                pipeline.run_child(command, stop, grace=10)
            thread.join()
            import torch
            ck = torch.load(root / "resumed" / "ckpt.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ck["step"], 1)
            pipeline.atomic_json(root / "checkpoint-before.json", {"step": ck["step"], "accountant_history": ck["accountant"]["history"]})
            self.assertEqual(pipeline.read_json(root / "resumed" / "checkpoint_info.json")["step"], 1)
            for name in ("resumed", "reference"):
                pipeline.run_child([sys.executable, "-m", "cluster.smoke", "child", "--directory", str(root),
                                    "--run-name", name], pipeline.Stop())
            self.assertAlmostEqual(smoke.verify_resume(root), 3, delta=.011)
            # Reuse the real Phase 1 manifest shape, with entirely local tiny model/data references.
            cfg = pipeline.read_json(root / "resumed" / "config.json")
            entry = {"training_hash": cfg["training_hash"], "snapshot_epochs": [.5, 1]}
            self.assertTrue(pipeline.training_complete(root / "resumed", entry))
            from evaluate import main as evaluate
            evaluate(["--train-run", str(root / "resumed"), "--snapshots", "all", "--batch-size", "1",
                      "--max-new-tokens", "8", "--min-answer-tokens", "0", "--min-tokens", "1", "--budgets", "1", "3"])
            plan = {"training_hash": cfg["training_hash"], "validation": cfg["sources"]["validation"]["reference"],
                    "generation": {**experiments.GEN_DEFAULTS, "batch_size": 1, "max_new_tokens": 8,
                                   "prompts": cfg["sources"]["evaluation"]["reference"]},
                    "detection": {**experiments.DETECT_DEFAULTS, "budgets": [1, 3], "min_tokens": 1,
                                  "min_answer_tokens": 0, "watermark": {"algorithm": "kgw", "parameters": {
                                      "delta": 2, "gamma": .25, "key": 15485863}}}}
            self.assertTrue(pipeline.evaluation_complete(root / "resumed", plan, [.5, 1]))
            index = pipeline.read_json(root / "resumed/evaluation_index.json")
            collection = Path(next(r for r in index["evaluations"] if r["target"] == "final")["generation_dir"])
            (collection / "DONE").unlink()
            with (collection / "generations.jsonl").open("ab") as f:
                f.write(b'{"torn":')
            self.assertFalse(pipeline.evaluation_complete(root / "resumed", plan, [.5, 1]))
            from student import generate
            with patch.object(generate, "load_target_model", side_effect=AssertionError("complete answers must be reused")):
                evaluate(["--train-run", str(root / "resumed"), "--snapshots", "all", "--batch-size", "1",
                          "--max-new-tokens", "8", "--min-answer-tokens", "0", "--min-tokens", "1", "--budgets", "1", "3"])
            self.assertTrue(pipeline.evaluation_complete(root / "resumed", plan, [.5, 1]))
            changed = copy.deepcopy(plan)
            changed["detection"]["budgets"] = [999]
            self.assertFalse(pipeline.evaluation_complete(root / "resumed", changed, [.5, 1]))


if __name__ == "__main__":
    unittest.main()
