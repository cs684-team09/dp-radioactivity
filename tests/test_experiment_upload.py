"""Single-repository configuration and worker publication. No Slurm or HF calls."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import experiments
import pipeline

ROOT = Path(__file__).resolve().parents[1]


class ExperimentPublicationTests(unittest.TestCase):
    def test_destination_does_not_change_scientific_identities(self):
        spec = json.loads((ROOT / "experiments/specs/core.json").read_text())
        original = experiments.expand_recipe(spec)
        spec["output_repo"] = "fixture/complete-study"
        changed = experiments.expand_recipe(spec)
        self.assertEqual(len(changed), 24)
        for left, right in zip(original, changed):
            for key in ("training_hash", "generation_hash", "detection_hash"):
                self.assertEqual(left[key], right[key])
            self.assertIsNone(right["output_repo"])
            self.assertEqual(right["experiment_repo"], "fixture/complete-study")
        spec["output_repo_prefix"] = "fixture/per-run"
        with self.assertRaisesRegex(ValueError, "choose output_repo"):
            experiments.expand_recipe(spec)
        spec["output_repo_prefix"] = None
        spec["output_repo"] = "invalid"
        with self.assertRaisesRegex(ValueError, "namespace"):
            experiments.expand_recipe(spec)

    def test_one_complete_assignment_and_no_per_run_upload_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = json.loads((ROOT / "experiments/specs/core.json").read_text())
            spec["output_repo"] = "fixture/complete-study"
            source = root / "recipe.json"
            pipeline.atomic_json(source, spec)
            work = experiments.make_worklist([source], root / "students")
            self.assertEqual(work["experiment_repo"], "fixture/complete-study")
            self.assertEqual(len(work["entries"]), 24)
            for entry in work["entries"]:
                self.assertFalse(any(op.startswith("upload:") for op, _ in
                                     pipeline.stage_commands(work, entry, root / "worker")))
            for options in ({"num_shards": 4}, {"seed": 0}, {"run_id": work["entries"][0]["run_id"]}):
                with self.assertRaisesRegex(ValueError, "complete unsharded"):
                    experiments.make_worklist([source], root / "students", **options)

    def test_worker_aggregates_then_publishes_outside_worker_lock(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            path = root / "worker/worklist.json"
            path.parent.mkdir()
            work = {"repo_root": str(ROOT), "runs_root": str(root / "students"), "entries": [],
                    "experiment_repo": "fixture/study", "continuation": "none"}
            state = {"state": "compute_complete", "runs": {}}
            calls = []
            def runner(command, stop, **kwargs):
                calls.append(Path(command[1]).name)
                if calls[-1] == "aggregate.py":
                    Path(command[-1]).write_text("record_type,status\nindividual,complete\n")
                else:
                    # This would fail if pipeline still held its worker lock.
                    with pipeline.locked(path.parent / ".worker.lock"):
                        pipeline.atomic_json(path.parent / "experiment_upload_receipt.json",
                                             {"repo": "fixture/study", "commit_oid": "mock-commit"})
                        pipeline.atomic_json(path.parent / "status.json", {**state, "state": "fully_complete"})
            with patch.object(pipeline, "load_worklist", return_value=work), \
                    patch.object(pipeline, "prepare_worklist"), patch.object(pipeline, "validate_worker_inputs"), \
                    patch.object(pipeline, "run_pipeline", return_value=state), patch.object(pipeline, "run_child", side_effect=runner):
                self.assertEqual(pipeline.main(["--work-list", str(path), "--local"]), 0)
            self.assertEqual(calls, ["aggregate.py", "upload.py"])

    def test_failed_network_and_upload_warning_preserve_compute_without_continuation(self):
        for failure in (RuntimeError("offline"), pipeline.Interrupted("upload-time warning")):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                root = Path(directory)
                path = root / "worklist.json"
                state = {"state": "compute_complete", "runs": {"run": {"state": "compute_complete"}}}
                pipeline.atomic_json(root / "status.json", state)
                work = {"repo_root": str(ROOT), "runs_root": str(root), "experiment_repo": "fixture/study"}
                with patch.object(pipeline, "run_child", side_effect=failure), \
                        patch.object(pipeline, "arrange_continuation", side_effect=AssertionError("must not requeue")):
                    pipeline.publish_experiment(work, path, pipeline.Stop())
                saved = pipeline.read_json(root / "status.json")
                self.assertEqual(saved["state"], "upload_pending")
                self.assertEqual(saved["runs"], state["runs"])
                self.assertIn("--experiment", saved["pending_uploads"][0])
