import csv
import json
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipeline import Interrupted
from quality_job import combine_reports, extend_answers, select_shard, submit_stages, worker


class QualityJobTests(unittest.TestCase):
    def run_worker(self, runner, progress, *, extras=None, stage="serial", shard=None):
        work = {"prompts": {"repo_id": "team/data", "filename": "heldout.jsonl", "revision": "0" * 40},
                "student": {"revision": "1" * 40}, "teacher": {"repo_id": "team/teacher", "revision": "2" * 40},
                "n_prompts": 128, "continuation": "requeue"}
        work.update(extras or {})
        torch = Mock()
        torch.cuda.device_count.return_value = 1
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"SLURM_JOB_ID": "1"}), \
             patch.dict("sys.modules", {"torch": torch}), patch("quality_job.signal.signal"), \
             patch("quality_job.validate_work", return_value=work), patch("quality_job.run_child", runner), \
             patch("quality_job.progress", side_effect=progress), patch("quality_job.arrange_continuation") as requeue:
            result = worker(Path(tmp) / "worklist.json", stage, shard)
            return result, requeue.call_count

    def test_worker_generates_scores_then_publishes_online(self):
        run_child = Mock()
        self.assertEqual(self.run_worker(run_child, [0]), (0, 0))
        commands = [call.args[0] for call in run_child.call_args_list]
        self.assertIn("teacher.generate", commands[0])
        self.assertEqual(commands[1][2], "score")
        self.assertEqual(commands[2][2], "publish")
        self.assertTrue(run_child.call_args_list[2].kwargs["online"])

    def test_time_limit_requeues_only_after_progress(self):
        def interrupted(command, stop, **kwargs):
            stop.receive(signal.SIGUSR1, None)
            raise Interrupted()
        self.assertEqual(self.run_worker(interrupted, [0, 1]), (0, 1))
        self.assertEqual(self.run_worker(interrupted, [0, 0]), (75, 0))

    def test_extension_uses_saved_evaluation_settings_and_resumes_per_run(self):
        work = {"run_plans": {"/tmp/saved-model": {"training_hash": "run-hash", "generation": {}}},
                "checkpoints": ["base", "epoch-1", "epoch-3", "final"], "score_prompts": 500}
        with tempfile.TemporaryDirectory() as tmp, patch("quality_job.run_child") as run:
            extend_answers(work, Path(tmp), Mock())
            extend_answers(work, Path(tmp), Mock())
            run.assert_called_once()
            command = run.call_args.args[0]
            self.assertEqual(command[1:4], ["evaluate.py", "--train-run", "/tmp/saved-model"])
            self.assertEqual(command[-8:], ["--n-prompts", "500", "--intermediate-prompts", "500",
                                           "--snapshots", "epoch-1", "epoch-3", "final"])

    def test_parallel_dependencies_and_per_worker_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "worklist.json"
            execute = Mock(side_effect=["101\n", "102\n", "103\n", "104\n", "105\n", "106\n"])
            work = {"parallel_limit": 2, "runs": [f"/saved/student-{i}" for i in range(4)]}
            jobs = submit_stages(work, path, path.parent / "submission.json", execute=execute)
            commands = [call.args[0] for call in execute.call_args_list]
            self.assertEqual(jobs["publish"], "106")
            self.assertIn("--dependency=afterok:101", commands[1])
            self.assertIn("--dependency=afterok:101,afterany:102", commands[3])
            self.assertIn("--dependency=afterok:101,afterany:103", commands[4])
            self.assertTrue(all("--gres=gpu:1" in cmd for cmd in commands[:5]))
            self.assertIn("--dependency=afterok:102:103:104:105", commands[-1])
            self.assertFalse(any("--gres" in opt for opt in commands[-1]))
            shard, out = select_shard(work, path.parent, 2)
            self.assertEqual(shard["runs"], ["/saved/student-2"])
            self.assertEqual(out.name, "student-2")

    def test_shard_scores_without_regenerating_teacher_or_publishing(self):
        runner = Mock()
        extras = {"parallel_limit": 2, "runs": ["/saved/student-1", "/saved/student-2"]}
        self.assertEqual(self.run_worker(runner, [0], extras=extras, stage="shard", shard=1), (0, 0))
        runner.assert_called_once()
        self.assertEqual(runner.call_args.args[0][2], "score")
        self.assertEqual(runner.call_args.args[0][-2:], ["--shard", "1"])

    def test_merge_checks_that_every_worker_scored_identical_questions(self):
        work = {"checkpoints": ["base", "final"], "runs": ["/saved/student-1", "/saved/student-2"]}
        ids = [9, 2]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "shared-questions.json").write_text(json.dumps(ids))
            for run in work["runs"]:
                folder = out / "workers" / Path(run).name
                folder.mkdir(parents=True)
                summary = {"question_ids": ids, "metrics": {},
                           "checkpoints": [{"run": run, "checkpoint": label, "n_answers": 2}
                                           for label in work["checkpoints"]]}
                (folder / "summary.json").write_text(json.dumps(summary))
                with (folder / "per-answer.csv").open("w", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["run", "checkpoint", "question_id"])
                    writer.writerows((run, label, qid) for label in work["checkpoints"] for qid in ids)
            combine_reports(work, out)
            self.assertEqual(len(json.loads((out / "summary.json").read_text())["checkpoints"]), 4)
            self.assertEqual(len((out / "per-answer.csv").read_text().splitlines()), 9)
            summary["question_ids"] = [2, 9]
            (folder / "summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "differently sampled"):
                combine_reports(work, out)


if __name__ == "__main__":
    unittest.main()
