import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipeline import Interrupted
from quality_job import worker


class QualityJobTests(unittest.TestCase):
    def run_worker(self, runner, progress):
        work = {"prompts": {"repo_id": "team/data", "filename": "heldout.jsonl", "revision": "0" * 40},
                "student": {"revision": "1" * 40}, "teacher": {"repo_id": "team/teacher", "revision": "2" * 40},
                "n_prompts": 128, "continuation": "requeue"}
        torch = Mock()
        torch.cuda.device_count.return_value = 1
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"SLURM_JOB_ID": "1"}), \
             patch.dict("sys.modules", {"torch": torch}), patch("quality_job.signal.signal"), \
             patch("quality_job.validate_work", return_value=work), patch("quality_job.run_child", runner), \
             patch("quality_job.progress", side_effect=progress), patch("quality_job.arrange_continuation") as requeue:
            result = worker(Path(tmp) / "worklist.json")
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


if __name__ == "__main__":
    unittest.main()
