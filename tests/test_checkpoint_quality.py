import csv
import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

import checkpoint_quality as quality
from experiments import canonical_hash
from hf_data import file_metadata


GRADE = {"score": 2, "plausible_alternative": False, "questionable_reference": False, "reason": "Same ideas."}


def write_json(path, value):
    path.write_text(json.dumps(value))


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class Values(list):
    def tolist(self):
        return self


class CheckpointQualityTests(unittest.TestCase):
    def make_run(self, root):
        entries = []
        for target, ids in (("epoch-1", [7, 2]), ("final", [7, 2, 19])):
            directory = root / target
            directory.mkdir(parents=True)
            protocol = {"checkpoint_hash": target, "prompts_source": "heldout"}
            identity = canonical_hash(protocol)
            rows = [{"question_id": qid, "question": f"Question {qid}?",
                     "answer": "a new explanation" if target == "final" and qid == 2 else "same explanation",
                     "prompt_index": order, "generation_hash": identity, "checkpoint_hash": target,
                     "token_ids": [1], "finished_with_eos": True, "num_answer_tokens": 1}
                    for order, qid in enumerate(ids)]
            write_rows(directory / "generations.jsonl", rows)
            write_json(directory / "config.json", {"generation_input": protocol, "generation_hash": identity,
                                                   "n_prompts": len(rows), "target": {"checkpoint_hash": target}})
            digest = file_metadata({}, directory / "generations.jsonl")["sha256"]
            write_json(directory / "DONE", {"generation_hash": identity, "n_answers": len(rows), "sha256": digest})
            analysis = {"target": target, "selected_answers_sha256": canonical_hash(rows)}
            evaluation_hash = canonical_hash(analysis)
            write_json(directory / "summary.json", {"status": "complete", "generation_hash": identity,
                                                     "evaluation_hash": evaluation_hash, "evaluation_input": analysis,
                                                     "evidence": {"n_answers": len(rows)}})
            entries.append({"target": target, "generation_dir": target, "generation_hash": identity,
                            "evaluation_hash": evaluation_hash, "summary_path": f"{target}/summary.json"})
        write_json(root / "evaluation_index.json", {"evaluations": entries})

    def test_join_uses_common_questions_and_reuses_completed_judge_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "student"
            self.make_run(run)
            refs = root / "references.jsonl"
            write_rows(refs, [{"question_id": qid, "question": f"Question {qid}?", "answer": "reference"}
                             for qid in (2, 7)])
            args = Namespace(run=[str(run)], checkpoints=None, references=str(refs), reference_filename=None,
                             reference_revision=None, limit=None, out=str(root / "quality"),
                             metrics=["judge", "bertscore"], judge_url="http://localhost:11434/v1", judge_model="mock")
            scores = Mock()
            scores._tokenizer.model_max_length = 3
            scores._tokenizer.encode.side_effect = lambda text, **kw: text.split() + ["bos", "eos"]
            scores.score.side_effect = lambda c, r: tuple(Values([v] * len(c)) for v in (0.8, 0.7, 0.75))
            judge = Mock(return_value=GRADE)
            load_bert = Mock(return_value=(scores, {"model": "mock"}))

            summary = quality.evaluate(args, judge, load_bert)
            self.assertEqual(summary["question_ids"], [7, 2])
            self.assertEqual(judge.call_count, 3)
            self.assertEqual([c["bertscore_f1_mean"] for c in summary["checkpoints"]], [0.75, 0.75])
            self.assertEqual([c["bert_truncated_pairs"] for c in summary["checkpoints"]], [2, 2])
            self.assertEqual(summary["checkpoints"][1]["judge_full_agreement_rate"], 1)
            self.assertEqual(quality.evaluate(args, judge, load_bert), summary)
            self.assertEqual(judge.call_count, 3)
            with (root / "quality/per-answer.csv").open() as file:
                self.assertEqual(len(list(csv.DictReader(file))), 4)

            args.metrics = ["bertscore"]
            args.out = str(root / "bert-only")
            self.assertEqual(len(quality.evaluate(args, judge, load_bert)["checkpoints"]), 2)
            self.assertEqual(judge.call_count, 3)
            self.assertFalse((root / "bert-only/judge-cache.sqlite3").exists())

            ids_file = root / "shared-questions.json"
            write_json(ids_file, [2, 7])
            args.question_ids_file = str(ids_file)
            self.assertEqual(quality.evaluate(args, judge, load_bert)["question_ids"], [2, 7])
            write_json(ids_file, [19])
            with self.assertRaisesRegex(ValueError, "frozen shared questions"):
                quality.evaluate(args, judge, load_bert)
            args.question_ids_file = None

            write_rows(refs, [{"question_id": 7, "question": "Question 7?", "answer": "reference"}])
            with self.assertRaisesRegex(ValueError, "missing teacher answer"):
                quality.evaluate(args, judge, load_bert)

    def test_judge_request_contains_only_question_and_answers(self):
        response = {"choices": [{"message": {"content": json.dumps(GRADE)}}]}
        example = ({"question_id": 7, "question": "Why?", "answer": "Reference answer."}, "Student answer.")
        with patch.object(quality, "urlopen", return_value=io.StringIO(json.dumps(response))) as post:
            self.assertEqual(quality.judge_answer({"endpoint": "http://localhost/v1", "model": "fake"}, example), GRADE)
            body = json.loads(post.call_args.args[0].data)
            sample = json.loads(body["messages"][1]["content"])
            self.assertEqual(set(sample), {"question", "teacher_answer", "student_answer"})
            self.assertEqual(body["temperature"], 0)
        with self.assertRaises(ValueError):
            quality.validate_judgment({**GRADE, "score": True})


if __name__ == "__main__":
    unittest.main()
