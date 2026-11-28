"""The core study recipe (16 students) and the split files it trains on. No model, network or GPU."""
import json
import unittest
from collections import Counter
import copy
from make_splits import SOURCES
from pathlib import Path

import experiments
import make_splits

ROOT = Path(__file__).resolve().parents[1]


def rows(ids, delta):
    return [{"question_id": i, "question": f"Why is thing number {i} so?", "answer": f"d{delta} answer {i}",
             "token_ids": [i, delta], "finished_with_eos": True, "num_answer_tokens": 2} for i in ids]


def jsonl(rs):
    return "".join(json.dumps(r) + "\n" for r in rs).encode()


class SplitTests(unittest.TestCase):
    def sets(self, n=30):
        return {d: jsonl(rows(range(n), d)) for d in (0, 1, 2, 4)}, jsonl(rows(range(1000, 1005), 0))

    def test_same_questions_prefix_and_disjoint_validation(self):
        train, evaluation = self.sets()
        out = make_splits.build_splits(train, evaluation, n_train=20, n_validation=5)
        for d in (0, 1, 2, 4):
            lines = train[d].splitlines(keepends=True)
            self.assertEqual(out[f"d{d}/train_10k.jsonl"], b"".join(lines[:20]))
        validation = [json.loads(line) for line in out["validation.jsonl"].splitlines()]
        self.assertEqual([r["question_id"] for r in validation], list(range(20, 25)))
        self.assertTrue(all(r["answer"].startswith("d0") for r in validation))  # clean (delta 0) answers
        self.assertEqual(out["eval_heldout.jsonl"], evaluation)

    def test_refuses_different_question_order_too_few_rows_and_overlap(self):
        train, evaluation = self.sets()
        swapped = rows(range(30), 2)
        swapped[3], swapped[4] = swapped[4], swapped[3]
        with self.assertRaises(SystemExit):
            make_splits.build_splits({**train, 2: jsonl(swapped)}, evaluation, n_train=20, n_validation=5)
        with self.assertRaises(SystemExit):
            make_splits.build_splits(train, evaluation, n_train=28, n_validation=5)
        with self.assertRaises(ValueError):  # a held-out question that is also a validation question
            make_splits.build_splits(train, jsonl(rows([22], 0)), n_train=20, n_validation=5)


class RecipeTests(unittest.TestCase):
    def runs(self):
        path = ROOT / "experiments/specs/core4-grid.json"
        spec = json.loads(path.read_text())
        self.assertEqual(len(experiments.expand_recipe(spec, base_dir=path.parent)), 4)
        clean = spec['datasets'][0]
        spec['datasets'] = []
        for delta, (repo, revision, _) in SOURCES.items():
            dataset = copy.deepcopy(clean)
            dataset['name'] = f'd{delta}'
            dataset['watermark']['parameters']['delta'] = delta
            dataset['data'] = {'repo_id': repo, 'revision': revision, 'filename': 'train.jsonl'}
            spec['datasets'].append(dataset)
        return experiments.expand_recipe(spec, base_dir=path.parent)

    def test_sixteen_runs_four_deltas_by_four_modes_and_account_independent_inputs(self):
        runs = self.runs()
        self.assertEqual(len(runs), 16)
        self.assertEqual(len({r["run_id"] for r in runs}), 16)
        modes = Counter((r["detection"]["watermark"]["parameters"]["delta"], r["training"]["mode"],
                         r["training"].get("epsilon")) for r in runs)
        self.assertEqual(set(modes.values()), {1})
        self.assertEqual({k[0] for k in modes}, {0.0, 1.0, 2.0, 4.0})
        self.assertEqual({(k[1], k[2]) for k in modes}, {("standard", None), ("dp", 8.0), ("dp", 3.0), ("dp", 1.0)})
        for r in runs:  # a local path would put each person's home directory into the run id
            for ref in (r["training"]["data"], r["validation"], r["generation"]["prompts"]):
                self.assertIn("repo_id", ref, ref)
            self.assertEqual(r["training"]["data"]["filename"], "train.jsonl")
            self.assertNotIn("preparation", r)
        # sorted by run id, the first four are one mode (dp-eps1), so person k taking shards k, k+4, k+8, k+12 gets one of each
        ids = sorted(r["run_id"] for r in runs)
        self.assertEqual([i.split("-r8-")[0] for i in ids[::4]], ["student-dp-eps1", "student-dp-eps3", "student-dp-eps8",
                                                                  "student-standard"])
        for k in range(4):
            self.assertEqual(len({i.split("-r8-")[0] for i in ids[k::4]}), 4)

    def test_assigned_shards_split_the_sixteen_runs_without_overlap(self):
        plans = self.runs()
        taken = []
        for shard in range(16):
            taken += [e["run_id"] for e in experiments.assigned_entries(plans, shard, 16)]
        self.assertEqual(sorted(taken), sorted(r["run_id"] for r in plans))


if __name__ == "__main__":
    unittest.main()
