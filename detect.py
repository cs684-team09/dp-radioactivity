"""Detect the KGW watermark in generation runs: per-answer z-score / p-value and a summary per run.

Reads key, gamma and vocab size from each run's config.json. Writes <run>/scores.jsonl and
<run>/summary.json, and prints a table. With --key or --gamma (e.g. a wrong-key sanity check)
it only prints. --null-run (e.g. the delta=0 run) adds ROC-AUC of each run's z-scores against it.
CPU only.
"""
import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

from kgw import GreenList, score


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", help="run dirs containing generations.jsonl")
    p.add_argument("--null-run", help="unwatermarked run to compute ROC-AUC against")
    p.add_argument("--key", type=int, help="override the run's key")
    p.add_argument("--gamma", type=float, help="override the run's gamma")
    p.add_argument("--z-threshold", type=float, default=4.0)
    p.add_argument("--min-tokens", type=int, default=16, help="answers with fewer scored tokens are skipped")
    return p.parse_args()


def score_run(run, args):
    cfg = json.loads((run / "config.json").read_text())
    key = cfg["key"] if args.key is None else args.key
    gamma = cfg["gamma"] if args.gamma is None else args.gamma
    green = GreenList(key, gamma, cfg["vocab_size"])
    rows, seen = [], set()
    for line in (run / "generations.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # half-written last line of a running job
            continue
        qid = r["question_id"] if "question_id" in r else r["id"]  # older runs and student/generate.py use "id"
        if qid in seen:
            continue
        seen.add(qid)
        rows.append({"question_id": qid, **score(r["token_ids"], green)})
    return cfg, rows


def auc(pos, neg):
    """P(z_pos > z_neg), ties counted as 1/2 (Mann-Whitney U with average ranks)."""
    ranked = sorted([(z, 1) for z in pos] + [(z, 0) for z in neg])
    rank_sum, r = 0.0, 1
    for _, group in itertools.groupby(ranked, key=lambda t: t[0]):
        group = list(group)
        avg = r + (len(group) - 1) / 2
        rank_sum += avg * sum(label for _, label in group)
        r += len(group)
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    args = parse_args()
    override = args.key is not None or args.gamma is not None
    null_z = None
    if args.null_run:
        _, null_rows = score_run(Path(args.null_run), args)
        null_z = [r["z"] for r in null_rows if r["n_scored"] >= args.min_tokens]

    print(f"{'run':<32} {'delta':>5} {'n':>6} {'tokens':>6} {'mean z':>7} {'med z':>7} "
          f"{'z>' + str(args.z_threshold):>7} {'AUC':>6}")
    for run in map(Path, args.runs):
        cfg, rows = score_run(run, args)
        zs = [r["z"] for r in rows if r["n_scored"] >= args.min_tokens]
        summary = {
            "delta": cfg["delta"], "gamma": args.gamma or cfg["gamma"], "key": args.key or cfg["key"],
            "n_answers": len(rows), "n_scored": len(zs), "min_tokens": args.min_tokens,
            "mean_scored_tokens": statistics.mean(r["n_scored"] for r in rows) if rows else math.nan,
            "mean_z": statistics.mean(zs) if zs else math.nan,
            "median_z": statistics.median(zs) if zs else math.nan,
            "z_threshold": args.z_threshold,
            "detection_rate": sum(z > args.z_threshold for z in zs) / len(zs) if zs else math.nan,
            "auc_vs_null": auc(zs, null_z) if null_z and zs else None,
        }
        if not override:
            (run / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        a = summary["auc_vs_null"]
        print(f"{run.name:<32} {cfg['delta']:>5g} {len(zs):>6} {summary['mean_scored_tokens']:>6.0f} "
              f"{summary['mean_z']:>7.2f} {summary['median_z']:>7.2f} {summary['detection_rate']:>7.1%} "
              f"{'-' if a is None else f'{a:.3f}':>6}")


if __name__ == "__main__":
    main()
