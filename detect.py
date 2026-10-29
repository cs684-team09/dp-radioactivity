"""Detect the KGW watermark in generation runs: per-answer z-score / p-value and a summary per run.

Reads key, gamma and vocab size from each run's config.json. Writes <run>/scores.jsonl and
<run>/summary.json, and prints a table. With --key or --gamma (e.g. a wrong-key sanity check)
it only prints. --null-run (e.g. the delta=0 run) adds ROC-AUC of each run's z-scores against it.
Besides the per-answer scores, one pooled z-test runs over the unique (previous token, token) pairs of all
scored answers together ("pool z" / "pool p"): a weak watermark that no single answer shows can still be
significant over many answers. --min-answer-tokens leaves out answers shorter than that (use 200,
config.MIN_ANSWER_TOKENS, for student answers) from every summary statistic; scores.jsonl keeps all answers.
CPU only.
"""
import argparse
import itertools
import json
import math
import statistics
from collections import defaultdict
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
    p.add_argument("--min-answer-tokens", type=int, default=0,
                   help="answers with fewer tokens are skipped (default 0: none; 200 for student answers)")
    return p.parse_args()


def is_scored(row, args):
    return row["n_scored"] >= args.min_tokens and row["num_answer_tokens"] >= args.min_answer_tokens


def pooled_test(by_prev, green):
    """One z-test over every unique (prev, token) pair in by_prev ({prev: set of tokens}), same test as kgw.score.

    Pairs are counted once across all answers (as in Sander et al. 2024), so text repeated between answers
    doesn't inflate the score. Grouped by prev so each green list is drawn once.
    """
    n = sum(len(tokens) for tokens in by_prev.values())
    n_green = sum(int(green.mask(prev)[list(tokens)].sum()) for prev, tokens in by_prev.items())
    if n == 0:
        return {"n_pairs": 0, "n_green": 0, "z": math.nan, "p": math.nan}
    g = green.gamma
    z = (n_green - g * n) / math.sqrt(n * g * (1 - g))
    return {"n_pairs": n, "n_green": n_green, "z": z, "p": 0.5 * math.erfc(z / math.sqrt(2))}


def score_run(run, args):
    cfg = json.loads((run / "config.json").read_text())
    key = cfg["key"] if args.key is None else args.key
    gamma = cfg["gamma"] if args.gamma is None else args.gamma
    green = GreenList(key, gamma, cfg["vocab_size"])
    rows, seen, by_prev = [], set(), defaultdict(set)
    for line in (run / "generations.jsonl").read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # half-written last line of a running job
            continue
        qid = r["question_id"] if "question_id" in r else r["id"]  # older runs and student/generate.py use "id"
        if qid in seen:
            continue
        seen.add(qid)
        ids = r["token_ids"]
        rows.append({"question_id": qid, **score(ids, green), "num_answer_tokens": len(ids)})
        if is_scored(rows[-1], args):
            for prev, tok in zip(ids[:-1], ids[1:]):
                by_prev[prev].add(tok)
    return cfg, rows, pooled_test(by_prev, green)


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
        _, null_rows, _ = score_run(Path(args.null_run), args)
        null_z = [r["z"] for r in null_rows if is_scored(r, args)]

    print(f"{'run':<32} {'delta':>5} {'n':>6} {'tokens':>6} {'mean z':>7} {'med z':>7} "
          f"{'z>' + str(args.z_threshold):>7} {'AUC':>6} {'pool z':>8} {'pool p':>9}")
    for run in map(Path, args.runs):
        cfg, rows, pooled = score_run(run, args)
        zs = [r["z"] for r in rows if is_scored(r, args)]
        n_short = sum(r["num_answer_tokens"] < args.min_answer_tokens for r in rows)
        summary = {
            "delta": cfg["delta"], "gamma": args.gamma or cfg["gamma"], "key": args.key or cfg["key"],
            "n_answers": len(rows), "n_scored": len(zs), "min_tokens": args.min_tokens,
            "mean_scored_tokens": statistics.mean(r["n_scored"] for r in rows) if rows else math.nan,
            "mean_z": statistics.mean(zs) if zs else math.nan,
            "median_z": statistics.median(zs) if zs else math.nan,
            "z_threshold": args.z_threshold,
            "detection_rate": sum(z > args.z_threshold for z in zs) / len(zs) if zs else math.nan,
            "auc_vs_null": auc(zs, null_z) if null_z and zs else None,
            "min_answer_tokens": args.min_answer_tokens,
            "n_skipped_short": n_short,
            "pooled_n_pairs": pooled["n_pairs"],
            "pooled_n_green": pooled["n_green"],
            "pooled_z": pooled["z"],
            "pooled_p": pooled["p"],
        }
        if not override:
            (run / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        a = summary["auc_vs_null"]
        print(f"{run.name:<32} {cfg['delta']:>5g} {len(zs):>6} {summary['mean_scored_tokens']:>6.0f} "
              f"{summary['mean_z']:>7.2f} {summary['median_z']:>7.2f} {summary['detection_rate']:>7.1%} "
              f"{'-' if a is None else f'{a:.3f}':>6} {pooled['z']:>8.2f} {pooled['p']:>9.1e}")
        if n_short:
            print(f"  {n_short} answers under {args.min_answer_tokens} tokens left out")


if __name__ == "__main__":
    main()
