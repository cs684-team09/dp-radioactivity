"""Filter teacher answers into training sets that are identical across watermark strengths.

Applies the same filters to every run given (e.g. delta 0, 1, 2, 4), in this order:
  1. length: config.MIN_ANSWER_TOKENS <= tokens <= config.MAX_ANSWER_TOKENS and finished with EOS
  2. repetition: some word 4-gram occurs more than config.MAX_NGRAM_REPEATS times, or distinct 4-grams / all 4-grams < 0.5
  3. formatting: more than 2 lines starting with "-", "*", "#" or "N." (lists, headings)
A question's answer is its original one if that passes, else the first re-asked answer that passes (re-asked answers
are in <run>/retries_r*.jsonl, made by teacher/generate.py --retry-ids).
Then keeps only the questions that survived in ALL runs and writes each run's surviving answers to
<run>/train.jsonl, in question-pool order (already shuffled with config.SEED by prep_eli5.py). The order is shared,
so the first k lines of every run's train.jsonl are the same k questions: the nested training subsets (10k, 25k, ...)
are prefixes. Re-asking adds questions to the shared list wherever they fall in pool order, so re-run this after the
last round of re-asking and before training; the subsets of an earlier train.jsonl are not stable across re-asking.
Logs how many answers each filter removed to <run>/filter_log.json and prints them.

--retry-round N also writes <run>/retry_ids_round<N>.json: the questions that fail in this run but pass in every
other run, i.e. the ones that one more good answer would make usable everywhere.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import config

SUBSET_SIZES = [10_000, 25_000, 50_000, 100_000]
LIST_LINE = re.compile(r"^\s*(?:[-*#]|\d+\.)")


def too_repetitive(answer):
    words = answer.lower().split()
    grams = Counter(zip(words, words[1:], words[2:], words[3:]))
    total = sum(grams.values())
    return total > 0 and (max(grams.values()) > config.MAX_NGRAM_REPEATS or len(grams) / total < 0.5)


def has_list_formatting(answer):
    return sum(bool(LIST_LINE.match(line)) for line in answer.splitlines()) > 2


FILTERS = [
    ("length_or_no_eos", lambda r: not (r["finished_with_eos"]
                                        and config.MIN_ANSWER_TOKENS <= r["num_answer_tokens"]
                                        <= config.MAX_ANSWER_TOKENS)),
    ("repetitive", lambda r: too_repetitive(r["answer"])),
    ("list_formatting", lambda r: has_list_formatting(r["answer"])),
]


def first_failed_filter(r):
    """Name of the first filter the answer fails, or None if it passes all."""
    return next((name for name, drop in FILTERS if drop(r)), None)


def read_jsonl(path):
    """Rows of a jsonl file; a half-written last line (a job killed mid-write, or still appending) is ignored."""
    lines = path.read_text().splitlines()
    rows = []
    for n, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if n < len(lines) - 1:
                raise
    return rows


def load_candidates(run):
    """question_id -> answers for it: the original first, then the re-asked ones by round. In pool order."""
    cfg = json.loads((run / "config.json").read_text())
    gens = read_jsonl(run / "generations.jsonl")
    if not ((run / "DONE").exists() or len(gens) == cfg["n_prompts"]):
        raise SystemExit(f"{run} has no DONE marker and {len(gens)} of {cfg['n_prompts']} answers: the run isn't finished")
    cands = {r["question_id"]: [r] for r in gens}
    retries = [r for path in sorted(run.glob("retries_r*.jsonl")) for r in read_jsonl(path)]
    for r in sorted(retries, key=lambda r: r["round"]):
        if r["question_id"] in cands:
            cands[r["question_id"]].append(r)
    return cands


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", help="finished teacher run dirs")
    p.add_argument("--retry-round", type=int, help="also write retry_ids_round<N>.json in every run dir")
    args = p.parse_args()
    runs = list(map(Path, args.runs))
    if args.retry_round is not None:
        for run in runs:
            path = run / f"retry_ids_round{args.retry_round}.json"
            if path.exists():  # a started round's list must stay as it is: restarted jobs must see the same list
                raise SystemExit(f"{path} exists; use the next round number, or delete it if no job has used it")

    kept, logs, pool = {}, {}, {}
    for run in runs:
        cands = load_candidates(run)
        pool[run] = list(cands)
        first = Counter(first_failed_filter(rs[0]) for rs in cands.values())
        rows, rescued = {}, 0
        for i, rs in cands.items():
            for k, r in enumerate(rs):
                if first_failed_filter(r) is None:
                    rows[i] = r
                    rescued += k > 0
                    break
        log = {"answers": len(cands),
               "truncated_at_max_new_tokens": sum(not rs[0]["finished_with_eos"] for rs in cands.values()) / len(cands)}
        log.update({f"removed_{name}": first[name] for name, _ in FILTERS})
        log.update(kept_first_try=first[None], retries_made=sum(len(rs) - 1 for rs in cands.values()),
                   rescued_by_retry=rescued, kept=len(rows))
        kept[run], logs[run] = rows, log

    in_all = set.intersection(*(set(rows) for rows in kept.values()))
    shared = [i for i in next(iter(kept.values())) if i in in_all]  # candidates are in pool order
    for run, rows in kept.items():
        logs[run].update(kept_in_all_runs=len(shared), runs=[str(r) for r in kept],
                         subsets_available=[k for k in SUBSET_SIZES if k <= len(shared)])
        (run / "train.jsonl").write_text("".join(json.dumps(rows[i]) + "\n" for i in shared))
        (run / "filter_log.json").write_text(json.dumps(logs[run], indent=2) + "\n")
        print(run, json.dumps(logs[run]))
    if args.retry_round is not None:
        for run, rows in kept.items():
            others = [kept[o] for o in kept if o != run]
            ids = [i for i in pool[run] if i not in rows and all(i in o for o in others)]
            (run / f"retry_ids_round{args.retry_round}.json").write_text(json.dumps(ids) + "\n")
            print(f"{run}: {len(ids)} questions to re-ask (retry_ids_round{args.retry_round}.json)")
    print(f"{len(shared)} questions usable in all {len(kept)} runs")
    if logs and max(log["truncated_at_max_new_tokens"] for log in logs.values()) > 0.2:
        print("WARNING: over 20% of answers hit max_new_tokens; raise config.MAX_NEW_TOKENS to 640 and regenerate")


if __name__ == "__main__":
    main()
