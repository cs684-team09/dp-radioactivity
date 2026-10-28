"""Filter teacher answers into training sets that are identical across watermark strengths.

Applies the same filters to every run given (e.g. delta 0, 1, 2, 4), in this order:
  1. length: config.MIN_ANSWER_TOKENS <= tokens <= config.MAX_ANSWER_TOKENS and finished with EOS
  2. repetition: some word 4-gram occurs more than 3 times, or distinct 4-grams / all 4-grams < 0.5
  3. formatting: more than 2 lines starting with "-", "*", "#" or "N." (lists, headings)
Then keeps only the questions that survived in ALL runs and writes each run's surviving answers to
<run>/train.jsonl, in question-pool order (already shuffled with config.SEED by prep_eli5.py). The order is shared,
so the first k lines of every run's train.jsonl are the same k questions: the nested training subsets (10k, 25k, ...)
are prefixes. Generation follows the same order, so extending the runs only appends: earlier subsets don't change.
Logs how many answers each filter removed to <run>/filter_log.json and prints them.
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
    return total > 0 and (max(grams.values()) > 3 or len(grams) / total < 0.5)


def has_list_formatting(answer):
    return sum(bool(LIST_LINE.match(line)) for line in answer.splitlines()) > 2


FILTERS = [
    ("length_or_no_eos", lambda r: not (r["finished_with_eos"]
                                        and config.MIN_ANSWER_TOKENS <= r["num_answer_tokens"]
                                        <= config.MAX_ANSWER_TOKENS)),
    ("repetitive", lambda r: too_repetitive(r["answer"])),
    ("list_formatting", lambda r: has_list_formatting(r["answer"])),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", help="finished teacher run dirs")
    args = p.parse_args()

    kept, logs = {}, {}
    for run in map(Path, args.runs):
        if not (run / "DONE").exists():
            raise SystemExit(f"{run} has no DONE marker, the run isn't finished")
        rows = {}
        for line in (run / "generations.jsonl").read_text().splitlines():
            r = json.loads(line)
            rows[r["question_id"]] = r
        log = {"answers": len(rows),
               "truncated_at_max_new_tokens": sum(not r["finished_with_eos"] for r in rows.values()) / len(rows)}
        for name, drop in FILTERS:
            n = len(rows)
            rows = {i: r for i, r in rows.items() if not drop(r)}
            log[f"removed_{name}"] = n - len(rows)
        log["kept"] = len(rows)
        kept[run], logs[run] = rows, log

    in_all = set.intersection(*(set(rows) for rows in kept.values()))
    shared = [i for i in next(iter(kept.values())) if i in in_all]  # generations.jsonl is in pool order
    for run, rows in kept.items():
        logs[run].update(kept_in_all_runs=len(shared), runs=[str(r) for r in kept],
                         subsets_available=[k for k in SUBSET_SIZES if k <= len(shared)])
        (run / "train.jsonl").write_text("".join(json.dumps(rows[i]) + "\n" for i in shared))
        (run / "filter_log.json").write_text(json.dumps(logs[run], indent=2) + "\n")
        print(run, json.dumps(logs[run]))
    if logs and max(log["truncated_at_max_new_tokens"] for log in logs.values()) > 0.2:
        print("WARNING: over 20% of answers hit max_new_tokens; raise config.MAX_NEW_TOKENS to 640 and regenerate")


if __name__ == "__main__":
    main()
