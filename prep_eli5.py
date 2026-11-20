"""Build the question sets from ELI5: a held-out evaluation set and a generation pool.

Uses only the `question` column of sentence-transformers/eli5 (config `pair`, split `train`); answers are discarded.
Cleans, deduplicates, shuffles with config.SEED, then splits off the first 1,000 questions as eval_heldout
(never used for training). The rest, in shuffled order, is the generation pool: generation takes its first
--n-prompts questions, so a run can be extended later. Writes <out-dir>/eval_heldout.jsonl, pool.jsonl
(one {"question_id", "question"} per line; question_id is the row index in the ELI5 train split) and prep_log.json.
"""
import argparse
import json
import random
import re
from pathlib import Path

from config import SEED

N_HELDOUT = 1000
MIN_WORDS, MAX_WORDS = 5, 60
URL = re.compile(r"https?://|www\.", re.IGNORECASE)


def normalize(q):
    """Lowercase, strip punctuation and collapse whitespace: the key for deduplication."""
    return " ".join(re.sub(r"[^\w\s]", " ", q.lower()).split())


def question_sets(questions):
    """The original deterministic selection, shared by the CLI and pipeline."""
    log = {"source": "sentence-transformers/eli5 pair train", "rows": len(questions), "seed": SEED}
    rows = [(i, q.strip()) for i, q in enumerate(questions)]

    n = len(rows)
    rows = [(i, q) for i, q in rows if not URL.search(q)]
    log["removed_url"], n = n - len(rows), len(rows)
    rows = [(i, q) for i, q in rows if MIN_WORDS <= len(q.split()) <= MAX_WORDS]
    log[f"removed_not_{MIN_WORDS}_to_{MAX_WORDS}_words"], n = n - len(rows), len(rows)
    seen, unique = set(), []
    for i, q in rows:
        if normalize(q) not in seen:
            seen.add(normalize(q))
            unique.append((i, q))
    log["removed_duplicate"], rows = n - len(unique), unique

    random.Random(SEED).shuffle(rows)
    parts = {"eval_heldout": rows[:N_HELDOUT], "pool": rows[N_HELDOUT:]}
    log.update({name: len(part) for name, part in parts.items()})
    return parts, log


def write_sets(questions, out_dir, *, heldout_only=False, source=None):
    parts, log = question_sets(questions)
    if len(parts["eval_heldout"]) != N_HELDOUT:
        raise ValueError(f"need {N_HELDOUT} eligible held-out questions")
    if source is not None:
        log["pinned_source"] = source
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    def atomic_text(name, text):
        path = out / name
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
    for name, part in parts.items():
        if heldout_only and name != "eval_heldout":
            continue
        atomic_text(f"{name}.jsonl", "".join(json.dumps({"question_id": i, "question": q}) + "\n"
                                            for i, q in part))
    atomic_text("prep_log.json", json.dumps(log, indent=2) + "\n")
    return out / "eval_heldout.jsonl", log


def generate_heldout(parquet_files, out_dir, source):
    """CPU-only preparation from already downloaded, pinned HF parquet shards."""
    from datasets import load_dataset
    ds = load_dataset("parquet", data_files=list(parquet_files), split="train")
    return write_sets(ds["question"], out_dir, heldout_only=True, source=source)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="data/eli5")
    args = p.parse_args()
    from datasets import load_dataset
    ds = load_dataset("sentence-transformers/eli5", "pair", split="train")
    _, log = write_sets(ds["question"], args.out_dir)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
