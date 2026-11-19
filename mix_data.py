"""Build matched constant-size clean/watermarked training sets; no uploads.

python mix_data.py --help
Inputs use the same pinned HF/local reference format as student training.
"""
import argparse
import json
import math
import os
import random
import tempfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import config
from experiments import canonical_hash
from hf_data import (ANSWER_FIELDS, check_disjoint, exact_revision, file_metadata, load_jsonl,
                     question_key, read_jsonl, reference, resolve_file, sibling, tokenizer_fingerprint)


def load_source(source, revision=None):
    ref = reference(source, "train.jsonl", revision)
    path = resolve_file(ref)
    config_ref = sibling(ref, "config.json")
    config_path = resolve_file(config_ref)
    return (read_jsonl(path, ANSWER_FIELDS), json.loads(config_path.read_text()),
            {"data": file_metadata(ref, path), "config": file_metadata(config_ref, config_path)})


def check_tokenizers(clean_cfg, watermarked_cfg):
    from transformers import AutoTokenizer
    tokenizers = []
    for cfg in (clean_cfg, watermarked_cfg):
        if cfg.get("system_prompt", config.SYSTEM_PROMPT) != config.SYSTEM_PROMPT:
            raise ValueError("source system prompt differs from shared config")
        revision = cfg.get("model_revision")
        if revision is not None:
            exact_revision(revision)
        tok = AutoTokenizer.from_pretrained(cfg["model"], revision=revision)
        if cfg.get("tokenizer_fingerprint") not in (None, tokenizer_fingerprint(tok)):
            raise ValueError("source tokenizer fingerprint does not match tokenizer files")
        tokenizers.append(tok)
    config.check_tokenizers(*tokenizers)
    if clean_cfg["vocab_size"] != watermarked_cfg["vocab_size"]:
        raise ValueError("source model vocabulary sizes differ")
    return tokenizers[0]


def build_mixtures(clean_rows, marked_rows, *, size, fractions, seed, excluded):
    """Select one fixed question set; watermark prefixes form nested fractions."""
    if type(size) is not int or size <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("size must be positive and seed must be nonnegative")
    if not fractions or len(set(fractions)) != len(fractions):
        raise ValueError("fractions must be a nonempty unique list")
    if any(type(f) not in (int, float) or not math.isfinite(f) or not 0 <= f <= 1 for f in fractions):
        raise ValueError("watermarked fractions must be between 0 and 1")
    clean = {r["question_id"]: (i, r) for i, r in enumerate(clean_rows)}
    marked = {r["question_id"]: (i, r) for i, r in enumerate(marked_rows)}
    if len(clean) != len(clean_rows) or len(marked) != len(marked_rows):
        raise ValueError("duplicate source question IDs")
    check_disjoint(excluded)
    forbidden_ids = {r["question_id"] for rows in excluded.values() for r in rows}
    forbidden_text = {question_key(r["question"]) for rows in excluded.values() for r in rows}
    common = clean.keys() & marked.keys()
    for qid in common:
        if clean[qid][1]["question"] != marked[qid][1]["question"]:
            raise ValueError(f"source question text differs for {qid!r}")
    eligible = [qid for qid in common if qid not in forbidden_ids
                and question_key(clean[qid][1]["question"]) not in forbidden_text]
    eligible.sort(key=lambda q: (type(q).__name__, str(q)))
    random.Random(seed).shuffle(eligible)
    if len(eligible) < size:
        raise ValueError(f"only {len(eligible)} eligible paired questions, requested {size}")
    selected = eligible[:size]
    output = {}
    for fraction in sorted(fractions):
        count = int((Decimal(str(fraction)) * size).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        rows = []
        for rank, qid in enumerate(selected):
            kind = "watermarked" if rank < count else "clean"
            index, row = (marked if kind == "watermarked" else clean)[qid]
            rows.append({**row, "source": kind, "source_row": index,
                         "source_row_sha256": canonical_hash(row)})
        check_disjoint({"training": rows, **excluded})
        output[float(fraction)] = (rows, {"size": size, "watermarked_count": count,
                                         "clean_count": size - count, "requested_fraction": float(fraction),
                                         "actual_fraction": count / size, "seed": seed,
                                         "question_ids_sha256": canonical_hash(selected),
                                         "paired_questions": len(common), "eligible_questions": len(eligible),
                                         "excluded_questions": len(common) - len(eligible),
                                         "rounding": "nearest integer, half up"})
    return output


def write_mixture(path, rows, manifest, teacher_config):
    """Stage a complete immutable dataset directory before atomic rename."""
    path = Path(path)
    manifest = {**manifest, "rows_sha256": canonical_hash(rows)}
    cfg = {**teacher_config, "kind": "mixture", "mixture": manifest,
           "n_prompts": len(rows), "prompts": "paired mixture; provenance in mixture_manifest.json"}
    if path.exists():
        old = json.loads((path / "mixture_manifest.json").read_text())
        if old != manifest or canonical_hash(read_jsonl(path / "train.jsonl", ANSWER_FIELDS)) != manifest["rows_sha256"]:
            raise ValueError(f"mixture {path} already exists with different contents")
        if json.loads((path / "config.json").read_text()) != cfg:
            raise ValueError(f"mixture {path} already exists with different metadata")
        if not (path / "DONE").exists():
            raise ValueError(f"mixture {path} is incomplete")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    with (temp / "train.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    for name, value in (("config.json", cfg), ("mixture_manifest.json", manifest)):
        (temp / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    (temp / "DONE").write_text(f"{len(rows)} paired examples\n")
    os.rename(temp, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clean", required=True)
    p.add_argument("--watermarked", required=True)
    p.add_argument("--clean-revision", type=exact_revision)
    p.add_argument("--watermarked-revision", type=exact_revision)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--fractions", type=float, nargs="+", default=[0, 0.25, 0.5, 1])
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--validation", required=True, help="reference JSON or local JSONL to exclude")
    p.add_argument("--eval-prompts", required=True, help="held-out questions to exclude")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    clean, clean_cfg, clean_source = load_source(args.clean, args.clean_revision)
    marked, marked_cfg, marked_source = load_source(args.watermarked, args.watermarked_revision)
    if clean_cfg.get("delta") != 0 or marked_cfg.get("delta", 0) <= 0:
        raise ValueError("need a delta=0 clean source and a positive-strength watermarked source")
    tok = check_tokenizers(clean_cfg, marked_cfg)
    valid_ids = set(tok.get_vocab().values())
    if any(t not in valid_ids for row in clean + marked for t in row["token_ids"]):
        raise ValueError("source answer tokens are not in the shared tokenizer")
    validation, val_source = load_jsonl(reference(args.validation))
    evaluation, eval_source = load_jsonl(reference(args.eval_prompts))
    mixed = build_mixtures(clean, marked, size=args.size, fractions=args.fractions, seed=args.seed,
                           excluded={"validation": validation, "evaluation": evaluation})
    marked_cfg["tokenizer_fingerprint"] = tokenizer_fingerprint(tok)
    for fraction, (rows, stats) in mixed.items():
        stats.update(sources={"clean": clean_source, "watermarked": marked_source},
                     exclusions={"validation": val_source, "evaluation": eval_source},
                     tokenizer_fingerprint=tokenizer_fingerprint(tok))
        # Each row's source label resolves to a pinned source and content digest in this manifest.
        out = Path(args.out_dir) / f"wm-{fraction * 100:g}pct"
        write_mixture(out, rows, stats, marked_cfg)
        print(f"{out}: {stats['watermarked_count']}/{stats['size']} watermarked ({stats['actual_fraction']:.1%})")


if __name__ == "__main__":
    main()
