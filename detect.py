"""Detect the KGW watermark in generation runs: per-answer z-score / p-value and a summary per run.

Reads key, gamma and vocab size from each run's config.json. Writes <run>/scores.jsonl and
<run>/summary.json, and prints a table. With --key or --gamma (e.g. a wrong-key sanity check)
it only prints. --null-run (e.g. the delta=0 run) adds ROC-AUC of each run's z-scores against it.
Besides the per-answer scores, one pooled z-test runs over the unique (previous token, token) pairs of all
scored answers together ("pool z" / "pool p"): a weak watermark that no single answer shows can still be
significant over many answers. --min-answer-tokens leaves out answers shorter than that (use 200,
config.MIN_ANSWER_TOKENS, for student answers) from every summary statistic; scores.jsonl keeps all answers.
CPU only.

--teacher-run scores the exact train.jsonl referenced by a student config and
saves teacher_detection.json (full-pool and budget results). It does not generate text.
"""
import argparse
import itertools
import json
import math
import statistics
import random
from collections import defaultdict
from pathlib import Path

from watermarks import create_watermark, from_run_config, kgw_pooled_test


def ordered_answers(rows):
    """Canonical numeric IDs first, then string IDs, independent of restart append order."""
    if rows and all("prompt_index" in row for row in rows):
        if any(type(row["prompt_index"]) is not int or row["prompt_index"] < 0 for row in rows):
            raise ValueError("invalid prompt_index")
        if len({row["prompt_index"] for row in rows}) != len(rows):
            raise ValueError("duplicate prompt_index")
        return sorted(rows, key=lambda row: row["prompt_index"])
    if any("prompt_index" in row for row in rows):
        raise ValueError("mixed indexed and unindexed generations")
    return sorted(rows, key=lambda r: (0, r["question_id"]) if type(r["question_id"]) is int
                  else (1, r["question_id"]))


def count_score(n, green_count, gamma):
    if n == 0:
        return {"z": None, "p": None}
    z = (green_count - gamma * n) / math.sqrt(n * gamma * (1 - gamma))
    return {"z": z, "p": 0.5 * math.erfc(z / math.sqrt(2))}


def evidence_cache(rows, watermark, min_tokens, min_answer_tokens):
    """Draw each previous-token green mask once, reused across question permutations."""
    eligible, by_prev = {}, defaultdict(set)
    for row in rows:
        pairs = set(watermark.events(row["token_ids"]))
        eligible[row["question_id"]] = len(row["token_ids"]) >= min_answer_tokens and len(pairs) >= min_tokens
        if eligible[row["question_id"]]:
            for prev, tok in pairs:
                by_prev[prev].add(tok)
    hits = {}
    for prev, tokens in by_prev.items():
        mask = watermark.green.mask(prev)
        hits.update({(prev, token): bool(mask[token]) for token in tokens})
    return eligible, hits


def budget_curves(rows, watermark, budgets, *, min_tokens=16, min_answer_tokens=0,
                  threshold=4.0, cache=None):
    """Exact unique response-pair budgets; raw cost includes filtered answers/repeats.

    raw_tokens_consumed stops where the detector stops. raw_tokens_collected includes
    the entire last answer because generation and utility always preserve full answers.
    """
    budgets = sorted(set(budgets))
    if not budgets or any(type(n) is not int or n <= 0 for n in budgets):
        raise ValueError("evidence budgets must be positive integers")
    eligible, hits = cache or evidence_cache(rows, watermark, min_tokens, min_answer_tokens)
    seen, green_count, raw, collected, full, touched, skipped = set(), 0, 0, 0, 0, 0, 0
    output, next_budget = [], 0

    def record(budget, sufficient, partial):
        score = count_score(len(seen), green_count, watermark.green.gamma)
        return {"budget": budget, "status": "complete" if sufficient else "insufficient_evidence",
                "eligible_events": len(seen), "n_green": green_count, **score,
                "threshold": threshold, "detected": score["z"] > threshold if sufficient else None,
                "raw_tokens_consumed": raw, "raw_tokens_collected": collected,
                "answers_fully_consumed": full, "answers_touched": touched,
                "partial_last_answer": partial, "answers_filtered": skipped}

    for row in rows:
        touched += 1
        ids = row["token_ids"]
        collected += len(ids)
        if not eligible[row["question_id"]]:
            raw += len(ids)
            full += 1
            skipped += 1
            continue
        raw += bool(ids)
        for index, event in enumerate(watermark.events(ids), 1):
            raw += 1
            if event in seen:
                continue
            seen.add(event)
            green_count += hits[event]
            if len(seen) == budgets[next_budget]:
                partial = index < len(ids) - 1
                if not partial:
                    full += 1
                output.append(record(budgets[next_budget], True, partial))
                next_budget += 1
                if not partial:
                    full -= 1
                if next_budget == len(budgets):
                    return output
        full += 1
    for budget in budgets[next_budget:]:
        output.append(record(budget, False, False))
    return output


def detection_report(rows, spec, vocab_size, *, budgets=(1000, 5000, 10000, 50000), wrong_keys=(42,),
                    order_seeds=(0, 1, 2, 3, 4), min_tokens=16, min_answer_tokens=0, threshold=4.0,
                    include_full_pool=False):
    """Question-order sensitivity is descriptive; it is not independent seed replication."""
    if spec["algorithm"] != "kgw":
        raise ValueError("budget evidence units currently implement KGW; add algorithm-specific units for a new detector")
    if len(set(wrong_keys)) != len(wrong_keys) or spec["parameters"]["key"] in wrong_keys:
        raise ValueError("wrong keys must be unique and differ from the target key")
    if len(set(order_seeds)) != len(order_seeds):
        raise ValueError("question-order seeds must be unique")
    rows = ordered_answers(rows)
    reports = []
    for label, key in [("correct", spec["parameters"]["key"])] + [("wrong", k) for k in wrong_keys]:
        wm_spec = {**spec, "parameters": {**spec["parameters"], "key": key}}
        watermark = create_watermark(wm_spec, vocab_size)
        cache = evidence_cache(rows, watermark, min_tokens, min_answer_tokens)
        kwargs = dict(min_tokens=min_tokens, min_answer_tokens=min_answer_tokens, threshold=threshold, cache=cache)
        canonical = budget_curves(rows, watermark, budgets, **kwargs)
        permutations = []
        for seed in order_seeds:
            shuffled = list(rows)
            random.Random(seed).shuffle(shuffled)
            permutations.append({"seed": seed, "curves": budget_curves(shuffled, watermark, budgets, **kwargs)})
        sensitivity = []
        for curve in canonical:
            samples = [next(c for c in p["curves"] if c["budget"] == curve["budget"])
                       for p in permutations]
            samples = [c for c in samples if c["status"] == "complete"]
            zs = [c["z"] for c in samples]
            sensitivity.append({"budget": curve["budget"], "n_orderings": len(zs),
                                "z_mean": statistics.mean(zs) if zs else None,
                                "z_sd": statistics.stdev(zs) if len(zs) > 1 else None,
                                "z_min": min(zs) if zs else None, "z_max": max(zs) if zs else None,
                                "fraction_detected_over_orderings": statistics.mean(c["detected"] for c in samples)
                                if samples else None})
        reports.append({"key_role": label, "key": key, "curves": canonical,
                        "orderings": permutations, "order_sensitivity": sensitivity})
        if include_full_pool:
            count, green_count = len(cache[1]), sum(cache[1].values())
            full_score = count_score(count, green_count, watermark.green.gamma)
            reports[-1]["full_pool"] = {"eligible_events": count, "n_green": green_count,
                                        "green_fraction": green_count / count if count else None,
                                        **full_score, "threshold": threshold,
                                        "detected": full_score["z"] > threshold if count else None}
    return {"watermark": spec, "budgets": sorted(set(budgets)), "min_tokens": min_tokens,
            "min_answer_tokens": min_answer_tokens, "threshold": threshold,
            "evidence_unit": "globally unique within-answer adjacent response-token pair",
            "p_value_method": "one-sided normal approximation to the KGW unique-pair statistic; verify empirical clean behavior",
            "canonical_order": "source prompt_index; legacy fallback: integer question ID then string question ID",
            "n_answers": len(rows), "raw_generated_tokens": sum(len(r["token_ids"]) for r in rows),
            "uncertainty": "question-order sensitivity only; orderings and nested budgets are correlated, not independent experiments",
            "keys": reports}


def teacher_detection(train_run, *, budgets=(1000, 5000, 10000, 50000), wrong_keys=(42,),
                      order_seeds=(0, 1, 2, 3, 4), min_tokens=16, min_answer_tokens=200,
                      threshold=4.0, clean_data=None):
    """Score the exact supervised teacher answers, not student generations.

    Caller holds the run's evaluation lock. No model/tokenizer is loaded.
    Optional clean data must contain the same questions in the same order.
    Runs sharing a parent directory share one locked report per input/settings identity.
    """
    from experiments import canonical_hash
    from hf_data import ANSWER_FIELDS, load_jsonl, reference, resolve_file, sibling, file_metadata
    from pipeline import atomic_json
    run = Path(train_run).resolve()
    cfg = json.loads((run / "config.json").read_text())
    source = reference(cfg["sources"]["training"]["reference"])
    rows, metadata = load_jsonl(source, ANSWER_FIELDS)
    teacher_ref = sibling(source, "config.json")
    teacher_path = resolve_file(teacher_ref)
    teacher = json.loads(teacher_path.read_text())
    teacher_metadata = file_metadata(teacher_ref, teacher_path)
    if (metadata["sha256"] != cfg["sources"]["training"]["sha256"]
            or teacher_metadata["sha256"] != cfg["sources"]["teacher"]["sha256"]):
        raise ValueError("teacher detection inputs differ from the actual training sources")
    wm = from_run_config(teacher)
    if wm != from_run_config(cfg["teacher"]) or teacher["vocab_size"] != cfg["teacher"]["vocab_size"]:
        raise ValueError("teacher detection settings differ from training metadata")
    size = teacher["vocab_size"]
    def indexed(data):
        if any(t >= size for row in data for t in row["token_ids"]):
            raise ValueError("teacher answer token ID exceeds detector vocabulary")
        return [{**row, "prompt_index": i} for i, row in enumerate(data)]
    rows = indexed(rows)
    settings = {"budgets": sorted(set(budgets)), "wrong_keys": list(wrong_keys),
                "order_seeds": list(order_seeds), "min_tokens": min_tokens,
                "min_answer_tokens": min_answer_tokens, "threshold": threshold}
    control_rows, control = None, None
    if clean_data:
        clean_ref = reference(clean_data)
        control_rows, clean_source = load_jsonl(clean_ref, ANSWER_FIELDS)
        clean_cfg_ref = sibling(clean_ref, "config.json")
        clean_cfg_path = resolve_file(clean_cfg_ref)
        clean_cfg = json.loads(clean_cfg_path.read_text())
        clean_wm = from_run_config(clean_cfg)
        if (clean_wm["algorithm"] != wm["algorithm"] or clean_wm["parameters"]["delta"] != 0
                or clean_wm["parameters"]["key"] != wm["parameters"]["key"]
                or clean_wm["parameters"]["gamma"] != wm["parameters"]["gamma"]
                or clean_cfg["vocab_size"] != size or clean_cfg["model"] != teacher["model"]):
            raise ValueError("clean teacher control must have delta 0 and matching model/key/gamma/vocabulary")
        if [(r["question_id"], r["question"]) for r in control_rows] != [(r["question_id"], r["question"]) for r in rows]:
            raise ValueError("clean teacher control must contain the same training questions in source order")
        control_rows = indexed(control_rows)
        control = {"data": clean_source, "config": file_metadata(clean_cfg_ref, clean_cfg_path)}
    identity = {"version": 1, "include_full_pool": True, "training_source": metadata, "teacher_config_source": teacher_metadata,
                "watermark": wm, "vocab_size": size, "settings": settings, "clean_control": control,
                "order": "training JSONL source order; within-answer globally unique pairs"}
    path = run / "teacher_detection.json"
    analysis_hash = canonical_hash(identity)
    shared = run.parent / "teacher-detection" / analysis_hash
    shared.mkdir(parents=True, exist_ok=True)
    cache = shared / "summary.json"

    def compatible(report):
        return (report.get("status") == "complete" and report.get("data_role") == "teacher_training_answers"
                and report.get("analysis_input") == identity and report.get("analysis_hash") == analysis_hash
                and report.get("n_answers") == len(rows) and "keys" in report.get("evidence", {}))

    # Separate opens plus flock serialize concurrent worker processes. A killed
    # owner releases the lock; only an atomic, complete summary can be reused.
    import fcntl
    with (shared / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache.exists():
            result = json.loads(cache.read_text())
            if not compatible(result):
                raise ValueError(f"shared teacher detection cache is inconsistent: {cache}")
            print(f"Reusing teacher training-data check: {cache}", flush=True)
        elif path.exists() and compatible(json.loads(path.read_text())):
            # Promote an existing report without rerunning detection.
            result = json.loads(path.read_text())
            atomic_json(cache, result)
            print(f"Cached existing teacher training-data check: {cache}", flush=True)
        else:
            evidence = detection_report(rows, wm, size, include_full_pool=True, **settings)
            curves = evidence["keys"][0]["curves"]
            complete = [curve for curve in curves if curve["status"] == "complete"]
            budget_check = ("detected" if any(c["detected"] for c in complete) else "not_detected") if complete else "insufficient_evidence"
            full = evidence["keys"][0]["full_pool"]
            check = ("detected" if full["detected"] else "not_detected") if full["eligible_events"] else "insufficient_evidence"
            result = {"schema_version": 1, "status": "complete", "analysis_hash": canonical_hash(identity),
                      "analysis_input": identity, "data_role": "teacher_training_answers", "n_answers": len(rows),
                      "evidence": evidence, "correct_key_check": check, "correct_key_budget_check": budget_check,
                      "clean_control": {"sources": control, "evidence": detection_report(control_rows, wm, size, include_full_pool=True, **settings)}
                                      if control_rows is not None else None,
                      "interpretation": "Input-watermark diagnostic, not student inheritance or an independent training replicate. "
                                        "No detection is not proof of absent watermark; inspect budget sufficiency and controls."}
            atomic_json(cache, result)
            print(f"Teacher training-data check: {check}; {cache}", flush=True)
        # Preserve portable per-student artifacts and existing upload/aggregate
        # interfaces. Copying a report never recomputes the teacher evidence.
        atomic_json(path, result)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="*", help="run dirs containing generations.jsonl")
    p.add_argument("--teacher-run", help="student training directory: score its exact teacher training data and save teacher_detection.json")
    p.add_argument("--teacher-clean-data", help="optional matched delta-0 train JSONL or pinned reference JSON; with --teacher-run")
    p.add_argument("--null-run", help="unwatermarked run to compute ROC-AUC against")
    p.add_argument("--key", type=int, help="override the run's key")
    p.add_argument("--gamma", type=float, help="override the run's gamma")
    p.add_argument("--z-threshold", type=float, default=4.0)
    p.add_argument("--min-tokens", type=int, default=16, help="answers with fewer scored tokens are skipped")
    p.add_argument("--min-answer-tokens", type=int, default=0,
                   help="answers with fewer tokens are skipped (default 0: none; 200 for student answers)")
    p.add_argument("--budgets", type=int, nargs="+", help="also write exact evidence curves (complete generations only)")
    p.add_argument("--wrong-keys", type=int, nargs="*", default=[42])
    p.add_argument("--order-seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    return p.parse_args(argv)


def is_scored(row, args):
    return row["n_scored"] >= args.min_tokens and row["num_answer_tokens"] >= args.min_answer_tokens


def pooled_test(by_prev, green):
    """One z-test over every unique (prev, token) pair in by_prev ({prev: set of tokens}), same test as kgw.score.

    Pairs are counted once across all answers (as in Sander et al. 2024), so text repeated between answers
    doesn't inflate the score. Grouped by prev so each green list is drawn once.
    """
    return kgw_pooled_test(by_prev, green)


def score_run(run, args):
    cfg = json.loads((run / "config.json").read_text())
    key = cfg["key"] if args.key is None else args.key
    gamma = cfg["gamma"] if args.gamma is None else args.gamma
    spec = from_run_config(cfg)
    if spec["algorithm"] != "kgw":
        raise ValueError("detect.py's legacy report is KGW-specific; use the algorithm's detector methods")
    spec = {**spec, "parameters": {**spec["parameters"], "key": key, "gamma": gamma}}
    watermark = create_watermark(spec, cfg["vocab_size"])
    rows, seen, pairs = [], set(), set()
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
        rows.append({"question_id": qid, **watermark.score(ids), "num_answer_tokens": len(ids)})
        if is_scored(rows[-1], args):
            pairs.update(watermark.events(ids))
    return cfg, rows, watermark.score_events(pairs)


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


def main(argv=None):
    args = parse_args(argv)
    if args.teacher_run:
        if args.runs or args.key is not None or args.gamma is not None or args.null_run:
            raise ValueError("teacher-run reads the actual training key/config; omit runs, key/gamma overrides and null-run")
        from pipeline import locked
        with locked(Path(args.teacher_run) / ".evaluation.lock"):
            return teacher_detection(args.teacher_run, budgets=args.budgets or (1000, 5000, 10000, 50000),
                                     wrong_keys=args.wrong_keys, order_seeds=args.order_seeds,
                                     min_tokens=args.min_tokens, min_answer_tokens=args.min_answer_tokens,
                                     threshold=args.z_threshold, clean_data=args.teacher_clean_data)
    if not args.runs or args.teacher_clean_data:
        raise ValueError("provide generation run directories, or use --teacher-run")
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
            "delta": cfg["delta"], "gamma": cfg["gamma"] if args.gamma is None else args.gamma,
            "key": cfg["key"] if args.key is None else args.key,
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
        if args.budgets:
            from hf_data import complete_generations
            _, complete_rows = complete_generations(run)
            spec = from_run_config(cfg)
            spec = {**spec, "parameters": {**spec["parameters"], "key": args.key if args.key is not None else cfg["key"],
                                           "gamma": args.gamma if args.gamma is not None else cfg["gamma"]}}
            summary["evidence"] = detection_report(complete_rows, spec, cfg["vocab_size"], budgets=args.budgets,
                                                   wrong_keys=args.wrong_keys, order_seeds=args.order_seeds,
                                                   min_tokens=args.min_tokens, min_answer_tokens=args.min_answer_tokens,
                                                   threshold=args.z_threshold)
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
