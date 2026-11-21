"""Sander et al. (NeurIPS 2024), supervised open-model KGW reading mode.

Sections 4.2 and D.2.2, with top-1 predictions and the inclusive binomial
tail from the authors' released KGW detector. Use the project's original
window-1 green lists and separate ELI5 question/answer contexts.
"""
import math
from collections import defaultdict
from itertools import accumulate

import config
from experiments import canonical_hash
from hf_data import ANSWER_FIELDS, load_jsonl
from pipeline import atomic_json, read_json
from watermarks import create_watermark

METHOD = "kgw_reading_mode_v1"
ALPHA = 1e-5


def prediction_pairs(ids, predictions, answer_start):
    """Use each answer window only at its first occurrence in the input prefix."""
    seen_windows = set(ids[:answer_start])
    for context, predicted in zip(ids[answer_start:-1], predictions[answer_start:-1], strict=True):
        if context not in seen_windows:
            yield context, predicted
        seen_windows.add(context)


def score_pairs(pairs, watermark, vocab_size, budgets, wrong_keys):
    from scipy.special import betainc

    gamma = watermark["parameters"]["gamma"]
    budgets = sorted(set(budgets))
    by_context = defaultdict(list)
    for index, (context, prediction) in enumerate(pairs):
        by_context[context].append((index, prediction))
    keys = []
    for role, key in [("correct", watermark["parameters"]["key"]), *[("wrong", k) for k in wrong_keys]]:
        spec = {**watermark, "parameters": {**watermark["parameters"], "key": key}}
        green = create_watermark(spec, vocab_size).green
        hits = [False] * len(pairs)
        for context, positions in by_context.items():
            mask = green.mask(context)
            for index, prediction in positions:
                hits[index] = bool(mask[prediction])
        cumulative = [0, *accumulate(hits)]
        def score(n, count, budget=None):
            sufficient = n > 0 and (budget is None or n == budget)
            # The released code floors the lower tail at 1e-200.
            p = max(1e-200, float(betainc(count, n - count + 1, gamma))) if count else 1.0
            return {"budget": budget, "eligible_events": n, "n_green": count,
                    "green_fraction": count / n if n else None, "p": p if n else None,
                    "log10_p": math.log10(p) if n else None,
                    "status": "complete" if sufficient else "insufficient_evidence",
                    "detected": p < ALPHA if sufficient else None}
        keys.append({"key_role": role, "key": key, "full_pool": score(len(hits), cumulative[-1]),
                     "curves": [score(min(b, len(hits)), cumulative[min(b, len(hits))], b) for b in budgets]})
    return keys


def evaluate(cfg, adapter, target, out, watermark, *, n_prompts, budgets, wrong_keys):
    """Collect top-1 pairs in source order and resume from atomically saved batches."""
    if watermark["algorithm"] != "kgw":
        raise ValueError("reading mode requires the experiment's original KGW settings")
    if watermark["parameters"]["key"] in wrong_keys or len(set(wrong_keys)) != len(wrong_keys):
        raise ValueError("reading mode requires distinct wrong keys different from the target key")
    expected = cfg["sources"]["training"]
    rows, source = load_jsonl(expected["reference"], ANSWER_FIELDS)
    if source != expected:
        raise ValueError("reading-mode probe differs from the recorded training corpus")
    rows = rows[:n_prompts]
    identity = {"method": METHOD, "probe_role": "training_examples", "source": source,
                "checkpoint_hash": target["checkpoint_hash"], "n_prompts": n_prompts,
                "system_prompt": config.SYSTEM_PROMPT, "vocab_size": cfg["teacher"]["vocab_size"],
                "max_len": cfg["max_len"], "watermark": watermark,
                "budgets": sorted(set(budgets)), "wrong_keys": list(wrong_keys), "alpha": ALPHA,
                "selection": "first training rows in source order", "top_k": 1,
                "boundary": "within saved answer; full rendered prompt visible"}
    digest = canonical_hash(identity)
    path = out / "reading-mode" / f"{digest}.json"
    saved = read_json(path, {})
    if saved.get("status") == "complete":
        if saved.get("analysis_input") != identity or saved.get("analysis_hash") != digest:
            raise ValueError("cached reading-mode identity differs from the requested analysis")
        return saved
    if saved and saved.get("analysis_hash") != digest:
        raise ValueError("reading-mode progress identity differs from the requested analysis")
    processed = saved.get("processed", 0)
    pairs = dict.fromkeys(tuple(pair) for pair in saved.get("pairs", []))
    if processed < len(rows):
        import torch
        from student.generate import load_target_model
        from student.train import encode_examples

        model, tok, device = load_target_model(cfg, adapter)
        # A single forward pass yields predictions for every prefix in the answer.
        # Process one answer at a time to bound the size of the logits tensor.
        with torch.inference_mode():
            for i, (ids, answer_start) in enumerate(
                    encode_examples(rows[processed:], tok, cfg["max_len"]), start=processed + 1):
                # encode_examples may append EOS for supervised training.
                ids = ids[:answer_start + len(rows[i - 1]["token_ids"])]
                inputs = torch.tensor([ids], device=device)
                logits = model(input_ids=inputs, use_cache=False).logits[0]
                predictions = logits.topk(1, dim=-1).indices.squeeze(-1).tolist()
                del logits
                pairs.update(dict.fromkeys(prediction_pairs(ids, predictions, answer_start)))
                if i % 32 == 0 or i == len(rows):
                    atomic_json(path, {"analysis_hash": digest, "processed": i, "pairs": list(pairs)})
                    print(f"Reading mode {target['label']}: {i}/{len(rows)} teacher answers", flush=True)
        del model
    result = {"analysis_input": identity, "analysis_hash": digest, "status": "complete",
              "n_answers": len(rows), "keys": score_pairs(list(pairs), watermark, identity["vocab_size"],
                                                         budgets, wrong_keys)}
    atomic_json(path, result)
    return result


def validate_report(report, cfg, checkpoint_hash, detector, n_prompts=None):
    """Check an embedded report before accepting or publishing an evaluation."""
    identity = report["analysis_input"]
    if (report["status"] != "complete" or report["analysis_hash"] != canonical_hash(identity)
            or identity["method"] != METHOD or identity["checkpoint_hash"] != checkpoint_hash
            or identity["source"] != cfg["sources"]["training"]
            or any(identity[key] != detector[key] for key in ("watermark", "budgets", "wrong_keys"))
            or (n_prompts is not None and identity["n_prompts"] != n_prompts)):
        raise ValueError("reading-mode report differs from the requested model, corpus or detector")
