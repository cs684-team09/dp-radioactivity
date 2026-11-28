"""Compare teacher-answer fit and KGW green-token probability on saved checkpoints."""

import argparse
import json
from pathlib import Path

import config
from experiments import canonical_hash
from hf_data import ANSWER_FIELDS, load_jsonl
from pipeline import atomic_json, locked
from watermarks import create_watermark, from_run_config


def green_positions(ids, answer_start):
    """Return logit positions at the first occurrence of each answer context."""
    seen = set(ids[:answer_start])
    positions = []
    for i in range(answer_start, len(ids) - 1):
        if ids[i] not in seen:
            positions.append(i)
        seen.add(ids[i])
    return positions


def answer_totals(logits, ids, answer_start, green_lists):
    import torch
    import torch.nn.functional as F

    # Logits at position i predict the token at i + 1.
    targets = torch.tensor(ids[answer_start:], device=logits.device)
    nll = F.cross_entropy(logits[answer_start - 1:-1].float(), targets, reduction="sum")
    positions = green_positions(ids, answer_start)
    sums = [0.0] * len(green_lists)
    for start in range(0, len(positions), 32):
        chunk = positions[start:start + 32]
        prob = logits[chunk].float().softmax(dim=-1)
        for key_index, green in enumerate(green_lists):
            mask = torch.stack([green.mask(ids[i]) for i in chunk]).to(prob.device)
            sums[key_index] += (prob * mask).sum(dtype=torch.float64).item()
    return nll.item(), len(targets), sums, len(positions)


def evaluate(run, n_answers, wrong_key):
    import torch
    from student.generate import load_target_model, target_info
    from student.train import encode_examples

    if not torch.cuda.is_available():
        raise ValueError("checkpoint probe requires a GPU allocation")
    cfg, _, _ = target_info(run, base_only=True)
    saved_prompt = cfg.get("scientific_config", {}).get("system_prompt")
    if saved_prompt is not None and saved_prompt != config.SYSTEM_PROMPT:
        raise ValueError("current system prompt differs from the saved training prompt")
    expected = cfg["sources"]["training"]
    rows, source = load_jsonl(expected["reference"], ANSWER_FIELDS, offline=True)
    if source != expected:
        raise ValueError("training probe bytes do not match the saved training source")
    if n_answers > len(rows):
        raise ValueError(f"requested {n_answers} probes but the training source contains {len(rows)}")
    rows = rows[:n_answers]
    watermark = from_run_config(cfg["teacher"])
    if watermark["algorithm"] != "kgw":
        raise ValueError("this probe supports KGW checkpoints")
    correct_key = watermark["parameters"]["key"]
    if correct_key == wrong_key:
        raise ValueError("the wrong key must differ from the training key")
    vocab_size = cfg["teacher"]["vocab_size"]
    green_lists = [
        create_watermark({**watermark, "parameters": {**watermark["parameters"], "key": key}}, vocab_size).green
        for key in (correct_key, wrong_key)
    ]
    snapshots = sorted(
        (p for p in (run / "snapshots").glob("*") if (p / "metadata.json").is_file()),
        key=lambda p: json.loads((p / "metadata.json").read_text())["step"],
    )
    labels = ["base", *(p.name for p in snapshots), "final"]
    report = {"method": "teacher_answer_checkpoint_probe_v1", "training_hash": cfg["training_hash"],
              "source": source, "probe_role": "training_examples", "n_answers": n_answers,
              "question_ids_hash": canonical_hash([row["question_id"] for row in rows]),
              "selection": "first training rows in source order", "system_prompt": config.SYSTEM_PROMPT,
              "watermark": watermark, "vocab_size": vocab_size,
              "correct_key": correct_key, "wrong_key": wrong_key,
              "loss_positions": "all saved answer tokens; appended EOS excluded",
              "green_positions": "within-answer first occurrences, excluding contexts in the prompt; "
                                 "counted independently across answers",
              "checkpoints": []}
    for label in labels:
        _, adapter, target = target_info(run, snapshot=label, base_only=label == "base")
        model, tok, device = load_target_model(cfg, adapter)
        if model.config.vocab_size != vocab_size:
            raise ValueError("probe model vocabulary differs from teacher KGW vocabulary")
        examples = [(ids[:start + len(row["token_ids"])], start)
                    for (ids, start), row in zip(encode_examples(rows, tok, cfg["max_len"]), rows, strict=True)]
        input_hash = canonical_hash(examples)
        if report.setdefault("encoded_probe_hash", input_hash) != input_hash:
            raise ValueError("tokenized probe positions differ across checkpoints")

        loss_sum, loss_tokens, green_count = 0.0, 0, 0
        green_sums = [0.0, 0.0]
        with torch.inference_mode():
            for i, (ids, start) in enumerate(examples, 1):
                if not 0 < start < len(ids):
                    raise ValueError("expected a nonempty prompt and answer")
                inputs = torch.tensor([ids], device=device)
                logits = model(input_ids=inputs, use_cache=False).logits[0]
                loss, tokens, masses, positions = answer_totals(logits, ids, start, green_lists)
                del logits
                loss_sum += loss
                loss_tokens += tokens
                green_count += positions
                for j, mass in enumerate(masses):
                    green_sums[j] += mass
                if i % 50 == 0 or i == n_answers:
                    print(f"{label}: {i}/{n_answers} teacher answers", flush=True)
        del model
        if not green_count:
            raise ValueError("no eligible within-answer positions for green probability")
        result = {k: target[k] for k in ("label", "checkpoint_hash", "step", "epsilon")}
        result.update(teacher_answer_nll=loss_sum / loss_tokens, teacher_answer_tokens=loss_tokens,
                      green_positions=green_count, correct_green_probability=green_sums[0] / green_count,
                      wrong_green_probability=green_sums[1] / green_count)
        base = report["checkpoints"][0] if report["checkpoints"] else result
        for role in ("correct", "wrong"):
            key = f"{role}_green_probability"
            result[f"{role}_green_change_pp"] = 100 * (result[key] - base[key])
        result["teacher_answer_nll_change"] = result["teacher_answer_nll"] - base["teacher_answer_nll"]
        report["checkpoints"].append(result)
        print(f"{label}: NLL {result['teacher_answer_nll']:.5f}, "
              f"correct green {result['correct_green_probability']:.2%}, "
              f"wrong green {result['wrong_green_probability']:.2%}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-run", required=True, type=Path)
    parser.add_argument("--n-answers", type=int, default=500)
    parser.add_argument("--wrong-key", type=int, default=42)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.n_answers < 1:
        parser.error("--n-answers must be positive")
    out = args.out.resolve()
    if out.suffix != ".json" or out.name in {"config.json", "evaluation_index.json", "teacher_detection.json",
                                             "publication.json", "upload_receipt.json"}:
        parser.error("--out must be a separate diagnostic JSON report")
    with locked(out.with_suffix(".lock")):
        if out.exists():
            parser.error("output already exists; use a new report filename")
        report = evaluate(args.train_run.resolve(), args.n_answers, args.wrong_key)
        atomic_json(out, report)
    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
