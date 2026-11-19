"""Generate normal complete answers from a base, final, or selected snapshot model.

Pinned inputs and checkpoint identity are checked before reuse. A larger
--n-prompts extends the same collection without changing previously saved rows.
"""
import argparse
import fcntl
import json
import math
import re
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessorList,
                          TemperatureLogitsWarper, TopPLogitsWarper)

import config
from experiments import canonical_hash
from hf_data import (ANSWER_FIELDS, complete_generations, exact_revision, file_metadata, load_jsonl, read_jsonl, reference,
                     verify_adapter)
from student.train import atomic_json
from teacher.generate import git_commit, load_done_ids
from watermarks import from_run_config


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-run", required=True)
    p.add_argument("--snapshot", default="final", help="final or a snapshot directory name such as epoch-1")
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--prompts", help="local JSONL, reference JSON, or pinned HF repo; default: training's evaluation reference")
    p.add_argument("--prompts-revision", type=exact_revision)
    p.add_argument("--prompts-filename", default="eval_heldout.jsonl")
    p.add_argument("--out-dir")
    p.add_argument("--n-prompts", type=int, help="collect first N questions; excluded from generation identity")
    p.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    p.add_argument("--top-p", type=float, default=config.TOP_P)
    p.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    if (not math.isfinite(args.temperature) or args.temperature <= 0 or not 0 < args.top_p <= 1
            or args.max_new_tokens <= 0 or args.batch_size <= 0 or args.seed < 0
            or args.n_prompts is not None and args.n_prompts <= 0):
        p.error("invalid sampling settings or question count")
    if args.base_only and args.snapshot != "final":
        p.error("--base-only cannot select a trained snapshot")
    return args


BASE_LOCK_WAIT = 4 * 3600  # seconds a worker waits for another worker that is writing the shared base collection


def acquire(handle, path, wait=0):
    """Exclusive lock on an open file. Fails at once if someone holds it, or after polling for `wait` seconds."""
    deadline = time.monotonic() + wait
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise ValueError(f"another generator or evaluator is writing to {path}")
            time.sleep(10)


def load_prompts(path, n):
    ref = path if isinstance(path, dict) else reference(path)
    rows, _ = load_jsonl(ref)
    return [(r["question_id"], r["question"]) for r in rows[:n]]


def target_info(train_run, snapshot="final", base_only=False):
    train_run = Path(train_run).resolve()
    cfg = json.loads((train_run / "config.json").read_text())
    model = {"repo_id": cfg["model"], "revision": cfg.get("model_revision")}
    if Path(cfg["model"]).is_dir():
        hashes = {str(p.relative_to(cfg["model"])): file_metadata({"path": str(p)}, p)["sha256"]
                  for p in sorted(Path(cfg["model"]).rglob("*")) if p.is_file()}
        expected = cfg.get("scientific_config", {}).get("local_model_files")
        if expected is not None and hashes != expected:
            raise ValueError("local base model changed since training")
        model["local_files"] = hashes
    elif not model["revision"]:
        raise ValueError("base model revision is unknown; pin it before creating reusable evaluations")
    if base_only:
        return cfg, None, {"label": "base", "checkpoint_hash": canonical_hash({"base": model}),
                           "model": model, "step": 0, "epsilon": None, "model_role": "base"}
    if snapshot == "final":
        if not (train_run / "DONE").is_file():
            raise ValueError("final model training is not complete")
        adapter = train_run / "adapter"
    else:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", snapshot):
            raise ValueError("snapshot must be a directory name, not a path")
        adapter = train_run / "snapshots" / snapshot
    metadata, hashes = verify_adapter(adapter)
    if snapshot != "final" and metadata is None:
        raise ValueError("intermediate snapshot has no completion metadata")
    metadata = metadata or {}
    for key in ("training_hash", "execution_hash"):
        if metadata.get(key) is not None and cfg.get(key) != metadata[key]:
            raise ValueError(f"snapshot {key} differs from training")
    fraction = (cfg.get("teacher", {}).get("mixture") or {}).get("actual_fraction")
    role = "clean" if cfg["teacher"].get("delta") == 0 or fraction == 0 else "watermarked_or_mixed"
    identity = {"model": model, "adapter_files": hashes}
    return cfg, adapter, {**metadata, "label": snapshot, "model": model, "model_role": role,
                          "checkpoint_hash": canonical_hash(identity),
                          "step": metadata.get("step", cfg.get("total_steps")),
                          "epsilon": metadata.get("epsilon"), "adapter_files": hashes}


def prepare_generation(args):
    cfg, adapter, target = target_info(args.train_run, args.snapshot, args.base_only)
    source = args.prompts or cfg.get("sources", {}).get("evaluation", {}).get("reference") or "data/eli5/eval_heldout.jsonl"
    ref = reference(source, args.prompts_filename, args.prompts_revision)
    rows, metadata = load_jsonl(ref)
    if args.n_prompts is not None and args.n_prompts > len(rows):
        raise ValueError(f"requested {args.n_prompts} questions but input has {len(rows)}")
    wanted = args.n_prompts or len(rows)
    protocol = {"checkpoint_hash": target["checkpoint_hash"], "model": target["model"],
                "prompts_source": metadata, "system_prompt": config.SYSTEM_PROMPT,
                "sampling": {k: getattr(args, k) for k in ("temperature", "top_p", "max_new_tokens", "batch_size", "seed")},
                "sampling_version": "seeded-full-question-pool-batches-v1"}
    generation_hash = canonical_hash(protocol)
    teacher = cfg["teacher"]
    out_cfg = {"kind": "student_generation", "generation_hash": generation_hash, "generation_input": protocol,
               "model": cfg["model"], "model_revision": cfg.get("model_revision"),
               "train_run": str(Path(args.train_run).resolve()), "base_only": args.base_only, "target": target,
               "prompts_source": metadata, "n_prompts": wanted, "pool_size": len(rows),
               "vocab_size": teacher["vocab_size"], "watermark": from_run_config(teacher),
               "delta": teacher["delta"], "gamma": teacher["gamma"], "key": teacher["key"],
               "training_hash": None if args.base_only else cfg.get("training_hash"),
               "mode": "base" if args.base_only else cfg.get("mode", "standard"),
               "training_seed": None if args.base_only else cfg.get("seed"),
               "target_epsilon": None if args.base_only else cfg.get("epsilon"),
               "training_data": None if args.base_only else cfg.get("sources", {}).get("training")}
    return cfg, adapter, target, rows, wanted, out_cfg


def load_target_model(train_cfg, adapter):
    tok = AutoTokenizer.from_pretrained(train_cfg["model"], revision=train_cfg.get("model_revision"), padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(train_cfg["model"], revision=train_cfg.get("model_revision"),
                                               dtype=torch.float32, attn_implementation="eager").to(device)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval(), tok, device


def generate(args, prepared=None):
    cfg, adapter, target, pool, wanted, out_cfg = prepared or prepare_generation(args)
    default = "eval_base" if args.base_only else "eval" if args.snapshot == "final" else f"eval_{args.snapshot}"
    out = Path(args.out_dir or Path(args.train_run) / default)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock, (out / ".analysis.lock").open("a") as analysis_lock:
        wait = BASE_LOCK_WAIT if args.base_only else 0  # the base collection is shared by all workers of a runs root
        acquire(lock, out, wait)
        acquire(analysis_lock, out, wait)
        path = out / "generations.jsonl"
        config_path = out / "config.json"
        if config_path.exists():
            old = json.loads(config_path.read_text())
            if old.get("generation_hash") != out_cfg["generation_hash"] or old.get("generation_input") != out_cfg["generation_input"]:
                raise ValueError("generation identity differs; use a separate output directory (legacy outputs stay readable)")
            wanted = max(wanted, old["n_prompts"])
            out_cfg = {**old, "n_prompts": wanted}
        elif path.exists() and path.stat().st_size:
            raise ValueError("generations exist without their configuration")
        done = load_done_ids(path, key="question_id")
        if (out / "DONE").exists():
            complete_generations(out)
        rows = read_jsonl(path, ANSWER_FIELDS) if path.exists() and path.stat().st_size else []
        by_id = {r["question_id"]: r for r in pool}
        positions = {r["question_id"]: i for i, r in enumerate(pool)}
        if any(r["question_id"] not in by_id or r["question"] != by_id[r["question_id"]]["question"]
               or r.get("generation_hash") != out_cfg["generation_hash"]
               or r.get("checkpoint_hash") != target["checkpoint_hash"]
               or r.get("prompt_index") != positions[r["question_id"]] for r in rows):
            raise ValueError("stored answers do not match the generation identity/questions")
        expected_ids = {r["question_id"] for r in pool[:wanted]}
        if not done <= expected_ids:
            raise ValueError("stored answers extend beyond the recorded collection size")
        if done == expected_ids:
            seal_generations(out, out_cfg, len(done))
            return out
        # A previous DONE certifies a smaller collection and must not survive an extension.
        (out / "DONE").unlink(missing_ok=True)
        out_cfg["git_commit"] = git_commit()
        atomic_json(config_path, out_cfg)
        model, tok, device = load_target_model(cfg, adapter)
        processors = LogitsProcessorList([TemperatureLogitsWarper(args.temperature), TopPLogitsWarper(args.top_p)])
        model.generation_config = GenerationConfig(
            do_sample=True, temperature=1., top_p=1., top_k=0, max_new_tokens=args.max_new_tokens,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        stops = {tok.eos_token_id, tok.pad_token_id}
        with path.open("a") as f:
            # Partition the entire fixed pool, even when collecting only a prefix.
            # Extending N never changes the size/seed of an earlier partial batch.
            for b, start in enumerate(range(0, wanted, args.batch_size)):
                batch = pool[start:start + args.batch_size]
                keep = [r for r in batch if r["question_id"] in expected_ids and r["question_id"] not in done]
                if not keep:
                    continue
                began = time.monotonic()
                torch.manual_seed(args.seed * 1_000_003 + b)
                texts = [config.render(tok, r["question"]) for r in batch]
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False,
                          return_token_type_ids=False).to(device)
                with torch.no_grad():
                    seqs = model.generate(**enc, logits_processor=processors)
                for offset, (r, ids) in enumerate(zip(batch, seqs[:, enc.input_ids.shape[1]:].tolist())):
                    if r["question_id"] not in expected_ids or r["question_id"] in done:
                        continue
                    end = next((i for i, token in enumerate(ids) if token in stops), None)
                    finished_with_eos = end is not None and ids[end] == tok.eos_token_id
                    stop_reason = "eos" if finished_with_eos else "pad" if end is not None else "max_new_tokens"
                    ids = ids if end is None else ids[:end]
                    output = {**r, "answer": tok.decode(ids, skip_special_tokens=True), "token_ids": ids,
                              "num_answer_tokens": len(ids), "finished_with_eos": finished_with_eos,
                              "stop_reason": stop_reason, "truncated_at_limit": stop_reason == "max_new_tokens",
                              "prompt_index": start + offset,
                              "generation_hash": out_cfg["generation_hash"], "checkpoint_hash": target["checkpoint_hash"]}
                    f.write(json.dumps(output) + "\n")
                    done.add(r["question_id"])
                f.flush()
                print(f"{out.name}: {len(done)}/{wanted} questions, {time.monotonic() - began:.1f}s", flush=True)
        seal_generations(out, out_cfg, len(done))
    return out


def seal_generations(out, cfg, count):
    atomic_json(out / "config.json", cfg)
    path = out / "generations.jsonl"
    atomic_json(out / "DONE", {"generation_hash": cfg["generation_hash"], "n_answers": count,
                              "sha256": file_metadata({"path": str(path)}, path)["sha256"]})


def main(argv=None):
    return generate(parse_args(argv))


if __name__ == "__main__":
    main()
