"""Teacher: answer questions with SmolLM2, optionally with a KGW watermark (--delta > 0).

Run from the repo root as `python -m teacher.generate ...` (so the shared config.py and kgw.py import).
Prompt, decoding and watermark settings come from config.py; only the run-specific ones are flags.
Answers the first --n-prompts questions of --prompts (made by prep_eli5.py).
Writes <run-dir>/config.json and appends one batch at a time to <run-dir>/generations.jsonl.
On restart it skips questions that are already done; it writes <run-dir>/DONE at the end.
--n-prompts can be raised on a finished run's config to extend it (earlier answers stay the same).
"""
import argparse
import fcntl
import json
import subprocess
import time
from pathlib import Path

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessorList,
                          TemperatureLogitsWarper, TopPLogitsWarper)

import config
from hf_data import exact_revision, load_jsonl, reference
from watermarks import REGISTRY, create_watermark, kgw_config, validate_watermark

# Settings that change the outputs: a resumed run must match the existing config.json on these.
FIXED = ["model", "prompts", "delta", "gamma", "key", "system_prompt", "temperature", "top_p", "max_new_tokens",
         "batch_size", "seed", "fp16", "vocab_size"]
PINNED = ["model_revision", "student_revision", "prompts_source", "watermark"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--prompts", default="data/eli5/pool.jsonl", help="local JSONL, reference JSON, or pinned HF repo")
    p.add_argument("--n-prompts", type=int, default=20000)
    p.add_argument("--delta", type=float, default=0.0, help="watermark strength; 0 = no watermark")
    p.add_argument("--model", default=config.TEACHER)
    p.add_argument("--model-revision", type=exact_revision, help="exact teacher model commit")
    p.add_argument("--student-revision", type=exact_revision, help="exact student tokenizer commit")
    p.add_argument("--prompts-revision", type=exact_revision, help="exact HF dataset commit")
    p.add_argument("--prompts-filename", default="pool.jsonl", help="file in HF prompt repo")
    p.add_argument("--watermark", choices=REGISTRY, default="kgw")
    p.add_argument("--key", type=int, default=config.KEY)
    p.add_argument("--gamma", type=float, default=config.GAMMA)
    p.add_argument("--batch-size", type=int, default=12, help="12 fits SmolLM2-1.7B with 512 new tokens in 11 GB")
    p.add_argument("--fp16", action="store_true")
    return p.parse_args()


def git_commit():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True,
                                        stderr=subprocess.DEVNULL)
        return commit + ("-dirty" if dirty.strip() else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def load_prompts(path, n):
    """The first n (question_id, question) pairs of a prep_eli5.py file."""
    ref = path if isinstance(path, dict) else reference(path)
    rows, _ = load_jsonl(ref)
    rows = rows[:n]
    if len(rows) < n:
        raise SystemExit(f"{path} has only {len(rows)} questions, asked for {n}")
    return [(r["question_id"], r["question"]) for r in rows]


def load_done_ids(path, key="id"):
    """Ids already in generations.jsonl. Drops a half-written last line left by a killed job."""
    if not path.exists():
        return set()
    lines = path.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines = lines[:-1]
        path.write_text("".join(lines))
    return {json.loads(line)[key] for line in lines}


def main():
    args = parse_args()
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / ".lock").open("w")  # held until exit, so two jobs never append to the same run
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another generate.py is already writing to {run}")
    if (run / "DONE").exists():
        print(f"{run}/DONE exists, nothing to do")
        return
    print(f"git commit: {git_commit()}", flush=True)
    print(f"model: {args.model}, delta: {args.delta}, batch size: {args.batch_size}", flush=True)

    prompts_ref = reference(args.prompts, args.prompts_filename, args.prompts_revision)
    prompt_rows, prompts_source = load_jsonl(prompts_ref)
    if args.n_prompts <= 0 or len(prompt_rows) < args.n_prompts:
        raise SystemExit(f"need {args.n_prompts} questions; input contains {len(prompt_rows)}")
    prompts = [(r["question_id"], r["question"]) for r in prompt_rows[:args.n_prompts]]
    watermark_spec = validate_watermark({"algorithm": args.watermark,
                                         "parameters": kgw_config(args.delta, args.key, args.gamma)["parameters"]})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    config.check_tokenizers(tok, AutoTokenizer.from_pretrained(config.STUDENT, revision=args.student_revision))
    dtype = torch.float16 if args.fp16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.model_revision, dtype=dtype).to(device).eval()
    watermark = create_watermark(watermark_spec, model.config.vocab_size)

    cfg = {k: v for k, v in vars(args).items() if k != "run_dir"}
    cfg.update(system_prompt=config.SYSTEM_PROMPT, temperature=config.TEMPERATURE, top_p=config.TOP_P,
               max_new_tokens=config.MAX_NEW_TOKENS, seed=config.SEED, key=args.key, gamma=args.gamma,
               context_width=1, vocab_size=model.config.vocab_size)
    cfg.update(prompts_source=prompts_source, watermark=watermark_spec,
               model_revision=getattr(model.config, "_commit_hash", None) or args.model_revision)
    cfg_path = run / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), cfg[k]) for k in FIXED + [k for k in PINNED if k in old]
                if old.get(k) != cfg[k]}
        if diff:
            raise SystemExit(f"{cfg_path} doesn't match these settings (old, new): {diff}")
    cfg["git_commit"] = git_commit()
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    # The watermark goes on the raw logits, then temperature and top-p. The model's own
    # generation_config is replaced so none of its defaults add more sampling processors.
    processors = LogitsProcessorList([*watermark.generation_processors(),
                                      TemperatureLogitsWarper(config.TEMPERATURE),
                                      TopPLogitsWarper(config.TOP_P)])
    model.generation_config = GenerationConfig(
        do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=config.MAX_NEW_TOKENS,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    stop_ids = {tok.eos_token_id, tok.pad_token_id}

    out = run / "generations.jsonl"
    done = load_done_ids(out, key="question_id")
    batches = [prompts[i:i + args.batch_size] for i in range(0, len(prompts), args.batch_size)]
    print(f"{len(done)}/{len(prompts)} questions already done", flush=True)

    with out.open("a") as f:
        for b, batch in enumerate(batches):
            if all(i in done for i, _ in batch):
                continue
            t0 = time.time()
            torch.manual_seed(config.SEED * 1_000_003 + b)  # same batch -> same samples after a restart
            texts = [config.render(tok, q) for _, q in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                seqs = model.generate(**enc, logits_processor=processors)
            lines = []
            for (i, question), ids in zip(batch, seqs[:, enc.input_ids.shape[1]:].tolist()):
                if i in done:
                    continue
                end = next((k for k, t in enumerate(ids) if t in stop_ids), None)
                ids = ids if end is None else ids[:end]
                lines.append(json.dumps({"question_id": i, "question": question,
                                         "answer": tok.decode(ids, skip_special_tokens=True),
                                         "num_answer_tokens": len(ids), "finished_with_eos": end is not None,
                                         "token_ids": ids}))
                done.add(i)
            f.write("".join(line + "\n" for line in lines))
            f.flush()
            n_new = sum(json.loads(line)["num_answer_tokens"] for line in lines)
            n_steps = seqs.shape[1] - enc.input_ids.shape[1]
            dt = time.time() - t0
            mem = f", peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device == "cuda" else ""
            print(f"batch {b + 1}/{len(batches)}: {len(done)}/{len(prompts)} done, "
                  f"{n_new / dt:.0f} tok/s, {1000 * dt / n_steps:.0f} ms/step{mem}", flush=True)

    (run / "DONE").write_text(f"{len(done)} questions\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
