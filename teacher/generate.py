"""Teacher: answer instruction prompts with SmolLM2, optionally with a KGW watermark (--delta > 0).

Run from the repo root as `python -m teacher.generate ...` (so the shared kgw.py imports).
Writes <run-dir>/config.json and appends one batch at a time to <run-dir>/generations.jsonl.
On restart it skips prompts that are already done; it writes <run-dir>/DONE at the end.
--n-prompts can be raised on a finished run's config to extend it (earlier prompts stay the same).
"""
import argparse
import fcntl
import json
import subprocess
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessorList,
                          TemperatureLogitsWarper, TopPLogitsWarper)

from kgw import GreenList, KGWLogitsProcessor

# Settings that change the outputs: a resumed run must match the existing config.json on these.
FIXED = ["model", "dataset", "delta", "gamma", "key", "temperature", "top_p", "max_new_tokens",
         "batch_size", "seed", "fp16", "vocab_size"]

# Teacher models by short name: (Hugging Face id, default batch size). The batch sizes fit an 11 GB GPU in fp32.
# All SmolLM2 sizes share one tokenizer, so the same key gives the same green lists for every teacher.
MODELS = {
    "smollm2-360m": ("HuggingFaceTB/SmolLM2-360M-Instruct", 64),
    "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 16),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--model", default="smollm2-1.7b", help=f"one of {list(MODELS)} or a Hugging Face id")
    p.add_argument("--dataset", default="tatsu-lab/alpaca")
    p.add_argument("--n-prompts", type=int, default=200)
    p.add_argument("--delta", type=float, default=0.0, help="watermark strength; 0 = no watermark")
    p.add_argument("--gamma", type=float, default=0.25, help="green-list fraction")
    p.add_argument("--key", type=int, default=15485863, help="watermark secret key")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--batch-size", type=int, help="default: per model, see MODELS (16 for other ids)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fp16", action="store_true")
    args = p.parse_args()
    model_id, batch_size = MODELS.get(args.model, (args.model, 16))
    args.model, args.batch_size = model_id, args.batch_size or batch_size
    return args


def git_commit():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True,
                                        stderr=subprocess.DEVNULL)
        return commit + ("-dirty" if dirty.strip() else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def load_prompts(name, n, seed):
    """n random (row index, prompt) pairs. Alpaca format: instruction + optional input."""
    ds = load_dataset(name, split="train")
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    rows = ds.select(idx)
    return [(i, r["instruction"] + (f"\n\n{r['input']}" if r["input"] else "")) for i, r in zip(idx, rows)]


def load_done_ids(path):
    """Ids already in generations.jsonl. Drops a half-written last line left by a killed job."""
    if not path.exists():
        return set()
    lines = path.read_text().splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines = lines[:-1]
        path.write_text("".join(lines))
    return {json.loads(line)["id"] for line in lines}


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
    print(f"model: {args.model}, batch size: {args.batch_size}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if args.fp16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    cfg = {k: v for k, v in vars(args).items() if k != "run_dir"}
    cfg["vocab_size"] = model.config.vocab_size
    cfg_path = run / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), cfg[k]) for k in FIXED if old.get(k) != cfg[k]}
        if diff:
            raise SystemExit(f"{cfg_path} doesn't match these args (old, new): {diff}")
    cfg["git_commit"] = git_commit()
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    # The watermark goes on the raw logits, then temperature and top-p. The model's own
    # generation_config is replaced so none of its defaults add more sampling processors.
    green = GreenList(args.key, args.gamma, model.config.vocab_size)
    processors = LogitsProcessorList([KGWLogitsProcessor(green, args.delta),
                                      TemperatureLogitsWarper(args.temperature),
                                      TopPLogitsWarper(args.top_p)])
    model.generation_config = GenerationConfig(
        do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=args.max_new_tokens,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    stop_ids = {tok.eos_token_id, tok.pad_token_id}

    out = run / "generations.jsonl"
    done = load_done_ids(out)
    prompts = load_prompts(args.dataset, args.n_prompts, args.seed)
    batches = [prompts[i:i + args.batch_size] for i in range(0, len(prompts), args.batch_size)]
    print(f"{len(done)}/{len(prompts)} prompts already done", flush=True)

    with out.open("a") as f:
        for b, batch in enumerate(batches):
            if all(i in done for i, _ in batch):
                continue
            t0 = time.time()
            torch.manual_seed(args.seed * 1_000_003 + b)  # same batch -> same samples after a restart
            texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True) for _, p in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                seqs = model.generate(**enc, logits_processor=processors)
            lines = []
            for (i, prompt), ids in zip(batch, seqs[:, enc.input_ids.shape[1]:].tolist()):
                if i in done:
                    continue
                end = next((k for k, t in enumerate(ids) if t in stop_ids), None)
                ids = ids if end is None else ids[:end]
                lines.append(json.dumps({"id": i, "prompt": prompt,
                                         "response": tok.decode(ids, skip_special_tokens=True),
                                         "token_ids": ids, "n_tokens": len(ids), "finished": end is not None}))
                done.add(i)
            f.write("".join(line + "\n" for line in lines))
            f.flush()
            n_new = sum(len(json.loads(line)["token_ids"]) for line in lines)
            n_steps = seqs.shape[1] - enc.input_ids.shape[1]
            dt = time.time() - t0
            mem = f", peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device == "cuda" else ""
            print(f"batch {b + 1}/{len(batches)}: {len(done)}/{len(prompts)} done, "
                  f"{n_new / dt:.0f} tok/s, {1000 * dt / n_steps:.0f} ms/step{mem}", flush=True)

    (run / "DONE").write_text(f"{len(done)} prompts\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
