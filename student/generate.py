"""Student: answer held-out prompts with a trained student (base model + LoRA adapter), no watermark.

Run from the repo root as `python -m student.generate ...`.
--prompts is a jsonl file with one {"question_id", "question"} per line, by default the held-out ELI5 questions
made by prep_eli5.py. Prompts, sampling and the answer length limit come from config.py, as for the teacher; no
watermark is applied. Writes <out-dir>/generations.jsonl in the teacher's format, appending one batch at a time
and skipping finished prompts on restart, and <out-dir>/config.json with the teacher's watermark settings, so it
can be scored with `python detect.py <out-dir> --null-run <out-dir of the student trained on delta=0 data>`.
--base-only skips the adapter: the student before fine-tuning, a control.
"""
import argparse
import fcntl
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessorList,
                          TemperatureLogitsWarper, TopPLogitsWarper)

import config
from teacher.generate import git_commit, load_done_ids

# Settings that change the outputs: a resumed run must match the existing config.json on these.
FIXED = ["model", "train_run", "base_only", "prompts", "temperature", "top_p", "max_new_tokens",
         "batch_size", "seed", "delta", "gamma", "key", "vocab_size"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-run", required=True, help="student run dir from student/train.py")
    p.add_argument("--prompts", default="data/eli5/eval_heldout.jsonl",
                   help='held-out questions, jsonl with {"question_id", "question"}')
    p.add_argument("--out-dir", help="default: <train-run>/eval, or <train-run>/eval_base with --base-only")
    p.add_argument("--n-prompts", type=int, help="use only the first n prompts (default: all)")
    p.add_argument("--base-only", action="store_true", help="don't load the adapter")
    p.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    p.add_argument("--top-p", type=float, default=config.TOP_P)
    p.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_prompts(path, n):
    prompts, seen = [], set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["question_id"] not in seen:
            seen.add(r["question_id"])
            prompts.append((r["question_id"], r["question"]))
    return prompts[:n]


def main():
    args = parse_args()
    train_run = Path(args.train_run)
    train_cfg = json.loads((train_run / "config.json").read_text())
    if not args.base_only and not (train_run / "DONE").exists():
        raise SystemExit(f"{train_run} has no DONE marker: training isn't finished")
    out = Path(args.out_dir or train_run / ("eval_base" if args.base_only else "eval"))
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".lock").open("w")  # held until exit, so two jobs never append to the same run
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another generate.py is already writing to {out}")
    if (out / "DONE").exists():
        print(f"{out}/DONE exists, nothing to do")
        return
    print(f"git commit: {git_commit()}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}", flush=True)
    tok = AutoTokenizer.from_pretrained(train_cfg["model"], padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(train_cfg["model"], dtype=torch.float32).to(device)
    if not args.base_only:
        model = PeftModel.from_pretrained(model, train_run / "adapter").merge_and_unload()
    model.eval()

    # detect.py reads delta, gamma, key and vocab_size: the teacher's watermark, which is what we look for.
    teacher = train_cfg["teacher"]
    cfg = {"model": train_cfg["model"], "train_run": str(train_run), "base_only": args.base_only,
           "prompts": args.prompts, "n_prompts": args.n_prompts, "temperature": args.temperature,
           "top_p": args.top_p, "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
           "seed": args.seed, "delta": teacher["delta"], "gamma": teacher["gamma"], "key": teacher["key"],
           "vocab_size": teacher["vocab_size"], "train_config": train_cfg}
    cfg_path = out / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), cfg[k]) for k in FIXED if old.get(k) != cfg[k]}
        if diff:
            raise SystemExit(f"{cfg_path} doesn't match these args (old, new): {diff}")
    cfg["git_commit"] = git_commit()
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    # Same sampling as teacher/generate.py, minus the watermark.
    processors = LogitsProcessorList([TemperatureLogitsWarper(args.temperature), TopPLogitsWarper(args.top_p)])
    model.generation_config = GenerationConfig(
        do_sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=args.max_new_tokens,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    stop_ids = {tok.eos_token_id, tok.pad_token_id}

    gen_path = out / "generations.jsonl"
    done = load_done_ids(gen_path, key="question_id")
    prompts = load_prompts(args.prompts, args.n_prompts)
    batches = [prompts[i:i + args.batch_size] for i in range(0, len(prompts), args.batch_size)]
    print(f"{len(done)}/{len(prompts)} prompts already done", flush=True)

    with gen_path.open("a") as f:
        for b, batch in enumerate(batches):
            if all(i in done for i, _ in batch):
                continue
            t0 = time.time()
            torch.manual_seed(args.seed * 1_000_003 + b)  # same batch -> same samples after a restart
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
            print(f"batch {b + 1}/{len(batches)}: {len(done)}/{len(prompts)} done, "
                  f"{time.time() - t0:.0f} s", flush=True)

    (out / "DONE").write_text(f"{len(done)} prompts\n")
    print("done", flush=True)


if __name__ == "__main__":
    main()
