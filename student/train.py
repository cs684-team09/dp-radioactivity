"""Student: LoRA fine-tune on teacher answers, optionally with DP-SGD (--dp, Opacus).

Run from the repo root as `python -m student.train ...` (so the shared code imports).
--data is a teacher run's Hugging Face dataset repo (e.g. cs684-team09/eli5-1.7b-kgw-delta2) or a local run dir.
Either way it needs the filtered train.jsonl (teacher/filter.py) and config.json. Jobs run offline: download the
repo once on the login node (`hf download <repo> --repo-type dataset`) and the job reads it from the cache.
Trains on train.jsonl: the prompt from config.render, then the teacher's token_ids (+ EOS if the answer
finished), with the loss on the answer tokens only. An example longer than --max-len stops the run, never truncates.

Batches are Poisson-sampled for DP and non-DP alike: at each step every example joins with probability
batch_size / N, so a batch's size varies around --batch-size. Step k's batch depends only on (seed, k),
so the data position after a restart is just the step. With --dp, each example's gradient is clipped
to --max-grad-norm and Gaussian noise is added, calibrated to reach --epsilon after all steps.

Checkpoints to <run-dir>/ckpt.pt every --ckpt-minutes and on SIGTERM (sent by train.sbatch before the
time limit), and resumes from it. Writes <run-dir>/adapter/ and <run-dir>/DONE at the end.
"""
import argparse
import fcntl
import json
import math
import os
import signal
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError, LocalEntryNotFoundError
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from teacher.generate import git_commit

# Args that don't change the result: a resumed run may differ from config.json on these.
FREE = {"run_dir", "ckpt_minutes", "log_every", "git_commit", "noise_multiplier"}  # noise: derived


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--data", required=True,
                   help="teacher run with train.jsonl and config.json: a Hugging Face dataset repo or a local dir")
    p.add_argument("--model", default=config.STUDENT)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=32, help="expected examples per step")
    p.add_argument("--micro-batch-size", type=int, default=8, help="examples per forward pass (memory only)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--max-len", type=int, default=config.MAX_SEQ_LEN,
                   help="prompt + answer + EOS tokens; a longer example stops the run")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dp", action="store_true", help="train with DP-SGD")
    p.add_argument("--epsilon", type=float, default=3.0, help="DP target epsilon after all steps")
    p.add_argument("--dp-delta", type=float, default=1e-5)
    p.add_argument("--max-grad-norm", type=float, default=1.0,
                   help="per-example clip norm with --dp, else clip norm of the batch gradient")
    p.add_argument("--ckpt-minutes", type=float, default=20.0)
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args()


def fetch(source, name):
    """Path of `name` in a local run dir, or in a Hugging Face dataset repo (cached, so offline jobs work)."""
    if Path(source).is_dir():
        path = Path(source) / name
        if not path.exists():
            raise SystemExit(f"{path} not found")
        return path
    try:
        return Path(hf_hub_download(source, name, repo_type="dataset"))
    except (HfHubHTTPError, LocalEntryNotFoundError) as e:
        raise SystemExit(f"{source} is not a local dir and {name} could not be fetched from Hugging Face "
                         f"(not logged in or not in the org? not downloaded yet on the login node?): {e}")


def load_examples(train_path, tok, max_len):
    """(token ids, prompt length) per answer, prompt rendered by config.render exactly as in teacher/generate.py."""
    examples, seen, too_long = [], set(), []
    for line in train_path.read_text().splitlines():
        r = json.loads(line)
        if r["question_id"] in seen:
            continue
        seen.add(r["question_id"])
        prompt = tok(config.render(tok, r["question"]), add_special_tokens=False).input_ids
        ids = prompt + r["token_ids"] + ([tok.eos_token_id] if r["finished_with_eos"] else [])
        if len(ids) > max_len:
            too_long.append(len(ids))
        examples.append((ids, len(prompt)))
    if too_long:
        raise SystemExit(f"{len(too_long)} of {len(examples)} examples are longer than --max-len {max_len} "
                         f"(longest {max(too_long)}): truncating would cut off the answer's end, so stopping")
    return examples


def batch_indices(step, n, q, seed):
    """Poisson sampling: each of the n examples is in step's batch with probability q."""
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    return (torch.rand(n, generator=g) < q).nonzero().flatten().tolist()


def collate(examples, pad_id, device):
    T = max(len(ids) for ids, _ in examples)
    input_ids = torch.full((len(examples), T), pad_id)
    attention_mask = torch.zeros((len(examples), T), dtype=torch.long)
    labels = torch.full((len(examples), T), -100)
    for j, (ids, n_prompt) in enumerate(examples):
        input_ids[j, :len(ids)] = torch.tensor(ids)
        attention_mask[j, :len(ids)] = 1
        labels[j, n_prompt:len(ids)] = torch.tensor(ids[n_prompt:])
    return input_ids.to(device), attention_mask.to(device), labels.to(device)


def per_example_loss(model, input_ids, attention_mask, labels):
    """Mean next-token loss over each example's answer tokens, shape (batch,)."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
    labels = labels[:, 1:]
    ce = F.cross_entropy(logits[:, :-1].transpose(1, 2), labels, ignore_index=-100, reduction="none")
    return ce.sum(1) / (labels != -100).sum(1).clamp(min=1)


def main():
    args = parse_args()
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / ".lock").open("w")  # held until exit, so two jobs never train the same run
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another train.py is already running in {run}")
    if (run / "DONE").exists():
        print(f"{run}/DONE exists, nothing to do")
        return
    print(f"git commit: {git_commit()}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}", flush=True)
    torch.manual_seed(args.seed)  # LoRA init
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)

    teacher = json.loads(fetch(args.data, "config.json").read_text())
    if teacher["vocab_size"] != model.config.vocab_size:
        raise SystemExit(f"teacher vocab {teacher['vocab_size']} != student vocab {model.config.vocab_size}: "
                         "the watermark is defined over teacher token ids, use a student with the same tokenizer")
    config.check_tokenizers(AutoTokenizer.from_pretrained(teacher["model"]), tok)
    train_path = fetch(args.data, "train.jsonl")
    examples = load_examples(train_path, tok, args.max_len)
    n = len(examples)
    q = args.batch_size / n
    total_steps = math.ceil(args.epochs * n / args.batch_size)

    cfg = {k: v for k, v in vars(args).items() if k != "run_dir"}
    # For a Hugging Face repo the snapshot folder is named after the commit, so a resume can't silently use newer data.
    cfg.update(data_revision=None if Path(args.data).is_dir() else train_path.parent.name,
               n_examples=n, sample_rate=q, total_steps=total_steps,
               teacher={k: teacher.get(k) for k in ["model", "delta", "gamma", "key", "vocab_size", "git_commit"]})
    cfg_path = run / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), cfg.get(k)) for k in (old.keys() | cfg.keys()) - FREE if old.get(k) != cfg.get(k)}
        if diff:
            raise SystemExit(f"{cfg_path} doesn't match these args (old, new): {diff}")

    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=args.lora_targets.split(","), task_type="CAUSAL_LM"))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{n} examples, {total_steps} steps, {sum(p.numel() for p in params):,} trainable params", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(1, int(args.warmup_ratio * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))))

    train_model, optimizer, accountant, sigma = model, opt, None, None
    if args.dp:
        from opacus import GradSampleModule
        from opacus.accountants import RDPAccountant
        from opacus.accountants.utils import get_noise_multiplier
        from opacus.optimizers import DPOptimizer
        sigma = get_noise_multiplier(target_epsilon=args.epsilon, target_delta=args.dp_delta, sample_rate=q,
                                     steps=total_steps, accountant="rdp")
        # The loss is a sum of per-example losses, so per-example grads need no rescaling ("sum");
        # the optimizer divides the clipped, noised sum by the expected batch size ("mean").
        train_model = GradSampleModule(model, loss_reduction="sum")
        optimizer = DPOptimizer(opt, noise_multiplier=sigma, max_grad_norm=args.max_grad_norm,
                                expected_batch_size=args.batch_size, loss_reduction="mean")
        accountant = RDPAccountant()
        print(f"DP-SGD: noise multiplier {sigma:.3f} for epsilon {args.epsilon} at delta {args.dp_delta}",
              flush=True)
    cfg["noise_multiplier"] = sigma
    cfg["git_commit"] = git_commit()
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    step = 0
    ckpt, prev = run / "ckpt.pt", run / "ckpt_prev.pt"
    latest = ckpt if ckpt.exists() else prev if prev.exists() else None
    if latest:
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(model, ck["lora"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        step = ck["step"]
        torch.set_rng_state(ck["rng_cpu"])
        if device == "cuda" and ck["rng_cuda"] is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"])
        if args.dp:
            accountant.history = ck["accountant_history"]
        print(f"resumed from {latest.name} at step {step}", flush=True)

    def save_ckpt():
        """Write to a temp file, then rename. Keeps the previous checkpoint as ckpt_prev.pt."""
        tmp = run / "ckpt.pt.tmp"
        torch.save({"lora": get_peft_model_state_dict(model), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "step": step, "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
                    "accountant_history": accountant.history if args.dp else None}, tmp)
        if ckpt.exists():
            os.replace(ckpt, prev)
        os.replace(tmp, ckpt)
        print(f"checkpoint at step {step}", flush=True)

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
    last_save = t0 = time.time()
    while step < total_steps:
        idx = batch_indices(step, n, q, args.seed)
        chunks = [idx[i:i + args.micro_batch_size] for i in range(0, len(idx), args.micro_batch_size)]
        loss_sum = 0.0
        for c, chunk in enumerate(chunks):
            losses = per_example_loss(train_model, *collate([examples[i] for i in chunk], tok.pad_token_id, device))
            (losses.sum() if args.dp else losses.sum() / args.batch_size).backward()
            loss_sum += losses.sum().item()
            if args.dp:  # clips and accumulates each chunk; adds noise and steps after the last one
                optimizer.signal_skip_step(do_skip=c < len(chunks) - 1)
                optimizer.step()
                optimizer.zero_grad()
        if chunks and not args.dp:
            torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            opt.step()
            opt.zero_grad()
        # An empty batch (probability ~e^-batch_size) skips the update; it reveals nothing about the data.
        sched.step()
        if args.dp:
            accountant.step(noise_multiplier=sigma, sample_rate=q)
        step += 1

        if step % args.log_every == 0 or step == total_steps:
            eps = f", epsilon {accountant.get_epsilon(delta=args.dp_delta):.2f}" if args.dp else ""
            print(f"step {step}/{total_steps}: loss {loss_sum / max(1, len(idx)):.4f}, batch {len(idx)}, "
                  f"lr {sched.get_last_lr()[0]:.2e}{eps}, {(time.time() - t0) / 60:.1f} min", flush=True)
        if stop or time.time() - last_save > 60 * args.ckpt_minutes:
            save_ckpt()
            last_save = time.time()
            if stop:
                print("stopped by SIGTERM", flush=True)
                return

    save_ckpt()
    model.save_pretrained(run / "adapter")
    done = {"steps": step, "epsilon": accountant.get_epsilon(delta=args.dp_delta) if args.dp else None}
    (run / "DONE").write_text(json.dumps(done) + "\n")
    print(f"done: {done}", flush=True)


if __name__ == "__main__":
    main()
