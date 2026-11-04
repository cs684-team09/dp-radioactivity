"""LoRA distillation with standard, clipping-only, noise-only, or private AdamW.

Run from the repo root: python -m student.train --help.
Inputs are pinned HF references or local files. Validation and evaluation questions
must be disjoint from training. Recovery includes optimizer, RNG, and accountant.
"""
import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import pickle
import random
import signal
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from experiments import TRAIN_DEFAULTS, canonical_hash, provenance
from hf_data import (ANSWER_FIELDS, check_disjoint, exact_revision, file_metadata, load_jsonl, read_jsonl, reference,
                     resolve_file, sibling, tokenizer_fingerprint)
from student.mechanisms import MODES, GradientAccumulator, calibrate_noise, wrap_for_grad_samples


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--manifest", help="optional Phase 1 resolved plan or training.json")
    p.add_argument("--data", help="filtered teacher directory, pinned HF repo, or reference JSON")
    p.add_argument("--model", default=config.STUDENT)
    p.add_argument("--model-revision", type=exact_revision)
    p.add_argument("--teacher-model-revision", type=exact_revision)
    p.add_argument("--data-revision", type=exact_revision)
    p.add_argument("--data-filename", default="train.jsonl")
    p.add_argument("--data-config-filename", default="config.json")
    for name in ("epochs", "lr", "warmup_ratio", "weight_decay", "lora_alpha", "lora_dropout", "max_grad_norm", "dp_delta"):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=TRAIN_DEFAULTS[name])
    for name in ("batch_size", "micro_batch_size", "lora_r", "max_len"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=TRAIN_DEFAULTS[name])
    p.add_argument("--lora-targets", default=",".join(TRAIN_DEFAULTS["lora_targets"]))
    p.add_argument("--optimizer", choices=["adamw"], default="adamw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--dp", action="store_true", help="deprecated alias for --mode dp")
    p.add_argument("--epsilon", type=float, help="full-DP target; defaults to 3 in dp mode")
    p.add_argument("--matched-epsilon", type=float, help="full-DP reference epsilon for mechanism ablations")
    p.add_argument("--global-max-grad-norm", type=float, help="optional standard-only batch clipping (default off)")
    p.add_argument("--validation", help="clean question/answer JSONL or pinned reference JSON")
    p.add_argument("--eval-prompts", help="held-out detection questions; used here only to check split separation")
    p.add_argument("--snapshot-epochs", type=float, nargs="*", default=[])
    p.add_argument("--snapshot-steps", type=int, nargs="*", default=[])
    p.add_argument("--validation-batch-size", type=int, default=8)
    p.add_argument("--ckpt-minutes", type=float, default=20.0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--stop-after-step", type=int, help="save and exit at this absolute step, for local resume smoke tests")
    known, _ = p.parse_known_args(argv)
    manifest = json.loads(Path(known.manifest).read_text()) if known.manifest else None
    mapped = {}
    if manifest:
        training = manifest["training"]
        if canonical_hash(training) != manifest["training_hash"]:
            p.error("manifest training hash is invalid")
        mapped = {k: v for k, v in training.items() if k in TRAIN_DEFAULTS or k in
                  {"mode", "epsilon", "matched_epsilon", "seed", "global_max_grad_norm"}}
        mapped.update(data=training["data"], model=training["model"]["repo_id"],
                      model_revision=training["model"]["revision"],
                      teacher_model_revision=training["teacher"]["revision"])
        mapped["lora_targets"] = ",".join(training["lora_targets"])
        mapped.pop("sampling", None)
        mapped.pop("dtype", None)
        if manifest.get("validation"):
            mapped["validation"] = manifest["validation"]
        if manifest.get("generation"):
            mapped["eval_prompts"] = manifest["generation"]["prompts"]
        mapped["snapshot_epochs"] = manifest.get("snapshot_epochs", [])
        p.set_defaults(**mapped)
    args = p.parse_args(argv)
    if args.dp:
        if args.mode not in (None, "dp"):
            p.error("--dp conflicts with --mode")
        warnings.warn("--dp is deprecated; use --mode dp", FutureWarning)
    args.mode = args.mode or ("dp" if args.dp else "standard")
    args.dp = args.mode == "dp"
    args.epsilon = (3.0 if args.epsilon is None else args.epsilon) if args.dp else args.epsilon
    if not args.dp and args.epsilon is not None:
        p.error("--epsilon is only for full DP; use --matched-epsilon for ablations")
    if args.mode in {"clip_only", "noise_only"}:
        if args.matched_epsilon is None:
            p.error("ablations require --matched-epsilon")
    elif args.matched_epsilon is not None:
        p.error("--matched-epsilon is only for ablations")
    if args.global_max_grad_norm is not None and args.mode != "standard":
        p.error("--global-max-grad-norm is standard-only; per-example clipping uses --max-grad-norm")
    for name in ("data", "validation", "eval_prompts"):
        if not getattr(args, name):
            p.error(f"--{name.replace('_', '-')} is required (never substitute training data for validation)")
    positive = ["epochs", "lr", "lora_alpha", "max_grad_norm", "batch_size", "micro_batch_size", "lora_r",
                "max_len", "validation_batch_size", "ckpt_minutes", "log_every"]
    positive += [k for k in ("epsilon", "matched_epsilon", "global_max_grad_norm", "stop_after_step")
                 if getattr(args, k) is not None]
    for name in positive:
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            p.error(f"{name} must be finite and positive")
    if args.seed < 0 or not 0 < args.dp_delta < 1 or not 0 <= args.lora_dropout < 1 or not 0 <= args.warmup_ratio < 1:
        p.error("invalid seed, privacy delta, dropout, or warmup")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0 or not args.lora_targets:
        p.error("invalid weight decay or LoRA targets")
    if any(not math.isfinite(x) or x <= 0 or x > args.epochs for x in args.snapshot_epochs):
        p.error("snapshot epochs must be positive and no later than the final epoch")
    if any(x <= 0 for x in args.snapshot_steps):
        p.error("snapshot steps must be positive")
    if len(set(args.snapshot_steps)) != len(args.snapshot_steps) or len(set(args.snapshot_epochs)) != len(args.snapshot_epochs):
        p.error("snapshot milestones must be unique")
    if manifest:
        for key, value in mapped.items():
            if key not in {"validation", "eval_prompts", "snapshot_epochs"} and getattr(args, key) != value:
                p.error(f"{key} overrides the resolved manifest; create a new configuration")
    args.resolved_manifest = manifest
    return args


def fetch(source, name, revision=None):
    ref = reference(source, "train.jsonl", revision)
    return resolve_file(ref if name == "train.jsonl" else sibling(ref, name))


def encode_examples(rows, tok, max_len, reference_answers=False):
    examples, too_long = [], []
    for r in rows:
        prompt = tok(config.render(tok, r["question"]), add_special_tokens=False).input_ids
        answer = r.get("token_ids")
        if answer is None and reference_answers:
            answer = tok(r["answer"], add_special_tokens=False).input_ids
        if not isinstance(answer, list) or not answer or any(type(t) is not int or t < 0 for t in answer):
            raise ValueError("answers must have nonempty valid token IDs")
        if "finished_with_eos" in r and type(r["finished_with_eos"]) is not bool:
            raise ValueError("finished_with_eos must be a Boolean")
        if "num_answer_tokens" in r and r["num_answer_tokens"] != len(answer):
            raise ValueError("answer token count differs from token IDs")
        ids = prompt + answer + ([tok.eos_token_id] if r.get("finished_with_eos", True) else [])
        if len(ids) > max_len:
            too_long.append(len(ids))
        examples.append((ids, len(prompt)))
    if too_long:
        raise SystemExit(f"{len(too_long)} of {len(examples)} examples are longer than --max-len {max_len} "
                         f"(longest {max(too_long)}): truncating would cut off the answer's end, so stopping")
    return examples


def load_examples(train_path, tok, max_len):
    return encode_examples(read_jsonl(train_path, ANSWER_FIELDS), tok, max_len)


def batch_indices(step, n, q, seed):
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    return (torch.rand(n, generator=g) < q).nonzero().flatten().tolist()


def collate(examples, pad_id, device):
    length = max(len(ids) for ids, _ in examples)
    inputs = torch.full((len(examples), length), pad_id)
    mask = torch.zeros_like(inputs)
    labels = torch.full_like(inputs, -100)
    for j, (ids, n_prompt) in enumerate(examples):
        inputs[j, :len(ids)] = torch.tensor(ids)
        mask[j, :len(ids)] = 1
        labels[j, n_prompt:len(ids)] = torch.tensor(ids[n_prompt:])
    return inputs.to(device), mask.to(device), labels.to(device)


def answer_loss(model, input_ids, attention_mask, labels):
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
    target = labels[:, 1:]
    ce = F.cross_entropy(logits[:, :-1].transpose(1, 2), target, ignore_index=-100, reduction="none")
    return ce.sum(1), (target != -100).sum(1)


def per_example_loss(model, input_ids, attention_mask, labels):
    sums, counts = answer_loss(model, input_ids, attention_mask, labels)
    return sums / counts.clamp(min=1)


def rng_state():
    return {"cpu": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None}


def restore_rng(state):
    torch.set_rng_state(state["cpu"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextlib.contextmanager
def preserved_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def validation_nll(model, examples, pad_id, device, batch_size):
    was_training = model.training
    with preserved_rng():
        try:
            model.eval()
            loss_sum, tokens = 0.0, 0
            with torch.no_grad():
                for start in range(0, len(examples), batch_size):
                    sums, counts = answer_loss(model, *collate(examples[start:start + batch_size], pad_id, device))
                    loss_sum += sums.sum().item()
                    tokens += counts.sum().item()
            if not tokens:
                raise ValueError("validation has no answer tokens")
            return loss_sum / tokens
        finally:
            model.train(was_training)


def atomic_json(path, document):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as f:
        json.dump(document, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def adapter_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(get_peft_model_state_dict(model).items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((str(tensor.dtype), list(tensor.shape))).encode())
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save_snapshot(model, path, metadata):
    """Atomic directory commit; validate existing snapshots without replacing them."""
    path = Path(path)
    expected = {**metadata, "adapter_sha256": adapter_digest(model)}
    if path.exists():
        existing = json.loads((path / "metadata.json").read_text())
        for key in ("training_hash", "execution_hash", "step", "validation_hash", "adapter_sha256"):
            if existing.get(key) != expected.get(key):
                raise ValueError(f"immutable snapshot {path} differs on {key}")
        for name, digest in existing["files"].items():
            if file_metadata({"path": str(path / name)}, path / name)["sha256"] != digest:
                raise ValueError(f"snapshot file is corrupt: {path / name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    model.save_pretrained(temp)
    expected["files"] = {f.name: file_metadata({"path": str(f)}, f)["sha256"]
                         for f in temp.iterdir() if f.is_file()}
    atomic_json(temp / "metadata.json", expected)
    os.rename(temp, path)


def load_checkpoint(run, training_hash, execution_hash):
    required = {"schema_version", "training_hash", "execution_hash", "lora", "optimizer", "scheduler",
                "step", "rng", "noise_rng", "accountant", "elapsed_seconds", "sources", "code"}
    for name in ("ckpt.pt", "ckpt_prev.pt"):
        path = Path(run) / name
        if not path.exists():
            continue
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(ck, dict):
                raise ValueError("checkpoint is not a dictionary")
            if "training_hash" not in ck or ck.get("schema_version") != 2:
                raise SystemExit("legacy checkpoint cannot be resumed with Phase 2 mechanisms; use a new run directory")
            if ck["training_hash"] != training_hash or ck.get("execution_hash") != execution_hash:
                raise SystemExit("checkpoint training identity differs; use a new run directory")
            if not required.issubset(ck):
                raise ValueError("checkpoint is missing recovery state")
            return ck, name
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ValueError) as exc:
            print(f"cannot read {path.name}: {exc}; checking previous checkpoint", flush=True)
    if any((Path(run) / name).exists() for name in ("ckpt.pt", "ckpt_prev.pt")):
        raise SystemExit("no valid recovery checkpoint")
    return None, None


def recover_metrics(path, step):
    """Drop partial/speculative rows after a crash or fallback checkpoint."""
    if not path.exists():
        return
    kept = []
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise ValueError("corrupt non-final metrics row")
            break
        if row["step"] <= step:
            kept.append(json.dumps(row, allow_nan=False) + "\n")
    temp = path.with_name(path.name + ".tmp")
    temp.write_text("".join(kept))
    os.replace(temp, path)


def train_loop(model, tok, examples, validation, args, run, cfg, stop=None):
    """Train a prepared LoRA model; reusable for tiny offline integration tests."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("no trainable parameters")
    n = len(examples)
    if not 0 < args.batch_size <= n:
        raise ValueError("expected batch size must be positive and no greater than dataset size")
    q, total_steps = args.batch_size / n, math.ceil(args.epochs * n / args.batch_size)
    milestones = {}
    for epoch in args.snapshot_epochs:
        milestone = math.ceil(epoch * n / args.batch_size)
        if milestone in milestones:
            raise ValueError("snapshot epochs round to the same step; choose distinct milestones")
        milestones[milestone] = f"epoch-{epoch:g}"
    for step in args.snapshot_steps:
        if step > total_steps:
            raise ValueError("snapshot step exceeds training duration")
        if step in milestones:
            raise ValueError("snapshot step overlaps a requested epoch; request that milestone once")
        milestones[step] = f"step-{step}"
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(1, int(args.warmup_ratio * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))))
    reference_sigma = calibrate_noise(args.mode, args.epsilon, args.matched_epsilon, args.dp_delta, q, total_steps)
    noise_generator = torch.Generator(device=device).manual_seed(args.seed + 2_000_003)
    gradients = GradientAccumulator(params, args.mode, args.batch_size, args.max_grad_norm,
                                    reference_sigma, noise_generator, args.global_max_grad_norm)
    accountant = None
    if args.dp:
        from opacus.accountants import RDPAccountant
        accountant = RDPAccountant()
    cfg.update(n_examples=n, sample_rate=q, total_steps=total_steps, reference_noise_multiplier=reference_sigma,
               noise_multiplier=reference_sigma if args.mode in {"dp", "noise_only"} else 0.0,
               noise_std_on_sum=gradients.noise_std, privacy_accounted=args.dp,
               privacy_scope="example-level Poisson Gaussian accountant for adapter releases; "
                             "raw losses, validation metrics, and data-dependent preprocessing are not privatized; "
                             "seeded research RNG, not cryptographic randomness")
    print(f"{n} examples, {total_steps} steps, {sum(p.numel() for p in params):,} trainable params; "
          f"{args.mode} AdamW, reference sigma {reference_sigma:.6g}, noise std on sum {gradients.noise_std:.6g}",
          flush=True)
    if args.mode != "standard":
        import opacus
        cfg["opacus_version"] = opacus.__version__
    cfg_path = run / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old.get("training_hash") != cfg["training_hash"] or old.get("execution_hash") != cfg["execution_hash"]:
            raise SystemExit("run training configuration differs; use a new run directory")
        if old.get("validation_hash") != cfg["validation_hash"]:
            raise SystemExit("in-training validation reference differs; evaluate the saved model separately")
        for key in ("sample_rate", "total_steps", "reference_noise_multiplier", "opacus_version"):
            if old.get(key) != cfg.get(key):
                raise SystemExit(f"resume derived mechanism setting differs: {key}")
    ck, source = load_checkpoint(run, cfg["training_hash"], cfg["execution_hash"])
    step, elapsed = 0, 0.0
    if ck:
        set_peft_model_state_dict(model, ck["lora"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        step, elapsed = ck["step"], ck["elapsed_seconds"]
        if type(step) is not int or not 0 <= step <= total_steps:
            raise ValueError("invalid checkpoint step")
        if args.dp:
            accountant.load_state_dict(ck["accountant"])
        elif ck["accountant"] is not None:
            raise ValueError("non-private checkpoint unexpectedly contains an accountant")
        noise_generator.set_state(ck["noise_rng"])
        print(f"resumed from {source} at step {step}", flush=True)
    for milestone, name in milestones.items():
        if milestone <= step and not (run / "snapshots" / name).exists():
            raise ValueError(f"cannot create past snapshot {name} from step {step}; evaluate an existing adapter")
    atomic_json(cfg_path, cfg)
    if (run / "DONE").exists():
        if not (run / "adapter" / "metadata.json").is_file() or step != total_steps:
            raise ValueError("DONE run is missing its final adapter or final checkpoint")
        print(f"{run}/DONE exists, nothing to do", flush=True)
        return True
    metrics_path = run / "training_metrics.jsonl"
    recover_metrics(metrics_path, step)
    model.train()
    train_model = wrap_for_grad_samples(model, args.mode)
    # Restore after hook construction/imports, which may initialize library state.
    if ck:
        restore_rng(ck["rng"])
    previous_epsilon = accountant.get_epsilon(args.dp_delta) if accountant is not None and accountant.history else 0.0
    stop = stop if stop is not None else []
    start_time = last_save = time.monotonic()
    current_valid = source == "ckpt.pt"

    def save():
        nonlocal current_valid
        document = {"schema_version": 2, "training_hash": cfg["training_hash"],
                    "execution_hash": cfg["execution_hash"], "lora": get_peft_model_state_dict(model),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "step": step,
                    "rng": rng_state(), "noise_rng": noise_generator.get_state(),
                    "accountant": accountant.state_dict() if accountant is not None else None,
                    "elapsed_seconds": elapsed + time.monotonic() - start_time,
                    "sources": cfg["sources"], "code": cfg["code"]}
        temp = run / "ckpt.pt.tmp"
        with temp.open("wb") as f:
            torch.save(document, f)
            f.flush()
            os.fsync(f.fileno())
        if current_valid and (run / "ckpt.pt").exists():
            os.replace(run / "ckpt.pt", run / "ckpt_prev.pt")
        os.replace(temp, run / "ckpt.pt")
        current_valid = True
        # Informational progress only. Resume still validates/loads the actual checkpoint.
        atomic_json(run / "checkpoint_info.json", {"training_hash": cfg["training_hash"],
                    "execution_hash": cfg["execution_hash"], "step": step,
                    "epsilon": previous_epsilon if args.dp else None})
        print(f"checkpoint at step {step}", flush=True)

    try:
        while step < total_steps:
            if stop:
                save()
                return False
            idx = batch_indices(step, n, q, args.seed)
            gradients.begin()
            loss_sum = 0.0
            for start in range(0, len(idx), args.micro_batch_size):
                chunk = idx[start:start + args.micro_batch_size]
                losses = per_example_loss(train_model, *collate([examples[i] for i in chunk], tok.pad_token_id, device))
                losses.sum().backward()
                gradients.accumulate(len(chunk))
                loss_sum += losses.sum().item()
            gradients.finish(optimizer)
            scheduler.step()
            step += 1
            epsilon = None
            if accountant is not None:
                accountant.step(noise_multiplier=reference_sigma, sample_rate=q)
                epsilon = accountant.get_epsilon(args.dp_delta)
                if epsilon + 1e-10 < previous_epsilon:
                    raise RuntimeError("privacy expenditure decreased")
                previous_epsilon = epsilon
            val = None
            if step in milestones or step == total_steps:
                val = validation_nll(model, validation, tok.pad_token_id, device, args.validation_batch_size)
                metadata = {"training_hash": cfg["training_hash"], "execution_hash": cfg["execution_hash"],
                            "validation_hash": cfg["validation_hash"], "step": step,
                            "expected_epoch": step * args.batch_size / n, "training_loss": loss_sum / len(idx) if idx else None,
                            "validation_nll": val, "epsilon": epsilon, "target_epsilon": args.epsilon,
                            "dp_delta": args.dp_delta if args.dp else None, "privacy_accounted": args.dp,
                            "privacy_scope": cfg["privacy_scope"], "noise_std_on_sum": gradients.noise_std,
                            "mode": args.mode, "optimizer": "adamw", "sample_rate": q,
                            "noise_multiplier": cfg["noise_multiplier"], "reference_noise_multiplier": reference_sigma,
                            "matched_epsilon": args.matched_epsilon, "reference_dp_delta": args.dp_delta,
                            "max_grad_norm": args.max_grad_norm, "code": cfg["code"]}
                if step in milestones:
                    save_snapshot(model, run / "snapshots" / milestones[step], metadata)
                if step == total_steps:
                    save_snapshot(model, run / "adapter", metadata)
            if step % args.log_every == 0 or val is not None:
                row = {"step": step, "expected_epoch": step * args.batch_size / n,
                       "training_loss": loss_sum / len(idx) if idx else None, "validation_nll": val,
                       "batch_size": len(idx), "lr": scheduler.get_last_lr()[0], "epsilon": epsilon,
                       "mode": args.mode, "noise_std_on_sum": gradients.noise_std,
                       "elapsed_seconds": elapsed + time.monotonic() - start_time,
                       "peak_gpu_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None}
                with metrics_path.open("a") as f:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                    f.flush()
                print(f"step {step}/{total_steps}: loss {row['training_loss']}, epsilon {epsilon}, "
                      f"{row['elapsed_seconds'] / 60:.2f} min", flush=True)
            if stop or step in milestones or step == total_steps or time.monotonic() - last_save >= args.ckpt_minutes * 60:
                save()
                last_save = time.monotonic()
            if stop or args.stop_after_step is not None and step >= args.stop_after_step and step < total_steps:
                if not stop and step not in milestones:
                    save()
                return False
        epsilon = accountant.get_epsilon(args.dp_delta) if accountant is not None else None
        if epsilon is not None and not args.epsilon - 0.011 <= epsilon <= args.epsilon + 0.001:
            raise RuntimeError(f"final epsilon {epsilon} is outside calibration tolerance of target {args.epsilon}")
        atomic_json(run / "DONE", {"steps": step, "mode": args.mode, "optimizer": "adamw", "epsilon": epsilon,
                                   "privacy_accounted": args.dp, "training_hash": cfg["training_hash"]})
        return True
    finally:
        if train_model is not model:
            train_model.remove_hooks()


def main(argv=None):
    args = parse_args(argv)
    run = Path(args.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another train.py is already running in {run}")
        data_ref = reference(args.data, args.data_filename, args.data_revision)
        train_path = resolve_file(data_ref)
        teacher_ref = sibling(data_ref, args.data_config_filename)
        teacher_path = resolve_file(teacher_ref)
        teacher = json.loads(teacher_path.read_text())
        preparation = (args.resolved_manifest or {}).get("preparation")
        if preparation:
            from prepare_data import deferred_paths, verify_prepared
            digest = canonical_hash(preparation)
            if (args.resolved_manifest["training"].get("preparation_hash") != digest
                    or teacher.get("preparation_hash") != digest or not verify_prepared(preparation)
                    or str(train_path.resolve()) not in {p for p in deferred_paths(preparation)
                                                         if Path(p).name == "train.jsonl"}):
                raise ValueError("training inputs differ from their completed preparation manifest")
        rows = read_jsonl(train_path, ANSWER_FIELDS)
        val_ref, eval_ref = reference(args.validation), reference(args.eval_prompts)
        val_rows, val_source = load_jsonl(val_ref, ("question_id", "question", "answer"))
        eval_rows, eval_source = load_jsonl(eval_ref)
        if any(not isinstance(r["answer"], str) or not r["answer"].strip() for r in val_rows):
            raise ValueError("validation needs nonempty clean reference answers")
        check_disjoint({"training": rows, "validation": val_rows, "evaluation": eval_rows})
        if not 0 < args.batch_size <= len(rows):
            raise ValueError("expected batch size must be positive and no greater than dataset size")
        if teacher.get("system_prompt", config.SYSTEM_PROMPT) != config.SYSTEM_PROMPT:
            raise ValueError("teacher data uses a different system prompt")
        teacher_revision = args.teacher_model_revision or teacher.get("model_revision")
        if teacher_revision is not None:
            exact_revision(teacher_revision, "teacher model revision")
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed % 2**32)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"device: {torch.cuda.get_device_name() if device == 'cuda' else 'cpu'}", flush=True)
        tok = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if tok.pad_token_id is None or tok.eos_token_id is None:
            raise ValueError("tokenizer must define pad and EOS token IDs")
        teacher_tok = AutoTokenizer.from_pretrained(teacher["model"], revision=teacher_revision)
        config.check_tokenizers(teacher_tok, tok)
        if teacher.get("tokenizer_fingerprint") not in (None, tokenizer_fingerprint(tok)):
            raise ValueError("dataset tokenizer fingerprint differs from the student")
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.model_revision,
                                                    dtype=torch.float32, attn_implementation="eager").to(device)
        model.config.use_cache = False
        if teacher["vocab_size"] != model.config.vocab_size:
            raise ValueError("teacher/student model vocab sizes differ")
        valid_tokens = set(tok.get_vocab().values())
        if any(token not in valid_tokens for row in rows for token in row["token_ids"]):
            raise ValueError("teacher answers contain IDs outside the tokenizer vocabulary")
        examples = encode_examples(rows, tok, args.max_len)
        validation = encode_examples(val_rows, tok, args.max_len, reference_answers=True)
        if any(token not in valid_tokens for ids, _ in validation for token in ids):
            raise ValueError("validation contains IDs outside the tokenizer vocabulary")
        sources = {"training": file_metadata(data_ref, train_path), "teacher": file_metadata(teacher_ref, teacher_path),
                   "validation": val_source, "evaluation": eval_source}
        scientific = {key: getattr(args, key) for key in TRAIN_DEFAULTS if hasattr(args, key)}
        scientific.update(mode=args.mode, seed=args.seed, epsilon=args.epsilon, matched_epsilon=args.matched_epsilon,
                          global_max_grad_norm=args.global_max_grad_norm, system_prompt=config.SYSTEM_PROMPT,
                          model=args.model, model_revision=getattr(model.config, "_commit_hash", None) or args.model_revision,
                          teacher_revision=teacher_revision, data_source=sources["training"], teacher_source=sources["teacher"],
                          n_examples=len(examples), mechanism_version=2)
        if Path(args.model).is_dir():
            scientific["local_model_files"] = {
                str(p.relative_to(args.model)): file_metadata({"path": str(p)}, p)["sha256"]
                for p in sorted(Path(args.model).rglob("*")) if p.is_file()}
        if preparation:
            scientific["preparation_hash"] = canonical_hash(preparation)
        execution_hash = canonical_hash(scientific)
        manifest = args.resolved_manifest
        if manifest:
            expected = manifest["training"]
            if expected.get("data_sha256") and expected["data_sha256"] != sources["training"]["sha256"]:
                raise ValueError("local training input differs from manifest digest")
            if teacher["model"] != expected["teacher"]["repo_id"]:
                raise ValueError("teacher metadata differs from manifest")
            if "watermarked_fraction" in expected:
                declared = teacher.get("mixture", {}).get("requested_fraction")
                if declared != expected["watermarked_fraction"]:
                    raise ValueError("dataset's declared mixture fraction differs from manifest")
        training_hash = manifest["training_hash"] if manifest else execution_hash
        cfg = {k: v for k, v in vars(args).items() if k not in {"run_dir", "resolved_manifest"}}
        code = provenance()
        cfg.update(training_hash=training_hash, execution_hash=execution_hash, sources=sources,
                   validation_hash=canonical_hash(val_source), scientific_config=scientific, code=code,
                   git_commit=(code["git_commit"] or "unknown") + ("-dirty" if code["dirty"] else ""),
                   model_revision=scientific["model_revision"], data_revision=data_ref.get("revision"),
                   teacher={k: teacher.get(k) for k in ("model", "model_revision", "delta", "gamma", "key",
                                                       "vocab_size", "watermark", "git_commit", "mixture")})
        if preparation:
            cfg["preparation"] = preparation  # Preserve pinned raw HF provenance in published model configs.
        # Stable architecture and LoRA initialization are reconstructed before RNG restore.
        model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                               lora_dropout=args.lora_dropout, target_modules=args.lora_targets.split(","),
                               task_type="CAUSAL_LM"))
        stop = []
        old_handler = signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
        try:
            complete = train_loop(model, tok, examples, validation, args, run, cfg, stop)
            print(f"done: {json.loads((run / 'DONE').read_text())}" if complete
                  else "saved; resume with the same scientific settings", flush=True)
        finally:
            signal.signal(signal.SIGTERM, old_handler)


if __name__ == "__main__":
    main()
