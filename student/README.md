# Student

Fine-tune a student on the teacher's answers (LoRA, optionally DP-SGD), let it answer held-out prompts,
and check whether the teacher's KGW watermark shows up in its text ("radioactivity").
Detection uses the shared `kgw.py` / `detect.py` in the repo root. Run everything from the repo root.

| File | |
|---|---|
| `student/train.py` | LoRA fine-tune on `<teacher run>/generations.jsonl`; `--dp` for DP-SGD (Opacus). Resumable. |
| `student/generate.py` | trained student answers held-out prompts → `<student run>/eval/generations.jsonl` |
| `student/*.sbatch` | Cook jobs, resubmit themselves before the time limit |

## Setup

| | |
|---|---|
| Student | `HuggingFaceTB/SmolLM2-360M-Instruct`, fp32. Shares the tokenizer with all SmolLM2 teachers, so its `token_ids` are scored directly |
| Training data | `prompt` + teacher `token_ids` (+ EOS if `finished`) in the chat template; loss on the answer only |
| LoRA | r 16, α 32, dropout 0.05, on all attention and MLP projections |
| Batches | Poisson sampling (each example joins a step with probability batch_size / N), for DP and non-DP alike |
| DP-SGD | per-example clipping (`--max-grad-norm`), noise multiplier set so the RDP accountant reaches `--epsilon` at δ = `--dp-delta` (1e-5) after all steps. Privacy unit: one teacher answer |
| Eval prompts | a jsonl file with `{"id", "prompt"}` per line, provided with the data; must not overlap the training prompts |

`python -m student.train --help` lists all flags. Defaults (batch 32, lr 2e-4, 3 epochs) are untuned starting
points. DP-SGD usually needs a larger batch and lr (e.g. `--batch-size 256 --lr 1e-3`); for a fair comparison,
also train a non-DP student with the same batch size and lr.

## Run on Cook

Download the student model once on the login node (`hf download HuggingFaceTB/SmolLM2-360M-Instruct`), then:

```bash
mkdir -p logs
# train: one run dir per (teacher data, privacy, seed)
sbatch --job-name=student_d2_nodp student/train.sbatch \
  --run-dir runs/student_d2_nodp_seed0 --data runs/teacher_kgw_d2_g25
sbatch --job-name=student_d2_eps3 student/train.sbatch \
  --run-dir runs/student_d2_eps3_seed0 --data runs/teacher_kgw_d2_g25 --dp --epsilon 3 --batch-size 256 --lr 1e-3

# after DONE exists: answer held-out prompts
sbatch --job-name=eval_d2_eps3 student/generate.sbatch \
  --train-run runs/student_d2_eps3_seed0 --prompts <held-out prompts .jsonl>
```

- **Resuming:** checkpoints (`ckpt.pt`, plus `ckpt_prev.pt`) are written every 20 min and when the job gets the
  pre-timeout signal. They hold LoRA weights, optimizer, scheduler, step, RNG state and the privacy accountant. A
  resumed run gives the same weights as an uninterrupted one.
- **Changed settings:** restarting a run dir with different settings is refused.
- **Outputs:** `DONE` holds the step count and final ε, the adapter goes in `adapter/`.
- **Git:** checkpoints and adapters are git-ignored. Only `config.json`, `DONE` and `eval/` results go back to the laptop.

## Detect

```bash
python detect.py runs/student_d2_*/eval --null-run runs/student_d0_nodp_seed0/eval
```

`eval/config.json` carries the teacher's key and γ, so `detect.py` looks for the teacher's watermark.
Look at **pooled z** first: one z-test over all of a run's answers, with each `(prev, token)` pair counted once
across the run. Per-answer z will be weak in students.

Controls (all should give pooled z ≈ 0):
- **δ=0 student:** a student trained on δ=0 teacher data.
- **Wrong key:** the watermarked student scored with `--key 42`.
- **Untrained model:** the base model before fine-tuning (`generate.py --base-only`, writes `eval_base/`).
