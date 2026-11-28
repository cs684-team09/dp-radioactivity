# CLAUDE.md

## Project
CS684 research project, team of 4. Fine-tuning small LMs, text watermarking, DP-SGD,
distillation, and watermark radioactivity. The direction may drift from the proposal.

## Working style
- Keep the repo minimal. Add files, tools and structure only when a task needs them. No speculative scaffolding.
- When asked "how should we…", propose and discuss. Write code only when explicitly asked.
- No uv/conda/Hydra or other frameworks unless the team decides to add them. Scripts take plain `argparse` flags.

## Current experiment (details in README.md)
- Teacher SmolLM2-1.7B-Instruct answers ELI5 questions with a KGW watermark at δ = 0, 1, 2, 4 (0 = control);
  student SmolLM2-360M-Instruct is fine-tuned with DP-SGD on those answers; we test if the watermark shows up in it.
- `config.py` is the single source of truth for the system prompt, `build_messages`, decoding, watermark params,
  length limits and seed (42). Import it in every script (generation, training, evaluation); never redefine these
  values or build chat messages another way. Changing one means regenerating everything downstream.
- Questions: `prep_eli5.py` → `data/eli5/eval_heldout.jsonl` (1,000, never train on them) and `pool.jsonl`
  (generation uses its first `--n-prompts`, 20,000 for now). Deterministic; md5s are in the README.
- Teacher runs: `runs/eli5_1.7b_kgw_d{δ}_g25/`, rows `{question_id, question, answer, num_answer_tokens,
  finished_with_eos, token_ids}`. `teacher/filter.py` writes `train.jsonl` per run: the same questions in the same
  order for every δ; nested training subsets are its first k lines. Students train on `train.jsonl`, not
  `generations.jsonl`.
- Re-asking: questions failing in exactly one run are re-answered in that run only (`python -m teacher.filter <runs>
  --retry-round N`, then `generate.py --retry-ids ... --round N [--shard K/S]`). New answers go to
  `<run>/retries_r*.jsonl`, never into `generations.jsonl`; the filter takes each question's first passing answer.
  Re-run the filter after the last round and before training (subsets of an older `train.jsonl` change). The repetition
  limit is `config.MAX_NGRAM_REPEATS` (5); Yogesh's pipeline imports it from `teacher/filter.py`.
- Core study: `experiments/specs/core4-grid.json` now selects one delta (currently 2) and four training settings.
  Each teammate edits their own dataset entry for delta 0, 1, 2, or 4; see README for matching pinned raw inputs.
  `experiments.py prepare` downloads pinned filtered `train.jsonl`/configs and submits a CPU-only split/publication
  job; when no evaluation input is supplied it caches the original ELI5 pair/train parquet shards and recreates the
  established held-out set in that CPU job, verifying its checksum and disjointness before publication. Its output
  recipe pins prepared training, disjoint clean validation and held-out questions in a private HF dataset.
  Then run load/expand/submit. `submit --parallel --max-active-jobs 4` creates four independent one-GPU workers;
  omit parallel for sequential execution. Check Cook per-user limits first. Generic shard flags remain compatible.
  `results_repo` publishes each completed configuration into `students/<run-id>` in one private HF model repo,
  including recovery checkpoints. `experiments.py aggregate` explicitly fetches a pinned HF revision and combines
  completed configurations across teammates; run this via `cluster/tasks.sbatch`, with optional `--publish`.
  Upload failures preserve local artifacts and pending retry commands. Never mix source revisions or independently
  chosen hyperparameters in one result repo. See README for the normal and upload-only continuation behavior.
- The KGW green lists depend on SmolLM2 token ids: score students on their own `token_ids` with `detect.py`/`kgw.py`.
- Data goes to private Hugging Face dataset repos via `upload.py`, not to git (`runs/` and `data/` are gitignored).
  The old `runs/gen_kgw_*` (360M teacher, Alpaca, old row format) are a pilot only; don't mix them with ELI5 runs.
- Never start a second job on a run dir another job (or teammate) is writing; check `squeue` and the run's `.lock`.

## Compute
- Main compute: UMass **Cook** Slurm cluster (`ssh cook`; guide: `Cook GPU Cluster Quick Guide.pdf`).
  Colab and Thinking Machines **Tinker** (credits) may also be used.
- Cook GPUs: partition `gtx` (GTX 1080 Ti / TITAN X, 11–12 GB, max 4 per node) and `k80`.
  No bf16 on these GPUs: use fp32/fp16. Prefer small models + LoRA. Request 1 GPU unless more is needed.
- Cook Python: `module purge && module load llm-r580-llamacpp/2026.10` (Python 3.13, PyTorch,
  Transformers, PEFT), plus a personal venv `~/venvs/cs684` linked to the module's packages via the
  `.pth` trick from the guide, for extras like opacus. Never `pip install torch` into it.
  If `module` isn't found inside a job, run `. /etc/profile` first.
- Cook rules: no compute on the login node, always `--ntasks=1`, don't touch `CUDA_VISIBLE_DEVICES`,
  download models/datasets once to `~` from the login node (never per job).
- Cook gotchas: GPU 3 on cook033 is broken (jobs silently fall back to CPU; sbatch scripts should
  `#SBATCH --exclude=cook033` in the script itself, since self-resubmits drop command-line options).
  SmolLM2-1.7B fp32 with 512 new tokens fits batch 12 (9.4 GB), not 16. Set
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. GTX 1080 Ti / TITAN X are very slow at fp16: use fp32.
  `hf download` with `--exclude "onnx/*"` (SmolLM2 repos ship ~17 GB of ONNX files).
- Tinker exposes no per-example gradients, so DP-SGD runs on Cook/Colab (Opacus), not Tinker.

## Jobs get killed after ~1.5–2h: everything must be resumable
- Each experiment has a fixed run dir named after the experiment, not the job ID (e.g. `runs/dp_eps3_seed0/`).
- Training checkpoints every ~20 min and on the pre-timeout signal (`#SBATCH --signal=B:USR1@300`);
  on start it skips if a `DONE` marker exists, otherwise resumes from the latest checkpoint.
- Checkpoints include model/LoRA, optimizer, scheduler, step + data position, RNG state, and for
  DP-SGD **the privacy accountant state**. Save atomically (write temp, then rename) and keep only the last 1–2.
- Generation/eval: append results to `.jsonl` incrementally and skip finished items on restart.
- Set `--time` slightly under the limit. Unfinished runs get resubmitted (self-resubmit or `--dependency=afterany` chain).

## Workflow
- Code: edit locally → git push → `git pull` on Cook → `sbatch`. Log the git commit in every job.
- Results/logs back to the laptop with `rsync` (exclude checkpoints/weights). Recovery checkpoints stay on Cook
  unless explicitly publishing a completed private HF experiment archive with `upload.py --experiment`.
- Team results go in a shared folder on Cook (path TBD).
- Never commit checkpoints, model weights, datasets, or secrets.
