# CLAUDE.md

## Project
CS684 research project, team of 4. Fine-tuning small LMs, text watermarking, DP-SGD,
distillation, and watermark radioactivity. The direction may drift from the proposal.

## Working style
- Keep the repo minimal. Add files, tools and structure only when a task needs them. No speculative scaffolding.
- When asked "how should we…", propose and discuss. Write code only when explicitly asked.
- No uv/conda/Hydra or other frameworks unless the team decides to add them. Scripts take plain `argparse` flags.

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
- Results/logs back to the laptop with `rsync` (exclude checkpoints/weights). Checkpoints stay on Cook.
- Team results go in a shared folder on Cook (path TBD).
- Never commit checkpoints, model weights, datasets, or secrets.
