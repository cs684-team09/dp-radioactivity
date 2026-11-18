#!/bin/bash
#SBATCH --job-name=gen
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:25:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x-%j.out
#SBATCH --exclude=cook033  # a broken GPU there makes jobs fall back to CPU; here so resubmitted jobs keep it

# Usage (from the repo root on Cook, after `mkdir -p logs`):
#   sbatch --job-name=eli5_d2 teacher/generate.sbatch --run-dir runs/eli5_1.7b_kgw_d2_g25 --delta 2
# All arguments go to teacher/generate.py. 5 min before the time limit the job resubmits itself with
# the same arguments; generate.py resumes from generations.jsonl and stops once DONE exists.
# With HF_REPO set (sbatch --export=ALL,HF_REPO=<user>/<repo> ...), every job uploads the run with
# upload.py --partial when it ends, so Hugging Face is at most one job behind. Resubmits inherit HF_REPO.
# Re-asking the questions that failed in this run only (see the README), one shard of four:
#   sbatch --job-name=retry_d4_s1 teacher/generate.sbatch --run-dir runs/eli5_1.7b_kgw_d4_g25 --delta 4 \
#       --retry-ids runs/eli5_1.7b_kgw_d4_g25/retry_ids_round1.json --round 1 --shard 1/4
# It resubmits itself the same way and stops when retries_r1_s1of4.DONE exists. Its upload (HF_REPO set) sends
# only the retries_r*.jsonl and retry_ids files, never generations.jsonl or train.jsonl.

. /etc/profile
module purge
module load llm-r580-llamacpp/2026.10
source ~/venvs/cs684/bin/activate
export HF_HUB_OFFLINE=1  # model and dataset were downloaded once from the login node
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # the growing KV cache otherwise fragments GPU memory

echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown), args: $*"

run_dir() {
    while [ $# -gt 0 ]; do [ "$1" = --run-dir ] && { echo "$2"; return; }; shift; done
}

upload() {  # before resubmitting, so the next job isn't appending while the file uploads
    [ -n "$HF_REPO" ] || return 0
    local only=; case " $* " in *" --retry-ids "*) only=--retries-only;; esac
    HF_HUB_OFFLINE=0 python upload.py "$(run_dir "$@")" --repo "$HF_REPO" --partial $only || echo "upload failed"
}

resubmit() {
    echo "time limit near, resubmitting"
    kill -TERM "$PID"
    wait "$PID"
    upload "$@"
    sbatch --job-name="$SLURM_JOB_NAME" "$SLURM_SUBMIT_DIR/teacher/generate.sbatch" "$@"
    exit 0
}
trap 'resubmit "$@"' USR1

python -m teacher.generate "$@" &
PID=$!
wait "$PID"
upload "$@"
