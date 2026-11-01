#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:25:00
#SBATCH --signal=B:USR1@300
#SBATCH --exclude=cook033
#SBATCH --output=logs/%x-%j.out

# Usage (from the repo root on Cook, after `mkdir -p logs`):
#   sbatch --job-name=student_d2_eps3 student/train.sbatch \
#     --run-dir runs/student_d2_eps3_seed0 --data training-ref.json --mode dp --epsilon 3 \
#     --validation validation-ref.json --eval-prompts questions-ref.json
# --data is a Hugging Face dataset repo (download it once on the login node: `hf download <repo> --repo-type
# dataset --revision <full-commit>`, jobs run offline), a pinned reference JSON, or a local run dir.
# It needs train.jsonl from teacher/filter.py and disjoint clean validation / evaluation references.
# All arguments go to student/train.py. 5 min before the time limit the job sends train.py SIGTERM, waits until
# it has saved a checkpoint and exited, and only then resubmits itself with the same arguments (the new job
# would otherwise hit train.py's lock file); the new job resumes from the checkpoint.
# --exclude=cook033 is here (not on the command line) so resubmitted jobs keep it: GPU 3 there is broken.

. /etc/profile
module purge
module load llm-r580-llamacpp/2026.10
source ~/venvs/cs684/bin/activate
export HF_HUB_OFFLINE=1  # model was downloaded once from the login node

echo "job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse HEAD 2>/dev/null || echo unknown), args: $*"

resubmit() {
    echo "time limit near, resubmitting"
    kill -TERM "$PID"
    wait "$PID"  # train.py saves its checkpoint and exits; only then may the next job start
    sbatch --job-name="$SLURM_JOB_NAME" "$SLURM_SUBMIT_DIR/student/train.sbatch" "$@"
    exit 0
}
trap 'resubmit "$@"' USR1

python -m student.train "$@" &
PID=$!
wait "$PID"
