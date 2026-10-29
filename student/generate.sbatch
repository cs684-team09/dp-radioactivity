#!/bin/bash
#SBATCH --job-name=generate
#SBATCH --partition=gtx
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:25:00
#SBATCH --signal=B:USR1@300
#SBATCH --exclude=cook033
#SBATCH --output=logs/%x-%j.out

# Usage (from the repo root on Cook, after `mkdir -p logs`):
#   sbatch --job-name=eval_d2_eps3 student/generate.sbatch \
#     --train-run runs/student_d2_eps3_seed0   # answers data/eli5/eval_heldout.jsonl (made by prep_eli5.py)
# All arguments go to student/generate.py. 5 min before the time limit the job stops generate.py, waits until
# it has exited, then resubmits itself with the same arguments (the new job would otherwise hit generate.py's
# lock file); generate.py resumes from generations.jsonl and stops once DONE exists.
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
    wait "$PID"  # the lock is released only when generate.py has exited; only then may the next job start
    sbatch --job-name="$SLURM_JOB_NAME" "$SLURM_SUBMIT_DIR/student/generate.sbatch" "$@"
    exit 0
}
trap 'resubmit "$@"' USR1

python -m student.generate "$@" &
PID=$!
wait "$PID"
