#!/bin/bash
#SBATCH --job-name=dpw
#SBATCH --partition=gtx
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:25:00
#SBATCH --signal=B:USR1@600
#SBATCH --exclude=cook033,cook034
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
. /etc/profile
module purge
module load llm-r580-llamacpp/2026.10
source ~/venvs/cs684/bin/activate
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Slurm owns GPU visibility. Do not set CUDA_VISIBLE_DEVICES.
# Forward the ten-minute warning to the Python supervisor, which stops/waits
# for its child before arranging exactly one continuation.
PID=""
PENDING_SIGNAL=""
forward_warning() {
    PENDING_SIGNAL=USR1
    if [ -n "$PID" ]; then kill -USR1 "$PID" 2>/dev/null || true; fi
}
forward_term() {
    PENDING_SIGNAL=TERM
    if [ -n "$PID" ]; then kill -TERM "$PID" 2>/dev/null || true; fi
}
trap forward_warning USR1
trap forward_term TERM
python pipeline.py "$@" &
PID=$!
if [ -n "$PENDING_SIGNAL" ]; then kill -"$PENDING_SIGNAL" "$PID" 2>/dev/null || true; fi
# A signal interrupts bash wait; continue waiting until the supervisor exits.
while true; do
    set +e
    wait "$PID"
    RESULT=$?
    set -e
    if ! kill -0 "$PID" 2>/dev/null; then break; fi
done
exit "$RESULT"
