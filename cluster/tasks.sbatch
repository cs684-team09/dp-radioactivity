#!/bin/bash
#SBATCH --partition=k80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -eo pipefail
. /etc/profile
module purge
module load llm-r580-llamacpp/2026.10
source ~/venvs/cs684/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
# CPU-only task: split preparation/publication or result aggregation.
export HF_HUB_OFFLINE=0
exec "$@"
