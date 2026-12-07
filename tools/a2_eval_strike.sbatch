#!/bin/bash
# Frozen strike evaluation of A2 snapshots against the static common guard (sim/a2_eval.py):
# per snapshot, mean action + sampled action under the shared physics, and mean action
# under contact candidate C2 (NOT the shared rules). 20 games per target and slot, 10 s.
# Sized for the 2 CPUs left under the 32-CPU cpu_short cap while three training chains run.
# Usage: sbatch --account=<acct> tools/a2_eval_strike.sbatch OUT_DIR TAG=SNAPSHOT ...
#SBATCH --job-name=a2_eval_strike
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${A2_PYTHON:-/scratch/wz2445/venvs/swordnet/bin/python}
cd "${SLURM_SUBMIT_DIR}"
OUT=$1; shift
mkdir -p "$OUT"
echo "$SLURM_JOB_ID $(date -Is) $*" >> "$OUT/eval_jobs.txt"
for spec in "$@"; do
  tag=${spec%%=*}; snap=${spec#*=}
  run() { $PY -m sim.a2_eval --ckpt "$snap" --episodes 20 --episode-s 10 --workers "$SLURM_CPUS_PER_TASK" "${@:2}" \
            --out "$OUT/strike_$1_$tag.json" > "$OUT/strike_$1_$tag.txt"; }
  run det
  run st --stochastic
  run detc2 --contact c2
done
echo done
