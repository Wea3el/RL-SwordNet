#!/bin/bash
#SBATCH --job-name=a2m5_defab
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=01:30:00
#SBATCH --output=outputs/a2_in_a1/m5/defender_ab/job_%j.out
# Frozen m5 snapshot against the defender, 12 bouts per side, inside the A1 release (as tools/a2_m5_check.sbatch):
# did the learner's bouts against the defender change between update 140 and now (length, rounds with no result)?
# Usage: sbatch job.sbatch SNAPSHOT.pt
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python; REL=outputs/a1_check/tree/releases/a1-entry-25869641
SNAP=$1; U=$(basename $SNAP .pt | sed 's/^u0*//'); NAME="A2 m5 u$U"; OUT=outputs/a2_in_a1/m5/defender_ab/u$U; mkdir -p $OUT
B=$OUT/bundle; $PY -m tools.a2_export_policy $SNAP "$B" --name "$NAME" | tail -1 || exit 1
hostname; lscpu | grep "Model name"
$PY -I -B tools/a2_in_a1_env.py --release $REL --pairings a2a2 --governor a2 --a2-margins-deg 5=5 --seed 20261500 --bouts 12 \
  --out $OUT/run --a2 "$NAME=$B" "A2 defender m3def u330=outputs/a2_in_a1/m3_vs_a1/main_m3def_s0_u330/bundles/A2-m3-defence-seed-0-u330" > $OUT/run.log 2>&1
grep -c played $OUT/run.log
