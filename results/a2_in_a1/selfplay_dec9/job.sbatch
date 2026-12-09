#!/bin/bash
#SBATCH --job-name=a2_selfplay
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/a2_in_a1/selfplay_dec9/job_%j.out
# One frozen A2 policy against itself inside the A1 release (A2's limiter, J5 kept 5 deg inside), 30 s bouts.
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python; REL=outputs/a1_check/tree/releases/a1-entry-25869641
OUT=outputs/a2_in_a1/selfplay_dec9/m1_s0_J5m5
$PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "A2 m1 seed 0 u1360=outputs/a2_in_a1/fix_dec8/m1_s0_J5m5/bundles/A2-m1-seed-0-u1360" \
  --pairings a2a2 --self-play --bouts 6 --governor a2 --a2-margins-deg 5=5 --out $OUT/a2a2 > $OUT.log 2>&1
grep played $OUT.log | cut -c1-260
