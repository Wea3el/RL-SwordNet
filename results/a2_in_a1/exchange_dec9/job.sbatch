#!/bin/bash
#SBATCH --job-name=a2_exchange
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/a2_in_a1/exchange_dec9/job_%j.out
# Frozen A2 policies against each other inside the A1 release (A2's limiter, J5 kept 5 deg inside), 30 s bouts:
# a search for a bout in which both robots attack and score. No training, nothing retrained.
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python; REL=outputs/a1_check/tree/releases/a1-entry-25869641
OUT=outputs/a2_in_a1/exchange_dec9/cross
$PY -I -B tools/a2_in_a1_env.py --release $REL --a2 \
  "A2 m1 seed 0 u1360=outputs/a2_in_a1/fix_dec8/m1_s0_J5m5/bundles/A2-m1-seed-0-u1360" \
  "A2 v6c seed 0 u410=outputs/a2_in_a1/fix_dec8/v6c_s0_J5m5/bundles/A2-v6c-seed-0-u410" \
  "A2 m3 defence seed 0 u330=outputs/a2_in_a1/m3_vs_a1/main_m3def_s0_u330/bundles/A2-m3-defence-seed-0-u330" \
  "A2 m1 seed 2 u1430=outputs/a2_in_a1/fix_dec8/m1_s2_J5m5/bundles/A2-m1-seed-2-u1430" \
  --pairings a2a2 --bouts 2 --seed 20261301 --governor a2 --a2-margins-deg 5=5 --out $OUT/a2a2 > $OUT.log 2>&1
grep played $OUT.log | cut -c1-260
