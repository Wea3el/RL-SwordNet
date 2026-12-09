#!/bin/bash
#SBATCH --job-name=a2m5_diag
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=outputs/a2_runs/diag_m5/job_%j.out
# Diagnosis: where do the discarded bouts ("environment_error: TypeError ... NoneType") come from?
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export A2_ENV_ERROR_LOG=$PWD/outputs/a2_runs/diag_m5/errors.txt
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python; F=outputs/a2_runs/fixed_m5
rm -rf outputs/a2_runs/diag_m5/match
$PY -m sim.a2_train --stage match --run outputs/a2_runs/diag_m5/match --init outputs/a2_runs/diag_m5/init.pt \
  --env a1release --a1-release outputs/a1_check/tree/releases/a1-entry-25869641 --min-log-std -1.9 --workers 2 --min-steps 1000 \
  --hours .5 --seed 5 --a2-governor --a2-margins-deg 5=5 --void-reward -1 --void-reward-per-s 1 --void-blame --void-blame-contact \
  --opponents league=1 --league-names --league-redirect striker 4 \
  --league "$F/striker*.pt" "$F/defender*.pt"
$PY tools/a2_match_progress.py 500 outputs/a2_runs/diag_m5/match
