#!/bin/bash
#SBATCH --job-name=a2m1_match
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
# Frozen side-swapped 30 s match in A2's own environment at (0.01, 1): the three m1 finals, the v6b finals of
# seed 0 and seed 2 and the static guard, every pairing and each policy against itself, 4 bouts per side assignment.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
/scratch/wz2445/venvs/swordnet/bin/python -m sim.a2_match --policies "A2 m1 seed 0=outputs/a2_in_a1/m1_final/snapshots/s0/a2_m1_s0_u01360.pt" "A2 m1 seed 1=outputs/a2_in_a1/m1_final/snapshots/s1/a2_m1_s1_u01110.pt" "A2 m1 seed 2=outputs/a2_in_a1/m1_final/snapshots/s2/a2_m1_s2_u01430.pt" \
  "A2 v6b seed 0=checkpoints/a2_v6b/a2_v6b_s0_u01800.pt" "A2 v6b seed 2=checkpoints/a2_v6b/a2_v6b_s2_u01770.pt" static \
  --self-play --bouts 4 --stochastic --contact a1c --workers 8 --out outputs/a2_match/m1_final/match.json
