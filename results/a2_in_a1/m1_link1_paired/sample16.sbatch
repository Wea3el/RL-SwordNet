#!/bin/bash
#SBATCH --job-name=a2m1_s16
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/a2_in_a1/%x_%j.out
# m1 seed 2 (update 750) against itself, 16 bouts with seeds 12345.. per command path, inside A1's environment;
# then the same 16 seeds in A2's own environment. Also replays, with the corrected adapter, the four self-play bouts
# of outputs/a2_in_a1/m1_link1 that ran with A2's governor (the two robots had shared one control memory).
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python
REL=outputs/a1_check/tree/releases/a1-entry-25869641; L=outputs/a2_in_a1/m1_link1; OUT=outputs/a2_in_a1/m1_link1_paired
S0="A2 m1 seed 0 u00700=$L/bundles/A2-m1-seed-0-u00700"; S2="A2 m1 seed 2 u00750=$L/bundles/A2-m1-seed-2-u00750"
( $PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "$S0" --pairings a2a2 --self-play --bouts 2 --governor a2 --out $L/a2a2_selfplay_a2gov_fixed_s0 2>&1 | tail -4
  $PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "$S2" --pairings a2a2 --self-play --bouts 2 --governor a2 --out $L/a2a2_selfplay_a2gov_fixed_s2 2>&1 | tail -4 ) &
$PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "A2 m1 seed 2 u750=$L/bundles/A2-m1-seed-2-u00750" --pairings a2a2 --self-play --bouts 16 --seed 12345 \
    --governor a2 env --out $OUT/sample16 > $OUT/sample16.log 2>&1
wait
tail -40 $OUT/sample16.log
F=$L/snapshots/s2/m1_s2_u00750.pt
$PY -m sim.a2_match --policies "A2 m1 seed 2 u750=$F" "A2 m1 seed 2 u750 (same policy)=$F" --contact a1c --bouts 16 --stochastic --workers 2 \
    --states outputs/a2_match/m1_link1_s2_self16/states --out outputs/a2_match/m1_link1_s2_self16/match.json 2>&1 | tail -6
echo "done $(date +%T)"
