#!/bin/bash
#SBATCH --job-name=a2m1_paired
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=01:30:00
#SBATCH --output=outputs/a2_in_a1/%x_%j.out
# The same self-play bouts of m1 seed 2 (update 750) in both environments: same policy on both sides, same seeds
# (12345, 12346) as the frozen match of A2's environment in outputs/a2_match/m1_link1_s2_self.
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python
REL=outputs/a1_check/tree/releases/a1-entry-25869641; OUT=outputs/a2_in_a1/m1_link1_paired
B=outputs/a2_in_a1/m1_link1/bundles/A2-m1-seed-2-u00750
$PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "A2 m1 seed 2 u750=$B" --pairings a2a2 --self-play --bouts 2 --seed 12345 \
    --governor a2 env --out $OUT/a2a2 2>&1 | tail -8
S="outputs/a2_match/m1_link1_s2_self/states/A2 m1 seed 2 u750_vs_A2 m1 seed 2 u750 (same policy)_seed"
for g in a2 env; do for seed in 12345 12346; do
  echo "== governor $g seed $seed"
  $PY -I -B tools/a2_in_a1_env.py --compare-trace "$OUT/a2a2/traces/a2_A2-m1-seed-2-u750_vs_A2-m1-seed-2-u750_gov-${g}_seed$seed.npz" "$S$seed.states.npz"
done; done
echo "done $(date +%T)"
