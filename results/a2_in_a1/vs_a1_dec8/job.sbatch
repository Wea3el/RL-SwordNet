#!/bin/bash
#SBATCH --job-name=a2_vs_a1
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/a2_in_a1/vs_a1_dec8/job_%j.out
# The current A2 snapshots against the frozen A1 policy inside the A1 release's 30 s environment
# (tools/a2_in_a1_env.py, pairing "mixed", A1 on each side). Asked for on 2026-12-08: "just put the current
# A2 results against A1 in a 30 second run and see what happens". Integration diagnostic, not a formal comparison.
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python
REL=outputs/a1_check/tree/releases/a1-entry-25869641
OUT=outputs/a2_in_a1/vs_a1_dec8
SIDES=()
while IFS='=' read -r name path; do
  b=$OUT/bundles/$(echo "$name" | tr ' ' '-')
  $PY -m tools.a2_export_policy "$path" "$b" --name "$name" | tail -3 || exit 1
  SIDES+=("$name=$b")
done <<'LIST'
A2 m2 attack seed 2 u10=outputs/a2_in_a1/vs_a1_dec8/ckpt/m2atk_s2_u10.pt
A2 v6c seed 0 u410=checkpoints/a2_v6c/a2_v6c_s0_u00410.pt
A2 v6c seed 2 u390=checkpoints/a2_v6c/a2_v6c_s2_u00390.pt
LIST
echo "start $(date +%T) $(git rev-parse --short HEAD) A1 $(git rev-parse --short origin/A1)"
$PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "${SIDES[@]}" --pairings mixed --bouts 6 --governor env a2 --out $OUT/mixed > $OUT/mixed.log 2>&1
tail -60 $OUT/mixed.log
$PY -I -B tools/a2_in_a1_env.py --summarize $OUT/mixed > $OUT/summary.txt 2>&1; $PY -I -B tools/a2_in_a1_env.py --stops $OUT/mixed > $OUT/stops.tsv 2>&1
grep -H '"live_model_digest"' $OUT/mixed/physics_*.json
echo "done $(date +%T)"
