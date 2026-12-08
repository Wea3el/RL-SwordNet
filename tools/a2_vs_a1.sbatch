#!/bin/bash
# One A2 policy against the frozen A1 policy inside the A1 release's 30 s environment, A1 on each side
# (tools/a2_in_a1_env.py, pairing "mixed" only; one CPU). Integration diagnostic, not a formal comparison.
# Usage: sbatch --account=<acct> tools/a2_vs_a1.sbatch OUT_DIR BOUTS 'NAME=CHECKPOINT_OR_BUNDLE' [adapter args]
#   e.g. sbatch --account=torch_pr_1066_general tools/a2_vs_a1.sbatch outputs/a2_in_a1/fix/v6c_s0_J5m5 8 \
#        'A2 v6c seed 0 u410=checkpoints/a2_v6c/a2_v6c_s0_u00410.pt' --governor a2 --a2-margins-deg 5=5
#SBATCH --job-name=a2_vs_a1
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=${A2_PYTHON:-/scratch/wz2445/venvs/swordnet/bin/python}
REL=outputs/a1_check/tree/releases/a1-entry-25869641
OUT=$1; BOUTS=$2; SIDE=$3; shift 3
mkdir -p $OUT
name=${SIDE%%=*}; path=${SIDE#*=}
if [ -f "$path" ]; then                         # a checkpoint: export it (numpy policy checked against the torch policy)
  b=$OUT/bundles/$(echo "$name" | tr ' ' '-')
  $PY -m tools.a2_export_policy "$path" "$b" --name "$name" | tail -3 || exit 1
  path=$b
fi
echo "start $(date +%T) $(git rev-parse --short HEAD) A1 $(git rev-parse --short origin/A1) $name $*"
$PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "$name=$path" --pairings mixed --bouts $BOUTS --out $OUT/mixed "$@" > $OUT/mixed.log 2>&1
grep played $OUT/mixed.log | cut -c1-260
$PY -I -B tools/a2_in_a1_env.py --summarize $OUT/mixed > $OUT/summary.txt 2>&1; head -4 $OUT/summary.txt | cut -c1-400
$PY -I -B tools/a2_in_a1_env.py --stops $OUT/mixed > $OUT/stops.tsv 2>&1
grep -H '"live_model_digest"' $OUT/mixed/physics_*.json
echo "done $(date +%T)"
