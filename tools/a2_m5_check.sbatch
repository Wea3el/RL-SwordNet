#!/bin/bash
# A frozen snapshot of the m5 run inside the A1 release's 30 s environment, played as in training (policy + A2's
# limiter, J5 kept 5 deg inside). Integration diagnostic, not a formal comparison. One CPU.
#   MODE a1     against the A1 policy, A1 on each side (BOUTS per side, default 8)
#   MODE fixed  against each of the three fixed training opponents on each side (BOUTS per side, default 2;
#               the striker is told a new target every 4 s, as in training) and against itself (2*BOUTS)
# Usage: sbatch --account=<acct> tools/a2_m5_check.sbatch RUN MODE [BOUTS] [SNAPSHOT.pt, default the newest in the pool]
#SBATCH --job-name=a2m5_check
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=02:30:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=${A2_PYTHON:-/scratch/wz2445/venvs/swordnet/bin/python}
REL=outputs/a1_check/tree/releases/a1-entry-25869641
RUN=$1; MODE=$2
SNAP=${4:-$(ls outputs/a2_runs/$RUN/match/pool/*.pt | tail -1)}; U=$(basename $SNAP .pt | sed 's/^u0*//')
NAME="A2 m5 u$U"; OUT=outputs/a2_in_a1/m5/${RUN}_u$U/$MODE; mkdir -p $OUT/ckpt; cp $SNAP $OUT/ckpt/
if [ "$MODE" = a1 ]; then
  bash tools/a2_vs_a1.sbatch $OUT ${3:-8} "$NAME=$OUT/ckpt/$(basename $SNAP)" --governor a2 --a2-margins-deg 5=5
  exit
fi
B=$OUT/bundles/$(echo "$NAME" | tr ' ' '-')
$PY -m tools.a2_export_policy $OUT/ckpt/$(basename $SNAP) "$B" --name "$NAME" | tail -2 || exit 1
N=${3:-2}
run() {  # tag, then adapter arguments
  t=$1; shift
  $PY -I -B tools/a2_in_a1_env.py --release $REL --pairings a2a2 --governor a2 --a2-margins-deg 5=5 --redirect striker 4 \
      --seed 20261400 --out $OUT/$t "$@" > $OUT/$t.log 2>&1
  grep played $OUT/$t.log | cut -c1-250
}
run presser  --bouts $N --a2 "$NAME=$B" "A2 presser m1 s0=outputs/a2_in_a1/fix_dec8/m1_s0_J5m5/bundles/A2-m1-seed-0-u1360"
run striker  --bouts $N --a2 "$NAME=$B" "A2 striker v6c s0=outputs/a2_in_a1/fix_dec8/v6c_s0_J5m5/bundles/A2-v6c-seed-0-u410"
run defender --bouts $N --a2 "$NAME=$B" "A2 defender m3def u330=outputs/a2_in_a1/m3_vs_a1/main_m3def_s0_u330/bundles/A2-m3-defence-seed-0-u330"
run self     --bouts $((2*N)) --self-play --a2 "$NAME=$B"
echo "done $(date +%T)"
