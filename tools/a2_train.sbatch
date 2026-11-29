#!/bin/bash
# A2 training: strike pretraining (static guard, shaping, labelled pretraining)
# then self-play on the common rules, initialised from the strike weights.
# Usage: sbatch --account=<acct> tools/a2_train.sbatch <run_name> [strike_hours] [seed]
# Optional env:
#   A2_STRIKE_INIT  checkpoint to start the strike stage from
#   A2_DUEL_INIT    checkpoint to start the duel stage from (use with strike_hours=0)
#   A2_STRIKE_ARGS / A2_DUEL_ARGS  extra a2_train flags (e.g. "--void-reward -1")
#   A2_TOTAL_H      total training hours in the job (default 46)
#SBATCH --job-name=a2_train
#SBATCH --partition=cs
#SBATCH --cpus-per-task=64
#SBATCH --mem=150G
#SBATCH --time=47:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${A2_PYTHON:-python}
RUN=outputs/a2_runs/${1:?run name}
STRIKE_H=${2:-8}
SEED=${3:-0}
TOTAL_H=${A2_TOTAL_H:-46}
WORKERS=$(( SLURM_CPUS_PER_TASK - 3 ))
cd "${SLURM_SUBMIT_DIR}"
[ -f outputs/a2_scene/scene.mjb ] || $PY -m sim.a2_env compile
mkdir -p "$RUN"
git rev-parse HEAD > "$RUN/git_head.txt"; git status --short > "$RUN/git_status.txt"
env | grep '^A2_' > "$RUN/job_env.txt" || true
if [ "$STRIKE_H" != 0 ] && [ ! -f "$RUN/strike/done" ]; then
  SINIT=""
  [ -n "${A2_STRIKE_INIT:-}" ] && [ ! -f "$RUN/strike/latest.pt" ] && SINIT="--init $A2_STRIKE_INIT"
  $PY -m sim.a2_train --stage strike --run "$RUN/strike" $SINIT --workers $WORKERS --hours "$STRIKE_H" \
      --min-steps 600 --seed $SEED ${A2_STRIKE_ARGS:-}
  $PY -m sim.a2_eval --ckpt "$(ls -1 $RUN/strike/pool/*.pt | tail -1)" --episodes 20 --workers $WORKERS \
      --episode-s 10 --out "$RUN/strike/gate_eval.json" | tail -40
  touch "$RUN/strike/done"
fi
INIT=""
[ -f "$RUN/duel/latest.pt" ] || INIT="--init ${A2_DUEL_INIT:-$RUN/strike/latest.pt}"
$PY -m sim.a2_train --stage duel --run "$RUN/duel" $INIT --workers $WORKERS --min-steps 1000 --seed $SEED \
    --hours $(( TOTAL_H - STRIKE_H )) ${A2_DUEL_ARGS:-}
