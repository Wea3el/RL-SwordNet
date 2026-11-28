#!/bin/bash
# A2 training: strike pretraining (static guard, shaping, labelled pretraining)
# then self-play on the common rules, initialised from the strike weights.
# Usage: sbatch --account=<acct> tools/a2_train.sbatch <run_name> [strike_hours] [seed]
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
WORKERS=$(( SLURM_CPUS_PER_TASK - 3 ))
cd "${SLURM_SUBMIT_DIR}"
[ -f outputs/a2_scene/scene.mjb ] || $PY -m sim.a2_env compile
mkdir -p "$RUN"
git rev-parse HEAD > "$RUN/git_head.txt"; git status --short > "$RUN/git_status.txt"
if [ ! -f "$RUN/strike/done" ]; then
  $PY -m sim.a2_train --stage strike --run "$RUN/strike" --workers $WORKERS --hours "$STRIKE_H" \
      --min-steps 600 --seed $SEED
  $PY -m sim.a2_eval --ckpt "$(ls -1 $RUN/strike/pool/*.pt | tail -1)" --episodes 20 --workers $WORKERS \
      --episode-s 10 --out "$RUN/strike/gate_eval.json" | tail -40
  touch "$RUN/strike/done"
fi
INIT=""
[ -f "$RUN/duel/latest.pt" ] || INIT="--init $RUN/strike/latest.pt"
$PY -m sim.a2_train --stage duel --run "$RUN/duel" $INIT --workers $WORKERS --min-steps 1000 --seed $SEED \
    --hours $(( 46 - STRIKE_H ))
