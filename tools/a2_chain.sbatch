#!/bin/bash
# One 6 h link of a chained A2 run on cpu_short (32 CPUs). Each link resumes
# from latest.pt. Strike ends at a fixed update budget (A2_STRIKE_UPDATES),
# then the gate eval runs once and duel continues in this and later links.
# Usage: sbatch --account=<acct> [--dependency=afterany:<prev>] tools/a2_chain.sbatch <run_name> [seed]
# Env: A2_PYTHON, A2_STRIKE_UPDATES (default 1200), A2_STRIKE_INIT, A2_DUEL_INIT,
#      A2_STRIKE_ARGS, A2_DUEL_ARGS, A2_LINK_H (default 5.6), A2_DUEL_STAGE (default duel; or defend)
# Globs in A2_*_ARGS are passed to Python unexpanded (set -f): a2_train re-globs them
# every update and treats each --league/--attackers pattern as one opponent group.
#SBATCH --job-name=a2_chain
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${A2_PYTHON:-python}
RUN=outputs/a2_runs/${1:?run name}
SEED=${2:-0}
LINK_H=${A2_LINK_H:-5.6}
WORKERS=$(( SLURM_CPUS_PER_TASK - 3 ))
cd "${SLURM_SUBMIT_DIR}"
set -f
mkdir -p "$RUN"
echo "$SLURM_JOB_ID $(git rev-parse HEAD) $(date -Is)" >> "$RUN/links.txt"
env | grep '^A2_' > "$RUN/job_env.txt" || true
left() { python3 -c "print(max(0., $LINK_H - $SECONDS/3600))"; }
if [ -z "${A2_DUEL_INIT:-}" ] && [ ! -f "$RUN/strike/done" ]; then
  SINIT=""
  [ -n "${A2_STRIKE_INIT:-}" ] && [ ! -f "$RUN/strike/latest.pt" ] && SINIT="--init $A2_STRIKE_INIT"
  $PY -m sim.a2_train --stage strike --run "$RUN/strike" $SINIT --workers $WORKERS --hours "$(left)" \
      --updates "${A2_STRIKE_UPDATES:-1200}" --min-steps 600 --seed $SEED ${A2_STRIKE_ARGS:-}
  if [ -f "$RUN/strike/finished" ]; then
    $PY -m sim.a2_eval --ckpt "$RUN/strike/latest.pt" --episodes 20 --workers $WORKERS \
        --episode-s 10 --out "$RUN/strike/gate_eval.json" | tail -40
    touch "$RUN/strike/done"
  fi
fi
if { [ -f "$RUN/strike/done" ] || [ -n "${A2_DUEL_INIT:-}" ]; } && python3 -c "import sys; sys.exit(not $(left) > .25)"; then
  INIT=""
  STAGE=${A2_DUEL_STAGE:-duel}
  [ -f "$RUN/$STAGE/latest.pt" ] || INIT="--init ${A2_DUEL_INIT:-$RUN/strike/latest.pt}"
  $PY -m sim.a2_train --stage $STAGE --run "$RUN/$STAGE" $INIT --workers $WORKERS --min-steps 1000 --seed $SEED \
      --hours "$(left)" ${A2_DUEL_ARGS:-}
fi
