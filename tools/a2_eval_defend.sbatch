#!/bin/bash
# Frozen defence evaluation of A2 defend-stage snapshots (sim/a2_defence.py drills,
# full-speed Blind attackers, deterministic defender). Sized for the CPUs left under
# the 32-CPU cpu_short cap while three 10-CPU training chains run.
# Usage: sbatch --account=<acct> tools/a2_eval_defend.sbatch OUT_DIR SNAP... [-- EPISODES]
#   1. gate set: training attackers (v2 strikes), static guard = threat control, C2 physics
#   2. held-out attackers never trained against: v1 strikes, six A1 library replays
#      (A1 right attacks foul on the static guard: not threats, see the static row)
#   3. the same blocks under the shared physics (current rules)
#SBATCH --job-name=a2_eval_defend
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${A2_PYTHON:-/scratch/wz2445/venvs/swordnet/bin/python}
cd "${SLURM_SUBMIT_DIR}"
OUT=$1; shift
SNAPS=(); N=7
while [ $# -gt 0 ]; do
  if [ "$1" = "--" ]; then N=$2; break; fi
  SNAPS+=("$1"); shift
done
W=$SLURM_CPUS_PER_TASK
R=outputs/a2_runs
mkdir -p "$OUT"
echo "$SLURM_JOB_ID $(date -Is) episodes=$N ${SNAPS[*]}" >> "$OUT/eval_jobs.txt"
TRAIN_ATT="$R/main_v2_s0/strike/latest.pt $R/main_v2_s1/strike/latest.pt $R/main_v2_s2/strike/latest.pt"
HELD_ATT="$R/main_s0/strike/latest.pt $R/main_s1/strike/latest.pt a1:cut_down_left_to_right a1:cut_up_right_to_left \
a1:cut_down_right_to_left a1:cut_up_left_to_right a1:cut_down_center a1:thrust_center"
run_def() { $PY -m sim.a2_defence --workers "$W" "$@" > /dev/null; }
run_def --episodes "$N" --contact c2 --defenders static "${SNAPS[@]}" --attackers $TRAIN_ATT \
    --out "$OUT/gate_c2_v2attackers.json"
run_def --episodes 5 --contact c2 --defenders static "${SNAPS[@]}" --attackers $HELD_ATT \
    --out "$OUT/heldout_c2.json"
run_def --episodes 3 --contact shared --defenders "${SNAPS[@]}" --attackers $TRAIN_ATT \
    --out "$OUT/gate_shared_v2attackers.json"
echo done
