#!/bin/bash
# Frozen evaluation of A2 v4 "defend" snapshots (three seeds). All defence games
# are drills (sim/a2_defence.py): only the attacker can score on the public region.
# Usage: sbatch --account=<acct> [--cpus-per-task=N] tools/a2_eval_v4.sbatch OUT_DIR SNAP_S0 SNAP_S1 SNAP_S2 [episodes=10]
#SBATCH --job-name=a2_eval_v4
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${A2_PYTHON:-/scratch/wz2445/venvs/swordnet/bin/python}
cd "${SLURM_SUBMIT_DIR}"
OUT=$1 S0=$2 S1=$3 S2=$4 N=${5:-10}
W=$SLURM_CPUS_PER_TASK
R=outputs/a2_runs
mkdir -p "$OUT"
echo "$SLURM_JOB_ID $(git rev-parse HEAD) $(date -Is) $S0 $S1 $S2 episodes=$N" >> "$OUT/eval_jobs.txt"
V3=(checkpoints/a2_v3/a2_v3_s0_u05290.pt checkpoints/a2_v3/a2_v3_s1_u05130.pt checkpoints/a2_v3/a2_v3_s2_u05790.pt)
# drill attackers used in training (as Blind) / never used in training
TRAIN_ATT="$R/main_v2_s0/strike/latest.pt $R/main_v2_s1/strike/latest.pt $R/main_v2_s2/strike/latest.pt"
HELD_ATT="$R/main_s0/strike/latest.pt $R/main_s1/strike/latest.pt a1:cut_down_left_to_right a1:cut_up_right_to_left \
a1:cut_down_right_to_left a1:cut_up_left_to_right a1:cut_down_center a1:thrust_center"
run_def() { $PY -m sim.a2_defence --episodes "$N" --workers "$W" "$@" | tail -2; }
# 1. defence under contact candidate C2: static = threat control, v3 finals = baseline
run_def --contact c2 --attacker-mode blind --defenders static "$S0" "$S1" "$S2" "${V3[@]}" \
    --attackers $TRAIN_ATT --out "$OUT/defence_c2_blind_train_attackers.json"
run_def --contact c2 --attacker-mode blind --defenders static "$S0" "$S1" "$S2" "${V3[@]}" \
    --attackers $HELD_ATT --out "$OUT/defence_c2_heldout_attackers.json"
run_def --contact c2 --attacker-mode reactive --defenders static "$S0" "$S1" "$S2" \
    --attackers $TRAIN_ATT --out "$OUT/defence_c2_reactive_attackers.json"
# 2. the same blocks under the shared physics (current rules)
run_def --contact shared --attacker-mode blind --defenders "$S0" "$S1" "$S2" \
    --attackers $TRAIN_ATT --out "$OUT/defence_shared_blind_train_attackers.json"
# 3. targeted strikes vs the static guard and free-play cross-play, under C2
for S in "$S0" "$S1" "$S2"; do
  name=$(basename "$(dirname "$(dirname "$(dirname "$S")")")")_$(basename "$S" .pt)
  $PY -m sim.a2_eval --contact c2 --ckpt "$S" --stochastic --episodes "$N" --workers "$W" \
      --opponents "$S0" "$S1" "$S2" "${V3[@]}" --out "$OUT/strike_xplay_c2_$name.json" | tail -25
done
