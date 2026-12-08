#!/bin/bash
# A2 m2: the 30 s match trained INSIDE the A1 side's released environment
# (sim.a2_train --env a1release; sim/a2_a1env.py; tools/a2_a1env_server.py).
# Why: m1 was trained in A2's own environment on the same physics and did not carry over.
# Its policies leaned on A2's own reference bound, and inside the A1 release every bout
# stopped within a second (docs/a2_updates.md, 2026-12-08 10:30). Here every training step
# is played by the release's unmodified code with two continuous players (kind="a2"): its
# command path (rate limit and shared reference filter), referee, overlap rule and stop rules.
# The release labels this environment a candidate that is not admitted to training or to
# formal comparison; m2 is an A2-side experiment and has to be reported as such.
# Same as m1: start from the v6c end states, stage 'match', reward = own new points minus
# the opponent's, no shaping, no end bonus, a stopped bout is cut at the previous observation
# and bootstrapped (no cost on a stop), --min-log-std -1.9, games self-play .50 / own
# snapshot pool .20 / league .15 / static guard .15.
# Different from m1: the league holds only the other m2 seeds' snapshots. The frozen
# policies m1 used there (v2 strike, v6b finals) were trained in A2's environment and stop
# within a second inside the release, so a bout against them teaches nothing.
# Speed inside the release (measured 2026-12-08): 0.05 s per decision while a bout runs,
# plus about 7 s for every bout that stops (4 s reset, 3 s stop handling). 1.8 GB per worker.
# Release condition: frozen side-swapped bouts inside the release (tools/a2_in_a1_env.sbatch)
# against itself, across seeds and against the A1 policy, stops reported with the results.
# Usage: bash tools/a2_launch_m2.sh [SEEDS="0 2"] [CPUS=15] [LINKS=4] [SOURCE=main_v6c]
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=(${1:-0 2})
CPUS=${2:-15}
LINKS=${3:-4}
SRC=${4:-main_v6c}
ACCOUNTS=(torch_pr_1066_tandon_advanced torch_pr_1066_tandon_priority torch_pr_1066_general)
R=outputs/a2_runs
export A2_PYTHON=/scratch/wz2445/venvs/swordnet/bin/python A2_DUEL_STAGE=match
n=0
for S in "${SEEDS[@]}"; do
  mkdir -p $R/main_m2_s$S
  { git rev-parse HEAD; git status --short; } > $R/main_m2_s$S/code_status.txt
  git diff HEAD > $R/main_m2_s$S/code_at_launch.diff
  cp sim/a2_a1env.py sim/a2_train.py tools/a2_a1env_server.py tools/a2_launch_m2.sh $R/main_m2_s$S/
  others=$(for o in "${SEEDS[@]}"; do [ $o = $S ] || printf '%s ' "$R/main_m2_s$o/match/pool/*.pt"; done)
  export A2_DUEL_INIT=$R/${SRC}_s$S/defend/latest.pt      # read when the first link starts
  # the later --workers / --min-steps override the chain script's own
  export A2_DUEL_ARGS="--env a1release --min-log-std -1.9 --workers $CPUS --min-steps 400 ${others:+--league $others}"
  dep=""
  for ((i = 0; i < LINKS; i++)); do
    id=$(sbatch --parsable --account=${ACCOUNTS[$((n % 3))]} --cpus-per-task=$CPUS --mem=$((CPUS*3+6))G --job-name=a2m2_s$S \
         $dep tools/a2_chain.sbatch main_m2_s$S $S)
    echo "seed $S link $i: $id"
    dep="--dependency=afterany:$id"
  done
  n=$((n+1))
done
