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
# Usage: bash tools/a2_launch_m2.sh [SEEDS="0 2"] [CPUS=15] [LINKS=4] [SOURCE=main_v6c] [NAME=m2] [EXTRA_ARGS] [LEAGUE_GLOBS]
#   NAME          runs are outputs/a2_runs/main_NAME_sSEED; an existing run is resumed from its latest.pt
#   EXTRA_ARGS    more a2_train flags, e.g. "--opponents static=1" for attack practice only (same reward and rules)
#   LEAGUE_GLOBS  snapshot globs of other runs trained inside the release, added to the league
#   A2_ACCOUNT    Slurm account for all seeds (default: the three 1066 accounts in turn)
#   A2_INIT       checkpoint a new run starts from, instead of SOURCE's defend/latest.pt of the same seed
#   A2_AFTER      job id the first link waits for (to add links to a run whose current link is still running)
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=(${1:-0 2})
CPUS=${2:-15}
LINKS=${3:-4}
SRC=${4:-main_v6c}
NAME=${5:-m2}
EXTRA=${6:-}
LEAGUE=${7:-}
ACCOUNTS=(torch_pr_1066_tandon_advanced torch_pr_1066_tandon_priority torch_pr_1066_general)
R=outputs/a2_runs
export A2_PYTHON=/scratch/wz2445/venvs/swordnet/bin/python A2_DUEL_STAGE=match
# the release is read from a job-local copy (tools/a2_chain.sbatch); same bytes, verified in every worker
export A2_A1_RELEASE_LOCAL=$PWD/outputs/a1_check/tree/releases/a1-entry-25869641
n=0
for S in "${SEEDS[@]}"; do
  RUN=$R/main_${NAME}_s$S
  mkdir -p $RUN
  { date -Is; git rev-parse HEAD; git status --short; } >> $RUN/code_status.txt
  git diff HEAD > $RUN/code_at_launch.diff
  cp sim/a2_a1env.py sim/a2_train.py tools/a2_a1env_server.py tools/a2_launch_m2.sh tools/a2_chain.sbatch $RUN/
  others=$(for o in "${SEEDS[@]}"; do [ $o = $S ] || printf '%s ' "$R/main_${NAME}_s$o/match/pool/*.pt"; done)
  league="$others$LEAGUE"
  export A2_DUEL_INIT=${A2_INIT:-$R/${SRC}_s$S/defend/latest.pt}      # read when the first link starts
  # the later --workers / --min-steps override the chain script's own
  export A2_DUEL_ARGS="--env a1release --min-log-std -1.9 --workers $CPUS --min-steps 400 $EXTRA ${league:+--league $league}"
  dep=${A2_AFTER:+--dependency=afterany:$A2_AFTER}     # A2_AFTER=<job id>: the first link waits for that job
  for ((i = 0; i < LINKS; i++)); do
    id=$(sbatch --parsable --account=${A2_ACCOUNT:-${ACCOUNTS[$((n % 3))]}} --cpus-per-task=$CPUS --mem=$((CPUS*3+6))G \
         --job-name=a2${NAME}_s$S $dep tools/a2_chain.sbatch main_${NAME}_s$S $S)
    echo "$NAME seed $S link $i: $id"
    dep="--dependency=afterany:$id"
  done
  n=$((n+1))
done
