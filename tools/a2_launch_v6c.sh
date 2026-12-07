#!/bin/bash
# A2 v6c: the last link of v6b (tools/a2_launch_v6b.sh) with the game mix shifted back to
# defence drills. Only the opponent shares change.
# Why: at update ~1600-1800 v6b had the targeted strike back (left/right/upper 40/40 with the
# mean action, all seeds, holding outcome-only since update 1200), but the frozen defence
# evaluation (results/a2_v6b/u1600) showed the upper defence had dropped: seed 0 41/42 ->
# 24/42, seed 2 42/42 -> 27/42 (v5 finals -> v6b). In v6b drills were .35 of games (v5: .5)
# and strike practice .25.
# Change: practice .25 -> .10, drill .35 -> .50. Practice stays outcome-only (no teacher, no
# shaping); everything else as v6b. No log_std reset.
# Question this answers: does the upper defence come back when the drill share is restored,
# and does the strike hold at a .10 practice share? Release condition: frozen strike and
# defence evaluation of the final snapshots.
# v6c starts from each v6b run's latest.pt as left by its third link (v6b's fourth link is
# cancelled); pass the three link-3 job ids so the first v6c job waits for them.
# Usage: bash tools/a2_launch_v6c.sh JOB_S0 JOB_S1 JOB_S2 [links=1]
set -euo pipefail
cd "$(dirname "$0")/.."
WAIT=($1 $2 $3)
LINKS=${4:-1}
ACCOUNTS=(torch_pr_1066_general torch_pr_1066_tandon_priority torch_pr_1066_tandon_advanced)
V5=(main_v5_s0 main_v5i_s1 main_v5_s2)
R=outputs/a2_runs
export A2_PYTHON=/scratch/wz2445/venvs/swordnet/bin/python A2_DUEL_STAGE=defend
for S in 0 1 2; do
  mkdir -p $R/main_v6c_s$S
  { git rev-parse HEAD; git status --short; } > $R/main_v6c_s$S/code_status.txt
  git diff HEAD > $R/main_v6c_s$S/code_at_launch.diff
  cp sim/a2_train.py sim/a2_defence.py tools/a2_launch_v6c.sh $R/main_v6c_s$S/
  others=$(for o in 0 1 2; do [ $o = $S ] || printf '%s ' "$R/main_v6c_s$o/defend/pool/*.pt" "$R/main_v6b_s$o/defend/pool/*.pt" "$R/${V5[$o]}/defend/pool/*.pt"; done)
  export A2_DUEL_INIT=$R/main_v6b_s$S/defend/latest.pt        # read when the first link starts, after v6b's link 3
  export A2_DUEL_ARGS="--contact c2 --void-reward -1 --void-blame --min-log-std -1.9 \
--opponents practice=.10,drill=.50,drill_latest=.05,latest=.12,pool=.05,league=.13,static=.05 \
--practice-bag right,right,right,upper,upper,left --practice-s 10 --drill-s 8 \
--attackers $R/main_v2_s0/strike/latest.pt $R/main_v2_s1/strike/latest.pt $R/main_v2_s2/strike/latest.pt \
--league checkpoints/a2_v3/*.pt $others"
  dep="--dependency=afterany:${WAIT[$S]}"
  for ((i = 0; i < LINKS; i++)); do
    id=$(sbatch --parsable --account=${ACCOUNTS[$S]} --cpus-per-task=10 --mem=36G --job-name=a2v6c_s$S \
         $dep tools/a2_chain.sbatch main_v6c_s$S $S)
    echo "seed $S link $i: $id"
    dep="--dependency=afterany:$id"
  done
done
