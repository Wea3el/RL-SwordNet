#!/bin/bash
# A2 v6 "defend + strike practice": three seeds continue from their v5 finals (stage 'defend',
# contact candidate C2, NOT the shared rules). Purpose: get the targeted strike back, first of
# all the right target, without giving up the v5 defence.
# Why: v5 finals score 0/40 on the right target against the static guard (all timeouts) and
# upper regressed, although the stage-1 strike policies hit every target 20/20. In v3-v5 a
# right-target game against the static guard was only ~1 % of games (static .1 x targeted .5
# x right 1/3-1/4), and the policy lost the path around the guard's blade.
# Changes from v5 (tools/a2_launch_v5.sh), all training-side:
#  - new opponent kind 'practice' (.25 of games): targeted strike vs the static guard, 10 s,
#    goal bag right x3, upper x2, left x1 (the stage 'strike' task inside the defend stage).
#  - --practice-shaping .8 held to update 700, fading to 0 by 1500: the stage-1 distance
#    shaping, in practice games only, labelled and logged apart. After 1500 the practice
#    games are outcome-only, so the final policy has to keep the strike on +1/-1 alone.
#  - drill .35 (was .5), latest .12, league .13, static .05; drills at full speed, no defence
#    shaping (both curricula had ended in v5).
#  - league: v3 finals, the other seeds' v5 pools and live v6 pools.
#  - log_std reset to -1.5 at init (as every earlier stage change), floor -1.9.
# Seed 1 starts from main_v5i_s1 (the v5 intercept-shaping variant; v5_s1 was stopped at u257).
# Usage: bash tools/a2_launch_v6.sh [links=4]
set -euo pipefail
cd "$(dirname "$0")/.."
LINKS=${1:-4}
ACCOUNTS=(torch_pr_1066_general torch_pr_1066_tandon_priority torch_pr_1066_tandon_advanced)
V5=(main_v5_s0 main_v5i_s1 main_v5_s2)
R=outputs/a2_runs
export A2_PYTHON=/scratch/wz2445/venvs/swordnet/bin/python A2_DUEL_STAGE=defend
for S in 0 1 2; do
  mkdir -p $R/main_v6_s$S
  { git rev-parse HEAD; git status --short; } > $R/main_v6_s$S/code_status.txt
  git diff HEAD > $R/main_v6_s$S/code_at_launch.diff
  cp sim/a2_train.py sim/a2_defence.py tools/a2_launch_v6.sh $R/main_v6_s$S/
  cp $R/${V5[$S]}/defend/latest.pt $R/main_v6_s$S/init_from_v5.pt
  others=$(for o in 0 1 2; do [ $o = $S ] || printf '%s ' "$R/main_v6_s$o/defend/pool/*.pt" "$R/${V5[$o]}/defend/pool/*.pt"; done)
  export A2_DUEL_INIT=$R/main_v6_s$S/init_from_v5.pt
  export A2_DUEL_ARGS="--contact c2 --void-reward -1 --void-blame --min-log-std -1.9 --init-log-std -1.5 \
--opponents practice=.25,drill=.35,drill_latest=.05,latest=.12,pool=.05,league=.13,static=.05 \
--practice-bag right,right,right,upper,upper,left --practice-s 10 \
--practice-shaping .8 --practice-shaping-anneal 700,1500 --drill-s 8 \
--attackers $R/main_v2_s0/strike/latest.pt $R/main_v2_s1/strike/latest.pt $R/main_v2_s2/strike/latest.pt \
--league checkpoints/a2_v3/*.pt $others"
  dep=""
  for ((i = 0; i < LINKS; i++)); do
    id=$(sbatch --parsable --account=${ACCOUNTS[$S]} --cpus-per-task=10 --mem=36G --job-name=a2v6_s$S \
         $dep tools/a2_chain.sbatch main_v6_s$S $S)
    echo "seed $S link $i: $id"
    dep="--dependency=afterany:$id"
  done
done
