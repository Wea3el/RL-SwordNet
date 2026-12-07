#!/bin/bash
# A2 v6b: v6 (tools/a2_launch_v6.sh) plus a stage-1 teacher on the strike practice games.
# Why: v6 stalled. By update ~290 the right-target practice was 0 hits in every seed and the
# blade's closest approach was flat for 130+ updates (tools/a2_practice_probe.py,
# outputs/a2_eval/v6_probe): seed 0 at 0.49 m and seed 1 at 0.26 m pushing against joint
# margins (J1/J5/J6 governed 20-55 % of steps), seed 2 hovering at 0.09 m with no contact.
# The distance shaping alone walks each v5 policy into a dead end, and with log_std ~ -1.6
# it does not find the path the stage-1 policy uses (hit at 1.3 s, 6/6 under C2).
# Change, training-side only: --practice-teacher = the seed's own stage-1 strike policy
# (main_v2_sN/strike/latest.pt, the ancestor of this lineage; A2's own policy, no A1 data).
# On practice-game steps an auxiliary loss .5*|mu - mu_teacher|^2 is added, held to update
# 300 and fading to 0 by 600; practice shaping .8 held to 600, 0 by 1200. After 1200 the
# practice games are outcome-only: the release condition is the frozen strike evaluation of
# the final snapshots, taken after both aids are gone.
# v6 runs main_v6_s{0,1,2} are kept as stopped (the failed variant). v6b starts from each
# v6 run's last latest.pt (weights only; update count and schedules restart at 0).
# Usage: bash tools/a2_launch_v6b.sh [links=4]
set -euo pipefail
cd "$(dirname "$0")/.."
LINKS=${1:-4}
ACCOUNTS=(torch_pr_1066_general torch_pr_1066_tandon_priority torch_pr_1066_tandon_advanced)
V5=(main_v5_s0 main_v5i_s1 main_v5_s2)
R=outputs/a2_runs
export A2_PYTHON=/scratch/wz2445/venvs/swordnet/bin/python A2_DUEL_STAGE=defend
for S in 0 1 2; do
  mkdir -p $R/main_v6b_s$S
  { git rev-parse HEAD; git status --short; } > $R/main_v6b_s$S/code_status.txt
  git diff HEAD > $R/main_v6b_s$S/code_at_launch.diff
  cp sim/a2_train.py sim/a2_defence.py tools/a2_launch_v6b.sh $R/main_v6b_s$S/
  cp $R/main_v6_s$S/defend/latest.pt $R/main_v6b_s$S/init_from_v6.pt
  others=$(for o in 0 1 2; do [ $o = $S ] || printf '%s ' "$R/main_v6b_s$o/defend/pool/*.pt" "$R/${V5[$o]}/defend/pool/*.pt"; done)
  export A2_DUEL_INIT=$R/main_v6b_s$S/init_from_v6.pt
  export A2_DUEL_ARGS="--contact c2 --void-reward -1 --void-blame --min-log-std -1.9 --init-log-std -1.5 \
--opponents practice=.25,drill=.35,drill_latest=.05,latest=.12,pool=.05,league=.13,static=.05 \
--practice-bag right,right,right,upper,upper,left --practice-s 10 \
--practice-shaping .8 --practice-shaping-anneal 600,1200 \
--practice-teacher $R/main_v2_s$S/strike/latest.pt --practice-bc .5 --practice-bc-anneal 300,600 --drill-s 8 \
--attackers $R/main_v2_s0/strike/latest.pt $R/main_v2_s1/strike/latest.pt $R/main_v2_s2/strike/latest.pt \
--league checkpoints/a2_v3/*.pt $others"
  dep=""
  for ((i = 0; i < LINKS; i++)); do
    id=$(sbatch --parsable --account=${ACCOUNTS[$S]} --cpus-per-task=10 --mem=36G --job-name=a2v6b_s$S \
         $dep tools/a2_chain.sbatch main_v6b_s$S $S)
    echo "seed $S link $i: $id"
    dep="--dependency=afterany:$id"
  done
done
