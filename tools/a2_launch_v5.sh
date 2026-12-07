#!/bin/bash
# A2 v5 "defend": three seeds continue from their v4 defend states (stage 'defend' of
# sim/a2_train.py) under contact candidate C2 (blade+guard solref 0.003, NOT the shared
# rules). Changes from v4 (tools/a2_launch_v4.sh), all training-side:
#  - drill attackers = only the three v2 strike snapshots, verified threats (static guard
#    hit 72/72). v3 finals and own pools are no longer drill attackers: as blind attackers
#    v3 s1 never attacks and v3 s0/s2 time out on right (s2 also upper), i.e. free "defences".
#  - more drills: drill .5, drill_latest .05 (was .35/.15).
#  - --drill-speed .35,1,0,600: training curriculum, a drill attacker's commands are scaled
#    by U(lo,1) (25 % always full speed), lo -> 1 by update 600. Evaluation is full speed.
#  - --void-blame: a joint-limit void scores -1 only for the robot whose joint faulted (the
#    other side's data is dropped), so blocking an attacker into its own wrist limit is not
#    punished like a hit. Unattributed faults still score -1 for both.
#  - defence shaping k_def .5 held to update 300, fading out by 900.
# Usage: bash tools/a2_launch_v5.sh [links=4]
set -euo pipefail
cd "$(dirname "$0")/.."
LINKS=${1:-4}
ACCOUNTS=(torch_pr_1066_general torch_pr_1066_tandon_priority torch_pr_1066_tandon_advanced)
R=outputs/a2_runs
export A2_PYTHON=/scratch/wz2445/venvs/swordnet/bin/python A2_DUEL_STAGE=defend
for S in 0 1 2; do
  mkdir -p $R/main_v5_s$S
  { git rev-parse HEAD; git status --short; } > $R/main_v5_s$S/code_status.txt
  git diff HEAD > $R/main_v5_s$S/code_at_launch.diff
  cp sim/a2_train.py sim/a2_defence.py tools/a2_launch_v5.sh $R/main_v5_s$S/
  cp $R/main_v4_s$S/defend/latest.pt $R/main_v5_s$S/init_from_v4.pt     # v4 keeps running/ends; fixed init
  others=$(for o in 0 1 2; do [ $o = $S ] || printf '%s ' "$R/main_v5_s$o/defend/pool/*.pt"; done)
  export A2_DUEL_INIT=$R/main_v5_s$S/init_from_v4.pt
  export A2_DUEL_ARGS="--contact c2 --void-reward -1 --void-blame --min-log-std -1.9 --init-log-std -1.5 \
--opponents drill=.5,drill_latest=.05,latest=.15,pool=.05,league=.15,static=.1 \
--defend-shaping .5 --defend-shaping-anneal 300,900 --drill-speed .35,1,0,600 --drill-s 8 \
--attackers $R/main_v2_s0/strike/latest.pt $R/main_v2_s1/strike/latest.pt $R/main_v2_s2/strike/latest.pt \
--league checkpoints/a2_v3/*.pt $others"
  dep=""
  for ((i = 0; i < LINKS; i++)); do
    id=$(sbatch --parsable --account=${ACCOUNTS[$S]} --cpus-per-task=10 --mem=36G --job-name=a2v5_s$S \
         $dep tools/a2_chain.sbatch main_v5_s$S $S)
    echo "seed $S link $i: $id"
    dep="--dependency=afterany:$id"
  done
done
