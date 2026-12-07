#!/bin/bash
# A2 v5i "defend", seed 1 only: v5 (tools/a2_launch_v5.sh) plus a training-only
# exploration aid, --intercept-shaping 1 (drill potential -k_int * the defender blade
# gap to the interception point between its goal region and the attacker blade,
# A2Duel.intercept_gap; fades with k_def 300 -> 900). Referee, rewards for outcomes,
# observation and physics (contact candidate C2) are unchanged.
# Why: main_v5_s1 (and its v2-v4 lineage) never touched the attacker blade in any
# drill (0 weapon contact in ~1000 drills by update 170; frozen eval
# outputs/a2_eval/v5_u150: 0/126 defended, all hits). Action noise (std ~0.2, i.e.
# ~0.04 rad of reference drift in 0.5 s) cannot find the attack line by chance, so
# the outcome reward never varies. Seeds 0 and 2 already make contact and keep the
# plain v5 recipe (control). Continues from main_v5_s1/defend/latest.pt (own lineage).
# Usage: bash tools/a2_launch_v5i.sh [links=4]
set -euo pipefail
cd "$(dirname "$0")/.."
LINKS=${1:-4}
S=1
ACCOUNT=torch_pr_1066_tandon_priority
R=outputs/a2_runs
RUN=main_v5i_s$S
export A2_PYTHON=/scratch/wz2445/venvs/swordnet/bin/python A2_DUEL_STAGE=defend
mkdir -p $R/$RUN
{ git rev-parse HEAD; git status --short; } > $R/$RUN/code_status.txt
git diff HEAD > $R/$RUN/code_at_launch.diff
cp sim/a2_train.py sim/a2_env.py sim/a2_defence.py tools/a2_launch_v5i.sh $R/$RUN/
cp $R/main_v5_s$S/defend/latest.pt $R/$RUN/init_from_v5.pt
others="$R/main_v5_s0/defend/pool/*.pt $R/main_v5_s2/defend/pool/*.pt"
export A2_DUEL_INIT=$R/$RUN/init_from_v5.pt
export A2_DUEL_ARGS="--contact c2 --void-reward -1 --void-blame --min-log-std -1.9 --init-log-std -1.5 \
--opponents drill=.5,drill_latest=.05,latest=.15,pool=.05,league=.15,static=.1 \
--defend-shaping .5 --intercept-shaping 1 --defend-shaping-anneal 300,900 --drill-speed .35,1,0,600 --drill-s 8 \
--attackers $R/main_v2_s0/strike/latest.pt $R/main_v2_s1/strike/latest.pt $R/main_v2_s2/strike/latest.pt \
--league checkpoints/a2_v3/*.pt $others"
dep=""
for ((i = 0; i < LINKS; i++)); do
  id=$(sbatch --parsable --account=$ACCOUNT --cpus-per-task=10 --mem=36G --job-name=a2v5i_s$S \
       $dep tools/a2_chain.sbatch $RUN $S)
  echo "seed $S link $i: $id"
  dep="--dependency=afterany:$id"
done
