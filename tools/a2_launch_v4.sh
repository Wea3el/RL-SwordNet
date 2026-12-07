#!/bin/bash
# A2 v4 "defend": three seeds continue from their v3 duel finals under contact
# candidate C2 (blade+guard solref 0.003, NOT the shared rules) with defence
# drills (stage 'defend' of sim/a2_train.py). Each seed is a chain of LINKS
# 6 h cpu_short links (tools/a2_chain.sbatch), 10 CPUs each so all three fit the
# 32-CPU cpu_short user cap. Globs below stay quoted; the chain runs with set -f.
# Usage: bash tools/a2_launch_v4.sh [links=4]
set -euo pipefail
cd "$(dirname "$0")/.."
LINKS=${1:-4}
ACCOUNTS=(torch_pr_1066_general torch_pr_1066_tandon_priority torch_pr_1066_tandon_advanced)
R=outputs/a2_runs
export A2_PYTHON=/scratch/wz2445/venvs/swordnet/bin/python A2_DUEL_STAGE=defend
for S in 0 1 2; do
  # code provenance: the runs use the working tree (uncommitted changes saved here)
  mkdir -p $R/main_v4_s$S
  { git rev-parse HEAD; git status --short; } > $R/main_v4_s$S/code_status.txt
  git diff HEAD > $R/main_v4_s$S/code_at_launch.diff
  cp sim/a2_defence.py tools/a2_launch_v4.sh $R/main_v4_s$S/
  others=$(for o in 0 1 2; do [ $o = $S ] || printf '%s ' "$R/main_v4_s$o/defend/pool/*.pt"; done)
  export A2_DUEL_INIT=$R/main_v3_s$S/duel/latest.pt
  export A2_DUEL_ARGS="--contact c2 --void-reward -1 --min-log-std -1.9 --init-log-std -1.5 \
--defend-shaping .5 --defend-shaping-anneal 0,400 --drill-s 8 \
--attackers $R/main_v2_s0/strike/latest.pt $R/main_v2_s1/strike/latest.pt $R/main_v2_s2/strike/latest.pt \
checkpoints/a2_v3/a2_v3_s0_u05290.pt checkpoints/a2_v3/a2_v3_s2_u05790.pt $R/main_v4_s$S/defend/pool/*.pt \
--league checkpoints/a2_v3/*.pt $others"
  dep=""
  for ((i = 0; i < LINKS; i++)); do
    id=$(sbatch --parsable --account=${ACCOUNTS[$S]} --cpus-per-task=10 --mem=40G --job-name=a2v4_s$S \
         $dep tools/a2_chain.sbatch main_v4_s$S $S)
    echo "seed $S link $i: $id"
    dep="--dependency=afterany:$id"
  done
done
