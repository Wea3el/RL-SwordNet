#!/bin/bash
# A2 m1: first training in the 30 s match (stage 'match', a2_env.MATCH_RULE_VERSION):
# cumulative score, play continues after a hit, reward = own new points - opponent's new
# points, no shaping, no end bonus; a stopped bout is cut and bootstrapped, never scored.
# The policy reads all 91 observation entries (score, can-score, re-arm state); it starts
# as the same function as its 85-input source policy (zero weights on the new entries).
# Why: every A2 policy up to v6c was trained with "first touch ends the bout" and has never
# played on after a hit. The A1 side's list of 2026-12-07 asks for continuous sparring in
# which both sides can score (docs/a2_match30_alignment.md).
# Games: self-play .50, own snapshot pool .20, league .15 (frozen v2 strike attackers, the
# v6b finals and the other seeds' m1 pools: all can score), static-guard attack practice .15.
# Not copied from A1: its 50/35/15 course and its algorithm.
# CONTACT must be the value agreed with the A1 side before the formal test: c2 = blade and
# sword-guard solref (0.003, 1), a1c = (0.01, 1) as A1 reported, or 'timeconst,dampratio'.
# Release condition: frozen side-swapped match (sim.a2_match) against the v6b finals and
# across seeds, and the strike/defence evaluations of v6b for what was kept.
# Usage: bash tools/a2_launch_m1.sh CONTACT [SOURCE=main_v6c] [LINKS=2] [WAIT_JOB_S0 WAIT_JOB_S1 WAIT_JOB_S2]
set -euo pipefail
cd "$(dirname "$0")/.."
CONTACT=${1:?contact: c2 | a1c | timeconst,dampratio}
SRC=${2:-main_v6c}
LINKS=${3:-2}
WAIT=(${4:-} ${5:-} ${6:-})
ACCOUNTS=(torch_pr_1066_general torch_pr_1066_tandon_priority torch_pr_1066_tandon_advanced)
R=outputs/a2_runs
export A2_PYTHON=/scratch/wz2445/venvs/swordnet/bin/python A2_DUEL_STAGE=match
for S in 0 1 2; do
  mkdir -p $R/main_m1_s$S
  { git rev-parse HEAD; git status --short; } > $R/main_m1_s$S/code_status.txt
  git diff HEAD > $R/main_m1_s$S/code_at_launch.diff
  cp sim/a2_env.py sim/a2_train.py tools/a2_launch_m1.sh $R/main_m1_s$S/
  others=$(for o in 0 1 2; do [ $o = $S ] || printf '%s ' "$R/main_m1_s$o/match/pool/*.pt"; done)
  export A2_DUEL_INIT=$R/${SRC}_s$S/defend/latest.pt      # read when the first link starts
  export A2_DUEL_ARGS="--contact $CONTACT --min-log-std -1.9 \
--league $R/main_v2_s0/strike/latest.pt $R/main_v2_s1/strike/latest.pt $R/main_v2_s2/strike/latest.pt \
checkpoints/a2_v6b/*.pt $others"
  dep=""
  [ -n "${WAIT[$S]:-}" ] && dep="--dependency=afterany:${WAIT[$S]}"
  for ((i = 0; i < LINKS; i++)); do
    id=$(sbatch --parsable --account=${ACCOUNTS[$S]} --cpus-per-task=10 --mem=36G --job-name=a2m1_s$S \
         $dep tools/a2_chain.sbatch main_m1_s$S $S)
    echo "seed $S link $i: $id"
    dep="--dependency=afterany:$id"
  done
done
