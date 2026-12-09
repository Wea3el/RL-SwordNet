#!/bin/bash
# A2 m5: one policy against a small fixed set of opponents, in the two-way 30 s scoring game inside the A1 release
# (points 2 and 3 of the plan Wesley sent on 2026-12-09; point 1, the demonstration clips, is not part of this run).
# The same reward and rules for attack and defence in every bout: own new points minus the opponent's.
#   learner      starts from m1 seed 0 (the one policy with hits on a moving opponent inside the release)
#   opponents    85% the three fixed files in outputs/a2_runs/fixed_m5 (one third each), 15% the run's own earlier snapshots
#     presser_m1s0_u1360.pt       goes to the target and stays there (m1 seed 0)
#     striker_v6cs0_u410.pt       v6c seed 0 strike policy, told a new target region every 4 s (sim.a2_train.Redirect)
#     defender_m3defs0_u330.pt    the m3 defence part at its best check against A1 (holds off, seldom hits)
#   A parry-then-counter opponent does not exist on the A2 side; the defender file is the nearest thing and is not one.
#   A2 player    policy + A2's limiter with J5 kept 5 deg inside (as m3/m4), for the learner and for the opponents
#   stop cost    training only, as m4: -1 and -1 per second not played, on the robot the stop names
#                since 2026-12-09 05:00 (--void-blame-contact): a stop for a too-deep contact with the floor or with
#                the robot's own body is on that robot alone; before, the release named no robot and both paid
# Usage: bash tools/a2_launch_m5.sh [CPUS=15] [LINKS=3] [ACCOUNT=torch_pr_1066_tandon_advanced]
#   A2_AFTER=<job id>   add links to the existing run after its running link (tools/a2_launch_m2.sh)
#   A2_M5_PER_S=<x>     the stop cost per second not played (default 1, as m4)
#   A2_M5_NAME=<name>   run outputs/a2_runs/main_<name>_s0 instead of main_m5_s0 (default m5). A side run that
#                       continues m5 from a snapshot: copy m5's match/latest.pt to main_<name>_s0/match/ first
#   A2_M5_EXTRA="..."   more a2_train flags, after all others (e.g. "--min-steps 3000" for a 2-CPU side run:
#                       2 workers x 3000 decisions = the 6000 per update that 15 workers x 400 give)
# Progress (one line per opponent): python tools/a2_match_progress.py 50 outputs/a2_runs/main_m5_s0/match
set -euo pipefail
cd "$(dirname "$0")/.."
F=outputs/a2_runs/fixed_m5
ls $F/presser*.pt $F/striker*.pt $F/defender*.pt > /dev/null
A2_ACCOUNT=${3:-torch_pr_1066_tandon_advanced} A2_INIT=outputs/a2_runs/main_m1_s0/match/latest.pt \
  bash tools/a2_launch_m2.sh "0" ${1:-15} ${2:-3} main_m1 ${A2_M5_NAME:-m5} \
  "--a2-governor --a2-margins-deg 5=5 --void-reward -1 --void-reward-per-s ${A2_M5_PER_S:-1} --void-blame --void-blame-contact --opponents league=.85,pool=.15 --league-names --league-redirect striker 4 ${A2_M5_EXTRA:-}" \
  "$F/presser*.pt $F/striker*.pt $F/defender*.pt"
