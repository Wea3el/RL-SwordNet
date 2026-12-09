#!/bin/bash
#SBATCH --job-name=a2_m4_smoke
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=3
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=outputs/a2_a1env_smoke/smoke_m4_%j.out
# Code test only (3 updates on 2 workers): the per-second stop cost (--void-reward-per-s) inside the A1 release,
# from the m1 seed 0 weights, attack practice on the standing guard; then the A2 unit tests. Not a training run.
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python
REL=outputs/a1_check/tree/releases/a1-entry-25869641
LOCAL=${SLURM_TMPDIR:-/dev/shm/$USER.$SLURM_JOB_ID}/a1release; mkdir -p $LOCAL && cp -a $REL $LOCAL/
RUN=outputs/a2_runs/smoke_m4; rm -rf $RUN
COMMON="--stage match --env a1release --a1-release $LOCAL/$(basename $REL) --run $RUN --workers 2 --min-steps 300 --seed 0 --min-log-std -1.9 --a2-governor --a2-margins-deg 5=5 --void-reward -1 --void-reward-per-s 1 --void-blame --opponents static=1"
$PY -m sim.a2_train $COMMON --init outputs/a2_runs/main_m1_s0/match/latest.pt --updates 3 --hours 0.3 2>&1 | tail -25
$PY tools/a2_match_progress.py 3 $RUN | cut -c1-330
$PY - <<'PYEOF'
import json
c = json.load(open('outputs/a2_runs/smoke_m4/config.json'))
print({k: c[k] for k in ('stopped_bout', 'a2_player', 'reward')})
rows = [json.loads(l) for l in open('outputs/a2_runs/smoke_m4/log.jsonl')]
for r in rows:
    print({k: r[k] for k in ('update', 'samples', 'sps', 'episodes', 'safety_stop', 'v', 'explained_var', 'mean_episode_s')}, str(r['match'])[:260])
PYEOF
echo "== refused without --void-reward"; $PY -m sim.a2_train --stage match --env a1release --a1-release $LOCAL/$(basename $REL) --run outputs/a2_runs/smoke_m4_x --workers 1 --void-reward-per-s 1 --updates 1 2>&1 | tail -1
echo "== unit tests"; $PY -m unittest tests.test_a2_env tests.test_a2_match tests.test_a2_command_contract 2>&1 | tail -4
echo "done $(date +%T)"
