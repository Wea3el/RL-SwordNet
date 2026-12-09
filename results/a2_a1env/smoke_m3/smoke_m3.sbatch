#!/bin/bash
#SBATCH --job-name=a2_m3_smoke
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=00:40:00
#SBATCH --output=outputs/a2_a1env_smoke/smoke_m3_%j.out
# Smoke test of training inside the A1 release with A2's own reference limiter (J5 margin 5 deg) and the
# training-only stop cost on the robot the stop names; then the A2 unit tests.
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python
REL=outputs/a1_check/tree/releases/a1-entry-25869641
LOCAL=${SLURM_TMPDIR:-/dev/shm/$USER.$SLURM_JOB_ID}/a1release; mkdir -p $LOCAL && cp -a $REL $LOCAL/
RUN=outputs/a2_runs/smoke_m3; rm -rf $RUN
COMMON="--stage match --env a1release --a1-release $LOCAL/$(basename $REL) --run $RUN --workers 5 --min-steps 200 --seed 0 --min-log-std -1.9 --a2-governor --a2-margins-deg 5=5 --void-reward -1 --void-blame --opponents static=.5,latest=.5"
$PY -m sim.a2_train $COMMON --init outputs/a2_runs/main_v6c_s2/defend/latest.pt --updates 3 --hours 0.3 2>&1 | tail -25
echo "== resume"; $PY -m sim.a2_train $COMMON --updates 4 --hours 0.2 2>&1 | tail -6
$PY tools/a2_match_progress.py 4 $RUN | cut -c1-330
$PY - <<'PYEOF'
import json
c = json.load(open('outputs/a2_runs/smoke_m3/config.json'))
print({k: c[k] for k in ('stopped_bout', 'a2_player', 'reward')})
rows = [json.loads(l) for l in open('outputs/a2_runs/smoke_m3/log.jsonl')]
print(len(rows), {k: rows[-1][k] for k in list(rows[-1])[:12]})
PYEOF
echo "== unit tests"; $PY -m pytest -q tests/test_a2_env.py tests/test_a2_match.py tests/test_a2_command_contract.py 2>&1 | tail -5
echo "done $(date +%T)"
