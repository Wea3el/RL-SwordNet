#!/bin/bash
#SBATCH --job-name=a2a1env_smoke
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:40:00
#SBATCH --output=outputs/a2_a1env_smoke/%x_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python; REL=outputs/a1_check/tree/releases/a1-entry-25869641
echo "== identify"; /usr/bin/time -v $PY -I -B tools/a2_a1env_server.py $REL --identify 2> outputs/a2_a1env_smoke/identify.time | head -40
grep -E "Maximum resident|Elapsed" outputs/a2_a1env_smoke/identify.time
echo; echo "== raw speed, 400 random decisions"; /usr/bin/time -v $PY -I -B tools/a2_a1env_server.py $REL --time 400 2> outputs/a2_a1env_smoke/time.time
echo; grep -E "Maximum resident|Elapsed" outputs/a2_a1env_smoke/time.time
echo "== trainer, 3 workers, 3 updates of 60 steps"
rm -rf outputs/a2_runs/smoke_a1env
$PY -m sim.a2_train --stage match --env a1release --run outputs/a2_runs/smoke_a1env/match --init outputs/a2_runs/main_v6c_s0/defend/latest.pt \
    --workers 3 --min-steps 60 --updates 3 --snapshot-every 1 --min-log-std -1.9 --league "checkpoints/a2_v6b/*.pt" 2>&1 | tail -30
echo "== resume, 2 more updates"
$PY -m sim.a2_train --stage match --env a1release --run outputs/a2_runs/smoke_a1env/match --workers 3 --min-steps 60 --updates 5 --snapshot-every 1 --min-log-std -1.9 2>&1 | tail -6
$PY tools/a2_match_progress.py 5 outputs/a2_runs/smoke_a1env/match
echo "== unedited release after the run"; cd $REL && git status --short . | head -5; echo "done $(date +%T)"
