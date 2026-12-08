#!/bin/bash
#SBATCH --job-name=a2a1env_local
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/a2_a1env_smoke/%x_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python; REL=outputs/a1_check/tree/releases/a1-entry-25869641
echo "TMPDIR=${TMPDIR:-} SLURM_TMPDIR=${SLURM_TMPDIR:-}"; df -h /tmp /dev/shm /scratch 2>&1 | cut -c1-110
L=/dev/shm/$USER.a1rel.$SLURM_JOB_ID; trap 'rm -rf $L' EXIT
t0=$SECONDS; mkdir -p $L && cp -a $REL $L/ && echo "copied in $((SECONDS-t0)) s: $(du -sh $L | cut -f1)"
echo "== release on /scratch"; $PY -I -B tools/a2_a1env_server.py $REL --time 300 1.0 2> outputs/a2_a1env_smoke/local_scratch.err; echo
echo "== the same bytes on /dev/shm"; $PY -I -B tools/a2_a1env_server.py $L/a1-entry-25869641 --time 300 1.0 2> outputs/a2_a1env_smoke/local_shm.err; echo
echo "done $(date +%T)"
