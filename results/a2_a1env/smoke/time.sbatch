#!/bin/bash
#SBATCH --job-name=a2a1env_time
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/a2_a1env_smoke/%x_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python; REL=outputs/a1_check/tree/releases/a1-entry-25869641
echo "== small actions (long bouts)"; $PY -I -B tools/a2_a1env_server.py $REL --time 600 0.05 2> outputs/a2_a1env_smoke/time_small.err; echo
echo "== large actions (short bouts)"; $PY -I -B tools/a2_a1env_server.py $REL --time 400 1.0 2> outputs/a2_a1env_smoke/time_large.err; echo
echo "== profile of short bouts"; $PY -I -B -c "
import cProfile, pstats, sys, runpy
sys.argv = ['tools/a2_a1env_server.py', '$REL', '--time', '250', '1.0']
cProfile.run('runpy.run_path(\"tools/a2_a1env_server.py\", run_name=\"__main__\")', 'outputs/a2_a1env_smoke/profile.out')
" 2> outputs/a2_a1env_smoke/profile.err; echo
$PY -I -B -c "
import pstats; p = pstats.Stats('outputs/a2_a1env_smoke/profile.out'); p.sort_stats('cumulative').print_stats(45)" | cut -c1-200
echo "done $(date +%T)"
