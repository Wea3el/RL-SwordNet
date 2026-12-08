#!/bin/bash
#SBATCH --job-name=a2_adapterchk
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/a2_in_a1/%x_%j.out
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python
REL=outputs/a1_check/tree/releases/a1-entry-25869641; OUT=outputs/a2_in_a1/adapter_check; mkdir -p $OUT
$PY -m tools.a2_physics_fingerprint --contacts a1c --out $OUT/physics_a2_env.json 2>&1 | tail -2
$PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "A2 v6b seed 0=checkpoints/a2_v6b/bundle_s0_u01800" "A2 v6b seed 2=checkpoints/a2_v6b/bundle_s2_u01770" --pairings a2a2 --bouts 1 --governor a2 --out $OUT/a2a2 2>&1 | tail -6
for f in $OUT/a2a2/traces/*.npz; do echo "== $f"; $PY -I -B tools/a2_in_a1_env.py --compare-start $f $OUT/physics_a2_env.json; done
echo "done $(date +%T)"
