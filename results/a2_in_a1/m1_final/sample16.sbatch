#!/bin/bash
#SBATCH --job-name=a2m1_s16
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/a2_in_a1/%x_%j.out
# m1 seed 2 final (update 1430) against itself with the same 16 seeds (12345..) in both environments:
# A2's own first (with states, and a video of the first bout that ran 30 s), then A1's release with both command paths.
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python; B=/scratch/wz2445/venvs/mesa_egl
REL=outputs/a1_check/tree/releases/a1-entry-25869641; OUT=outputs/a2_in_a1/m1_final/s2_paired16; M=outputs/a2_match/m1_final_s2_self16
mkdir -p $OUT
$PY -m sim.a2_match --policies "A2 m1 seed 2 u1430=outputs/a2_in_a1/m1_final/snapshots/s2/a2_m1_s2_u01430.pt" "A2 m1 seed 2 u1430 (same policy)=outputs/a2_in_a1/m1_final/snapshots/s2/a2_m1_s2_u01430.pt" --contact a1c --bouts 16 --stochastic --workers 2 \
    --states $M/states --out $M/match.json 2>&1 | tail -4
$PY -m tools.a2_export_policy "outputs/a2_in_a1/m1_final/snapshots/s2/a2_m1_s2_u01430.pt" $OUT/bundle --name "A2 m1 seed 2 u1430" | tail -1
$PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "A2 m1 seed 2 u1430=$OUT/bundle" --pairings a2a2 --self-play --bouts 16 --seed 12345 \
    --governor a2 env --out $OUT/a2a2 > $OUT/a2a2.log 2>&1
tail -36 $OUT/a2a2.log
K=$($PY -c "import json; m=json.load(open('$M/match.json')); print(next((i for i, b in enumerate(m['bouts']) if b['status'] == 'completed'), 0))")
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LD_LIBRARY_PATH=$B/lib LIBGL_DRIVERS_PATH=$B/lib/dri __EGL_VENDOR_LIBRARY_FILENAMES=$B/50_mesa.json \
    $PY -m tools.a2_match_video $M/match.json $M/states $M/bout_30s.mp4 --bout $K 2>&1 | tail -1
echo "done $(date +%T)"
