#!/bin/bash
# Frozen side-swapped 30 s match between policies (sim/a2_match.py) and a labelled video
# of its first bout (tools/a2_match_video.py): names, model files, physics, running score
# and clock on every frame. Writes OUT_DIR/match.json, OUT_DIR/states/, OUT_DIR/bout0.mp4.
# Usage: sbatch --account=<acct> tools/a2_match.sbatch OUT_DIR CONTACT SIDE SIDE [more sim.a2_match arguments]
#   CONTACT = shared | c2 | a1c | timeconst,dampratio      SIDE = 'NAME=CHECKPOINT' or static
#   sbatch --account=torch_pr_1066_general tools/a2_match.sbatch results/a2_match/v6b_c2 c2 \
#     'A2 v6b seed 0=checkpoints/a2_v6b/a2_v6b_s0_u01800.pt' 'A2 v6b seed 2=checkpoints/a2_v6b/a2_v6b_s2_u01770.pt' --bouts 4
#SBATCH --job-name=a2_match
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${A2_PYTHON:-/scratch/wz2445/venvs/swordnet/bin/python}
B=${A2_MESA_EGL:-/scratch/wz2445/venvs/mesa_egl}
cd "${SLURM_SUBMIT_DIR}"
OUT=$1; CONTACT=$2; A=$3; C=$4; shift 4
$PY -m sim.a2_match --policies "$A" "$C" --contact "$CONTACT" --workers 2 --states "$OUT/states" --out "$OUT/match.json" "$@"
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LD_LIBRARY_PATH=$B/lib LIBGL_DRIVERS_PATH=$B/lib/dri \
  __EGL_VENDOR_LIBRARY_FILENAMES=$B/50_mesa.json $PY -m tools.a2_match_video "$OUT/match.json" "$OUT/states" "$OUT/bout0.mp4"
