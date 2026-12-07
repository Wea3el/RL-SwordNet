#!/bin/bash
# Record A2 clips (tools/a2_record.py): play the games through the evaluators' own game
# functions, render them with the Mesa EGL bundle (CPU only, about 0.8 s per frame on
# 2 CPUs; a 6 s clip is 300 frames) and stitch OUT_DIR/summary.mp4 from the clips of
# this call. Per clip: NAME.mp4, NAME.gif, NAME.states.npz, NAME.game.json; manifest.json.
# Usage: sbatch --account=<acct> tools/a2_record.sbatch OUT_DIR CLIP...
#        sbatch --account=<acct> tools/a2_record.sbatch reel STORYBOARD.json
#          (showcase reel cut from games already played: STORYBOARD.mp4, .manifest.json, .gif)
#   CLIP = built-in name, NAME,key=value,... spec or @FILE (see tools/a2_record.py), e.g.
#   sbatch --account=torch_pr_1066_general tools/a2_record.sbatch media/a2_v6 \
#     v6s0_strike_right,game=strike,goal=right,policy=outputs/a2_runs/main_v6_s0/defend/pool/u02800.pt \
#     v6s0_defend_right,game=defend,goal=right,contact=c2,policy=outputs/a2_runs/main_v6_s0/defend/pool/u02800.pt,opponent=outputs/a2_runs/main_v2_s0/strike/latest.pt
#SBATCH --job-name=a2_record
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
egl() { MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LD_LIBRARY_PATH=$B/lib LIBGL_DRIVERS_PATH=$B/lib/dri \
    __EGL_VENDOR_LIBRARY_FILENAMES=$B/50_mesa.json "$@"; }
OUT=$1; shift
if [ "$OUT" = reel ]; then
  egl $PY -m tools.a2_record reel "$1"
  exit
fi
$PY -m tools.a2_record play "$OUT" "$@"
egl $PY -m tools.a2_record render "$OUT" "$@"
$PY -m tools.a2_record summary "$OUT" "$@"
