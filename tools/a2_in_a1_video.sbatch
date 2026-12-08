#!/bin/bash
# Videos of bouts played inside the A1 release's environment (tools/a2_in_a1_video.py), rendered with the
# Mesa EGL bundle on the CPU (about 1 s per frame on one CPU; a 30 s bout at real time is 750 frames).
# Usage: sbatch --account=<acct> tools/a2_in_a1_video.sbatch RUN_DIR OUT_DIR [--tags TAG ...] [--completed] [--longest N] [--speed S]
#   e.g. sbatch --account=torch_pr_1066_general tools/a2_in_a1_video.sbatch results/a2_in_a1/m1_final/s0_s2/mixed media/a2_in_a1/m1_final --completed
#SBATCH --job-name=a2_in_a1_video
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${A2_PYTHON:-/scratch/wz2445/venvs/swordnet/bin/python}
B=${A2_MESA_EGL:-/scratch/wz2445/venvs/mesa_egl}
cd "${SLURM_SUBMIT_DIR}"
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LD_LIBRARY_PATH=$B/lib LIBGL_DRIVERS_PATH=$B/lib/dri \
    __EGL_VENDOR_LIBRARY_FILENAMES=$B/50_mesa.json $PY -m tools.a2_in_a1_video "$@"
