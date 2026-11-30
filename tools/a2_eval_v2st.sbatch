#!/bin/bash
# Frozen evaluation of the v2 runs: strike gates (left/right/upper/free) and
# cross-play vs the other seeds' duel finals and the run's own strike final.
#SBATCH --job-name=a2_eval_v2st
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${A2_PYTHON:-python}
cd "${SLURM_SUBMIT_DIR}"
R=outputs/a2_runs
D0=$R/main_v2_s0/duel/pool/u02620.pt
D1=$R/main_v2_s1/duel/pool/u01890.pt
D2=$(cat outputs/a2_eval/v2_ckpts.txt | tr " " "\n" | grep ^s2= | cut -d= -f2)
echo "s0=$D0 s1=$D1 s2=$D2" | tee outputs/a2_eval/v2st_ckpts.txt
$PY -m sim.a2_eval --ckpt $D0 --opponents $D1 $D2 $R/main_v2_s0/strike/latest.pt --workers 10 --stochastic --out outputs/a2_eval/v2st_s0.json > outputs/a2_eval/v2st_s0.txt &
$PY -m sim.a2_eval --ckpt $D1 --opponents $D0 $D2 $R/main_v2_s1/strike/latest.pt --workers 10 --stochastic --out outputs/a2_eval/v2st_s1.json > outputs/a2_eval/v2st_s1.txt &
$PY -m sim.a2_eval --ckpt $D2 --opponents $D0 $D1 $R/main_v2_s2/strike/latest.pt --workers 10 --stochastic --out outputs/a2_eval/v2st_s2.json > outputs/a2_eval/v2st_s2.txt &
wait
