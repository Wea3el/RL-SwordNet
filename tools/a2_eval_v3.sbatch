#!/bin/bash
# Frozen evaluation of the v3 finals: strike gates and cross-play vs the other v3
# finals, the v2 duel finals and the run's own strike start point.
# Usage: sbatch --account=<acct> tools/a2_eval_v3.sbatch [--stochastic]
#SBATCH --job-name=a2_eval_v3
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=30
#SBATCH --mem=90G
#SBATCH --time=01:30:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
PY=${A2_PYTHON:-python}
cd "${SLURM_SUBMIT_DIR}"
MODE=${1:-}
TAG=v3$([ -n "$MODE" ] && echo st || echo det)
R=outputs/a2_runs
last() { ls -1 $R/$1/duel/pool/*.pt | tail -1; }
F0=$(last main_v3_s0); F1=$(last main_v3_s1); F2=$(last main_v3_s2)
V0=$R/main_v2_s0/duel/pool/u02620.pt; V1=$R/main_v2_s1/duel/pool/u01890.pt; V2=$R/main_v2_s2/duel/pool/u02720.pt
echo "v3: $F0 $F1 $F2 | v2: $V0 $V1 $V2" | tee outputs/a2_eval/${TAG}_ckpts.txt
$PY -m sim.a2_eval --ckpt $F0 --opponents $F1 $F2 $V0 $V1 $V2 $R/main_v2_s0/strike/latest.pt --workers 10 $MODE --out outputs/a2_eval/${TAG}_s0.json > outputs/a2_eval/${TAG}_s0.txt &
$PY -m sim.a2_eval --ckpt $F1 --opponents $F0 $F2 $V0 $V1 $V2 $R/main_v2_s1/strike/latest.pt --workers 10 $MODE --out outputs/a2_eval/${TAG}_s1.json > outputs/a2_eval/${TAG}_s1.txt &
$PY -m sim.a2_eval --ckpt $F2 --opponents $F0 $F1 $V0 $V1 $V2 $R/main_v2_s2/strike/latest.pt --workers 10 $MODE --out outputs/a2_eval/${TAG}_s2.json > outputs/a2_eval/${TAG}_s2.txt &
wait
