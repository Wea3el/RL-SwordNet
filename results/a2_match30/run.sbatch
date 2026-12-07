#!/bin/bash
#SBATCH --job-name=a2_match30
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=outputs/a2_logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=/scratch/wz2445/venvs/swordnet/bin/python
O=outputs/a2_match30
V6C="checkpoints/a2_v6c/a2_v6c_s0_u00240_inprogress.pt checkpoints/a2_v6c/a2_v6c_s1_u00260_inprogress.pt checkpoints/a2_v6c/a2_v6c_s2_u00220_inprogress.pt"
V6B="checkpoints/a2_v6b/a2_v6b_s0_u01800.pt checkpoints/a2_v6b/a2_v6b_s1_u02000.pt checkpoints/a2_v6b/a2_v6b_s2_u01770.pt"
echo "smoke $(date +%T)"; $PY tools/a2_match30.py --policies checkpoints/a2_v6b/a2_v6b_s0_u01800.pt --episodes 1 --contact c2 --stochastic | tail -1; echo "$(date +%T)"
$PY tools/a2_match30.py --policies $V6C --episodes 8 --stochastic --workers 2 --out $O/v6c_sampled.json > $O/v6c_sampled.txt; echo "v6c sampled $(date +%T)"
$PY tools/a2_match30.py --policies $V6C --episodes 1 --workers 2 --out $O/v6c_mean.json > $O/v6c_mean.txt
$PY tools/a2_match30.py --policies $V6B --episodes 8 --stochastic --workers 2 --out $O/v6b_sampled.json > $O/v6b_sampled.txt; echo "v6b sampled $(date +%T)"
$PY tools/a2_match30.py --policies $V6B --episodes 1 --workers 2 --out $O/v6b_mean.json > $O/v6b_mean.txt
echo "done $(date +%T)"
