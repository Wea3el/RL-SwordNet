#!/bin/bash
#SBATCH --job-name=a2m3_vs_a1
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/a2_in_a1/m3_vs_a1/job_%j.out
# The newest snapshot of a training run (frozen at job start) against the A1 policy inside the A1 release,
# played by the same A2 player as in training: policy + A2's reference limiter with J5 kept 5 deg inside.
# Usage: sbatch --account=<acct> outputs/a2_in_a1/m3_vs_a1/job.sbatch RUN_NAME "LABEL" [BOUTS=8]
cd "${SLURM_SUBMIT_DIR}"
RUN=$1; LABEL=$2; BOUTS=${3:-8}
SNAP=$(ls outputs/a2_runs/$RUN/match/pool/*.pt | tail -1); U=$(basename $SNAP .pt | sed 's/^u0*//')
OUT=outputs/a2_in_a1/m3_vs_a1/${RUN}_u$U; mkdir -p $OUT/ckpt; cp $SNAP $OUT/ckpt/
bash tools/a2_vs_a1.sbatch $OUT $BOUTS "$LABEL u$U=$OUT/ckpt/$(basename $SNAP)" --governor a2 --a2-margins-deg 5=5
