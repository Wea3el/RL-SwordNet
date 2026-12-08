#!/bin/bash
#SBATCH --job-name=a1_relchk
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:40:00
#SBATCH --output=outputs/a1_check/a1_relchk_%j.out
# Does the A1 side's published release (origin/A1, releases/a1-entry-25869641) run on this cluster?
# Runs only its own documented commands, on a copy extracted from git, with A2's Python environment.
set -uo pipefail
cd /scratch/wz2445/RL-SwordNet-a2
PY=/scratch/wz2445/venvs/swordnet/bin/python
D=outputs/a1_check
REL=$D/tree/releases/a1-entry-25869641
if [ ! -f $REL/peer.py ]; then
  mkdir -p $D/tree && git archive origin/A1 releases/a1-entry-25869641 | tar -x -C $D/tree
fi
git rev-parse origin/A1 > $D/a1_commit.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for step in prepare-scene verify; do
  echo "== $step $(date +%T)"; $PY -I -B $REL/peer.py $step > $D/$step.$SLURM_JOB_ID.json 2> $D/$step.$SLURM_JOB_ID.err; echo "exit $?"; tail -c 600 $D/$step.$SLURM_JOB_ID.err
done
echo "== smoke $(date +%T)"; $PY -I -B $REL/peer.py smoke --output $PWD/$D/smoke.$SLURM_JOB_ID.json > /dev/null 2> $D/smoke.$SLURM_JOB_ID.err; echo "exit $?"; tail -c 1500 $D/smoke.$SLURM_JOB_ID.err
echo "== selfplay sampled $(date +%T)"; $PY -I -B $REL/peer.py selfplay --max-wall-seconds 900 --output $PWD/$D/selfplay.$SLURM_JOB_ID.json > /dev/null 2> $D/selfplay.$SLURM_JOB_ID.err; echo "exit $?"; tail -c 1500 $D/selfplay.$SLURM_JOB_ID.err
echo "done $(date +%T)"
