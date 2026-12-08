#!/bin/bash
#SBATCH --job-name=a2_in_a1
#SBATCH --partition=cpu_short
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=03:00:00
#SBATCH --output=outputs/a2_in_a1/%x_%j.out
# A2 policies inside the A1 side's released 30 s environment (tools/a2_in_a1_env.py):
# A2 against A2 and A1 against A2 with sides swapped, as two parallel processes.
# The release is taken from git (origin/A1) into outputs/a1_check/tree and its scene is
# restored with its own prepare-scene; the release itself is never edited.
# Usage: mkdir -p outputs/a2_in_a1 && sbatch --account=<acct> tools/a2_in_a1_env.sbatch OUT_DIR BOUTS [runner args]
#   e.g. sbatch --account=torch_pr_1066_general tools/a2_in_a1_env.sbatch outputs/a2_in_a1/run1 4 --governor env a2
# Which A2 policies: A2_SIDES='NAME=PATH;NAME=PATH' (default: the v6b finals of seed 0 and seed 2). PATH is a
# hand-over bundle folder, or a training checkpoint (.pt), which is exported to OUT_DIR/bundles/ first.
#   e.g. A2_SIDES='A2 m1 seed 0 u150=outputs/a2_runs/main_m1_s0/match/pool/u00150.pt;A2 m1 seed 2 u170=...' sbatch ...
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR}"
PY=${A2_PYTHON:-/scratch/wz2445/venvs/swordnet/bin/python}
TREE=outputs/a1_check/tree; REL=$TREE/releases/a1-entry-25869641
if [ ! -f $REL/scene/scene.mjb ]; then
  mkdir -p $TREE && git archive origin/A1 releases/a1-entry-25869641 | tar -x -C $TREE
  $PY -I -B $REL/peer.py prepare-scene > /dev/null || exit 1
fi
OUT=$1; BOUTS=$2; shift 2
mkdir -p $OUT
IFS=';' read -ra ENTRIES <<< "${A2_SIDES:-A2 v6b seed 0=checkpoints/a2_v6b/bundle_s0_u01800;A2 v6b seed 2=checkpoints/a2_v6b/bundle_s2_u01770}"
SIDES=()
for e in "${ENTRIES[@]}"; do
  name=${e%%=*}; path=${e#*=}
  if [ -f "$path" ]; then                       # a checkpoint: export it (numpy policy checked against the torch policy)
    b=$OUT/bundles/$(echo "$name" | tr ' ' '-')
    $PY -m tools.a2_export_policy "$path" "$b" --name "$name" | tail -3 || exit 1
    path=$b
  fi
  SIDES+=("$name=$path")
done
echo "start $(date +%T) $(git rev-parse --short HEAD) A1 $(git rev-parse --short origin/A1)"
# what A2's own environment integrates under each contact setting, for comparison with physics_*.json of the runs below
echo "== physics of the A2 environment"; $PY -m tools.a2_physics_fingerprint --contacts shared c2 a1c --out $OUT/physics_a2_env.json 2>&1 | tail -5
$PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "${SIDES[@]}" --pairings a2a2 --bouts $BOUTS --out $OUT/a2a2 "$@" > $OUT/a2a2.log 2>&1 &
$PY -I -B tools/a2_in_a1_env.py --release $REL --a2 "${SIDES[@]}" --pairings mixed --bouts $BOUTS --out $OUT/mixed "$@" > $OUT/mixed.log 2>&1 &
wait
echo "== a2a2"; tail -60 $OUT/a2a2.log; echo "== mixed"; tail -90 $OUT/mixed.log
echo "== live model digests"; grep -H '"live_model_digest"' $OUT/physics_a2_env.json $OUT/a2a2/physics_*.json $OUT/mixed/physics_*.json
echo "done $(date +%T)"
