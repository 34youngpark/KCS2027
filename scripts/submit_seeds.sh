#!/bin/bash
# Extra training seeds for one code/distance: every model x the 3x3 grid,
# one Slurm job per (model, seed), two dependency chains (GPU 0 and 1).
# Each seed gets its own checkpoint and result folder, so nothing in
# checkpoint/ or results/train/ (the unseeded "seed 0" runs) is touched
# and run_hw.py / gather_results.py keep seeing only the original models.
#
#   DRY=1 bash scripts/submit_seeds.sh             # print only
#   bash scripts/submit_seeds.sh                   # surface d3, seeds 1 2
#   CODE=heavyhex DIST=33 SEEDS="1 2" bash scripts/submit_seeds.sh
#   MODELS="cnn gnn gcnii" bash scripts/submit_seeds.sh
#
# Output: checkpoint_seeds/s<seed>/  results/train_seeds/s<seed>/summary/
# Logs:   slurm_logs/seed<seed>-<model>-<code><dist>-<jobid>.out/.err
#         logs/seeds_<stamp>/manifest.tsv
# Then:   python analysis/seed_spread.py --code surface --distance 3
set -euo pipefail
cd "$(dirname "$0")/.."

CODE="${CODE:-surface}"; DIST="${DIST:-3}"; SEEDS="${SEEDS:-1 2}"
MODELS="${MODELS:-cnn gcn gcnii gat appnp gnn graph_transformer graph_mamba}"
NCHAIN="${NCHAIN:-2}"
A="realistic/dp0.001_mf0.01_rf0.01_gd0.008"
B="realistic/dp0.005_mf0.02_rf0.02_gd0.015"
C="realistic/dp0.01_mf0.05_rf0.05_gd0.01"

STAMP=$(date +%Y%m%d-%H%M%S)
LOGDIR="logs/seeds_${STAMP}"; mkdir -p "$LOGDIR" slurm_logs
MANIFEST="$LOGDIR/manifest.tsv"; printf "jobid\tname\tcommand\n" > "$MANIFEST"
declare -a CHAIN_LAST; NSUB=0

for seed in $SEEDS; do
  for model in $MODELS; do
    extra=""
    [ "$model" = graph_transformer ] && extra="--lr 0.0001 --batch-size 1024"
    [ "$model" = graph_mamba ] && extra="--lr 0.0001"
    name="seed${seed}-${model}-${CODE}${DIST}"
    chain=$((NSUB % NCHAIN)); NSUB=$((NSUB + 1))
    dep=""; [ -n "${CHAIN_LAST[$chain]:-}" ] && dep="--dependency=afterany:${CHAIN_LAST[$chain]}"
    cmd="sbatch --parsable -J $name $dep train.sbatch --model $model --code $CODE --distance $DIST -n $A $B $C --mwpm --seed $seed --ckpt-dir checkpoint_seeds/s$seed --outdir results/train_seeds/s$seed $extra"
    if [ "${DRY:-0}" = "1" ]; then
      echo "[chain $chain] $cmd"; CHAIN_LAST[$chain]="DRY"; continue
    fi
    jid=$($cmd); CHAIN_LAST[$chain]="$jid"
    printf "%s\t%s\t%s\n" "$jid" "$name" "$cmd" >> "$MANIFEST"
    echo "submitted $jid  [chain $chain]  $name"
  done
done
echo "manifest -> $MANIFEST"
