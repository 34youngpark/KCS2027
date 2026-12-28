#!/bin/bash
# Re-run on the lab server (Slurm, GPU 0/1 only) everything that was
# trained on RunPod on 2026-12-08, then re-analyse the 10 hardware jobs
# with --save-preds and regenerate the result tables.
#
#   bash scripts/rerun_runpod.sh            # submit everything
#   DRY=1 bash scripts/rerun_runpod.sh      # print the sbatch lines only
#   FRESH=1 bash scripts/rerun_runpod.sh    # add --fresh (ignore existing
#                                           # checkpoints / early-stop state)
#   ONLY=qpu bash scripts/rerun_runpod.sh   # subset: gm | gt | qpu | hw
#
# Rules this follows (lab server): GPU jobs go through sbatch only, one
# GPU per job (--gres=gpu:1), never nohup. Every job writes
# slurm_logs/<job-name>-<jobid>.out/.err, and this script writes a manifest
# of what it submitted to logs/rerun_<timestamp>/manifest.tsv so the
# whole batch can be audited and re-submitted.
#
# Prerequisites on the server:
#   * dataset/ for surface d5, heavyhex, color d5 and the two qpu/ profiles
#     (make_dataset.py; the qpu profiles need the circuit-shaped generator)
#   * hardware/runs/ibm_yonsei_2026120*/raw.npz (from back.tgz) for the
#     hardware step
#   * conda env KCS2 (CONDA_ENV=... to override)
set -euo pipefail
cd "$(dirname "$0")/.."

STAMP=$(date +%Y%m%d-%H%M%S)
LOGDIR="logs/rerun_${STAMP}"
mkdir -p "$LOGDIR" slurm_logs
MANIFEST="$LOGDIR/manifest.tsv"
printf "jobid\tname\tcommand\n" > "$MANIFEST"

FRESH_FLAG=""; [ "${FRESH:-0}" = "1" ] && FRESH_FLAG="--fresh"
ONLY="${ONLY:-all}"
A="realistic/dp0.001_mf0.01_rf0.01_gd0.008"
B="realistic/dp0.005_mf0.02_rf0.02_gd0.015"
C="realistic/dp0.01_mf0.05_rf0.05_gd0.01"
QPU_SURF="qpu/ibm_yonsei_surface_avg5_20261205"
QPU_HHEX="qpu/ibm_yonsei_heavyhex_avg5_20261205"
TRAIN_IDS=()
# two chains -> at most two training jobs run at once (GPU 0 and 1).
NCHAIN="${NCHAIN:-2}"
declare -a CHAIN_LAST
NSUB=0

submit() {   # submit <job-name> <sbatch script> <args...>
  local name="$1"; shift
  local script="$1"; shift
  local chain=$((NSUB % NCHAIN)); NSUB=$((NSUB + 1))
  local dep=""
  [ -n "${CHAIN_LAST[$chain]:-}" ] && dep="--dependency=afterany:${CHAIN_LAST[$chain]}"
  local cmd="sbatch --parsable -J $name $dep $script $*"
  if [ "${DRY:-0}" = "1" ]; then
    echo "[chain $chain] $cmd"; printf "DRY\t%s\t%s\n" "$name" "$cmd" >> "$MANIFEST"
    CHAIN_LAST[$chain]="DRY"; return
  fi
  local jid
  jid=$($cmd)
  printf "%s\t%s\t%s\n" "$jid" "$name" "$cmd" >> "$MANIFEST"
  echo "submitted $jid  [chain $chain]  $name"
  TRAIN_IDS+=("$jid"); CHAIN_LAST[$chain]="$jid"
}

# every training job: train.sbatch passes its arguments to train.py.
# -n <profile> is mandatory (without it train.py runs the whole 8-model
# sweep); --mwpm adds the baseline row; GT/GM need the sweep's lr.
train() {   # train <model> <code> <distance> <profile> [extra...]
  local model="$1" code="$2" dist="$3" prof="$4"; shift 4
  local tag
  tag="$(basename "$prof" | tr -c 'A-Za-z0-9_\n' '_')"
  submit "${model}-${code}${dist}-${tag}" train.sbatch \
    --model "$model" --code "$code" --distance "$dist" -n "$prof" \
    --mwpm $FRESH_FLAG "$@"
}

if [[ "$ONLY" == all || "$ONLY" == gm ]]; then
  # Graph Mamba: surface d5 x3, heavy-hex x3, color d5 x3 (lr 1e-4)
  for prof in "$A" "$B" "$C"; do
    train graph_mamba surface  5  "$prof" --lr 0.0001
    train graph_mamba heavyhex 33 "$prof" --lr 0.0001
    train graph_mamba color    5  "$prof" --lr 0.0001
  done
fi

if [[ "$ONLY" == all || "$ONLY" == gt ]]; then
  # Graph Transformer heavy-hex (the three conditions finished on RunPod;
  # the other six were already on the server). train.py skips a config
  # whose checkpoint is already early-stopped unless FRESH=1.
  for prof in "$A" "$B" "$C"; do
    train graph_transformer heavyhex 33 "$prof" --lr 0.0001 --batch-size 1024
  done
fi

if [[ "$ONLY" == all || "$ONLY" == qpu ]]; then
  # device-calibration profiles, all eight models, both codes
  for model in cnn gcn gcnii gat appnp gnn graph_transformer graph_mamba; do
    extra=""
    [ "$model" = graph_transformer ] && extra="--lr 0.0001 --batch-size 1024"
    [ "$model" = graph_mamba ] && extra="--lr 0.0001"
    train "$model" surface  3  "$QPU_SURF" $extra
    train "$model" heavyhex 33 "$QPU_HHEX" $extra
  done
fi

if [[ "$ONLY" == all || "$ONLY" == hw ]]; then
  # hardware re-analysis + tables, after every training job above ended
  # (afterany: also when one of them failed, so the tables still refresh)
  dep=""
  if [ ${#TRAIN_IDS[@]} -gt 0 ] && [ "${DRY:-0}" != "1" ]; then
    dep="--dependency=afterany:$(IFS=:; echo "${TRAIN_IDS[*]}")"
  fi
  cmd="sbatch --parsable -J hw-analyze $dep scripts/analyze_hw.sbatch"
  if [ "${DRY:-0}" = "1" ]; then
    echo "$cmd"; printf "DRY\thw-analyze\t%s\n" "$cmd" >> "$MANIFEST"
  else
    jid=$($cmd); printf "%s\thw-analyze\t%s\n" "$jid" "$cmd" >> "$MANIFEST"
    echo "submitted $jid  hw-analyze (after ${#TRAIN_IDS[@]} training jobs)"
  fi
fi

echo "manifest -> $MANIFEST"
echo "watch:    squeue -u \$USER ; tail -f slurm_logs/<name>-<jobid>.out"
