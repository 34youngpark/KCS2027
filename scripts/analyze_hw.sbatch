#!/bin/bash
#SBATCH --job-name=hw-analyze
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Re-decode the 10 ibm_yonsei hardware runs of 2026-12-05 with every
# matching checkpoint (needs the GPU for Graph Mamba), keeping the
# per-shot predictions (--save-preds), then rebuild the result tables.
# Usually submitted by scripts/rerun_runpod.sh after the training jobs;
# can be run alone:  sbatch scripts/analyze_hw.sbatch
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-KCS2}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
cd "${SLURM_SUBMIT_DIR:-$PWD}"

echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} env=$CONDA_ENV start=$(date -Is)"

# the 10 non-dry-run jobs (5 surface d3 + 5 heavy-hex), same calibration
# snapshot; job ids as in the report's Reproducibility section
SURFACE_JOBS="dc9e10i47qes73bje830 dc9o4kq47qes73bk0gtg dc9o4r4o36ts73d32380 dc9o51kaia7s73eq9ht0 dc9o57q47qes73bk0hi0"
HHEX_JOBS="dc9e16caia7s73epn3d0 dc9o4o06hquc73a6e2e0 dc9o4ucaia7s73eq9hq0 dc9o54q47qes73bk0hd0 dc9o5asaia7s73eq9ia0"

fail=0
for j in $SURFACE_JOBS; do
  echo "== analyze surface d3 $j  $(date -Is)"
  python hardware/run_hw.py analyze --job-id "$j" --code surface --distance 3 --save-preds || { echo "FAILED $j"; fail=1; }
done
for j in $HHEX_JOBS; do
  echo "== analyze heavyhex 33 $j  $(date -Is)"
  python hardware/run_hw.py analyze --job-id "$j" --code heavyhex --distance 33 --save-preds || { echo "FAILED $j"; fail=1; }
done

echo "== gather / spearman / plot  $(date -Is)"
python analysis/gather_results.py
python analysis/spearman.py
python analysis/plot.py

echo "== paired bootstrap  $(date -Is)"
python analysis/paired_bootstrap.py results/hardware/preds/ibm_yonsei_rotatedSurface_*.npz || fail=1
python analysis/paired_bootstrap.py results/hardware/preds/ibm_yonsei_heavyhex_*.npz || fail=1

echo "== detector statistics  $(date -Is)"
python analysis/detector_stats.py results/hardware/preds/ibm_yonsei_rotatedSurface_*.npz --code surface --distance 3 || fail=1
python analysis/detector_stats.py results/hardware/preds/ibm_yonsei_heavyhex_*.npz --code heavyhex --distance 33 || fail=1

echo "end=$(date -Is) fail=$fail"
exit $fail
