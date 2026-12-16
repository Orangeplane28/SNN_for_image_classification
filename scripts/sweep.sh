#!/usr/bin/env bash
# The main experiment: vary the number of simulation time steps T and keep
# everything else at configs/mnist.yaml. Two reference rows sit beside the sweep:
# the ReLU network with the same layers, and rate encoding at T=25 (the same
# network fed Bernoulli spike trains instead of constant pixel currents).
#
# Usage: bash scripts/sweep.sh [parallel_jobs]
set -euo pipefail
JOBS="${1:-4}"
OUT=runs/sweep
SEEDS="0 1 2"

VARIANTS=(
  "num_steps=50"
  "num_steps=25"
  "num_steps=10"
  "num_steps=5"
  "encoding=rate"
  "model=ann"
)

# Longest runs first so the parallel jobs finish at about the same time.
for override in "${VARIANTS[@]}"; do
  for seed in $SEEDS; do
    echo "python -m snn.train --config configs/mnist.yaml --seed $seed --set $override --out $OUT"
  done
done | xargs -P "$JOBS" -I{} sh -c "{} > /dev/null"
