#!/usr/bin/env bash
# Optimizer sweeps for the manuscript phantoms, one sweep per phantom.
#
# For each phantom: noiseless, then noisy (screening seeds), each run as
# coarse grid -> refinement -> boundary extension -> report. Each sweep writes
# out/tables/tuning_<phantom>_<regime>.md and caches runs under
# results/tuning_<phantom>/. Phantoms are never cross-applied: every phantom
# gets its own sweep.
#
#   bash scripts/tune_all.sh                      all four phantoms
#   bash scripts/tune_all.sh breast jaw           a subset, in the order given
#   bash scripts/tune_all.sh victre               VICTRE (3D); needs CUDA ASTRA,
#                                                run on the server only
#
# Environment:
#   PY                  interpreter (default: python)
#   NUMBA_NUM_THREADS   threads for numba and BLAS (default: 8)
#
# Re-running is cheap: finished runs are read from the cache, so an
# interrupted sweep resumes where it stopped.
#
# The noisy sweep is screening (3 seeds); the final step reruns each arm's best
# setting on 20 disjoint seeds (2000-2019).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python}"
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
SCREEN_SEEDS=(1000 1001 1002)

if [ "$#" -gt 0 ]; then
  PHANTOMS=("$@")
else
  PHANTOMS=(breast head shepp_logan jaw)
fi

mkdir -p logs
for ph in "${PHANTOMS[@]}"; do
  echo "== noiseless, $ph"
  "$PY" -u src/tune_breast.py --regime noiseless --phantom "$ph" --extend \
    > "logs/tune_${ph}_noiseless.log" 2>&1
  echo "== noisy, $ph (seeds ${SCREEN_SEEDS[*]})"
  "$PY" -u src/tune_breast.py --regime noisy --phantom "$ph" --extend \
    --seeds "${SCREEN_SEEDS[@]}" > "logs/tune_${ph}_noisy.log" 2>&1
  echo "== final, noisy, $ph (20 seeds, 2000-2019)"
  "$PY" -u src/tune_breast.py --regime noisy --phantom "$ph" --final \
    > "logs/final_${ph}_noisy.log" 2>&1
done
echo "done: ${PHANTOMS[*]}"
