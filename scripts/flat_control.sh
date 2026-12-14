#!/usr/bin/env bash
# The flat-tolerance control: the two-channel split held to the SINGLE-CHANNEL
# radius on both bands instead of each band's own.
#
# Why this run exists. The s=1 control already separates the split from the
# step amplification, and under noise it attributes almost the whole gain to
# the split. But "the split" there still bundles two things: the two-channel
# decomposition, and the per-band tolerance rule that sizes each band's
# residual ball to the noise that band sees. This arm unbundles them. It keeps
# the split, the filters, the steps, the relaxation and the budget identical,
# and changes only the tolerances: eps_hi = eps_lo = eps_single. Ramp-filtered
# noise is ~99.5% high-band, so the single-channel radius is ~20x the low
# band's own noise in 2D (~80x in 3D) and the low constraint is effectively
# inactive. Whatever the split is worth WITHOUT the per-band rule, it is worth
# here.
#
#     tmux new -s flat
#     bash scripts/flat_control.sh 2>&1 | tee logs/flat_$(date +%Y%m%d_%H%M).log
#     # Ctrl-b d to detach, tmux attach -t flat to come back
#
# Stages run sequentially, in priority order, and every solve goes through the
# runstore. That means this is safe to interrupt and safe to re-run: killing it
# after any stage keeps that stage's work, and restarting skips what is done.
# The single-channel arm is recomputed in each stage and MUST reproduce the
# per-band runs bit for bit, since eps_single is the same under both rules --
# that is the built-in check that this arm changed only what it claims to.
#
# Env knobs:
#   PY=python        interpreter
#   THREADS=8        cap on numba/BLAS threads (shared machine)
#   NICE=10          scheduling priority offset
#   REPS=30          2D realizations (must match the per-band runs to pair)
#   REPS3D=20        3D realizations
#   ITERMAX=2000     budget, both dimensions
#   RUN2=1           also run the optional s=4 flat arms
#   BANDS_HERO=1     also run the band-resolved breast arm at the published s=4

set -uo pipefail            # NOT -e: one failing stage must not kill the night

cd "$(dirname "$0")/.."
PY="${PY:-python}"
REPS="${REPS:-30}"
REPS3D="${REPS3D:-20}"
ITERMAX="${ITERMAX:-2000}"
RUN2="${RUN2:-1}"
BANDS_HERO="${BANDS_HERO:-0}"
export PYTHONUNBUFFERED=1   # stage output is tee'd, so stdout is a pipe

mkdir -p logs out/figs out/tables results

# Compute courtesy. This is a shared workstation, and left alone numba spreads
# over every core: the 2D stages measured 2302% CPU on a 24-core box, which is
# full saturation and makes the machine unpleasant for anyone else on it.
# THREADS caps the thread pools and NICE deprioritizes the whole job, so other
# users' work preempts ours rather than queueing behind it. Lower is politer
# and slower; the 3D stages are GPU-bound and barely notice. These must be
# exported BEFORE python starts -- numba reads NUMBA_NUM_THREADS at import and
# ignores it afterwards.
THREADS="${THREADS:-8}"
NICE="${NICE:-10}"
export NUMBA_NUM_THREADS="$THREADS"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
START=$(date +%s)
FAILED=()
declare -a TIMINGS=()

hdr() { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }
slug() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -cs '[:alnum:]' '_' \
         | sed 's/^_//; s/_$//'; }

stage() {
    local name="$1"; shift
    hdr "$name"
    echo "\$ $*"
    local t0 t1 rc log
    log="logs/flat_$(slug "$name").log"
    t0=$(date +%s)
    # PIPESTATUS, not $?: $? is tee's status, 0 even when the stage has died.
    nice -n "$NICE" "$@" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    t1=$(date +%s)
    if [[ $rc -eq 0 ]]; then
        TIMINGS+=("$(printf '%-52s %7ss  ok' "$name" "$((t1 - t0))")")
    else
        TIMINGS+=("$(printf '%-52s %7ss  FAILED (rc=%s)' "$name" "$((t1 - t0))" "$rc")")
        FAILED+=("$name|$log")
        echo ">>> STAGE FAILED: $name (rc=$rc) -- continuing; log: $log"
    fi
}

# --------------------------------------------------------------------------
hdr "environment"
$PY - <<'EOF'
import platform, sys
print("python  ", sys.version.split()[0], "|", platform.platform())
for m in ("numpy", "scipy", "numba", "astra"):
    try:
        print(f"{m:9s}", getattr(__import__(m), "__version__", "?"))
    except Exception as e:
        print(f"{m:9s} MISSING ({type(e).__name__})")
try:
    import astra
    print("astra CUDA:", astra.astra.use_cuda())
except Exception as e:
    print("astra CUDA: unavailable --", e)
EOF
git rev-parse HEAD 2>/dev/null | sed 's/^/commit  /'
git status --porcelain 2>/dev/null | sed 's/^/dirty   /'

# --------------------------------------------------------------------------
# Run 1, required. 2D first: it is the arm the decision rests on, and it needs
# no GPU, so it cannot be blocked by another user's job.
# --------------------------------------------------------------------------
stage "2D flat tolerance, s=1 (${REPS} realizations, all phantoms)" \
    $PY src/noise2d.py --phantom all \
        --reps "$REPS" --iters "$ITERMAX" --s 1 \
        --eps-mode noise_flat

# Band-resolved breast, at the budget the report asks for. Two arms at matched
# s=1 so the only difference between them is the tolerance rule; the published
# fig:bandresolved is per-band s=4 at 500 and is left alone.
stage "2D band-resolved breast, flat s=1 @${ITERMAX}" \
    $PY src/bands.py --phantom breast --reps 20 \
        --iters "$ITERMAX" --s 1 --eps-mode noise_flat

stage "2D band-resolved breast, per-band s=1 @${ITERMAX}" \
    $PY src/bands.py --phantom breast --reps 20 \
        --iters "$ITERMAX" --s 1 --eps-mode noise_per_band

# 3D last within Run 1: it is the expensive stage and the one that depends on a
# GPU that other users share.
stage "3D VICTRE flat tolerance, s=1 (${REPS3D} realizations)" \
    $PY src/noise3d.py --down 4 \
        --reps "$REPS3D" --itermax "$ITERMAX" --s 1 \
        --eps-mode noise_flat

# --------------------------------------------------------------------------
# Run 2, optional: the same flat arm with the amplification switched back on.
# Answers whether the step-up buys anything when the low band is not actually
# constrained.
# --------------------------------------------------------------------------
if [[ "$RUN2" == "1" ]]; then
    stage "2D flat tolerance, s=4 (${REPS} realizations, all phantoms)" \
        $PY src/noise2d.py --phantom all \
            --reps "$REPS" --iters "$ITERMAX" --s 4 \
            --eps-mode noise_flat

    stage "3D VICTRE flat tolerance, s=4 (${REPS3D} realizations)" \
        $PY src/noise3d.py --down 4 \
            --reps "$REPS3D" --itermax "$ITERMAX" --s 4 \
            --eps-mode noise_flat
fi

if [[ "$BANDS_HERO" == "1" ]]; then
    stage "2D band-resolved breast, per-band s=4 @${ITERMAX}" \
        $PY src/bands.py --phantom breast --reps 20 \
            --iters "$ITERMAX" --s 4 --eps-mode noise_per_band
fi

# --------------------------------------------------------------------------
hdr "summary"
((${#TIMINGS[@]})) && printf '%s\n' "${TIMINGS[@]}"
printf '\ntotal wall-clock: %s s\n' "$(( $(date +%s) - START ))"
if ((${#FAILED[@]})); then
    printf '\n\033[1;31m%s stage(s) FAILED:\033[0m\n' "${#FAILED[@]}"
    for entry in "${FAILED[@]}"; do
        printf '  - %s\n' "${entry%%|*}"
        f="${entry#*|}"
        [[ -s "$f" ]] && sed -e 's/^/      /' <(tail -n 6 "$f")
    done
    echo
    echo "Re-running is cheap: completed realizations return from the runstore,"
    echo "so only the failed work recomputes."
    exit 1
fi
echo "all stages completed"
echo "raw -> results/2d_noise_stats, results/3d_noise_stats, results/2d_band_resolved"
