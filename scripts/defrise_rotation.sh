#!/usr/bin/env bash
# The orientation study: Defrise with its plates turned into the missing wedge.
#
# Why this run exists. The 50-degree arc sits on the +x axis, so the scan
# measures the direction across the arc well and leaves the Fourier wedge
# around k_x unmeasured -- applying X^T X to a point source spreads it over 5
# pixels along array axis 0 and 1 pixel along axis 1. The Defrise phantom the
# paper reports has its plates stacked along axis 1, the measured direction,
# which is the FAVOURABLE orientation, and it is also the phantom with the
# largest reported gain (+70.2% at iteration 2000). Rotating it 90 degrees
# stacks the plates along axis 0 instead: the textbook hard case for
# limited-angle data, where the plate edges are exactly the structure the
# missing wedge removes. Nothing else changes -- same array, same geometry,
# same filters, same step rule, same tolerance rule, same budget.
#
# What the answer looks like either way. If the two-channel gain survives, it
# is not an artefact of having picked the orientation that suits the method.
# If it collapses, that is a real limit worth stating, and the band-energy row
# in the report is the first place to look for why.
#
#     tmux new -s rot
#     bash scripts/defrise_rotation.sh 2>&1 | tee logs/rot_$(date +%Y%m%d_%H%M).log
#     # Ctrl-b d to detach, tmux attach -t rot to come back
#
# Stages run sequentially, cheapest first, and every solve goes through the
# runstore. That makes this safe to interrupt and safe to re-run: killing it
# after any stage keeps that stage's work, and restarting skips what is done.
# The `defrise` arm of every comparison is already in the store from the paper
# runs and will come back as a cache hit, so this script's cost is the rotated
# phantom alone.
#
# Expect roughly 2.5-3 hours on a machine that does a 500-iteration 2D
# realization in ~37 s: the two noisy stages are 30 realizations x 2000
# iterations x two arms each, and they dominate. The noiseless stage is about
# two minutes. Nothing here needs a GPU.
#
# Env knobs:
#   PY=python        interpreter
#   THREADS=8        cap on numba/BLAS threads (shared machine)
#   NICE=10          scheduling priority offset
#   REPS=30          noise realizations (30 matches the published 2D runs)
#   ITERMAX=2000     noisy budget, as in tab:noise
#   CTRL=1           also run the s=1 control, so the report can separate the
#                    split from the step amplification as the paper's tables do
#   GALLERY=1        also render the side-by-side reconstruction panels
#   MATCHED_I0=      optional second noisy arm at a pinned i0; see below

set -uo pipefail            # NOT -e: one failing stage must not kill the night

cd "$(dirname "$0")/.."
PY="${PY:-python}"
REPS="${REPS:-30}"
ITERMAX="${ITERMAX:-2000}"
CTRL="${CTRL:-1}"
GALLERY="${GALLERY:-1}"
MATCHED_I0="${MATCHED_I0:-}"
BASE=defrise
ROT=defrise_rot90
EPS_MODE=noise_per_band
export PYTHONUNBUFFERED=1   # stage output is tee'd, so stdout is a pipe

mkdir -p logs out/figs out/tables results

# Compute courtesy. Left alone numba spreads over every core, which makes a
# shared workstation unpleasant for everyone else on it. THREADS caps the
# thread pools and NICE deprioritizes the job so other users' work preempts
# ours. These must be exported BEFORE python starts -- numba reads
# NUMBA_NUM_THREADS at import and ignores it afterwards.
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
    log="logs/rot_$(slug "$name").log"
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
for m in ("numpy", "scipy", "numba"):
    try:
        print(f"{m:9s}", getattr(__import__(m), "__version__", "?"))
    except Exception as e:
        print(f"{m:9s} MISSING ({type(e).__name__})")
EOF
git rev-parse HEAD 2>/dev/null | sed 's/^/commit  /'
git status --porcelain 2>/dev/null | sed 's/^/dirty   /'

# --------------------------------------------------------------------------
# Free stages first. If the rotation is wrong, it is wrong here, in seconds,
# rather than three hours into the noisy runs.
# --------------------------------------------------------------------------
stage "phantom preview, both orientations" \
    $PY src/phantoms2d.py --names "$BASE" "$ROT"

# The low channel's share of each orientation's projection energy. This is
# geometry and phantom only -- no reconstruction -- and it is the quantity
# that should predict whether the method can help at all, so it is worth
# having before the reconstructions rather than after.
stage "projection-domain band energy, both orientations" \
    $PY src/band_energy.py --phantom "$BASE"

stage "projection-domain band energy, rotated" \
    $PY src/band_energy.py --phantom "$ROT"

# --------------------------------------------------------------------------
# Noiseless. Cheap (three step scales at 500 iterations, deterministic, no
# realizations to average) and it is the regime where the paper attributes the
# whole gain to the step amplification, so it is the sharper test of whether
# orientation changes the mechanism.
# --------------------------------------------------------------------------
stage "noiseless convergence, rotated (s=1,4,8 @500)" \
    $PY src/convergence2d.py --phantom "$ROT"

# --------------------------------------------------------------------------
# Noisy. The published configuration, changed in the phantom and nothing else:
# per-band tolerances, 30 realizations, 2000 iterations, s=4.
#
# i0 is left on auto. noise2d.auto_i0 fixes the photon budget on the
# least-transmitted ray, and turning the phantom turns its long axis out of
# the beam, so the peak line integral falls from 12.0 to 4.1 and i0 falls with
# it, 8.0e6 -> 3.1e3. That is the matched comparison in the sense the paper
# already uses -- every phantom is studied at its own dose, and 3.1e3 sits
# inside the range the reported five already span (2.7e3 to 8.0e6). It does
# mean absolute RMSE is not comparable between the two orientations; only the
# single-vs-two reduction within an orientation is, and the report says so.
# --------------------------------------------------------------------------
stage "noisy, rotated, s=4 (${REPS} realizations @${ITERMAX})" \
    $PY src/noise2d.py --phantom "$ROT" \
        --reps "$REPS" --iters "$ITERMAX" --s 4 --eps-mode "$EPS_MODE"

if [[ "$CTRL" == "1" ]]; then
    # The s=1 control, the same split with no amplification. Without it the
    # report can say whether the method still wins in this orientation but not
    # which of its two ingredients is doing the work, which is the question
    # the paper's own tables are organized around.
    stage "noisy, rotated, s=1 control (${REPS} realizations @${ITERMAX})" \
        $PY src/noise2d.py --phantom "$ROT" \
            --reps "$REPS" --iters "$ITERMAX" --s 1 --eps-mode "$EPS_MODE"
fi

# Optional, off by default. Pins the rotated phantom's i0 instead of letting
# auto_i0 choose, which removes dose from the comparison at the cost of
# changing the operating point: at the unrotated phantom's i0=7.96e6 the
# rotated phantom is a LOWER-noise problem than any reported row, because its
# shorter path through the object transmits more photons. Useful only as a
# robustness check on the auto result, never as the headline.
#   MATCHED_I0=7.96e6 bash scripts/defrise_rotation.sh
if [[ -n "$MATCHED_I0" ]]; then
    stage "noisy, rotated, s=4 at pinned i0=${MATCHED_I0}" \
        $PY src/noise2d.py --phantom "$ROT" \
            --reps "$REPS" --iters "$ITERMAX" --s 4 \
            --eps-mode "$EPS_MODE" --i0 "$MATCHED_I0"
fi

# --------------------------------------------------------------------------
# Pictures. The RMSE table says whether the method still wins; these say what
# the win looks like, which for a plate phantom in the missing wedge is the
# part worth seeing. The `defrise` halves come from the store as cache hits.
# Filenames carry the phantom set, so none of these can land on the figures
# the manuscript includes.
# --------------------------------------------------------------------------
if [[ "$GALLERY" == "1" ]]; then
    stage "gallery, both orientations, noisy @${ITERMAX}" \
        $PY src/galleries.py --phantoms "$BASE" "$ROT" \
            --itermax "$ITERMAX" --eps-mode "$EPS_MODE" --ladder "$ROT"

    stage "gallery, both orientations, noiseless @500" \
        $PY src/galleries.py --phantoms "$BASE" "$ROT" \
            --itermax 500 --noiseless --ladder "$ROT"
fi

# --------------------------------------------------------------------------
# The report. Reads the store; solves nothing. Safe to re-run at any point,
# including before the runs finish -- missing rows are listed as missing with
# the command that would fill them.
# --------------------------------------------------------------------------
stage "orientation report" \
    $PY src/rotation_report.py --base "$BASE" --rotated "$ROT" \
        --itermax "$ITERMAX" --eps-mode "$EPS_MODE"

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
echo "report -> out/tables/rotation_${BASE}_vs_${ROT}.md"
echo "figures -> out/figs/gallery_${BASE}+${ROT}_*.png,"
echo "           out/figs/phantoms_2d_preview_${BASE}+${ROT}.png"
echo "raw     -> results/2d_noise_stats, results/2d_convergence"
