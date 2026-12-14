#!/usr/bin/env bash
# Run every experiment end to end. Designed to be started once inside tmux and
# left alone for hours.
#
#     tmux new -s ct
#     bash scripts/pipeline.sh 2>&1 | tee logs/pipeline_$(date +%Y%m%d_%H%M).log
#     # Ctrl-b d to detach, tmux attach -t ct to come back
#
# Everything runs sequentially, one stage at a time.
#
# Safe to re-run, and that is the intended way to use it. Every solve goes
# through runstore, which keys results on a config hash: unchanged config
# returns the stored arrays instantly, changed methodology gets a new key. An
# interrupted run therefore resumes where it stopped rather than starting
# over, and a run whose 3D stages died at 3am can be restarted in the morning
# without recomputing the 2D night behind it. The 3D figure and sweep stages
# are the exception and do recompute, which is why they are staged last.
#
# Env knobs:
#   STAGES="2d 3d"   which stage groups to run (default: all)
#   SEEDS="1 2 3"    seeds for the multi-seed stability checks
#   REPS=30          Poisson noise realizations for the 2D statistics stage
#   MIN_REPS=20      floor enforced by the audit stage; nothing reported may
#                    rest on fewer realizations than this
#   ITERMAX2D=2000   iteration budget for the 2D statistics stage; also the
#                    budget the tables and the audit are read at
#   ITERMAX3D=2000   iteration budget for the 3D statistics stage
#   REPS3D=10        Poisson noise realizations for the 3D statistics stage
#   PY=python        interpreter
#   THREADS=8        cap on numba/BLAS threads (shared machine)
#   NICE=10          scheduling priority offset
#   SKIP_SLOW=1      skip the 3D seed and sigma_lo sweeps (itermax 300). They
#                    probe step-size sensitivity and are not read by any table.
#   DOWN3D=4         3D downsample factor, checked by the preflight
#   SKIP_GPU_CHECK=1 start even if ASTRA, CUDA or the phantom look unusable

set -uo pipefail            # NOT -e: one failing stage must not kill the night

cd "$(dirname "$0")/.."
PY="${PY:-python}"
# Stage output is piped through tee, which makes stdout a pipe rather than a
# tty; python would then block-buffer and an hour-long stage would look hung.
export PYTHONUNBUFFERED=1
SEEDS="${SEEDS:-1 2 3 4 5}"
REPS="${REPS:-30}"
# 3D realizations are separately tunable: each is a full single+two GPU solve,
# so the 2D count of 30 would be a multi-day stage on its own. It may not go
# below MIN_REPS -- no reported number may rest on fewer realizations than
# that, and the audit stage at the end fails the run if one does.
REPS3D="${REPS3D:-20}"
MIN_REPS="${MIN_REPS:-20}"
# One budget per dimension, set here and threaded through the runs, the tables
# and the audit. Defining it in three places is how a figure ends up captioned
# at one iteration count and computed at another.
ITERMAX2D="${ITERMAX2D:-2000}"
ITERMAX3D="${ITERMAX3D:-2000}"
# The 3D downsample factor. Defined here because the preflight has to check for
# the phantom cache at the same factor the stages will ask for; a check at one
# factor and a run at another is no check at all.
DOWN3D="${DOWN3D:-4}"
# Realizations for the two sweeps that were historically single-realization.
REPS_TOL="${REPS_TOL:-20}"
REPS_BAND="${REPS_BAND:-20}"
STAGES="${STAGES:-diag 2d 3d analysis}"
SKIP_SLOW="${SKIP_SLOW:-0}"
# figs/ and tables/ are gitignored, so a fresh clone has neither.
mkdir -p logs out/figs out/tables results figures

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
declare -a TIMINGS=()        # assigned, not just declared: `declare -a X`
                             # leaves X unset, so ${#X[@]} trips `set -u`

hdr() { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }

# Run a stage, keep going on failure, record how long it took. A stage that dies
# at 3am must not silently look like a stage that was never reached, so failures
# are collected and reported in the summary at the end.
# Each stage also gets its own log. A stage that dies leaves a traceback
# somewhere in a six-figure-second transcript, which is the difference between
# a diagnosable failure and the string "rc=1"; the summary quotes the tail of
# each one so the end of the run explains itself.
slug() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]' | tr -cs '[:alnum:]' '_' | sed 's/^_//; s/_$//'; }

stage() {
    local name="$1"; shift
    hdr "$name"
    echo "\$ $*"
    local t0 t1 rc log
    log="logs/stage_$(slug "$name").log"
    t0=$(date +%s)
    # PIPESTATUS, not $?: $? is tee's exit status, which is 0 even when the
    # stage it is logging has died.
    nice -n "$NICE" "$@" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    t1=$(date +%s)
    if [[ $rc -eq 0 ]]; then
        TIMINGS+=("$(printf '%-42s %6ss  ok' "$name" "$((t1 - t0))")")
    else
        TIMINGS+=("$(printf '%-42s %6ss  FAILED (rc=%s)' "$name" "$((t1 - t0))" "$rc")")
        FAILED+=("$name|$log")
        echo ">>> STAGE FAILED: $name (rc=$rc) -- continuing; log: $log"
    fi
}

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

# --------------------------------------------------------------------------
hdr "environment"
$PY - <<'EOF'
import platform, sys
print("python  ", sys.version.split()[0], "|", platform.platform())
for m in ("numpy", "scipy", "numba", "matplotlib", "astra"):
    try:
        mod = __import__(m)
        print(f"{m:9s}", getattr(mod, "__version__", "?"))
    except Exception as e:
        print(f"{m:9s} MISSING ({type(e).__name__})")
try:
    import astra
    print("astra CUDA:", astra.astra.use_cuda())
except Exception as e:
    print("astra CUDA: unavailable —", e)
EOF
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null \
    || echo "nvidia-smi: not found (3D stages will fail)"
git rev-parse HEAD 2>/dev/null | sed 's/^/commit  /'

# Every 3D stage needs a CUDA-capable ASTRA, and the 3D block runs last.
# Without this gate the run spends the entire 2D night first and only then
# fails every 3D stage in turn, which is exactly how a pipeline reports
# fourteen failures and no reason for any of them. Probe once, up front, and
# refuse to start rather than deliver two thirds of a pipeline.
if has_stage 3d && [[ "${SKIP_GPU_CHECK:-0}" != "1" ]]; then
    if ! $PY - "$DOWN3D" <<'EOF'
import sys
try:
    import astra
except Exception as e:
    sys.exit(f"ASTRA will not import: {type(e).__name__}: {e}")
try:
    usable = astra.astra.use_cuda()
except Exception as e:
    sys.exit(f"ASTRA cannot report CUDA status: {type(e).__name__}: {e}")
if not usable:
    sys.exit("ASTRA imports but reports no usable CUDA device.")

# A GPU is not enough: every 3D stage loads the phantom as its first act, and
# the volume arrives either as a committed downsample cache or as the 601 MB
# .raw that is gitignored and so absent from a fresh checkout. Ask the repo
# itself where it will look, so this check cannot drift from the real one.
sys.path.insert(0, "src")
try:
    from victre3d import cache_path, phantom_files, phantom_id
except Exception as e:
    sys.exit(f"cannot import victre3d: {type(e).__name__}: {e}")
d = int(sys.argv[1])
cache, raw = cache_path(d), phantom_files()[1]
if not cache.exists() and not raw.exists():
    sys.exit(f"phantom {phantom_id()!r} is unavailable at down={d}: neither the "
             f"cache ({cache}) nor the source raw ({raw}) exists.")
EOF
    then
        cat >&2 <<'MSG'

=== refusing to start ===
The 3D stages cannot run in this interpreter, and they are staged last: a run
started now would spend the whole 2D night before failing on every one of them.

Pick one:
  2D work only       STAGES="diag 2d analysis" bash scripts/pipeline.sh
  another python     PY=/path/to/python bash scripts/pipeline.sh
  build the cache    python src/victre3d.py --cache-only --down N   (needs the .raw)
  go anyway          SKIP_GPU_CHECK=1 bash scripts/pipeline.sh

MSG
        exit 1
    fi
fi

# --------------------------------------------------------------------------
# Diagnostics. Cheap, and they gate the interpretation of everything else --
# if the certified step sizes are not trustworthy, no downstream number is.
# --------------------------------------------------------------------------
if has_stage diag; then
    stage "2D operator stability diagnostic" \
        $PY src/stability.py

    # Feeds tab:stability's margin and low-band-share columns. Not derivable
    # from the diagnostic above: that reports one s, this sweeps s.
    stage "2D stability margin vs step scale" \
        $PY src/stability_curve.py

    # Feeds fig:mechanism(b), the gain-vs-band-content panel. A property of
    # the phantoms and geometry alone, so it needs no reconstruction.
    stage "2D band energy per phantom" \
        $PY src/band_energy.py
fi

# --------------------------------------------------------------------------
# 2D. CPU only, no ASTRA, no GPU. This is the headline result: the long-run
# collapse study that turns "lower RMSE at iteration 500" into "same solution
# N times faster". Runs first because it needs nothing from the GPU.
# --------------------------------------------------------------------------
if has_stage 2d; then
    stage "2D convergence, all phantoms (500 iters)" \
        $PY src/convergence2d.py --phantom all

    # THE statistics run: REPS independent Poisson realizations per phantom,
    # paired single-vs-two on each realization, reported as mean difference with
    # a 95% CI plus median/IQR and a Wilcoxon p. i0 defaults to 'auto', scaling
    # with each phantom's peak line integral -- a fixed i0 clamps zero-count
    # rays on the thick phantoms (Defrise needs ~8e6 where Shepp-Logan needs
    # ~1e3) and silently biases those line integrals low.
    stage "2D Poisson noise statistics (${REPS} realizations, all phantoms)" \
        $PY src/noise2d.py --phantom all \
            --reps "$REPS" --iters "$ITERMAX2D" \
            --eps-mode noise_per_band

    # The s=1 control: the same two-channel split with the amplification
    # switched off, on the same noise draws. Without it nothing separates
    # "splitting the fidelity helped" from "amplifying the low-frequency step
    # helped", because the two arms differ in both at once. s is part of the
    # config hash, so these neither overwrite the s=4 runs nor get pooled
    # with them; tables.py intersects the two sets on the noise seed.
    stage "2D Poisson noise, s=1 control (${REPS} realizations, all phantoms)" \
        $PY src/noise2d.py --phantom all \
            --reps "$REPS" --iters "$ITERMAX2D" --s 1 \
            --eps-mode noise_per_band
fi

# --------------------------------------------------------------------------
# 3D. Requires ASTRA + CUDA. Staged last: it is the part that is NOT yet
# resumable, so if the night runs short the cheap resumable work is already done.
# --------------------------------------------------------------------------
if has_stage 3d; then
    # THE 3D statistics run. Until now every 3D number in the paper came from a
    # single realization, and the 3D seed sweep below measures step-size jitter,
    # NOT measurement noise -- the same distinction the 2D stages draw. This is
    # the 3D counterpart of the 2D Poisson stage: solver seed fixed, only the
    # noise seed varying, arms paired within each realization. It runs first in
    # the 3D block because it is the only 3D stage on runstore and so the only
    # one that resumes rather than restarting if the night runs short.
    # itermax is the published budget, and the per-band tolerance mode is the
    # one every reported 3D number uses. A longer run reproduces a shorter one
    # exactly -- PDHG's trajectory does not depend on where it is stopped --
    # so the budget here sets the ceiling, and anything shorter can still be
    # read off the stored trace afterwards.
    stage "3D VICTRE Poisson noise statistics (${REPS3D} realizations)" \
        $PY src/noise3d.py --down "$DOWN3D" \
            --reps "$REPS3D" --itermax "$ITERMAX3D" \
            --eps-mode noise_per_band

    # The 3D counterpart of the 2D s=1 control above. This is the expensive
    # one -- a second full set of REPS3D paired GPU solves -- so it runs
    # immediately after the s=4 statistics, while the night is still young
    # and before the stages that do not resume.
    stage "3D VICTRE Poisson noise, s=1 control (${REPS3D} realizations)" \
        $PY src/noise3d.py --down "$DOWN3D" \
            --reps "$REPS3D" --itermax "$ITERMAX3D" --s 1 \
            --eps-mode noise_per_band

    # Noiseless 3D, so the noiseless table has a 3D row instead of being 2D
    # only. Exact data makes the solve deterministic: there is no realization
    # to average and --reps does not apply, so this is one solve per step
    # scale, not REPS3D of them. Stored under the 3d_convergence experiment,
    # away from the noise statistics.
    for slo in 1 4; do
        stage "3D VICTRE noiseless, s=$slo" \
            $PY src/noise3d.py --noiseless --s "$slo" \
                --down "$DOWN3D" --itermax "$ITERMAX3D"
    done

    # fig:dbt. Writes its slices to results/figures3d/ so the figure can be
    # restyled later on a machine with no GPU.
    stage "3D DBT reconstruction panel" \
        $PY src/figures3d.py --down "$DOWN3D" --itermax "$ITERMAX3D" \
            --eps-mode noise_per_band

    stage "3D VICTRE (500 iters)" \
        $PY src/victre3d.py --down "$DOWN3D" --itermax 500


    if [[ "$SKIP_SLOW" != "1" ]]; then
        # Multi-seed VICTRE. Same caveat as the 2D seed sweep: this probes
        # step-size sensitivity, not noise statistics. --tag keeps the runs
        # from overwriting each other's figures and tables.
        for s in $SEEDS; do
            stage "3D VICTRE seed $s (stability check)" \
                $PY src/victre3d.py --down "$DOWN3D" --itermax 300 \
                    --seed "$s" --tag "seed$s"
        done

        # s-sweep: without s=1 there is no control separating "the split
        # helped" from "the amplification helped", and without s=8 nothing
        # shows what happens past the certified bound. The 2D story has all
        # three; 3D has only ever run s=4.
        for slo in 1 4 8; do
            stage "3D VICTRE sigma_lo scale s=$slo" \
                $PY src/victre3d.py --down "$DOWN3D" --itermax 300 \
                    --slo "$slo" --tag "s$slo"
        done
    fi
fi

# --------------------------------------------------------------------------
# Analysis. Cheap, CPU-only, and dependent on the stages above, so it runs
# last and can be re-run on its own with STAGES=analysis after a pull.
# --------------------------------------------------------------------------
if has_stage analysis; then
    stage "2D tolerance sweep (${REPS_TOL} realizations)" \
        $PY src/tolerance.py --phantom breast \
            --reps "$REPS_TOL"

    stage "2D band-resolved error (${REPS_BAND} realizations)" \
        $PY src/bands.py --phantom breast \
            --reps "$REPS_BAND"

    stage "paper figures" \
        $PY src/figures.py

    # fig:gallery and fig:ladder. Reconstructions are read from the noise
    # store, so this is a redraw at the published budget, not a new solve.
    stage "reconstruction galleries" \
        $PY src/galleries.py --itermax "$ITERMAX2D" --eps-mode noise_per_band

    stage "experiment tables" \
        $PY src/tables.py \
            --itermax-2d "$ITERMAX2D" --itermax-3d "$ITERMAX3D"

    # Last, and allowed to fail the run: this is the check that no reported
    # number rests on too few realizations. A pipeline that produced the
    # tables but cannot pass this has not finished its job.
    stage "realization-count audit" \
        $PY src/audit.py --min-reps "$MIN_REPS" \
            --itermax-2d "$ITERMAX2D" --itermax-3d "$ITERMAX3D"
fi

# --------------------------------------------------------------------------
hdr "summary"
# Guarded: expanding an empty array under `set -u` errors on bash < 4.4.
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
    echo "Re-running is cheap for the 2D stages: runstore returns completed"
    echo "runs instantly, so only the failed work recomputes."
    exit 1
fi
echo "all stages completed"
echo "figures  -> out/figs/                (regenerable, gitignored)"
echo "tables   -> out/tables/tex/           (LaTeX fragments, gitignored)"
echo "raw      -> results/                  (runstore, gitignored)"
