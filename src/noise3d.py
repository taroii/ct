"""3D DBT VICTRE: paired single-vs-two statistics over Poisson realizations.

The 3D story has never had error bars. Every 3D result in the paper is a single
realization, and the 3D seed sweep varies only the power-iteration start vector,
so it measures step-size sensitivity, not measurement noise -- exactly the
distinction run_2d_noise_stats draws, and for the same reason. This is the 3D
counterpart: the solver seed is held fixed and only the noise seed varies, so
the reported spread is measurement noise.

recon3d already carries the whole noise model (poisson_sinogram, calibrate_eps,
and a noise_seed deliberately independent of seed); it was simply never exposed
by a runner. Nothing new is being modelled here -- this drives what is already
there over `--reps` realizations and pairs the arms within each one.

Both arms reconstruct the SAME realization, so the per-realization difference
removes variation the two arms share and the comparison is paired. Full
per-iteration RMSE traces are stored for both arms, so stability_metrics.py can
be pointed at this store later without recomputing anything.

Unlike the other 3D runners this one goes through runstore, so an interrupted
run resumes instead of starting over. That matters more here than anywhere else
in the pipeline: this is the longest single stage in the suite.

    python src/noise3d.py --reps 10 --itermax 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

import recon3d                                        # noqa: E402
from victre3d import load_phantom, VICTRE_GEOM   # noqa: E402
from store import RunStore                         # noqa: E402
from stats import paired_stats               # noqa: E402

from paths import FIG, TAB                                 # noqa: E402

SOLVER_SEED = 42          # fixed on purpose: only the noise realization varies
HERO_S = 6.1044   # S*, the certified low-band scale (see stability.py)
# Table rows only -- not part of the run key, so extending this changes no
# result. 600 is kept so a longer run's table still reports, directly and
# without truncation arithmetic, the budget the published 3D row uses.
CHECKPOINTS = [10, 50, 100, 200, 300, 500, 600, 1000, 1500]
# Per-band calibration constants; hashed into the run key so a change to either
# produces new results rather than silently reusing the old ones.
EPS_CAL_DRAWS = 20
EPS_CAL_K = 4.0


def auto_i0(phantom, dx_cm, margin=50.0):
    """Pick i0 so even the most attenuated ray still collects photons.

    Same reasoning as the 2D auto_i0: counts are Poisson(i0 * exp(-p)), and
    where i0*exp(-p) falls below ~1 the draw returns zeros that must be clamped
    before the log, biasing those line integrals low. That is silent data
    corruption, not a noise model.

    p_max is estimated from axis-aligned column sums through the volume -- a
    proxy for the true cone-beam maximum, which is why `margin` is generous.
    """
    pmax = float(np.asarray(phantom).sum(axis=0).max()) * dx_cm
    return float(margin * np.exp(pmax))


def compute(cfg):
    phantom, dx_cm = load_phantom(cfg["down"])
    rc = dict(recon3d.DEFAULTS)
    rc.update(itermax=cfg["itermax"], sigma_lo_scale=cfg["s"],
              rho=cfg.get("rho", rc["rho"]),
              stepbalance=cfg.get("stepbalance", rc["stepbalance"]),
              seed=cfg["solver_seed"], noise_seed=cfg["noise_seed"],
              i0=cfg["i0"], eps_mode=cfg["eps_mode"],
              eps_factor=cfg["eps_factor"], npower=cfg["npower"],
              eps_cal_draws=cfg.get("eps_cal_draws", EPS_CAL_DRAWS),
              eps_cal_k=cfg.get("eps_cal_k", EPS_CAL_K))
    # Same geometry as run_3d_victre, passed as a copy: reconstruct() pops
    # "orbit" from the dict it receives.
    res = recon3d.reconstruct(phantom, dx_cm, cfg=rc, geom=dict(VICTRE_GEOM))
    noise = res.get("noise", {})
    return {
        "ierrs_single": np.asarray(res["single"]["ierrs"], dtype=np.float64),
        "ierrs_two": np.asarray(res["two"]["ierrs"], dtype=np.float64),
        "eps_used": np.float64(noise.get("eps", rc["eps"])),
        "eps_hi_used": np.float64(noise.get("eps_hi", np.nan)),
        "eps_lo_used": np.float64(noise.get("eps_lo", np.nan)),
        "zero_frac": np.float64(noise.get("zero_count_frac", 0.0)),
    }


def run(reps, i0, itermax, down, npower, force, eps_mode="noise",
        s=HERO_S, noiseless=False):
    """Paired single/two-channel 3D solves, one per noise realization.

    `noiseless` runs the same solver on exact data (i0=0 disables the Poisson
    draw in recon3d), which makes the result deterministic: there is one
    realization, not `reps` of them, and it lands in its own experiment so a
    noiseless trace can never be pooled into a noise statistic. The fixed
    tolerance it falls back on -- eps=0.001 with eps_lo_ratio=1.25, from
    recon3d.DEFAULTS -- is the same convention the 2D noiseless runs use, so
    the 3D row of the noiseless table is comparable to the 2D rows above it.
    """
    store = RunStore("3d_convergence" if noiseless else "3d_noise_stats")
    out, failed = [], []
    for k in range(1 if noiseless else reps):
        cfg = dict(phantom="victre", down=down, s=s, itermax=itermax,
                   solver_seed=SOLVER_SEED,      # fixed on purpose
                   noise_seed=None if noiseless else 1000 + k,
                   # eps_mode is part of the key, so per-band runs are stored
                   # alongside the originals instead of replacing them.
                   i0=0.0 if noiseless else i0,
                   eps_mode="fixed" if noiseless else eps_mode,
                   eps_factor=1.1, npower=npower,
                   eps_cal_draws=EPS_CAL_DRAWS, eps_cal_k=EPS_CAL_K,
                   # the full geometry, not a label, so a geometry change
                   # re-keys the store instead of returning stale results
                   geom=dict(VICTRE_GEOM), solver="recon3d.py")
        # A realization that dies must not take the rest of the night with
        # it. ASTRA's backprojection allocates against whatever GPU memory is
        # free at the moment of the call, so a process arriving mid-run can
        # fail one sub-block ("Error performing sub-BP") after hundreds of
        # identical calls have succeeded. That is a transient condition, not
        # a bad configuration: the realization is worth retrying later, and
        # the nineteen after it are worth attempting now.
        try:
            label = (f"victre_noiseless_s{s:g}" if noiseless
                     else f"victre_i0{i0:.0e}_rep{k}")
            out.append(store.load_or_run(cfg, compute, force=force,
                                         label=label))
        except Exception as e:                      # noqa: BLE001
            failed.append((1000 + k, type(e).__name__, str(e).strip()[:160]))
            print(f"\n*** realization {k} (seed {1000 + k}) FAILED: "
                  f"{type(e).__name__}: {str(e).strip()[:160]}")
            print(f"*** continuing with the remaining "
                  f"{reps - k - 1} realization(s); rerun the same command "
                  f"afterwards to fill this one in from the store.\n")
    if failed:
        print(f"\n{len(failed)} of {reps} realization(s) failed:")
        for seed, kind, msg in failed:
            print(f"  seed {seed}: {kind}: {msg}")
        print("Stored realizations are reusable, so rerunning this exact "
              "command recomputes only what is missing.")
    return out


def _suffix(eps_mode):
    """Per-band outputs get their own filenames: otherwise a per-band run
    overwrites the table and figure of the original run."""
    return "" if eps_mode == "noise" else f"_{eps_mode}"


def _stag(s):
    """Keep the published step scale's filenames stable and give every control
    its own. The step scale was missing from these names, so the s=1 control
    silently overwrote the s=6.1044 table and figure it was meant to be compared
    against -- at the end of a run measured in hours."""
    return "" if float(s) == HERO_S else f"_s{float(s):g}"


def _itertag(itermax):
    """Keep the default budget's filenames stable, and give any other budget
    its own. A longer rerun otherwise overwrites, at the very end of a job
    measured in hours, the table the current results rest on."""
    return "" if itermax == 600 else f"_it{itermax}"


def write_table(runs, i0, itermax, down, eps_mode="noise", s=HERO_S):
    cps = [c for c in CHECKPOINTS if c <= itermax]
    if itermax not in cps:
        cps.append(itermax)
    eps_used = np.array([float(r["eps_used"]) for r in runs])
    zf = np.array([float(r["zero_frac"]) for r in runs])
    n = len(runs)

    L = [f"# 3D DBT VICTRE: Poisson-noise statistics "
         f"(i0={i0:.6g}, {n} realizations, s={HERO_S:g}, down={down})\n",
         "Paired: both arms reconstruct the same realization, so the difference "
         "removes shared realization-to-realization variation. The solver seed "
         f"is fixed at {SOLVER_SEED} across all realizations and only the noise "
         "seed varies, so the spread below is measurement noise and NOT the "
         "step-size jitter that the 3D seed sweep measures. The two are "
         "different quantities and must not be reported interchangeably.\n",
         (f"eps calibrated to the noise from an independent draw: "
          f"{eps_used.mean():.4g} +/- {eps_used.std():.2g}. "
          if eps_mode == "noise" else
          f"Per-band tolerances, each sized by the noise its own band sees "
          f"({EPS_CAL_DRAWS} independent calibration draws, margin "
          f"mean + {EPS_CAL_K}*sd): single {eps_used.mean():.4g}, "
          f"hi {np.nanmean([float(r['eps_hi_used']) for r in runs]):.4g}, "
          f"lo {np.nanmean([float(r['eps_lo_used']) for r in runs]):.4g}. ")
         + f"Zero-count rays: {zf.max():.2e} worst case.\n",
         "Positive difference = two-channel has LOWER RMSE.\n",
         "| iter | single RMSE | two RMSE | mean diff | 95% CI | median [IQR] "
         "| win rate | Wilcoxon p |",
         "|---|---|---|---|---|---|---|---|"]
    for it in cps:
        st = paired_stats(runs, it)
        L.append(
            f"| {it} | {st['single']:.5f} | {st['two']:.5f} | "
            f"{st['mean']:+.5f} ({st['rel']:+.1f}%) | "
            f"[{st['lo']:+.5f}, {st['hi']:+.5f}] | "
            f"{st['median']:+.5f} [{st['q1']:+.5f}, {st['q3']:+.5f}] | "
            f"{st['win']:.0%} | {st['p']:.2g} |")
    L += ["", "A 95% CI that excludes zero means the difference at that "
              "iteration is resolved by this many realizations; one that "
              "straddles zero means it is not, regardless of the point "
              "estimate's sign.",
          "", f"With n = {n} paired samples the smallest attainable two-sided "
              f"Wilcoxon p is {2.0 / 2.0 ** n:.1e}; a p at that floor means "
              f"only that every pair had the same sign and carries no "
              f"information beyond the win rate. GPU time caps n here well "
              f"below the 2D runs, so the interval is what to read."]
    p = TAB / f"noise_stats_3d_victre{_suffix(eps_mode)}{_stag(s)}{_itertag(itermax)}.md"
    p.write_text("\n".join(L) + "\n")
    print(f"  saved {p}")


def fig_bands(runs, i0, eps_mode="noise", itermax=600, s=HERO_S):
    S = np.vstack([r["ierrs_single"] for r in runs])
    T = np.vstack([r["ierrs_two"] for r in runs])
    it = np.arange(1, S.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for M, c, lab in ((S, "k", "single-channel"),
                      (T, "#1f77b4", f"two-channel s={HERO_S:g}")):
        ax.semilogy(it, np.median(M, axis=0), "-", color=c, lw=1.8,
                    label=f"{lab} (median)")
        # Interquartile band, not mean +/- sd: RMSE trajectories are skewed and
        # a couple of bad realizations would drag a symmetric band off the data.
        ax.fill_between(it, np.percentile(M, 25, axis=0),
                        np.percentile(M, 75, axis=0), color=c, alpha=0.2)
    ax.set_xlabel("iteration"); ax.set_ylabel("image RMSE")
    ax.set_xscale("log"); ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title(f"3D VICTRE: median and IQR over {len(runs)} noise "
                 f"realizations", fontsize=10)
    fig.tight_layout()
    p = FIG / f"noise_stats_3d_victre{_suffix(eps_mode)}{_stag(s)}{_itertag(itermax)}.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"  saved {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=20,
                    help="Poisson realizations (default 10). Each is a full "
                         "single+two 3D solve, so this is the GPU cost driver.")
    ap.add_argument("--itermax", type=int, default=300)
    ap.add_argument("--down", type=int, default=4)
    # 200 matches run_3d_victre, so these statistics describe the same solver
    # the single-realization VICTRE results came from.
    ap.add_argument("--npower", type=int, default=200)
    ap.add_argument("--i0", default="auto",
                    help="'auto' scales with the phantom's peak line integral")
    ap.add_argument("--force", action="store_true",
                    help="recompute even when runstore already has the result")
    ap.add_argument("--s", type=float, default=HERO_S,
                    help=f"low-frequency dual step scale (default {HERO_S:g}). "
                         "s=1 is the matched split with no amplification, "
                         "which is the control for the amplification itself.")
    ap.add_argument("--noiseless", action="store_true",
                    help="exact data: one deterministic realization, stored "
                         "under the 3d_convergence experiment. Ignores --reps "
                         "and --i0.")
    ap.add_argument("--eps-mode", default="noise",
                    choices=["noise", "noise_per_band", "noise_flat"],
                    help="'noise': one tolerance from the single-channel noise, "
                         "reused as eps_hi=1.0x, eps_lo=1.25x (the original). "
                         "'noise_per_band': each band's tolerance sized by the "
                         "noise that band sees. "
                         "'noise_flat': the split with BOTH bands held to the "
                         "single-channel radius -- the control that separates "
                         "the per-band rule from the split itself.")
    args = ap.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    phantom, dx_cm = load_phantom(args.down)
    i0 = 0.0 if args.noiseless else (
        auto_i0(phantom, dx_cm) if args.i0 == "auto" else float(args.i0))
    if args.noiseless:
        print(f"3D VICTRE noiseless convergence: s={args.s:g}, "
              f"itermax={args.itermax}, down={args.down}")
    else:
        print(f"3D VICTRE noise statistics: i0={i0:.3e}, reps={args.reps}, "
              f"s={args.s:g}, itermax={args.itermax}, down={args.down}")

    runs = run(args.reps, i0, args.itermax, args.down, args.npower, args.force,
               args.eps_mode, s=args.s, noiseless=args.noiseless)
    if args.noiseless:
        # The noise table and the band figure are both statistics over
        # realizations; neither means anything for a single exact solve.
        r = runs[0]
        sg, tw = r["ierrs_single"], r["ierrs_two"]
        # The final iterate is always reported, not just the fixed
        # checkpoints: a run shorter than the first checkpoint would otherwise
        # print a header over an empty table and look like it had failed.
        cps = [it for it in (10, 50, 100, 200, 500, 1000, 2000)
               if it <= len(sg)]
        if len(sg) not in cps:
            cps.append(len(sg))
        print(f"\n  iter    single      s={args.s:g}    reduction")
        for it in cps:
            a, b = float(sg[it - 1]), float(tw[it - 1])
            print(f"  {it:5d}  {a:.5f}  {b:.5f}   {100 * (a - b) / a:+.1f}%")
        return
    write_table(runs, i0, args.itermax, args.down, args.eps_mode, s=args.s)
    fig_bands(runs, i0, args.eps_mode, args.itermax, s=args.s)

    st = paired_stats(runs, min(args.itermax, CHECKPOINTS[-1]))
    print(f"  @{min(args.itermax, CHECKPOINTS[-1])}: two-channel better by "
          f"{st['mean']:+.5f} ({st['rel']:+.1f}%), win {st['win']:.0%}")


if __name__ == "__main__":
    main()
