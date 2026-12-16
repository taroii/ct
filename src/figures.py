"""Consolidated main-body figures, built from results already on disk.

The study produced roughly sixty figures for about eight claims: five
per-phantom convergence plots, five iteration ladders, five error ladders, two
sets of five noise plots, eight near-identical 3D panels. That is a browsing
archive, not a paper. This builds the small set the Experiments section
actually needs, each one carrying a claim no other figure carries:

  noise_grid   one figure, five phantoms: single-channel semiconverges under
               noise and the two-channel arm does not. Replaces five separate
               noise figures.
  mechanism    (a) the result survives a 300x range of low-band tolerance, and
               the derived rule is not the optimum -- answering the only
               question a reader can ask about a derived constant; (b) the gain
               tracks how much of a phantom's data lives in the low band, which
               is the two-level theory's prediction.
  phantoms     all five phantoms. The existing preview shows three.

Everything is read from the runstore and the generated tables; nothing is
recomputed, so these cannot disagree with the numbers they illustrate.

    python src/figures.py                 # all
    python src/figures.py --only noise_grid
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import FIG, TAB, RESULTS, ensure                # noqa: E402

STORE2D = RESULTS / "2d_noise_stats"
ensure()

ORDER = ["breast", "head", "defrise", "jaw", "shepp_logan"]
LABEL = {"breast": "Breast", "head": "Head", "defrise": "Defrise",
         "jaw": "Jaw", "shepp_logan": "Shepp-Logan"}
SINGLE_C, TWO_C = "k", "#1f77b4"
HERO_S = 6.1044


# --------------------------------------------------------------------------
# The published 2D budget. tab:noise reports it, so the panels that quote a
# fixed-iteration number report it too; a figure captioned at one budget and
# a table at another is the drift this constant exists to prevent. Overridable
# on the command line for a sensitivity look.
HEADLINE_2D = 2000


def load_noise(eps_mode="noise_per_band", itermax=HEADLINE_2D, s=HERO_S):
    """Per-phantom stacks of RMSE traces for both arms, one config only.

    itermax is matched as strictly as eps_mode. Runs at a different budget are
    a different experiment: pooling them changes n and every statistic drawn
    from the stack, and the traces have different lengths, so the vstack below
    would either fail or -- if the budgets ever coincided -- quietly lie.

    The step scale is matched for the same reason, and matching it is not
    optional: once the s=1 control exists, every phantom holds two
    configurations with the SAME realization count, so the "most realizations"
    tie-break below cannot separate them and falls back to whichever config
    hash sorts first. That silently drew the control on three of five phantoms
    under a legend reading s=6.1044.
    """
    # Group by the WHOLE config, not just the two fields named above. The
    # store accumulates configurations across months -- the breast phantom
    # carries runs from before eps_cal_draws/eps_cal_k existed alongside runs
    # from after -- and matching on eps_mode and itermax alone stacks those
    # together into one array that looks like a larger sample of a single
    # experiment. Nothing errors; n just grows and the mean drifts.
    groups = defaultdict(lambda: {"single": [], "two": [], "seeds": set()})
    for jp in sorted(STORE2D.glob("*.json")):
        # macOS AppleDouble sidecars appear when results are copied off the
        # server; they are not manifests and json.loads would raise on them.
        if jp.name.startswith("._"):
            continue
        c = json.loads(jp.read_text())["config"]
        if (c.get("eps_mode") != eps_mode or c.get("itermax") != itermax
                or c.get("s") != s):
            continue
        sig = tuple(sorted((k, repr(v)) for k, v in c.items()
                           if k != "noise_seed"))
        g = groups[(c["phantom"], sig)]
        with np.load(jp.with_suffix(".npz")) as d:
            g["single"].append(np.asarray(d["ierrs_single"], float))
            g["two"].append(np.asarray(d["ierrs_two"], float))
        g["seeds"].add(c.get("noise_seed"))

    # One configuration per phantom is the normal case. Where there is more
    # than one, take the one with the most realizations and say so: picking
    # silently is how the pooling bug stayed invisible.
    best = {}
    for (phantom, sig), g in groups.items():
        n = len(g["seeds"])
        if phantom not in best or n > best[phantom][0]:
            best[phantom] = (n, sig, g)
    for phantom in sorted(best):
        others = [g for (ph, sg), g in groups.items()
                  if ph == phantom and sg != best[phantom][1]]
        if others:
            dropped = sum(len(g["seeds"]) for g in others)
            print(f"  load_noise: {phantom} has {len(others) + 1} distinct "
                  f"{eps_mode} configurations; using the one with "
                  f"n={best[phantom][0]}, ignoring {dropped} run(s) from "
                  f"{len(others)} other configuration(s)")
    return {ph: {a: np.vstack(g[a]) for a in ("single", "two")}
            for ph, (_, _, g) in best.items()}


# The manuscript's noise and noiseless figures show these four. Defrise stays in
# the tables, where the five-phantom statistics are reported.
FIGURE_ORDER = ["breast", "head", "shepp_logan", "jaw"]


def fig_noise_grid(eps_mode="noise_per_band", itermax=HEADLINE_2D):
    data = load_noise(eps_mode, itermax)
    names = [n for n in FIGURE_ORDER if n in data]
    if not names:
        print("  noise_grid: no runs for this mode -- skipped")
        return
    fig, axes = plt.subplots(1, len(names), figsize=(2.45 * len(names), 2.9),
                             sharex=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        d = data[name]
        it = np.arange(1, d["single"].shape[1] + 1)
        for arm, colour, lab in (("single", SINGLE_C, "single-channel"),
                                 ("two", TWO_C, f"two-channel ($s={HERO_S:g}$)")):
            med = np.median(d[arm], axis=0)
            ax.semilogx(it, med, "-", color=colour, lw=1.7, label=lab)
            # Interquartile band, not mean +/- sd: RMSE trajectories are skewed.
            ax.fill_between(it, np.percentile(d[arm], 25, axis=0),
                            np.percentile(d[arm], 75, axis=0),
                            color=colour, alpha=0.18, lw=0)
        ax.set_title(LABEL[name], fontsize=9)
        ax.grid(True, alpha=0.3, which="both")
        ax.set_xlabel("Iteration", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Image RMSE", fontsize=8)
    axes[0].legend(fontsize=6.5, loc="lower left")
    # Titles name the figure; what it shows and why goes in the caption.
    fig.suptitle("Image RMSE vs iteration under Poisson noise", fontsize=9)
    fig.tight_layout()
    p = FIG / "noise_grid.png"
    fig.savefig(p, dpi=170, bbox_inches="tight"); plt.close(fig)
    print(f"  saved {p}")


# --------------------------------------------------------------------------
def fig_noiseless_convergence(phantom="breast", itermax=2000):
    """Noiseless image RMSE against iteration, both arms, log-log.

    Cache-only: reads the noiseless runs galleries.py stored. Log-log because
    the error falls across decades and a linear axis would show only the first
    few hundred iterations. The budgets on the ladder figure are marked.
    """
    from galleries import _load, RESULTS as _R                  # noqa: E402
    import numpy as _np
    d = _load(phantom, 1000, "noiseless", itermax)
    if d is None:
        print(f"  noiseless_convergence: no cache for {phantom} "
              f"it{itermax} -- python src/galleries.py --noiseless "
              f"--itermax {itermax} --phantoms {phantom}")
        return
    s, t = _np.asarray(d["ierrs_single"]), _np.asarray(d["ierrs_two"])
    it = _np.arange(1, len(s) + 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.loglog(it, s, "-", color=SINGLE_C, lw=1.7, label="single-channel")
    ax.loglog(it, t, "-", color=TWO_C, lw=1.7,
              label=f"two-channel ($s={HERO_S:g}$)")
    for k in (100, 200, 500, 1000, 2000):
        if k <= len(s):
            ax.axvline(k, color="0.75", lw=0.8, zorder=0)
    ax.set_xlabel("Iteration", fontsize=8)
    ax.set_ylabel("Image RMSE", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title(f"{LABEL.get(phantom, phantom)}, noiseless", fontsize=9)
    fig.tight_layout()
    p = FIG / f"noiseless_convergence_{phantom}.png"
    fig.savefig(p, dpi=170, bbox_inches="tight"); plt.close(fig)
    print(f"  saved {p}")


# --------------------------------------------------------------------------
def _gain_at(data, name, it=500):
    """Percent RMSE reduction at iteration `it`, from the run store.

    This used to re-read the percentage out of the markdown table the runner
    prints, which made a human-readable report load-bearing: reformat a column
    and a figure changes. The stacks are already in hand, and the mean paired
    difference equals the difference of the means, so the number is the same
    one the table reports.
    """
    d = data.get(name)
    if d is None or d["single"].shape[1] < it:
        return None
    s = d["single"][:, it - 1].mean()
    return 100.0 * (s - d["two"][:, it - 1].mean()) / s if s else None


def _band_ratio():
    """Low/high band energy per phantom, written by band_energy.py."""
    q = TAB / "band_energy.json"
    if not q.exists():
        print("  mechanism: no band_energy.json -- run src/band_energy.py")
        return {}
    out = {k: v["lo_over_hi"] for k, v in json.loads(q.read_text()).items()
           if k in LABEL}
    return out


def _tolerance_sweep(phantom):
    """The low-band tolerance sweep, written by tolerance.py.

    One sweep, one file: the realization count is a field in the file rather
    than part of its name, so a rerun replaces the sweep instead of leaving
    two for a later reader to choose between.
    """
    q = TAB / f"tolerance_sensitivity_{phantom}.json"
    if not q.exists():
        print(f"  mechanism: no {q.name} -- run src/tolerance.py")
        return None
    d = json.loads(q.read_text())
    print(f"  mechanism: panel (a) from {q.name} (n={d.get('reps', '?')})")
    return d


def fig_mechanism(phantom="breast", itermax=HEADLINE_2D):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))

    # (a) robustness to the low-band tolerance
    ax = axes[0]
    sw = _tolerance_sweep(phantom)
    if sw is not None:
        single = float(sw["single"])
        mult, rmse = np.array(sw["mults"]), np.array(sw["two"])
        ax.axhline(single, color=SINGLE_C, ls="--", lw=1.5,
                   label="single-channel")
        ax.semilogx(mult, rmse, "o-", color=TWO_C, lw=1.7, ms=4.5,
                    label=f"two-channel ($s={HERO_S:g}$)")
        j = int(np.argmin(np.abs(mult - 1.0)))
        ax.plot([mult[j]], [rmse[j]], "o", ms=12, mfc="none", mec="crimson",
                mew=2, label="per-band rule (all reported runs)")
        win = mult[rmse < single]
        if len(win):
            ax.axvspan(win.min(), win.max(), color=TWO_C, alpha=0.07)
        ax.set_xlabel("Low-band tolerance, multiple of the per-band rule")
        ax.set_ylabel(f"Image RMSE at iteration {sw['itermax']}")
        ax.grid(True, alpha=0.3, which="both"); ax.legend(fontsize=7)
        ax.set_title(f"(a) {LABEL.get(phantom, phantom)}: sensitivity to "
                     f"the low-band tolerance", fontsize=9)
    else:
        ax.set_visible(False)
        print(f"  mechanism: {tp.name} missing -- panel (a) skipped")

    # (b) gain vs how much data lives in the low band
    ax = axes[1]
    ratio = _band_ratio()
    noise = load_noise("noise_per_band", itermax)
    xs, ys, labs = [], [], []
    for n in ORDER:
        g = _gain_at(noise, n, itermax)
        if g is not None and n in ratio:
            xs.append(ratio[n]); ys.append(g); labs.append(LABEL[n])
    if len(xs) >= 3:
        xs, ys = np.array(xs), np.array(ys)
        ax.semilogx(xs, ys, "o", color=TWO_C, ms=8)
        for x, y, l in zip(xs, ys, labs):
            ax.annotate(l, (x, y), textcoords="offset points", xytext=(7, -3),
                        fontsize=7.5)
        # The Spearman statistic used to live in this title; it is reported
        # in the text, where it can be stated with its caveats.
        ax.set_title("(b) RMSE reduction vs low-band content", fontsize=9)
        ax.set_xlabel("Low/high band energy ratio of the phantom's projections")
        ax.set_ylabel(f"RMSE reduction at iteration {itermax} (%)")
        ax.grid(True, alpha=0.3, which="both")
        ax.margins(x=0.18, y=0.18)
    else:
        ax.set_visible(False)
        print("  mechanism: not enough phantoms for panel (b)")
    fig.tight_layout()
    p = FIG / "mechanism.png"
    fig.savefig(p, dpi=170, bbox_inches="tight"); plt.close(fig)
    print(f"  saved {p}")


# --------------------------------------------------------------------------
def fig_phantoms():
    """All five phantoms. The existing preview shows three."""
    from convergence2d import PHANTOMS as REG
    from noise2d import _breast_phantom
    fig, axes = plt.subplots(1, len(ORDER), figsize=(2.1 * len(ORDER), 2.4))
    for ax, name in zip(np.atleast_1d(axes), ORDER):
        f = REG[name]()
        f = _breast_phantom() if f is None else np.asarray(f, float)
        ax.imshow(f, cmap="gray", vmin=0.0, vmax=float(np.percentile(f, 99.5)))
        ax.set_title(LABEL[name], fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    p = FIG / "phantoms_all.png"
    fig.savefig(p, dpi=170, bbox_inches="tight"); plt.close(fig)
    print(f"  saved {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+",
                    choices=["noise_grid", "mechanism", "phantoms",
                             "noiseless_convergence"],
                    default=["noise_grid", "mechanism", "phantoms"])
    ap.add_argument("--phantom", default="breast",
                    help="phantom for the tolerance panel")
    ap.add_argument("--itermax", type=int, default=HEADLINE_2D,
                    help="published 2D budget; must match the one the "
                         "manuscript tables are generated at")
    args = ap.parse_args()
    if "noise_grid" in args.only:
        print("noise_grid"); fig_noise_grid(itermax=args.itermax)
    if "mechanism" in args.only:
        print("mechanism"); fig_mechanism(args.phantom, args.itermax)
    if "phantoms" in args.only:
        print("phantoms"); fig_phantoms()
    if "noiseless_convergence" in args.only:
        print("noiseless_convergence"); fig_noiseless_convergence()


if __name__ == "__main__":
    main()
