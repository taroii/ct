"""Does the two-channel gain survive turning a phantom into the missing wedge?

The 50-degree arc sits on the +x axis, so the scan resolves the direction
across the arc well and leaves the wedge around k_x unmeasured: applying
X^T X to a point source spreads it over 5 pixels along array axis 0 and 1
pixel along axis 1. A phantom's orientation is therefore part of the
experiment, not a presentational choice, and the reported Defrise happens to
sit in the easy orientation -- its plates stack along axis 1, the direction
the data constrain. defrise_rot90 (phantoms2d.ROTATIONS) stacks them along
axis 0 instead, which is the textbook hard case for limited-angle data.

This script does no solving. It reads what convergence2d.py and noise2d.py
left in the store and writes one side-by-side report:

    noiseless   RMSE at iteration 500 for single, s=1 and s=4, from
                out/tables/<phantom>_rmse.md
    noisy       paired statistics over the stored realizations at the
                checkpoints given, from results/2d_noise_stats/
    band energy the low channel's share of each phantom's projection energy,
                from out/tables/band_energy*.json when it is there

Two cautions are built into the output rather than left to the reader:

1.  DOSE. i0 is chosen per phantom by noise2d.auto_i0, which fixes the photon
    budget on the least-transmitted ray. Turning Defrise swings its peak line
    integral from 12.0 to 4.1, so auto_i0 moves with it, from 8.0e6 to 3.1e3.
    That is the matched comparison -- both orientations are studied at the
    same worst-ray photon count, as every phantom in the paper is -- but the
    absolute RMSEs are not comparable between the two rows, and only the
    within-orientation single-vs-two reduction is. The report prints both i0
    values next to the rows so this cannot be read past.

2.  REALIZATION COUNT. Rows built on fewer than MIN_REPS realizations are
    flagged, not silently reported.

    python src/rotation_report.py
    python src/rotation_report.py --base jaw --rotated jaw_rot90
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import TAB, RESULTS, ensure                        # noqa: E402
from stats import paired_stats, oracle_stats                  # noqa: E402
from tables import _load_seeded, _md_rows, _val, MIN_REPS     # noqa: E402

STORE2D = RESULTS / "2d_noise_stats"
EPS_MODE = "noise_per_band"
HERO_S = 4.0
CTRL_S = 1.0
ITERMAX = 2000                 # the published 2D budget
CHECKPOINTS = (500, 2000)
NOISELESS_IT = 500             # the iteration tab:rmse reports


def _noiseless(name, it):
    """(single, s=1, s=4) at `it`, or None if that run has not been made."""
    p = TAB / f"{name}_rmse.md"
    if not p.exists():
        return None
    rows = {int(r[0]): r for r in _md_rows(p)}
    if it not in rows:
        return None
    r = rows[it]
    return _val(r[1]), _val(r[2]), _val(r[3])


def _noisy(name, itermax, eps_mode):
    """Stored realizations per s, intersected on the noise seed.

    Intersected rather than pooled: s=1 and s=4 are separate runs, and
    averaging whatever each happens to hold would compare them on different
    Poisson draws while still calling the comparison paired.
    """
    r4 = _load_seeded(STORE2D, phantom=name, s=HERO_S, itermax=itermax,
                      eps_mode=eps_mode)
    r1 = _load_seeded(STORE2D, phantom=name, s=CTRL_S, itermax=itermax,
                      eps_mode=eps_mode)
    seeds = sorted(set(r4) & set(r1)) if r1 else []
    return r4, r1, seeds


def _i0(name, itermax, eps_mode):
    for jp in sorted(STORE2D.glob("*.json")):
        if jp.name.startswith("._"):
            continue
        try:
            c = json.loads(jp.read_text())["config"]
        except Exception:
            continue
        if (c.get("phantom") == name and c.get("itermax") == itermax
                and c.get("eps_mode") == eps_mode):
            return float(c.get("i0", float("nan")))
    return float("nan")


def _band(name):
    """frac_lo from whichever band_energy json covers this phantom."""
    for q in sorted(TAB.glob("band_energy*.json")):
        try:
            d = json.loads(q.read_text())
        except Exception:
            continue
        if name in d:
            return float(d[name]["frac_lo"])
    return None


def _turnaround(runs, late):
    """Median best iterate and median rise from it, per arm."""
    out = {}
    for arm in ("single", "two"):
        its, rises = [], []
        for r in runs:
            v = np.asarray(r[f"ierrs_{arm}"], float)[:late]
            j = int(np.argmin(v))
            its.append(j + 1)
            rises.append(100.0 * (v[-1] - v[j]) / v[j])
        out[arm] = (float(np.median(its)), float(np.median(rises)))
    return out


def report(base, rot, itermax, eps_mode, checkpoints, noiseless_it):
    names = [base, rot]
    notes = []
    L = [f"# Orientation study: {base} vs {rot}\n",
         "The 50-degree arc sits on the +x axis, so array axis 0 is the "
         "direction the scan does not measure (X^T X spreads a point source "
         "over 5 px along axis 0 and 1 px along axis 1). The plates of "
         f"`{base}` stack along axis 1, the measured direction; `{rot}` turns "
         "them onto axis 0, into the missing wedge. Geometry, filters, step "
         "rule, tolerance rule and budget are identical -- the phantom is "
         "the same array, turned.\n"]

    # ------------------------------------------------------------ dose
    L += ["## Operating point\n",
          "| phantom | peak line integral | i0 | low-band share of "
          "projection energy |", "|---|---|---|---|"]
    try:
        from convergence2d import PHANTOMS
        from noise2d import auto_i0, _breast_phantom
    except Exception:                    # numba missing: report what is stored
        PHANTOMS = None
    for n in names:
        if PHANTOMS is not None and n in PHANTOMS:
            f = PHANTOMS[n]()
            f = _breast_phantom() if f is None else f
            pmax = float(np.asarray(f).sum(axis=0).max()) * (10.0 / 256)
            pm = f"{pmax:.2f}"
        else:
            pm = "--"
        i0 = _i0(n, itermax, eps_mode)
        fl = _band(n)
        L.append(f"| {n} | {pm} | "
                 f"{'--' if not np.isfinite(i0) else f'{i0:.2e}'} | "
                 f"{'--' if fl is None else f'{fl:.4f}'} |")
    L += ["", "i0 is set per phantom by `noise2d.auto_i0`, which fixes the "
              "photon budget on the least-transmitted ray. Turning the "
              "phantom turns its long axis out of the beam, so the peak line "
              "integral drops and i0 drops with it. Both orientations are "
              "therefore studied at the same worst-ray photon count, which is "
              "the matched comparison, but **absolute RMSE is not comparable "
              "between the two rows** -- only the single-vs-two reduction "
              "within a row is.\n"]

    # ------------------------------------------------------- noiseless
    L += [f"## Noiseless, iteration {noiseless_it}\n",
          "| phantom | single | s=1 | s=4 | s=4 vs single | s=1 vs single |",
          "|---|---|---|---|---|---|"]
    for n in names:
        v = _noiseless(n, noiseless_it)
        if v is None:
            L.append(f"| {n} | -- | -- | -- | -- | -- |")
            notes.append(f"no noiseless run for `{n}` "
                         f"(python src/convergence2d.py --phantom {n})")
            continue
        sg, s1, s4 = v
        L.append(f"| {n} | {sg:.5f} | {s1:.5f} | {s4:.5f} | "
                 f"{100 * (sg - s4) / sg:+.1f}% | {100 * (sg - s1) / sg:+.1f}% |")
    L += ["", "Positive = the two-channel arm has the lower RMSE. The gap "
              "between the last two columns is the step amplification; the "
              "last column alone is the split.\n"]

    # ----------------------------------------------------------- noisy
    L += [f"## Poisson noise, {eps_mode}, budget {itermax}\n"]
    for n in names:
        r4, r1, seeds = _noisy(n, itermax, eps_mode)
        if not r4:
            L += [f"### {n}\n", "No stored runs. Make them with:\n",
                  f"    python src/noise2d.py --phantom {n} --reps 30 "
                  f"--iters {itermax} --eps-mode {eps_mode} --s 4\n"]
            notes.append(f"no noisy run for `{n}` at itermax={itermax}")
            continue
        runs4 = [r4[k] for k in sorted(r4)]
        flag = "" if len(runs4) >= MIN_REPS else (
            f"  **PROVISIONAL: {len(runs4)} realizations, fewer than the "
            f"{MIN_REPS} any reported number needs**")
        L += [f"### {n} ({len(runs4)} realizations at s=4, "
              f"{len(seeds)} paired with s=1){flag}\n",
              "| iter | single | two (s=4) | reduction | 95% CI on the paired "
              "difference | win rate | two (s=1) | reduction |",
              "|---|---|---|---|---|---|---|---|"]
        for it in checkpoints:
            if it > min(len(r["ierrs_single"]) for r in runs4):
                continue
            a = paired_stats(runs4, it)
            if seeds:
                b = paired_stats([r1[k] for k in seeds], it)
                c1 = f"{b['two']:.5f}"
                c2 = f"{b['rel']:+.1f}%"
            else:
                c1 = c2 = "--"
            L.append(f"| {it} | {a['single']:.5f} | {a['two']:.5f} | "
                     f"{a['rel']:+.1f}% | [{a['lo']:+.5f}, {a['hi']:+.5f}] | "
                     f"{a['win']:.0%} | {c1} | {c2} |")
        o = oracle_stats(runs4, itermax)
        t = _turnaround(runs4, itermax)
        L += ["",
              f"Best-iterate (oracle) comparison: single {o['single']:.5f} vs "
              f"two {o['two']:.5f} ({o['rel']:+.1f}%), win rate "
              f"{o['win']:.0%}.",
              f"Median turnaround: single at iteration {t['single'][0]:.0f} "
              f"then rising {t['single'][1]:+.1f}% by {itermax}; "
              f"two at iteration {t['two'][0]:.0f} then "
              f"{t['two'][1]:+.1f}%.\n"]

    if notes:
        L += ["## Missing\n"] + [f"- {m}" for m in notes] + [""]

    ensure()
    p = TAB / f"rotation_{base}_vs_{rot}.md"
    p.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"saved {p}")
    return p


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="defrise")
    ap.add_argument("--rotated", default="defrise_rot90")
    ap.add_argument("--itermax", type=int, default=ITERMAX)
    ap.add_argument("--eps-mode", default=EPS_MODE)
    ap.add_argument("--checkpoints", type=int, nargs="+",
                    default=list(CHECKPOINTS))
    ap.add_argument("--noiseless-iter", type=int, default=NOISELESS_IT)
    args = ap.parse_args()
    report(args.base, args.rotated, args.itermax, args.eps_mode,
           args.checkpoints, args.noiseless_iter)


if __name__ == "__main__":
    main()
