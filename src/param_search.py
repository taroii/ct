"""Optimizer-parameter search for the noiseless breast reconstruction.

The noiseless comparison in the paper uses one setting per arm: the
relaxation rho=1.75, the tau/sigma balance stepbalance=100, and s=4 for the
two-channel arm. Nothing was swept. This script asks whether a different
choice of those optimizer parameters changes the conclusion.

Only parameters that change the TRAJECTORY and not the problem are searched:

    rho          He--Yuan relaxation (any value in (0, 2) converges)
    stepbalance  tau/sigma ratio; the product tau*sigma*||K||^2 is pinned by
                 the operator norm, so this moves along the stability boundary
    s            low-channel dual scale (two-channel only); bounded by the
                 certified margin in results/stability_curve

Held FIXED, because each changes the problem being solved: the filter cutoffs
(they set the fidelity split), the regularization weights, the noiseless
tolerances eps and eps_lo, and the phantom. A "better" setting of those would
be a different reconstruction, not a faster one.

Stages, each resumable from the runstore:
    1  coarse grid over (rho, stepbalance) at s=4, both arms, 500 iterations
    2  two-channel s sweep at the top stage-1 (rho, stepbalance) pairs
    3  finalists re-run to 2000 iterations so the answer is not a 500-step
       artefact

    python src/param_search.py                # all stages
    python src/param_search.py --stage 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import ROOT, RESULTS, TAB, ensure                 # noqa: E402
os.chdir(ROOT)
import reconstruction as cm                                   # noqa: E402
from convergence2d import PHANTOMS, MFACT                     # noqa: E402

OUT = RESULTS / "param_search"
RHOS = [1.0, 1.25, 1.5, 1.75, 1.9]
STEPBALANCES = [1.0, 10.0, 100.0, 1000.0, 10000.0]
DEFAULT = dict(rho=1.75, stepbalance=100.0, s=4.0)
S_SWEEP = [1.0, 2.0, 4.0, 6.0]
BUDGET_SHORT, BUDGET_LONG = 500, 2000
TOP_K_STAGE2 = 3
TOP_K_STAGE3 = 2


def _key(rho, sb, s, itermax):
    return f"rho{rho:g}_sb{sb:g}_s{s:g}_it{itermax}"


def run(rho, sb, s, itermax):
    """Both arms at one optimizer setting, cached. Returns the two traces."""
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (_key(rho, sb, s, itermax) + ".npz")
    if p.exists():
        with np.load(p) as d:
            return np.asarray(d["ierrs_single"]), np.asarray(d["ierrs_two"]), \
                np.asarray(d["gt"])
    # Same setup as galleries.run_case for the noiseless regime.
    cm.cutoffparm, cm.cutoffparm_lo = 4.0, 8.0
    cm.eps = cm.eps_hi = 0.001
    cm.eps_lo = 1.25 * 0.001
    cm.rho = float(rho)
    cm.stepbalance = float(sb)
    cm.sigma_lo_scale = float(s)
    phantom = PHANTOMS["breast"]()
    r = cm.run_reconstruction_for_mfact(
        MFACT, phantom_override=phantom, seed=42, itermax_override=itermax)
    si = np.asarray(r["ierrs_single"], float)
    tw = np.asarray(r["ierrs_two"], float)
    gt = np.asarray(r["phimage"], float)
    np.savez_compressed(p, ierrs_single=si, ierrs_two=tw, gt=gt)
    return si, tw, gt


def run_noisy(rho, sb, s, noise_seed, itermax=BUDGET_LONG):
    """Both arms on one Poisson realization at one optimizer setting, with the
    paper's noisy configuration: auto i0 and per-band tolerances. Cached."""
    from noise2d import auto_i0, EPS_CAL_DRAWS, EPS_CAL_K, SOLVER_SEED
    OUT.mkdir(parents=True, exist_ok=True)
    key = f"noisy_rho{rho:g}_sb{sb:g}_s{s:g}_seed{noise_seed}_it{itermax}"
    p = OUT / (key + ".npz")
    if p.exists():
        with np.load(p) as d:
            return np.asarray(d["ierrs_single"]), np.asarray(d["ierrs_two"])
    cm.cutoffparm, cm.cutoffparm_lo = 4.0, 8.0
    cm.eps = cm.eps_hi = 0.001
    cm.eps_lo = 1.25 * 0.001
    cm.rho = float(rho)
    cm.stepbalance = float(sb)
    cm.sigma_lo_scale = float(s)
    phantom = PHANTOMS["breast"]()
    i0 = auto_i0(phantom)
    r = cm.run_reconstruction_for_mfact(
        MFACT, phantom_override=phantom, seed=SOLVER_SEED,
        itermax_override=itermax, i0=i0, noise_seed=noise_seed,
        eps_mode="noise_per_band", eps_factor=1.1,
        eps_cal_draws=EPS_CAL_DRAWS, eps_cal_k=EPS_CAL_K)
    si = np.asarray(r["ierrs_single"], float)
    tw = np.asarray(r["ierrs_two"], float)
    np.savez_compressed(p, ierrs_single=si, ierrs_two=tw)
    return si, tw


def margin_at(s):
    """The certified margin tau*lambda_max(M) at s, from the stability curve.
    None when the curve does not cover s."""
    q = RESULTS / "stability_curve" / "margin_vs_s.json"
    if not q.exists():
        return None
    d = json.loads(q.read_text())
    s_arr, m_arr = np.array(d["s"]), np.array(d["margin"])
    i = int(np.argmin(np.abs(s_arr - s)))
    return float(m_arr[i]) if abs(s_arr[i] - s) < 1e-6 else None


def stage1():
    rows = []
    for rho in RHOS:
        for sb in STEPBALANCES:
            si, tw, _ = run(rho, sb, DEFAULT["s"], BUDGET_SHORT)
            rows.append(dict(rho=rho, sb=sb, s=DEFAULT["s"],
                             single=float(si[-1]), two=float(tw[-1])))
            print(f"  s1 rho={rho:<5g} sb={sb:<8g} "
                  f"single {si[-1]:.5f}  two {tw[-1]:.5f}")
    return rows


def stage2(rows):
    top = sorted(rows, key=lambda r: r["two"])[:TOP_K_STAGE2]
    out = []
    for base in top:
        for s in S_SWEEP:
            m = margin_at(s)
            si, tw, _ = run(base["rho"], base["sb"], s, BUDGET_SHORT)
            out.append(dict(rho=base["rho"], sb=base["sb"], s=s,
                            single=float(si[-1]), two=float(tw[-1]),
                            margin=m))
            tag = "" if m is None else f"  margin {m:.4f}"
            print(f"  s2 rho={base['rho']:<5g} sb={base['sb']:<8g} "
                  f"s={s:<3g} two {tw[-1]:.5f}{tag}")
    return out


def stage3(rows1, rows2):
    cands = {}
    for r in rows1 + rows2:
        cands.setdefault((r["rho"], r["sb"], r["s"]), r)
    best_single = min(rows1, key=lambda r: r["single"])
    best_two = min(rows1 + rows2, key=lambda r: r["two"])
    picks = {(best_single["rho"], best_single["sb"], DEFAULT["s"]),
             (best_two["rho"], best_two["sb"], best_two["s"]),
             (DEFAULT["rho"], DEFAULT["stepbalance"], DEFAULT["s"])}
    out = {}
    for rho, sb, s in sorted(picks):
        si, tw, _ = run(rho, sb, s, BUDGET_LONG)
        out[(rho, sb, s)] = dict(single=float(si[-1]), two=float(tw[-1]),
                                 single_trace=si, two_trace=tw)
        print(f"  s3 rho={rho:g} sb={sb:g} s={s:g}  "
              f"single@2000 {si[-1]:.5f}  two@2000 {tw[-1]:.5f}")
    return out


def report(rows1, rows2, fin):
    ensure()
    L = ["# Noiseless breast: optimizer-parameter search\n",
         "Both arms share the search over rho and stepbalance. The two-channel "
         "arm additionally sweeps s, bounded by the certified margin. Cutoffs, "
         "tolerances and regularization are fixed (they define the problem).\n",
         "## Stage 1: grid at s=4, RMSE at iteration 500\n",
         "| rho | stepbalance | single | two |", "|---|---|---|---|"]
    for r in sorted(rows1, key=lambda r: (r["rho"], r["sb"])):
        L.append(f"| {r['rho']:g} | {r['sb']:g} | {r['single']:.5f} | "
                 f"{r['two']:.5f} |")
    L += ["", "## Stage 2: two-channel s sweep at the top pairs, iteration 500\n",
          "| rho | stepbalance | s | two | certified margin |",
          "|---|---|---|---|---|"]
    for r in rows2:
        m = "--" if r["margin"] is None else f"{r['margin']:.4f}"
        L.append(f"| {r['rho']:g} | {r['sb']:g} | {r['s']:g} | "
                 f"{r['two']:.5f} | {m} |")
    L += ["", "## Stage 3: finalists at iteration 2000\n",
          "| rho | stepbalance | s | single @2000 | two @2000 |",
          "|---|---|---|---|---|"]
    for (rho, sb, s), v in sorted(fin.items()):
        L.append(f"| {rho:g} | {sb:g} | {s:g} | {v['single']:.5f} | "
                 f"{v['two']:.5f} |")
    p = TAB / "param_search_breast_noiseless.md"
    p.write_text("\n".join(L) + "\n")
    print(f"saved {p}")


def interior_sweep():
    """Extend the grids until the best values are interior.

    Single-channel's best sat at the edge of rho (1.9) and near the balance
    grid's lower interior. Two-channel's best sat at a balance of 10 and an rho
    of 1.25. This fills those neighbourhoods with finer steps and reports
    where the optimum lands. Noiseless, s=4 for the two-channel grid; the s
    sweep then runs at the best (rho, balance) pair.
    """
    single_rhos = [1.9, 1.95, 1.99]
    single_sbs = [3.0, 5.0, 10.0, 20.0, 30.0]
    two_rhos = [1.1, 1.25, 1.4, 1.6, 1.75, 1.9]
    two_sbs = [5.0, 10.0, 20.0]
    rows = []
    for rho in sorted(set(single_rhos + two_rhos)):
        for sb in sorted(set(single_sbs + two_sbs)):
            if (rho in single_rhos and sb in single_sbs) or \
               (rho in two_rhos and sb in two_sbs):
                si, tw, _ = run(rho, sb, DEFAULT["s"], BUDGET_SHORT)
                rows.append(dict(rho=rho, sb=sb, s=DEFAULT["s"],
                                 single=float(si[-1]), two=float(tw[-1])))
                print(f"  s4 rho={rho:<5g} sb={sb:<5g} single {si[-1]:.5f}  "
                      f"two {tw[-1]:.5f}")
    best_single = min(rows, key=lambda r: r["single"])
    best_two = min(rows, key=lambda r: r["two"])
    # s sweep at the best two-channel pair, certified values only.
    s_rows = []
    for s in [2.0, 3.0, 4.0, 5.0]:
        m = margin_at(s)
        si, tw, _ = run(best_two["rho"], best_two["sb"], s, BUDGET_SHORT)
        s_rows.append(dict(rho=best_two["rho"], sb=best_two["sb"], s=s,
                           single=float(si[-1]), two=float(tw[-1]), margin=m))
        print(f"  s5 rho={best_two['rho']:g} sb={best_two['sb']:g} s={s:g} "
              f"two {tw[-1]:.5f} margin {m}")
    return rows, s_rows, best_single, best_two


def noisy_test(best_single, best_two):
    """Default, tuned-single and tuned-two settings on three noise seeds."""
    configs = {
        "default": (DEFAULT["rho"], DEFAULT["stepbalance"], DEFAULT["s"]),
        "tuned single": (best_single["rho"], best_single["sb"], DEFAULT["s"]),
        "tuned two (s=4)": (best_two["rho"], best_two["sb"], DEFAULT["s"]),
    }
    seeds = [1000, 1001, 1002]
    out = {}
    for name, (rho, sb, s) in configs.items():
        for seed in seeds:
            si, tw = run_noisy(rho, sb, s, seed)
            out[(name, seed)] = dict(single=si, two=tw, rho=rho, sb=sb, s=s)
            print(f"  noisy {name:16s} seed {seed}: single best "
                  f"{si.min():.4f}@{si.argmin()+1}, final {si[-1]:.4f}; "
                  f"two best {tw.min():.4f}@{tw.argmin()+1}, final {tw[-1]:.4f}")
    return out


def report_tuning(rows, s_rows, best_single, best_two, noisy):
    ensure()
    L = ["# Noiseless breast: tuning, and the noisy test with tuned settings\n",
         "Tuning grid extended to place the optima in the interior. Two-channel "
         "rows are at s=4 except the s sweep. Noisy rows use three noise seeds; "
         "that is a diagnostic count, not a manuscript count (>=20 required).\n",
         "## Noiseless, iteration 500\n", "| rho | balance | single | two |",
         "|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["rho"], r["sb"])):
        L.append(f"| {r['rho']:g} | {r['sb']:g} | {r['single']:.5f} | {r['two']:.5f} |")
    L += ["", f"Best single: rho {best_single['rho']:g}, balance "
              f"{best_single['sb']:g} ({best_single['single']:.5f}). "
              f"Best two at s=4: rho {best_two['rho']:g}, balance "
              f"{best_two['sb']:g} ({best_two['two']:.5f}).", "",
          "## Two-channel s sweep at the best pair\n",
          "| s | two | certified margin |", "|---|---|---|"]
    for r in s_rows:
        m = "--" if r["margin"] is None else f"{r['margin']:.4f}"
        L.append(f"| {r['s']:g} | {r['two']:.5f} | {m} |")
    L += ["", "## Noisy, three seeds, iteration 2000\n",
          "| config | seed | single best @ it | single final | two best @ it | two final |",
          "|---|---|---|---|---|---|"]
    for (name, seed), v in sorted(noisy.items()):
        L.append(f"| {name} | {seed} | {v['single'].min():.4f} @ "
                 f"{v['single'].argmin()+1} | {v['single'][-1]:.4f} | "
                 f"{v['two'].min():.4f} @ {v['two'].argmin()+1} | "
                 f"{v['two'][-1]:.4f} |")
    p = TAB / "tuning_breast.md"
    p.write_text("\n".join(L) + "\n")
    print(f"saved {p}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], default=None)
    ap.add_argument("--tuning", action="store_true",
                    help="extend the grids to interior optima, then run the "
                         "noisy test on three seeds")
    args = ap.parse_args()
    if args.tuning:
        rows, s_rows, bs, bt = interior_sweep()
        noisy = noisy_test(bs, bt)
        report_tuning(rows, s_rows, bs, bt, noisy)
        return
    rows1 = stage1()
    if args.stage == 1:
        return
    rows2 = stage2(rows1)
    if args.stage == 2:
        return
    fin = stage3(rows1, rows2)
    report(rows1, rows2, fin)


if __name__ == "__main__":
    main()
