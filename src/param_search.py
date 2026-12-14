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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3], default=None)
    args = ap.parse_args()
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
