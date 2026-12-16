"""Optimizer tuning for one phantom: coarse grid, then refinement.

Two arms, both with the single-channel primal step and high-band dual step
(see reconstruction.py, the two-channel block):

    single      the baseline
    two, s=1    matched split, no amplification
    two, s=S*   the largest low-band scale that is certified at this step

S* is the largest s with tau*sigma*lambda_max(M(s)) <= 1, with tau*sigma taken
from the single-channel step. It is computed from the stability operator in
stability.py (product = 1.000000 at S*), and is the only value of s used.

Tunable knobs: the relaxation rho and the tau/sigma balance. The balance moves
tau and sigma in opposite directions, so tau*sigma, and with it the stability
product, is unchanged. Tau is never adjusted on its own.

Objectives:
    noiseless   best iterate within the budget, per arm (deterministic, so no
                averaging); the argmin iteration is recorded
    noisy       minimum over iterations of the seed-averaged RMSE trace, per
                arm, over the listed noise seeds

Images are saved every 100 iterations, for both arms, in each run's cache, so
the reported iterations can be chosen after the fact.

    python src/tune_breast.py --regime noiseless
    python src/tune_breast.py --regime noisy --seeds 1000 1001 1002
"""
from __future__ import annotations

import argparse
import itertools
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

PHANTOM = "breast"                 # overridden by --phantom
SWEEP_PHANTOMS = ["breast", "head", "shepp_logan", "jaw", "victre"]
VICTRE_DOWN = 4          # downsample factor of the cached VICTRE volume
VICTRE_NPOWER = 200      # matches the 3D paper runs (victre3d.py)
BUDGET = 2000
SNAP_ITERS = list(range(100, BUDGET + 1, 100))
S_ONE = 1.0
S_STAR = 6.1044          # largest certified s at the single-channel step
TOTALNORM_SINGLE = 1.4939  # solver's single-channel norm, breast, seed 42
# verify_s_star() recomputes S* from TOTALNORM_SINGLE and checks it against
# S_STAR; run() checks the solver's own norm against TOTALNORM_SINGLE.
RHOS = [1.0, 1.25, 1.5, 1.75, 1.9]
BALANCES = [5.0, 10.0, 20.0, 50.0, 100.0]
SOLVER_SEED = 42
OUT = RESULTS / f"tuning_{PHANTOM}"


def _key(regime, rho, sb, s, seed):
    tag = "noiseless" if regime == "noiseless" else f"noisy_seed{seed}"
    return f"{tag}_rho{rho:g}_sb{sb:g}_s{s:g}_it{BUDGET}"


def run(regime, rho, sb, s, seed=None):
    """Both arms at one setting. Returns (single, two, snapshots) and caches."""
    if PHANTOM == "victre":
        return run3d(regime, rho, sb, s, seed)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (_key(regime, rho, sb, s, seed) + ".npz")
    if p.exists():
        with np.load(p) as d:
            snaps = {arm: {it: np.asarray(d[f"snap_{arm}_{it}"])
                           for it in SNAP_ITERS} for arm in ("single", "two")}
            return (np.asarray(d["ierrs_single"]), np.asarray(d["ierrs_two"]),
                    snaps)
    cm.cutoffparm, cm.cutoffparm_lo = 4.0, 8.0
    cm.eps = cm.eps_hi = 0.001
    cm.eps_lo = 1.25 * 0.001
    cm.rho = float(rho)
    cm.stepbalance = float(sb)
    cm.sigma_lo_scale = float(s)
    phantom = PHANTOMS[PHANTOM]()
    if regime == "noiseless":
        r = cm.run_reconstruction_for_mfact(
            MFACT, phantom_override=phantom, seed=SOLVER_SEED,
            itermax_override=BUDGET, snapshot_iters=SNAP_ITERS)
    else:
        from noise2d import auto_i0, EPS_CAL_DRAWS, EPS_CAL_K
        r = cm.run_reconstruction_for_mfact(
            MFACT, phantom_override=phantom, seed=SOLVER_SEED,
            itermax_override=BUDGET, i0=auto_i0(phantom), noise_seed=seed,
            eps_mode="noise_per_band", eps_factor=1.1,
            eps_cal_draws=EPS_CAL_DRAWS, eps_cal_k=EPS_CAL_K,
            snapshot_iters=SNAP_ITERS)
    tn = float(r["totalnorm_single"])
    assert abs(tn - TOTALNORM_SINGLE) < 1e-3, (
        f"{PHANTOM}: solver single-channel norm {tn:.4f} differs from "
        f"TOTALNORM_SINGLE={TOTALNORM_SINGLE}; S* must be recomputed for it")
    si = np.asarray(r["ierrs_single"], float)
    tw = np.asarray(r["ierrs_two"], float)
    arrays = dict(ierrs_single=si, ierrs_two=tw)
    snaps = {"single": {}, "two": {}}
    for arm in ("single", "two"):
        for it in SNAP_ITERS:
            img = np.asarray(r[f"snapshots_{arm}"][it], np.float32)
            arrays[f"snap_{arm}_{it}"] = img
            snaps[arm][it] = img
    np.savez_compressed(p, **arrays)
    return si, tw, snaps


def run3d(regime, rho, sb, s, seed=None):
    """VICTRE (3D, recon3d solver): same grid, same S*, same objectives.

    Both arms at one setting, through noise3d.compute, which runs the 3D
    solver (CUDA ASTRA; it cannot run on a machine without CUDA). Images are
    not kept for 3D runs, so the snapshot dict is empty; the traces are the
    volume RMSE per iteration, as in the paper's 3D tables.
    """
    import noise3d
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (_key(regime, rho, sb, s, seed) + ".npz")
    if p.exists():
        with np.load(p) as d:
            return np.asarray(d["ierrs_single"]), np.asarray(d["ierrs_two"]), {}
    noiseless = regime == "noiseless"
    phantom, dx_cm = noise3d.load_phantom(VICTRE_DOWN)
    i0 = 0.0 if noiseless else noise3d.auto_i0(phantom, dx_cm)
    cfg = dict(phantom="victre", down=VICTRE_DOWN, s=s, itermax=BUDGET,
               solver_seed=SOLVER_SEED,
               noise_seed=None if noiseless else seed,
               i0=i0, eps_mode="fixed" if noiseless else "noise_per_band",
               eps_factor=1.1, npower=VICTRE_NPOWER,
               eps_cal_draws=noise3d.EPS_CAL_DRAWS,
               eps_cal_k=noise3d.EPS_CAL_K, rho=rho, stepbalance=sb)
    res = noise3d.compute(cfg)
    si, tw = res["ierrs_single"], res["ierrs_two"]
    np.savez_compressed(p, ierrs_single=si, ierrs_two=tw)
    return si, tw, {}


def _objective(trace):
    """Best iterate within the budget: (value, argmin iteration)."""
    k = int(np.argmin(trace))
    return float(trace[k]), k + 1


def _runs_for(regime, rho, sb, seeds):
    """Single trace and two-channel traces for one (rho, balance) setting.

    Noisy: the seed-averaged trace. Returns dict arm -> trace per s.
    """
    out = {}
    for s in (S_ONE, S_STAR):
        singles, twos = [], []
        for seed in (seeds if regime == "noisy" else [None]):
            si, tw, _ = run(regime, rho, sb, s, seed)
            singles.append(si); twos.append(tw)
        out[s] = dict(single=np.mean(singles, axis=0),
                      two=np.mean(twos, axis=0))
    # The single arm does not depend on s, so the two s values must agree.
    assert np.allclose(out[S_ONE]["single"], out[S_STAR]["single"]), \
        "single-channel arm changed with s; the solver is not decoupled"
    return out


def _grid_point(regime, rho, sb, seeds):
    """(single, two@1, two@S*) objective values for one grid point."""
    out = _runs_for(regime, rho, sb, seeds)
    return {"single": _objective(out[S_ONE]["single"]),
            "two_s1": _objective(out[S_ONE]["two"]),
            "two_sstar": _objective(out[S_STAR]["two"])}


def coarse(regime, seeds):
    table = {}
    for rho, sb in itertools.product(RHOS, BALANCES):
        table[(rho, sb)] = _grid_point(regime, rho, sb, seeds)
        v = table[(rho, sb)]
        print(f"  coarse rho={rho:<5g} balance={sb:<6g} "
              f"single {v['single'][0]:.5f}@{v['single'][1]}  "
              f"two(s=1) {v['two_s1'][0]:.5f}@{v['two_s1'][1]}  "
              f"two(s*) {v['two_sstar'][0]:.5f}@{v['two_sstar'][1]}")
    return table


def refine(regime, seeds, table):
    """A 3x3 neighbourhood around the best coarse point for each arm."""
    fine_out = {}
    for arm in ("single", "two_s1", "two_sstar"):
        (rho0, sb0), _ = min(table.items(), key=lambda kv: kv[1][arm][0])
        ri = RHOS.index(rho0)
        rho_nb = [RHOS[j] for j in (ri - 1, ri, ri + 1) if 0 <= j < len(RHOS)]
        sb_nb = [sb0 * f for f in (0.7, 1.0, 1.4)]
        for rho, sb in itertools.product(rho_nb, sb_nb):
            if (rho, sb) in table or (rho, sb) in fine_out:
                continue
            fine_out[(rho, sb)] = _grid_point(regime, rho, sb, seeds)
            v = fine_out[(rho, sb)]
            print(f"  refine({arm}) rho={rho:<5g} balance={sb:<7.2f} "
                  f"{arm} {v[arm][0]:.5f}@{v[arm][1]}")
    return fine_out


RHO_STEP = 0.25           # rho neighbourhood half-width when extending
RHO_LIMIT = (0.5, 1.95)   # He-Yuan relaxation kept in a useful range
BALANCE_CAP = 300.0      # extension never goes past this balance; beyond it
                         # the single-channel RMSE is flat (tau -> 0 asymptote)
BAL_FACTORS = (0.7, 1.0, 1.4)
MAX_ROUNDS = 10


def extend(regime, seeds, allpts):
    """Expand the search until each arm's best point is interior.

    For an arm whose best point lies on the edge of the explored (rho, balance)
    set, evaluate the 3x3 neighbourhood of that point, with rho stepped by
    RHO_STEP and balance scaled by BAL_FACTORS, then repeat. Points already
    evaluated are skipped. Returns the new points.
    """
    new = {}
    for arm in ("single", "two_s1", "two_sstar"):
        for _ in range(MAX_ROUNDS):
            pts = {**allpts, **new}
            (rho0, sb0), _v = min(pts.items(), key=lambda kv: kv[1][arm][0])
            rhos = sorted({r for r, _ in pts})
            sbs = sorted({b for _, b in pts})
            on_edge = (rho0 in (rhos[0], rhos[-1]) or
                       sb0 in (sbs[0], sbs[-1]))
            if not on_edge:
                print(f"  interior for {arm}: rho={rho0:g} balance={sb0:.3g}")
                break
            lo, hi = RHO_LIMIT
            rho_nb = sorted({min(hi, max(lo, round(rho0 + d, 4)))
                             for d in (-RHO_STEP, 0.0, RHO_STEP)})
            sb_nb = [sb0 * f for f in BAL_FACTORS if sb0 * f <= BALANCE_CAP]
            added = 0
            for rho, sb in itertools.product(rho_nb, sb_nb):
                if (rho, sb) in pts:
                    continue
                new[(rho, sb)] = _grid_point(regime, rho, sb, seeds)
                v = new[(rho, sb)]
                added += 1
                print(f"  extend({arm}) rho={rho:<5g} balance={sb:<7.2f} "
                      f"{arm} {v[arm][0]:.5f}@{v[arm][1]}")
            if added == 0:
                print(f"  no new points for {arm}; stopping")
                break
        else:
            print(f"  {arm}: round limit reached on edge")
    return new


FINAL_SEEDS = list(range(2000, 2020))   # disjoint from the tuning seeds
FINAL_CHECKPOINTS = [100, 500, 1000, 1500, 2000]


def _best_json(allpts, regime):
    """Best (rho, balance) per arm, written for the final 20-seed step."""
    import json
    best = {}
    for arm in ("single", "two_s1", "two_sstar"):
        (rho, sb), v = min(allpts.items(), key=lambda kv: kv[1][arm][0])
        best[arm] = dict(rho=rho, balance=sb, tuning_value=v[arm][0],
                         tuning_iteration=v[arm][1])
    p = TAB / f"tuning_{PHANTOM}_{regime}_best.json"
    p.write_text(json.dumps(best, indent=2) + "\n")
    return best


def final(seeds=FINAL_SEEDS):
    """20-seed rerun of each arm's best noisy setting, on disjoint seeds.

    Each arm runs at its own tuned (rho, balance). Traces are per seed, so the
    spread across seeds and the paired seed-by-seed comparison are available.
    Each run is cached, so an interrupted final resumes.
    """
    import json
    best = json.loads((TAB / f"tuning_{PHANTOM}_noisy_best.json").read_text())
    arms = {
        "single":    (best["single"]["rho"], best["single"]["balance"], S_ONE,
                      "single"),
        "two_s1":    (best["two_s1"]["rho"], best["two_s1"]["balance"], S_ONE,
                      "two"),
        "two_sstar": (best["two_sstar"]["rho"], best["two_sstar"]["balance"],
                      S_STAR, "two"),
    }
    traces = {}
    for arm, (rho, sb, s, which) in arms.items():
        per_seed = []
        for seed in seeds:
            si, tw, _ = run("noisy", rho, sb, s, seed)
            per_seed.append(si if which == "single" else tw)
        traces[arm] = np.asarray(per_seed)           # (n_seeds, budget)
        print(f"  final {arm}: {len(seeds)} seeds done")

    L = [f"# Breast, noisy: final, {len(seeds)} seeds\n",
         f"Seeds {seeds[0]}..{seeds[-1]} (disjoint from the tuning seeds). "
         "Each arm at its own tuned (rho, balance). RMSE is the seed mean "
         "at fixed iterations; 'best' is the minimum over iterations of the "
         "seed-mean trace, the same objective as tuning.\n",
         "## Settings\n",
         "| arm | rho | balance | s |", "|---|---|---|---|"]
    for arm, (rho, sb, s, _) in arms.items():
        L.append(f"| {arm} | {rho:g} | {sb:.3g} | {s:.4g} |")
    L += ["", "## Seed-mean RMSE at fixed iterations\n",
          "| arm | " + " | ".join(f"it {c}" for c in FINAL_CHECKPOINTS)
          + " | best (iter) |",
          "|---|" + "---|" * (len(FINAL_CHECKPOINTS) + 1)]
    best_seed = {}
    for arm, tr in traces.items():
        mean = tr.mean(axis=0)
        k = int(np.argmin(mean))
        vals = " | ".join(f"{mean[c - 1]:.5f}" for c in FINAL_CHECKPOINTS)
        L.append(f"| {arm} | {vals} | {mean[k]:.5f} ({k + 1}) |")
        best_seed[arm] = tr.min(axis=1)              # per-seed best
    L += ["", "## Per-seed best (min over iterations)\n",
          "| arm | mean | sd | min | max |", "|---|---|---|---|---|"]
    for arm, b in best_seed.items():
        L.append(f"| {arm} | {b.mean():.5f} | {b.std(ddof=1):.5f} | "
                 f"{b.min():.5f} | {b.max():.5f} |")
    single, two = best_seed["single"], best_seed["two_sstar"]
    wins = int(np.sum(two < single))
    L += ["", "## Paired comparison (per seed, best iterate)\n",
          f"Two-channel at s* has lower per-seed best RMSE than single-channel "
          f"in {wins} of {len(seeds)} seeds.\n"]
    ensure()
    p = TAB / f"final_{PHANTOM}_noisy.md"
    p.write_text("\n".join(L) + "\n")
    print(f"saved {p}")


def report(regime, seeds, table, fine):
    ensure()
    allpts = {**table, **fine}
    L = [f"# Breast, {regime}: tuning (coarse, then refine)\n"]
    if regime == "noisy":
        L.append(f"Seeds {list(seeds)}, objective is the minimum over "
                 "iterations of the seed-averaged RMSE. Three seeds is a "
                 "screening count; final numbers need 20 or more.\n")
    else:
        L.append("Deterministic; objective is the best iterate within 2000.\n")
    L.append(f"S* = {S_STAR} (largest certified low-band scale). "
             f"S_one = {S_ONE} (matched split).\n")
    L += ["## Best per arm\n", "| arm | rho | balance | best RMSE | at iteration |",
          "|---|---|---|---|---|"]
    for arm, label in (("single", "single"), ("two_s1", "two, s=1"),
                       ("two_sstar", f"two, s=S*")):
        (rho, sb), v = min(allpts.items(), key=lambda kv: kv[1][arm][0])
        L.append(f"| {label} | {rho:g} | {sb:.3g} | {v[arm][0]:.5f} | "
                 f"{v[arm][1]} |")
    L += ["", "## All grid points\n",
          "| rho | balance | single | two, s=1 | two, s=S* |",
          "|---|---|---|---|---|"]
    for (rho, sb), v in sorted(allpts.items()):
        L.append(f"| {rho:g} | {sb:.3g} | {v['single'][0]:.5f}@{v['single'][1]} "
                 f"| {v['two_s1'][0]:.5f}@{v['two_s1'][1]} "
                 f"| {v['two_sstar'][0]:.5f}@{v['two_sstar'][1]} |")
    p = TAB / f"tuning_{PHANTOM}_{regime}.md"
    p.write_text("\n".join(L) + "\n")
    _best_json(allpts, regime)
    print(f"saved {p}")


def verify_s_star():
    """Recompute S* from the single-channel norm and check it against S_STAR."""
    import stability
    s, p = stability.s_star(TOTALNORM_SINGLE)
    print(f"S* check: s*={s:.5f}, P(s*)={p:.6f} (S_STAR={S_STAR})")
    assert abs(s - S_STAR) < 5e-4, (
        f"S_STAR={S_STAR} but stability.s_star gives {s:.5f}")
    return s, p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regime", choices=["noiseless", "noisy"], required=True)
    ap.add_argument("--final", action="store_true",
                    help="20-seed rerun of the best noisy settings (run after "
                         "the noisy sweep has written its best-settings file)")
    ap.add_argument("--phantom", default="breast", choices=SWEEP_PHANTOMS,
                    help="phantom to sweep; each has its own sweep and cache")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    ap.add_argument("--extend", action="store_true",
                    help="expand the search until each arm's best is interior")
    args = ap.parse_args()
    global PHANTOM, OUT
    PHANTOM = args.phantom
    OUT = RESULTS / f"tuning_{PHANTOM}"
    verify_s_star()
    if args.final:
        if args.regime != "noisy":
            ap.error("--final is for the noisy regime")
        print(f"== final, noisy, {PHANTOM}, seeds {FINAL_SEEDS[0]}..{FINAL_SEEDS[-1]}")
        final()
        return
    seeds = args.seeds if args.regime == "noisy" else None
    print(f"== coarse grid, {args.regime}, {PHANTOM}")
    table = coarse(args.regime, seeds)
    print(f"== refinement, {args.regime}, {PHANTOM}")
    fine = refine(args.regime, seeds, table)
    if args.extend:
        print(f"== extension, {args.regime}, {PHANTOM}")
        fine.update(extend(args.regime, seeds, {**table, **fine}))
    report(args.regime, seeds, table, fine)


if __name__ == "__main__":
    main()
