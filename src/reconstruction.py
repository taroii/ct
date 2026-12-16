"""
Multi-Resolution Comparison of Single-Channel vs Two-Channel DTV Reconstruction

Runs both methods on 512x512, 256x256, and 128x128 image sizes and generates:
1. RMSE comparison table
2. Convergence plots (separate subplots and combined)

Results are cached per resolution - use --force to recompute all.
"""

import numpy as np
from numpy import *
from numpy.random import randn, poisson
import matplotlib.pyplot as plt
from numba import njit
import time
import os
import pickle
import argparse
from pathlib import Path

# Set seed for reproducibility
np.random.seed(42)

# Anchor all I/O to the repository root so the module works regardless of the
# caller's working directory (src/reconstruction.py -> parents[1] is the root).
_ROOT = Path(__file__).resolve().parents[1]
_DATA = _ROOT / 'data' / 'phantoms_from_paper'
RESULTS_DIR = str(_ROOT / 'out' / 'figs') + os.sep
CACHE_FILE = str(_ROOT / 'cache' / 'multiresolution_results.pkl')

# ============================================================================
# SHARED CONFIGURATION
# ============================================================================

imagenumber = 3
addnoise = 0
nph = 1.e6
nuxfact = 0.5
nuyfact = 0.5
l1f = 1.0
eps = 0.001
larc = 1.0
rho = 1.75
stepbalance = 100.0
cutoffparm = 4.0

# Two-channel parameters
cutoffparm_lo = 8.0
eps_hi = eps
eps_lo = 1.25*eps

# Two-channel preconditioner: the LF dual receives a sigma_lo_scale-times
# larger step than the HF/TV/L1 duals. The paper-config value 4.0 is the
# scaling that produced the abstract's reported iter-500 RMSE numbers.
sigma_lo_scale = 6.1044

# Resolution-specific alpha/beta (from DTVminHan.py comments)
# 128: alpha=1.95, beta=10
# 256: alpha=1.9, beta=10
# 512: alpha=1.7, beta=5
RESOLUTION_PARAMS = {
    128: {'alpha': 1.95, 'beta': 10.0, 'itermax': 2000},
    256: {'alpha': 1.9, 'beta': 10.0, 'itermax': 2000},
    512: {'alpha': 1.7, 'beta': 5.0, 'itermax': 2000},
}

# mfact values: 1->512, 2->256, 4->128
MFACT_VALUES = [1, 2, 4]

# ============================================================================
# RECONSTRUCTION FUNCTION
# ============================================================================


def run_reconstruction_for_mfact(mfact, snapshot_iters=None,
                                  phantom_override=None, seed=42,
                                  itermax_override=None, i0=None,
                                  noise_seed=0, eps_mode='fixed',
                                  eps_factor=1.1, eps_cal_draws=20,
                                  eps_cal_k=4.0, eps_lo_mult=1.0):
    """Run both single and two-channel reconstruction for a given mfact.

    If snapshot_iters is a list/set of iteration numbers, the result dict
    will include 'snapshots_single' and 'snapshots_two' dicts mapping
    each requested iteration to a copy of xbarim at that point.

    phantom_override: optional 2D float64 array of shape (nx, ny) where
    nx = ny = 512/mfact. When provided, the breast paper-phantom is
    skipped and the override is used directly. Useful for swapping in
    Shepp-Logan or other diagnostic phantoms on the same fan-beam recon.

    seed: re-seeds the global RNG at entry. The module-level seed(42) is set
    once at import, but the randn() calls below are power-iteration inits that
    consume the global stream sequentially -- so repeated calls in one process
    (e.g. a sigma_lo_scale sweep) would otherwise draw different vectors and
    land on slightly different operator norms, hence different step sizes.
    Re-seeding per call makes each (phantom, s) run independently reproducible.
    Pass seed=None to keep the legacy stream-consuming behaviour.

    itermax_override: run this many iterations instead of the resolution
    default (used by the long-run convergence study).

    i0: incident photons per ray for Poisson transmission noise. None falls
    back to the legacy module globals (addnoise/nph); 0 forces noiseless.

    noise_seed: indexes the noise REALIZATION, independent of `seed`. Gather
    statistics by varying noise_seed at fixed seed, so that spread across runs
    reflects measurement noise rather than power-iteration jitter. Both arms
    share the realization, so single vs two-channel is a paired comparison.

    eps_mode: 'noise' recalibrates the data tolerance to the noise level from
    an independent draw (see the data-generation block); 'fixed' keeps the
    module values. With noisy data 'fixed' at the noiseless eps excludes the
    truth from the feasible set, so 'noise' is the meaningful setting whenever
    i0 > 0.
    """

    snapshot_iters = set(snapshot_iters) if snapshot_iters else set()
    if seed is not None:
        np.random.seed(seed)

    # Local copies of the tolerance globals, bound HERE at function entry.
    # Two reasons, both load-bearing:
    #  1. The noise calibration below may reassign eps/eps_hi/eps_lo. In Python
    #     that makes them locals for the whole function body, so without this
    #     binding the earlier read at `epssc = eps*sqrt(nrays)` would raise
    #     UnboundLocalError on every call -- noise or not.
    #  2. Rebinding locals leaves the module globals untouched, so a calibrated
    #     eps cannot leak from one run into the next during a sweep.
    eps = globals()['eps']
    eps_hi = globals()['eps_hi']
    eps_lo = globals()['eps_lo']

    resolution = int(512/mfact)
    params = RESOLUTION_PARAMS[resolution]
    alpha = params['alpha']
    beta = params['beta']
    itermax = params['itermax'] if itermax_override is None else int(itermax_override)

    print(f"\n{'='*60}")
    print(f"RUNNING RECONSTRUCTION FOR {resolution}x{resolution} (mfact={mfact})")
    print(f"alpha={alpha}, beta={beta}, itermax={itermax}")
    print('='*60)

    if phantom_override is not None:
        if phantom_override.shape != (resolution, resolution):
            raise ValueError(
                f"phantom_override shape {phantom_override.shape} != "
                f"({resolution}, {resolution})"
            )
        print("Using phantom_override (skipping paper-breast load)")
        testimage = phantom_override.astype("float64")
    else:
        # Load phantom data
        print("Loading phantom data...")
        phantom1 = load(str(_DATA / "Phantom_Adipose.npy"))[imagenumber]
        phantom2 = load(str(_DATA / "Phantom_Fibroglandular.npy"))[imagenumber]
        phantom3 = load(str(_DATA / "Phantom_Calcification.npy"))[imagenumber]

        testimage = (0.5*phantom1 + 1.0*phantom2 + 2.0*phantom3).astype("float64")
        testimage = testimage[::mfact, ::mfact]*1.
    phimage = testimage*1.

    # Image parameters
    ximageside = 10.0
    yimageside = 10.0
    nx = int(512/mfact)
    ny = int(512/mfact)
    npix = nx*ny
    dx = ximageside/nx
    dy = yimageside/ny

    xar = arange(-ximageside/2. + dx/2, ximageside/2., dx)[:, newaxis]*ones([ny])
    yar = ones([nx, ny])*arange(-yimageside/2. + dy/2, yimageside/2., dy)
    rar = sqrt(xar**2 + yar**2)
    mask = phimage*0.
    mask[rar <= ximageside/2.] = 1.

    # Sinogram parameters
    radius = 50.0
    source_to_detector = 100.0
    srad = radius
    sd = source_to_detector
    slen = (50./180.)*pi
    slen0 = -slen/2.0
    ns0 = 25
    nu0 = 1024
    nviews = ns0
    nbins = nu0
    nrays = nbins*nviews
    # NOTE: epssc is deliberately NOT computed here. The noise calibration in
    # the data-generation block below may rewrite eps, and the two-channel
    # tolerances (epssc_hi/epssc_lo) are computed after that block. Fixing
    # single-channel's tolerance here would leave it on the pre-calibration eps
    # while two-channel used the calibrated one -- a ~137x tighter constraint
    # for single-channel, i.e. a rigged comparison. It is set after calibration.

    fanangle2 = arcsin((ximageside/2.)/radius)
    detectorlength = 2.*tan(fanangle2)*source_to_detector

    # Store larc in local scope for njit functions
    larc_local = larc

    # ========================================================================
    # PROJECTION/BACKPROJECTION OPERATORS
    # ========================================================================

    @njit
    def circularFanbeamProjection(image, sinogram):
        dx = ximageside/nx
        dy = yimageside/ny
        x0 = -ximageside/2.
        y0 = -yimageside/2.
        u0 = -detectorlength/2.
        du = detectorlength/nbins
        ds = slen/(nviews-larc_local)

        for sindex in range(nviews):
            s = sindex*ds + slen0
            xsource = radius*cos(s)
            ysource = radius*sin(s)
            xDetCenter = (radius - source_to_detector)*cos(s)
            yDetCenter = (radius - source_to_detector)*sin(s)
            eux = -sin(s)
            euy = cos(s)

            for uindex in range(nbins):
                u = u0 + (uindex + 0.5)*du
                xbin = xDetCenter + eux*u
                ybin = yDetCenter + euy*u
                xl = x0
                yl = y0
                xdiff = xbin - xsource
                ydiff = ybin - ysource
                xad = abs(xdiff)*dy
                yad = abs(ydiff)*dx

                if (xad > yad):
                    slope = ydiff/xdiff
                    travPixlen = dx*sqrt(1.0 + slope*slope)
                    yIntOld = ysource + slope*(xl - xsource)
                    iyOld = int(floor((yIntOld - y0)/dy))
                    raysum = 0.
                    for ix in range(nx):
                        x = xl + dx*(ix + 1.0)
                        yIntercept = ysource + slope*(x - xsource)
                        iy = int(floor((yIntercept - y0)/dy))
                        if iy == iyOld:
                            if ((iy >= 0) and (iy < ny)):
                                raysum = raysum + travPixlen*image[ix, iy]
                        else:
                            yMid = dy*(iy if iy > iyOld else iyOld) + yl
                            ydist1 = abs(yMid - yIntOld)
                            ydist2 = abs(yIntercept - yMid)
                            frac1 = ydist1/(ydist1 + ydist2)
                            frac2 = 1.0 - frac1
                            if ((iyOld >= 0) and (iyOld < ny)):
                                raysum = raysum + frac1*travPixlen*image[ix, iyOld]
                            if ((iy >= 0) and (iy < ny)):
                                raysum = raysum + frac2*travPixlen*image[ix, iy]
                        iyOld = iy
                        yIntOld = yIntercept
                else:
                    slopeinv = xdiff/ydiff
                    travPixlen = dy*sqrt(1.0 + slopeinv*slopeinv)
                    xIntOld = xsource + slopeinv*(yl - ysource)
                    ixOld = int(floor((xIntOld - x0)/dx))
                    raysum = 0.
                    for iy in range(ny):
                        y = yl + dy*(iy + 1.0)
                        xIntercept = xsource + slopeinv*(y - ysource)
                        ix = int(floor((xIntercept - x0)/dx))
                        if (ix == ixOld):
                            if ((ix >= 0) and (ix < nx)):
                                raysum = raysum + travPixlen*image[ix, iy]
                        else:
                            xMid = dx*(ix if ix > ixOld else ixOld) + xl
                            xdist1 = abs(xMid - xIntOld)
                            xdist2 = abs(xIntercept - xMid)
                            frac1 = xdist1/(xdist1 + xdist2)
                            frac2 = 1.0 - frac1
                            if ((ixOld >= 0) and (ixOld < nx)):
                                raysum = raysum + frac1*travPixlen*image[ixOld, iy]
                            if ((ix >= 0) and (ix < nx)):
                                raysum = raysum + frac2*travPixlen*image[ix, iy]
                        ixOld = ix
                        xIntOld = xIntercept
                sinogram[sindex, uindex] = raysum


    @njit
    def circularFanbeamBackProjection(sinogram, image):
        image.fill(0.)
        dx = ximageside/nx
        dy = yimageside/ny
        x0 = -ximageside/2.
        y0 = -yimageside/2.
        u0 = -detectorlength/2.
        du = detectorlength/nbins
        ds = slen/(nviews - larc_local)

        for sindex in range(nviews):
            s = sindex*ds + slen0
            xsource = radius*cos(s)
            ysource = radius*sin(s)
            xDetCenter = (radius - source_to_detector)*cos(s)
            yDetCenter = (radius - source_to_detector)*sin(s)
            eux = -sin(s)
            euy = cos(s)

            for uindex in range(nbins):
                sinoval = sinogram[sindex, uindex]
                u = u0 + (uindex + 0.5)*du
                xbin = xDetCenter + eux*u
                ybin = yDetCenter + euy*u
                xl = x0
                yl = y0
                xdiff = xbin - xsource
                ydiff = ybin - ysource
                xad = abs(xdiff)*dy
                yad = abs(ydiff)*dx

                if (xad > yad):
                    slope = ydiff/xdiff
                    travPixlen = dx*sqrt(1.0 + slope*slope)
                    yIntOld = ysource + slope*(xl - xsource)
                    iyOld = int(floor((yIntOld - y0)/dy))
                    for ix in range(nx):
                        x = xl + dx*(ix + 1.0)
                        yIntercept = ysource + slope*(x - xsource)
                        iy = int(floor((yIntercept - y0)/dy))
                        if iy == iyOld:
                            if ((iy >= 0) and (iy < ny)):
                                image[ix, iy] = image[ix, iy] + sinoval*travPixlen
                        else:
                            yMid = dy*(iy if iy > iyOld else iyOld) + yl
                            ydist1 = abs(yMid - yIntOld)
                            ydist2 = abs(yIntercept - yMid)
                            frac1 = ydist1/(ydist1 + ydist2)
                            frac2 = 1.0 - frac1
                            if ((iyOld >= 0) and (iyOld < ny)):
                                image[ix, iyOld] = image[ix, iyOld] + frac1*sinoval*travPixlen
                            if ((iy >= 0) and (iy < ny)):
                                image[ix, iy] = image[ix, iy] + frac2*sinoval*travPixlen
                        iyOld = iy
                        yIntOld = yIntercept
                else:
                    slopeinv = xdiff/ydiff
                    travPixlen = dy*sqrt(1.0 + slopeinv*slopeinv)
                    xIntOld = xsource + slopeinv*(yl - ysource)
                    ixOld = int(floor((xIntOld - x0)/dx))
                    for iy in range(ny):
                        y = yl + dy*(iy + 1.0)
                        xIntercept = xsource + slopeinv*(y - ysource)
                        ix = int(floor((xIntercept - x0)/dx))
                        if (ix == ixOld):
                            if ((ix >= 0) and (ix < nx)):
                                image[ix, iy] = image[ix, iy] + sinoval*travPixlen
                        else:
                            xMid = dx*(ix if ix > ixOld else ixOld) + xl
                            xdist1 = abs(xMid - xIntOld)
                            xdist2 = abs(xIntercept - xMid)
                            frac1 = xdist1/(xdist1 + xdist2)
                            frac2 = 1.0 - frac1
                            if ((ixOld >= 0) and (ixOld < nx)):
                                image[ixOld, iy] = image[ixOld, iy] + frac1*sinoval*travPixlen
                            if ((ix >= 0) and (ix < nx)):
                                image[ix, iy] = image[ix, iy] + frac2*sinoval*travPixlen
                        ixOld = ix
                        xIntOld = xIntercept

    # ========================================================================
    # GRADIENT OPERATORS
    # ========================================================================

    gmatx = zeros([nx, nx])
    for i in range(nx):
        gmatx[i, i] = -1.0
    for i in range(nx-1):
        gmatx[i, i+1] = 1.0

    gmaty = zeros([ny, ny])
    for i in range(ny):
        gmaty[i, i] = -1.0
    for i in range(ny-1):
        gmaty[i, i+1] = 1.0

    def gradx(image):
        return dot(gmatx, image)

    def grady(image):
        return array(dot(gmaty, image.T).T, order="C")

    def mdivx(image):
        return dot(gmatx.T, image)

    def mdivy(image):
        return array(dot(gmaty.T, image.T).T, order="C")

    def gradim(image):
        xgrad = image.copy()
        ygrad = image.copy()
        temp = image
        xgrad[:-1, :] = temp[1:, :] - temp[:-1, :]
        ygrad[:, :-1] = temp[:, 1:] - temp[:, :-1]
        xgrad[-1, :] = -1.0*temp[-1, :]
        ygrad[:, -1] = -1.0*temp[:, -1]
        return xgrad, ygrad

    # ========================================================================
    # FILTERING OPERATORS
    # ========================================================================

    nb0 = nbins
    blen0 = detectorlength
    db = blen0/nb0
    b00 = -blen0/2.
    uar = arange(b00 + db/2., b00 + blen0, db)*1.

    def hanning_window(uar, cutoffparm):
        uhanp = abs(b00)/cutoffparm
        han = 0.5*(1.0 + cos(pi*uar/uhanp))
        han[abs(uar) > uhanp] = 0.0
        return han

    ramp = abs(uar)
    W_sqrt_ramp = sqrt(ramp + 1e-12)

    F_single = W_sqrt_ramp

    han_lo = hanning_window(uar, cutoffparm_lo)
    han_hi = 1.0 - hanning_window(uar, cutoffparm)
    han_lo = clip(han_lo, 0.0, 1.0)
    han_hi = clip(han_hi, 0.0, 1.0)
    F_lo = W_sqrt_ramp * sqrt(han_lo)
    F_hi = W_sqrt_ramp * sqrt(han_hi)

    def R_fft_weight(sino, W):
        imft = fft.fft(sino, axis=1)
        pimft = (ones([nbins])*fft.fftshift(W))*imft
        res = (1.0*fft.ifft(pimft, axis=1).real)
        return res

    def R_lo(sino):
        return R_fft_weight(sino, F_lo)

    def R_hi(sino):
        return R_fft_weight(sino, F_hi)

    def fo(sinom):
        return R_fft_weight(sinom, F_single)

    # ========================================================================
    # DATA GENERATION
    # ========================================================================

    print("Generating sinogram data...")
    sinogram = zeros([nviews, nbins])
    truesino = sinogram*0.
    circularFanbeamProjection(phimage, truesino)

    # Poisson transmission noise. i0 (photons/ray) overrides the legacy module
    # globals addnoise/nph when given. Both arms below consume this one
    # `sinodata`, so the single- vs two-channel comparison is paired on the same
    # realization -- essential for tight statistics, and it is what makes a
    # per-realization difference meaningful rather than noise-on-noise.
    _i0 = float(i0) if i0 is not None else (float(nph) if addnoise else 0.0)
    noise_stats = {'i0': _i0, 'noise_seed': noise_seed}
    if _i0 > 0:
        # Independent of the power-iteration seed on purpose: statistics come
        # from varying noise_seed at fixed seed, so spread reflects measurement
        # noise rather than step-size jitter.
        nrng = np.random.default_rng(
            (int(noise_seed)*2_654_435_761 + 12345) % (2**63))
        counts = nrng.poisson(_i0*exp(-truesino))
        nzero = int((counts == 0).sum())
        sinodata = -log(maximum(counts, 1)/_i0)     # clamp: log(0) would be inf
        noise_stats['zero_count_frac'] = nzero/counts.size
        print(f"Poisson noise: i0={_i0:.3g}, seed={noise_seed}, "
              f"zero-count rays {nzero/counts.size:.2e}")
        if nzero/counts.size > 1e-3:
            print(f"  WARNING: {nzero/counts.size:.2%} of rays recorded zero "
                  f"photons and were clamped to 1; i0 is too low for this "
                  f"object and those line integrals are biased low.")
        if eps_mode == 'noise':
            # Calibrate eps from an INDEPENDENT draw, not the data draw: using
            # the realized noise would leak it into the reconstruction. With
            # noisy data the truth satisfies the constraint only to about the
            # filtered noise norm, so leaving eps at its noiseless value would
            # exclude the truth from the feasible set entirely.
            crng = np.random.default_rng(
                (int(noise_seed)*40_503 + 777) % (2**63))
            cal = -log(maximum(crng.poisson(_i0*exp(-truesino)), 1)/_i0)
            rn = sqrt((fo(cal - truesino)**2).sum())
            eps = eps_factor*rn/sqrt(nrays)
            eps_hi, eps_lo = eps, 1.25*eps
            print(f"  eps calibrated to noise: {eps:.6g}")
        elif eps_mode in ('noise_per_band', 'noise_flat'):
            crng = np.random.default_rng(
                (int(noise_seed)*40_503 + 777) % (2**63))
            # Each constraint gets a ball sized by the noise IT sees, not by
            # the single-channel noise. The 'noise' mode above sets
            # eps_lo = 1.25*eps from a single-channel calibration, but
            # ramp-filtered noise is ~99.5% high-band, so that ball comes out
            # ~20x the low-band noise in 2D (~80x in 3D) -- comparable to the
            # low-band SIGNAL, leaving the low channel free to discard
            # large-scale contrast. Harmless when eps is the noiseless 1e-3;
            # decisive once eps tracks the noise.
            #
            # The margin is not a chosen number either: each band's ball is
            # mean + k*sd of its own noise norm over `eps_cal_draws`
            # independent draws, so a band with few effective degrees of
            # freedom (the low band, and more so in 3D) earns a wider margin
            # automatically. Measured over 5 phantoms x 400 realizations, with
            # the calibration ball redrawn per realization exactly as the
            # runners do, k=4 with 20 draws leaves the truth infeasible in at
            # most 0.50% of realizations (Defrise; 0.00% everywhere else, and
            # 0.00% in the low band on every phantom). The two-channel arm's
            # joint rate equals the single arm's, because the high band carries
            # ~98% of the noise and so tracks the single-channel band closely.
            #
            # Note this makes the single and high balls TIGHTER than the flat
            # 1.1 of 'noise' mode (implied margins ~1.02-1.09), not looser.
            ops = {'single': fo, 'hi': R_hi, 'lo': R_lo}
            acc = {b: [] for b in ops}
            for _ in range(int(eps_cal_draws)):
                c = -log(maximum(crng.poisson(_i0*exp(-truesino)), 1)/_i0)
                d = c - truesino
                for b, op in ops.items():
                    acc[b].append(sqrt((op(d)**2).sum()))
            if int(eps_cal_draws) < 2:
                raise ValueError("eps_cal_draws must be >= 2: the margin is a "
                                 "sample sd, undefined for a single draw")
            ball = {b: (np.mean(v) + eps_cal_k*np.std(v, ddof=1))/sqrt(nrays)
                    for b, v in acc.items()}
            eps, eps_hi, eps_lo = ball['single'], ball['hi'], ball['lo']
            # Robustness handle, NOT a tuning knob: eps_lo_mult=1.0 is the rule
            # and is what every reported run uses. Sweeping it answers the only
            # question a reader can ask about a derived constant -- whether the
            # result depends on landing exactly on it.
            eps_lo = eps_lo * float(eps_lo_mult)
            if eps_mode == 'noise_flat':
                # The flat control. Same split, same filters, same steps, same
                # budget; the ONLY change is that both bands are held to the
                # single-channel radius instead of each band's own. Ramp-
                # filtered noise is ~99.5% high-band, so that radius is ~20x
                # the low band's own noise in 2D and the low constraint is
                # effectively inactive. Whatever the split is worth without
                # the per-band rule, it is worth here.
                eps_hi = eps_lo = eps
            _eps_label = ('flat, single-channel radius on both bands'
                          if eps_mode == 'noise_flat' else 'per-band')
            print(f"  eps {_eps_label} ({eps_cal_draws} draws, "
                  f"k={eps_cal_k}): single={eps:.6g} hi={eps_hi:.6g} "
                  f"lo={eps_lo:.6g} (lo/single={eps_lo/eps:.5f})")
        noise_stats['eps'] = eps
        # Persist what the arms were actually held to. Under per-band these
        # differ per band and are the numbers the whole comparison turns on, so
        # they must be auditable from the stored result, not just from stdout.
        noise_stats['eps_hi'] = eps_hi
        noise_stats['eps_lo'] = eps_lo
        noise_stats['eps_cal_draws'] = eps_cal_draws
        noise_stats['eps_cal_k'] = eps_cal_k
    else:
        sinodata = truesino*1.

    # Scaled tolerances, set AFTER any noise calibration so that both arms are
    # constrained by the same eps. epssc feeds single-channel; epssc_hi/lo are
    # derived from eps_hi/eps_lo further down.
    epssc = eps*sqrt(nrays)
    print(f"Tolerances: eps={eps:.6g}, eps_hi={eps_hi:.6g}, eps_lo={eps_lo:.6g}")

    xgrad_t, ygrad_t = gradim(phimage)
    gim = sqrt(xgrad_t**2 + ygrad_t**2)
    truetv = gim.sum()
    print(f"Ground truth TV: {truetv:.2f}")

    # ========================================================================
    # COMPUTE OPERATOR NORMS
    # ========================================================================

    print("Computing operator norms...")

    xim = randn(nx, ny)
    xim *= mask
    npower = 50
    worksino = truesino*0.

    for i in range(npower):
        circularFanbeamProjection(xim, worksino)
        worksino_f = fo(worksino)
        xim.fill(0.)
        worksino_f = fo(worksino_f)
        circularFanbeamBackProjection(worksino_f, xim)
        xim *= mask
        xnorm2 = sqrt((xim**2.).sum())
        xim /= (xnorm2 + 1e-12)

    snorm = sqrt(xnorm2 + 1e-12)
    nusino = 1./snorm

    xim = randn(nx, ny)
    xim *= mask
    for i in range(npower):
        xg = gradx(xim)
        xim.fill(0.)
        xim = mdivx(xg)
        xim *= mask
        xnorm2 = sqrt((xim**2.).sum())
        xim /= (xnorm2 + 1e-12)
    gnorm = sqrt(xnorm2 + 1e-12)
    nuxgrad = nuxfact/gnorm

    xim = randn(nx, ny)
    xim *= mask
    for i in range(npower):
        yg = grady(xim)
        xim.fill(0.)
        xim = mdivy(yg)
        xim *= mask
        xnorm2 = sqrt((xim**2.).sum())
        xim /= (xnorm2 + 1e-12)
    gnorm = sqrt(xnorm2 + 1e-12)
    nuygrad = nuyfact/gnorm

    # ========================================================================
    # SINGLE-CHANNEL RECONSTRUCTION
    # ========================================================================

    print("\nRunning single-channel...")

    sinodata_single = fo(sinodata)
    sinodatasc_single = nusino*sinodata_single

    xim = randn(nx, ny)
    xim *= mask
    xim1 = xim*0.
    npower = 200
    worksino = truesino*0.

    for i in range(npower):
        circularFanbeamProjection(xim, worksino)
        worksino_f = fo(worksino)
        worksino_f *= nusino
        xg = gradx(xim)
        xg *= nuxgrad
        yg = grady(xim)
        yg *= nuygrad
        yim = l1f*xim
        mag1 = sqrt((yim**2).sum() + (yg**2).sum() + (xg**2).sum() + (worksino_f**2).sum())

        if mag1 > 0:
            yim /= mag1
            yg /= mag1
            xg /= mag1
            worksino_f /= mag1

        xim1.fill(0.)
        worksino_f = fo(worksino_f)
        circularFanbeamBackProjection(worksino_f, xim1)
        xim1 *= (nusino*mask)
        xim2 = mdivx(xg)
        xim2 *= (nuxgrad*mask)
        xim3 = mdivy(yg)
        xim3 *= (nuygrad*mask)
        xim = xim1 + xim2 + xim3 + l1f*yim
        mag2 = sqrt((xim**2.).sum())
        if mag2 > 0:
            xim /= mag2

    totalnorm_single = (mag1 + mag2)*0.5
    sig_single = stepbalance/totalnorm_single
    tau_single = 1./(totalnorm_single*stepbalance)
    print(f"  Total norm: {totalnorm_single:.4f}, sig: {sig_single:.6f}, tau: {tau_single:.6f}")

    # Initialize
    xim = zeros([nx, ny])
    yim = xim*0.
    xbarim = xim*0.
    wimp = xim*0.
    ysino_single = zeros([nviews, nbins])
    ygradx = zeros([nx, ny])
    ygrady = zeros([nx, ny])

    ierrs_single = []
    derrs_single = []
    tvs_single = []
    snapshots_single = {}
    istops = [1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500]
    # Long runs (the 5000-iteration collapse study) would otherwise print
    # nothing after iteration 500.
    istops += list(range(1000, itermax + 1, 500))
    theta = 1.0
    start_time = time.time()

    for itr in range(1, itermax + 1):
        ysinoold = ysino_single*1.
        ygradxold = ygradx*1.
        ygradyold = ygrady*1.
        yimold = yim*1.

        wimp.fill(0.)
        worksino = fo(ysino_single)
        circularFanbeamBackProjection(worksino, wimp)
        wimp *= nusino
        wimp *= mask
        wimqx = mdivx(ygradx)
        wimqx *= nuxgrad
        wimqx *= mask
        wimqy = mdivy(ygrady)
        wimqy *= nuygrad
        wimqy *= mask
        wiml1 = l1f*yim

        ximold = xim*1.
        xim = xim - tau_single*(wimp + wimqx + wimqy + wiml1)
        xim[xim < 0.0] = 0.
        xbarim = xim + theta*(xim - ximold)

        worksino = zeros([nviews, nbins])
        circularFanbeamProjection(xbarim, worksino)
        worksino = fo(worksino)
        worksino *= nusino
        resid = worksino - sinodatasc_single
        wdist = sqrt((resid**2).sum())
        wdistn = (wdist/nusino)/sqrt(1.*nviews*nbins)
        derrs_single.append(wdistn)

        ysino_single = ysino_single + sig_single*resid
        ymag = sqrt((ysino_single**2).sum())
        if ymag - sig_single*nusino*epssc > 0:
            ysino_single *= (ymag - sig_single*nusino*epssc)/ymag
        else:
            ysino_single *= 0.

        tgx = gradx(xbarim)
        tgx *= nuxgrad
        ptilx = ygradx + sig_single*tgx
        ptilmag = maximum(sqrt(ptilx**2), (2.-alpha))
        ygradx = (2.-alpha)*ptilx/ptilmag

        tgy = grady(xbarim)
        tgy *= nuygrad
        ptily = ygrady + sig_single*tgy
        ptilmag = maximum(sqrt(ptily**2), (alpha))
        ygrady = alpha*ptily/ptilmag

        tl1 = l1f*xbarim
        ptil1 = yim + sig_single*tl1
        ptilmag = maximum(sqrt(ptil1**2), (beta))
        yim = beta*ptil1/maximum(ptilmag, 1.e-10)

        tgx_log, tgy_log = gradim(xbarim)
        tvc = sqrt((tgx_log**2 + tgy_log**2)).sum()
        tvs_single.append(tvc)

        ygradx = ygradxold - rho*(ygradxold - ygradx)
        ygrady = ygradyold - rho*(ygradyold - ygrady)
        ysino_single = ysinoold - rho*(ysinoold - ysino_single)
        yim = yimold - rho*(yimold - yim)
        xim = ximold - rho*(ximold - xim)

        idist = sqrt(((xbarim - phimage)**2).sum()/(nx*ny))
        ierrs_single.append(idist)

        if itr in snapshot_iters:
            snapshots_single[itr] = xbarim.copy()

        if itr in istops:
            print(f"  Iter {itr}: data_err={derrs_single[-1]:.6f}, img_err={ierrs_single[-1]:.6f}, TV={tvs_single[-1]:.2f}")

    single_time = time.time() - start_time
    xbarim_single = xbarim.copy()

    # ========================================================================
    # TWO-CHANNEL RECONSTRUCTION
    # ========================================================================

    print("Running two-channel...")

    sinodata_lo = R_lo(sinodata)
    sinodata_hi = R_hi(sinodata)
    sinodata_lo_sc = nusino*sinodata_lo
    sinodata_hi_sc = nusino*sinodata_hi

    xim = randn(nx, ny)
    xim *= mask
    xim1 = xim*0.
    npower = 200
    worksino = truesino*0.

    for i in range(npower):
        circularFanbeamProjection(xim, worksino)
        s_hi = R_hi(worksino)
        s_lo = R_lo(worksino)
        s_hi *= nusino
        s_lo *= nusino

        xg = gradx(xim)
        xg *= nuxgrad
        yg = grady(xim)
        yg *= nuygrad
        yim_loc = l1f*xim

        mag1 = sqrt((yim_loc**2).sum() + (yg**2).sum() + (xg**2).sum() + (s_hi**2).sum() + (s_lo**2).sum())

        if mag1 > 0:
            yim_loc /= mag1
            yg /= mag1
            xg /= mag1
            s_hi /= mag1
            s_lo /= mag1

        xim1.fill(0.)
        imtmp = xim1*0.
        circularFanbeamBackProjection(s_hi, imtmp)
        xim1 += imtmp
        imtmp.fill(0.0)
        circularFanbeamBackProjection(s_lo, imtmp)
        xim1 += imtmp
        xim1 *= (nusino*mask)

        xim2 = mdivx(xg)
        xim2 *= (nuxgrad*mask)
        xim3 = mdivy(yg)
        xim3 *= (nuygrad*mask)
        xim = xim1 + xim2 + xim3 + l1f*yim_loc
        mag2 = sqrt((xim**2.).sum())
        if mag2 > 0:
            xim /= mag2

    # Both arms share the single-channel primal step and high-band dual step,
    # so the two-channel iteration is certified at exactly the single-channel
    # boundary and s is the only thing that moves the low band. The two-channel
    # power iteration above is kept so the random stream is unchanged; its norm
    # is no longer used, because it was computed at unit low-band weight and
    # gave tau*sigma_hi*lambda_max(M(s)) = 1.077 at s=4.
    totalnorm_two = (mag1 + mag2)*0.5
    tau_two = tau_single
    sig_hi = sig_single
    sig_lo = sigma_lo_scale*sig_hi

    epssc_hi = eps_hi*sqrt(nrays)
    epssc_lo = eps_lo*sqrt(nrays)
    print(f"  Total norm: {totalnorm_two:.4f}, sig_hi: {sig_hi:.6f}, sig_lo: {sig_lo:.6f}, tau: {tau_two:.6f}")

    # Initialize
    xim = zeros([nx, ny])
    yim = xim*0.
    xbarim = xim*0.
    wimp = xim*0.
    ysino_hi = zeros([nviews, nbins])
    ysino_lo = zeros([nviews, nbins])
    ygradx = zeros([nx, ny])
    ygrady = zeros([nx, ny])

    ierrs_two = []
    derrs_two = []
    tvs_two = []
    snapshots_two = {}
    theta = 1.0
    start_time = time.time()

    for itr in range(1, itermax + 1):
        ysinoold_hi = ysino_hi*1.
        ysinoold_lo = ysino_lo*1.
        ygradxold = ygradx*1.
        ygradyold = ygrady*1.
        yimold = yim*1.

        wimp.fill(0.)
        imtmp = zeros_like(xim)
        circularFanbeamBackProjection(R_hi(ysino_hi), imtmp)
        wimp += imtmp
        imtmp.fill(0.)
        circularFanbeamBackProjection(R_lo(ysino_lo), imtmp)
        wimp += imtmp
        wimp *= nusino
        wimp *= mask

        wimqx = mdivx(ygradx)
        wimqx *= nuxgrad
        wimqx *= mask
        wimqy = mdivy(ygrady)
        wimqy *= nuygrad
        wimqy *= mask
        wiml1 = l1f*yim

        ximold = xim*1.
        xim = xim - tau_two*(wimp + wimqx + wimqy + wiml1)
        xim[xim < 0.0] = 0.
        xbarim = xim + theta*(xim - ximold)

        worksino = zeros([nviews, nbins])
        circularFanbeamProjection(xbarim, worksino)
        Ax_hi = R_hi(worksino)
        Ax_lo = R_lo(worksino)
        Ax_hi *= nusino
        Ax_lo *= nusino

        resid_hi = Ax_hi - sinodata_hi_sc
        resid_lo = Ax_lo - sinodata_lo_sc
        derr = sqrt(((resid_hi/nusino)**2).sum() + ((resid_lo/nusino)**2).sum())/sqrt(1.*nviews*nbins)
        derrs_two.append(derr)

        ysino_hi = ysino_hi + sig_hi*resid_hi
        ymag_hi = sqrt((ysino_hi**2).sum())
        if ymag_hi - sig_hi*nusino*epssc_hi > 0:
            ysino_hi *= (ymag_hi - sig_hi*nusino*epssc_hi)/ymag_hi
        else:
            ysino_hi *= 0.0

        ysino_lo = ysino_lo + sig_lo*resid_lo
        ymag_lo = sqrt((ysino_lo**2).sum())
        if ymag_lo - sig_lo*nusino*epssc_lo > 0:
            ysino_lo *= (ymag_lo - sig_lo*nusino*epssc_lo)/ymag_lo
        else:
            ysino_lo *= 0.0

        tgx = gradx(xbarim)
        tgx *= nuxgrad
        ptilx = ygradx + sig_hi*tgx
        ptilmag = maximum(sqrt(ptilx**2), (2.-alpha))
        ygradx = (2.-alpha)*ptilx/ptilmag

        tgy = grady(xbarim)
        tgy *= nuygrad
        ptily = ygrady + sig_hi*tgy
        ptilmag = maximum(sqrt(ptily**2), (alpha))
        ygrady = alpha*ptily/ptilmag

        tl1 = l1f*xbarim
        ptil1 = yim + sig_hi*tl1
        ptilmag = maximum(sqrt(ptil1**2), (beta))
        yim = beta*ptil1/maximum(ptilmag, 1.e-10)

        tgx_log, tgy_log = gradim(xbarim)
        tvc = sqrt((tgx_log**2 + tgy_log**2)).sum()
        tvs_two.append(tvc)

        ygradx = ygradxold - rho*(ygradxold - ygradx)
        ygrady = ygradyold - rho*(ygradyold - ygrady)
        ysino_hi = ysinoold_hi - rho*(ysinoold_hi - ysino_hi)
        ysino_lo = ysinoold_lo - rho*(ysinoold_lo - ysino_lo)
        yim = yimold - rho*(yimold - yim)
        xim = ximold - rho*(ximold - xim)

        idist = sqrt(((xbarim - phimage)**2).sum()/(nx*ny))
        ierrs_two.append(idist)

        if itr in snapshot_iters:
            snapshots_two[itr] = xbarim.copy()

        if itr in istops:
            print(f"  Iter {itr}: data_err={derrs_two[-1]:.6f}, img_err={ierrs_two[-1]:.6f}, TV={tvs_two[-1]:.2f}")

    two_time = time.time() - start_time
    xbarim_two = xbarim.copy()

    print(f"  Single-channel: {single_time:.1f}s, final RMSE={ierrs_single[-1]:.6f}")
    print(f"  Two-channel: {two_time:.1f}s, final RMSE={ierrs_two[-1]:.6f}")

    return {
        'resolution': resolution,
        'ierrs_single': ierrs_single,
        'ierrs_two': ierrs_two,
        'final_rmse_single': ierrs_single[-1],
        'final_rmse_two': ierrs_two[-1],
        'single_time': single_time,
        'two_time': two_time,
        'xbarim_single': xbarim_single,
        'xbarim_two': xbarim_two,
        'phimage': phimage,
        'truetv': truetv,
        'snapshots_single': snapshots_single,
        'snapshots_two': snapshots_two,
        # Convergence certificates: data-constraint residual and TV per
        # iteration. Computed by the loops above; previously discarded.
        'derrs_single': derrs_single,
        'derrs_two': derrs_two,
        'tvs_single': tvs_single,
        'tvs_two': tvs_two,
        # Step sizes / operator norms actually used, so a run can be audited
        # (and reproducibility of the norms checked) without re-deriving them.
        'itermax': itermax,
        'seed': seed,
        'sigma_lo_scale': sigma_lo_scale,
        'eps': eps, 'eps_hi': eps_hi, 'eps_lo': eps_lo,
        'noise': noise_stats,
        'cutoffparm': cutoffparm, 'cutoffparm_lo': cutoffparm_lo,
        'totalnorm_single': totalnorm_single,
        'totalnorm_two': totalnorm_two,
        'sig_single': sig_single, 'tau_single': tau_single,
        'sig_hi': sig_hi, 'sig_lo': sig_lo, 'tau_two': tau_two,
        'nusino': nusino,
    }


def main():
    parser = argparse.ArgumentParser(description='Multi-resolution DTV comparison')
    parser.add_argument('--force', action='store_true', help='Force recomputation')
    args = parser.parse_args()

    if not args.force and os.path.exists(CACHE_FILE):
        print(f"\nFound cached results in '{CACHE_FILE}'")
        print("Loading cached results (use --force to recompute)...\n")
        try:
            with open(CACHE_FILE, 'rb') as f:
                all_results = pickle.load(f)
            run_reconstruction = False
            print("Cached results loaded!")
        except Exception as e:
            print(f"Error loading cache: {e}. Running full reconstruction...")
            run_reconstruction = True
            all_results = {}
    else:
        if args.force:
            print("\n--force specified, running full reconstruction...")
        run_reconstruction = True
        all_results = {}

    if run_reconstruction:
        for mfact in MFACT_VALUES:
            resolution = int(512/mfact)
            result = run_reconstruction_for_mfact(mfact)
            all_results[resolution] = result

        print(f"\nSaving results to '{CACHE_FILE}'...")
        with open(CACHE_FILE, 'wb') as f:
            pickle.dump(all_results, f)
        print("Results saved!")

    print("\n" + "="*60)
    print("RMSE COMPARISON TABLE")
    print("="*60)

    print("\n| Resolution | Single-Channel RMSE | Two-Channel RMSE | Improvement |")
    print("|------------|---------------------|------------------|-------------|")

    for res in [512, 256, 128]:
        r = all_results[res]
        improvement = (r['final_rmse_single'] - r['final_rmse_two']) / r['final_rmse_single'] * 100
        print(f"| {res}x{res}    | {r['final_rmse_single']:.6f}            | {r['final_rmse_two']:.6f}         | {improvement:+.2f}%      |")

    with open(RESULTS_DIR + 'rmse_table.txt', 'w') as f:
        f.write("RMSE Comparison: Single-Channel vs Two-Channel DTV\n")
        f.write("="*55 + "\n\n")
        f.write("| Resolution | Single-Channel RMSE | Two-Channel RMSE | Improvement |\n")
        f.write("|------------|---------------------|------------------|-------------|\n")
        for res in [512, 256, 128]:
            r = all_results[res]
            improvement = (r['final_rmse_single'] - r['final_rmse_two']) / r['final_rmse_single'] * 100
            f.write(f"| {res}x{res}    | {r['final_rmse_single']:.6f}            | {r['final_rmse_two']:.6f}         | {improvement:+.2f}%      |\n")

    print(f"\nTable saved to '{RESULTS_DIR}rmse_table.txt'")

    print("\nGenerating three-subplot figure...")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))

    for idx, res in enumerate([512, 256, 128]):
        ax = axes[idx]
        r = all_results[res]

        iterations = range(1, len(r['ierrs_single']) + 1)

        ax.semilogy(iterations, r['ierrs_single'], 'r-', linewidth=1.5, label='Single-Channel')
        ax.semilogy(iterations, r['ierrs_two'], 'b-', linewidth=1.5, label='Two-Channel')

        ax.set_xlabel('Iteration', fontsize=10)
        if idx == 0:
            ax.set_ylabel('Image RMSE', fontsize=10)
        ax.set_title(f'{res}x{res}', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, which='both')
        ax.legend(fontsize=8, loc='upper right')

        ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(RESULTS_DIR + 'convergence_subplots.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {RESULTS_DIR}convergence_subplots.png")

    print("Generating combined single-plot figure...")

    fig, ax = plt.subplots(figsize=(5, 4))

    colors = {'512': '#1f77b4', '256': '#ff7f0e', '128': '#2ca02c'}

    for res in [512, 256, 128]:
        r = all_results[res]
        iterations = range(1, len(r['ierrs_single']) + 1)

        ax.semilogy(iterations, r['ierrs_single'],
                    color=colors[str(res)], linestyle='-', linewidth=1.5,
                    label=f'{res}x{res} Single')
        ax.semilogy(iterations, r['ierrs_two'],
                    color=colors[str(res)], linestyle='--', linewidth=1.5,
                    label=f'{res}x{res} Two-Ch')

    ax.set_xlabel('Iteration', fontsize=10)
    ax.set_ylabel('Image RMSE', fontsize=10)
    ax.set_title('Convergence Comparison', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(fontsize=8, loc='upper right', ncol=2)
    ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(RESULTS_DIR + 'convergence_combined.png', dpi=300, bbox_inches='tight')


if __name__ == "__main__":
    main()
