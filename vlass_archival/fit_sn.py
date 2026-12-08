"""Fit SN 2018ivc as a beam-shaped point source on top of a smooth M77 background.

Usage: python fit_sn.py <fits> [<fits> ...]
"""
import sys
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from scipy.optimize import least_squares

SN = SkyCoord(40.67198333, -0.00886667, unit="deg")
M77 = SkyCoord("02h42m40.71s", "-00d00m47.9s")


def load(path):
    h = fits.open(path)[0]
    d = np.squeeze(h.data) * 1e3  # mJy/beam
    w = WCS(h.header).celestial
    pix = abs(h.header["CDELT1"]) * 3600
    bmaj, bmin = h.header["BMAJ"] * 3600, h.header["BMIN"] * 3600
    bpa = np.deg2rad(h.header["BPA"])
    return d, w, pix, bmaj, bmin, bpa


def beam(x, y, x0, y0, bmaj, bmin, bpa):
    # BPA is east of north; image x increases to the west (RA decreases) for standard WCS,
    # so build in sky offsets: east = -(x-x0), north = (y-y0).
    e, n = -(x - x0), (y - y0)
    a, b = bmaj / 2.3548, bmin / 2.3548
    u = e * np.sin(bpa) + n * np.cos(bpa)   # along major axis
    v = e * np.cos(bpa) - n * np.sin(bpa)
    return np.exp(-0.5 * ((u / a) ** 2 + (v / b) ** 2))


def far_rms(d, x, y, pix):
    yy, xx = np.mgrid[: d.shape[0], : d.shape[1]]
    r = np.hypot(xx - x, yy - y) * pix
    ring = d[(r > 150) & (r < 300)]
    ring = ring[np.isfinite(ring)]
    return 1.4826 * np.median(np.abs(ring - np.median(ring)))


def fit(path, rad_arcsec, bg_order):
    d, w, pix, bmaj, bmin, bpa = load(path)
    xs, ys = (float(v) for v in w.world_to_pixel(SN))
    yy, xx = np.mgrid[: d.shape[0], : d.shape[1]]
    m = (np.hypot(xx - xs, yy - ys) * pix < rad_arcsec) & np.isfinite(d)
    X, Y, Z = (xx[m] - xs) * pix, (yy[m] - ys) * pix, d[m]   # arcsec offsets from SN

    def terms(X, Y):
        t = [np.ones_like(X), X, Y]
        if bg_order >= 2:
            t += [X * X, X * Y, Y * Y]
        return np.array(t)

    T = terms(X, Y)

    def model(p):
        amp, dx, dy = p[:3]
        return amp * beam(X, Y, dx, dy, bmaj, bmin, bpa) + p[3:] @ T

    p0 = np.r_[np.nanmax(Z) - np.median(Z), 0, 0, np.median(Z), np.zeros(len(T) - 1)]
    lo = np.r_[-np.inf, -1.5, -1.5, np.full(len(T), -np.inf)]
    hi = np.r_[np.inf, 1.5, 1.5, np.full(len(T), np.inf)]
    r = least_squares(lambda p: model(p) - Z, p0, bounds=(lo, hi))
    resid = r.fun
    dof = len(Z) - len(r.x)
    s2 = np.sum(resid ** 2) / dof
    cov = np.linalg.pinv(r.jac.T @ r.jac) * s2
    # pixels are correlated across a beam: inflate errors by sqrt(pixels per beam)
    npb = 1.1331 * bmaj * bmin / pix ** 2
    err = np.sqrt(np.diag(cov)) * np.sqrt(npb)
    amp, dx, dy = r.x[:3]
    bg_at_sn = r.x[3]
    return dict(amp=amp, amp_err=err[0], dx=dx, dy=dy, bg=bg_at_sn,
                resid_rms=np.std(resid), far_rms=far_rms(d, xs, ys, pix),
                sep_m77=SN.separation(M77).arcsec)


if __name__ == "__main__":
  for path in sys.argv[1:]:
    print(f"\n== {path}")
    for rad in (5, 7, 10):
        for order in (1, 2):
            f = fit(path, rad, order)
            print(f"  r<{rad:2d}\" bg=poly{order}: S_peak = {f['amp']:6.2f} ± {f['amp_err']:.2f} mJy/bm"
                  f"  offset=({f['dx']:+.2f}\",{f['dy']:+.2f}\")  bg@SN={f['bg']:6.2f}"
                  f"  resid_rms={f['resid_rms']:.2f}  far_rms={f['far_rms']:.2f}")
