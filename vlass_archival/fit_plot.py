"""Forced-position fits + data/model/residual figure. Usage: python fit_plot.py out.png <fits>..."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
from fit_sn import load, beam, SN, M77

out, paths = sys.argv[1], sys.argv[2:]
fig, axs = plt.subplots(len(paths), 3, figsize=(10, 3.3 * len(paths)))
for row, path in zip(np.atleast_2d(axs), paths):
    d, w, pix, bmaj, bmin, bpa = load(path)
    xs, ys = (float(v) for v in w.world_to_pixel(SN))
    xm, ym = (float(v) for v in w.world_to_pixel(M77))
    yy, xx = np.mgrid[: d.shape[0], : d.shape[1]]
    X, Y = (xx - xs) * pix, (yy - ys) * pix
    m = (np.hypot(X, Y) < 7) & np.isfinite(d)
    T = np.array([np.ones(m.sum()), X[m], Y[m], X[m]**2, X[m]*Y[m], Y[m]**2])
    B = beam(X[m], Y[m], 0, 0, bmaj, bmin, bpa)
    A = np.vstack([B, T]).T                       # linear: amp + quadratic bg, position fixed at SN
    p, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    res = d[m] - A @ p
    npb = 1.1331 * bmaj * bmin / pix**2
    cov = np.linalg.pinv(A.T @ A) * np.sum(res**2) / (m.sum() - A.shape[1])
    err = np.sqrt(cov[0, 0] * npb)
    print(f"{path}: forced S_peak = {p[0]:.2f} ± {err:.2f} mJy/bm (bg@SN {p[1]:.2f}, resid rms {res.std():.2f})")
    model = np.full(d.shape, np.nan); model[m] = A @ p
    resid = np.full(d.shape, np.nan); resid[m] = res
    h = int(25 / pix); sl = (slice(int(ys) - h, int(ys) + h), slice(int(xs) - h, int(xs) + h))
    ext = [-25, 25, -25, 25]
    for ax, img, t in zip(row, (d, model, resid), ("data", "model (SN beam + quad bg)", "residual")):
        im = ax.imshow(img[sl], origin="lower", extent=ext,
                       vmin=-3, vmax=15, cmap="inferno")
        ax.add_patch(plt.Circle((0, 0), 7, fill=False, color="cyan", ls="--"))
        ax.plot((xm - xs) * pix, (ym - ys) * pix, "w+", ms=10)
        ax.set_title(f"{path.split('_', 1)[1][:-5]}: {t}", fontsize=9)
        ax.set_xlabel('x offset (")'); ax.set_ylabel('y offset (")')
    fig.colorbar(im, ax=row, label="mJy/beam", shrink=0.8)
fig.savefig(out, dpi=120)
