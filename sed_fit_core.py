"""Core fitting code for the final single-epoch radio SED fits (1365-2664 d).

Used by `run_sed_fits.py` (heavy runs, one variant per call) and
`figure_notebooks/sed_fits_final.ipynb` (loads saved results, comparison, figures).
Method and decisions: CLAUDE_radio_SOP.md, "Final single-epoch SED fits".

Model: n components (SSA, Nayana et al. 2022 form, or FFA external screen), one optically
thin spectral index alpha per epoch shared by all components (F_nu ∝ nu^-alpha). Fit vector
theta = [alpha, log F_1..n, log nu_1, dlog nu_2..n] (+ [a, b] for the joint 2474+2549 epoch);
the leading alpha is dropped when alpha is fixed (`fixa` not None). F in mJy, nu in GHz.

Parameterized in alpha, not p, since 2026-12-08 (user decision): the alpha-p relation depends
on whether the band is above the cooling break (alpha = (p-1)/2 uncooled, p/2 cooled). The SSA
kernel's optically thick-to-thin transition needs a p; it uses the uncooled p = 2 alpha + 1.
Results tables give alpha plus p under both relations (p_uncooled, p_cooled).
Results saved before this change (tags freep, pX.Y, pglobal_*) are p-based; `load_variant`
converts them to alpha on load. The p-based code is in git history (commit ad4f84d).
"""
import itertools
import pickle
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import least_squares

DATA = "data/radio_18ivc_data.csv"          # relative to the repo root
OUT_PARAMS = "model_params"
N_SIM = 2000            # bootstrap simulations per n -> n+1 test
P_THRESH = 0.0027       # 3 sigma
DCHI2_FFA = 4.0         # FFA combination must beat best all-SSA by this much
N_START = 40            # multi-start count for fits to the real data
N_START_SIM = 3         # random starts per fit inside the bootstrap (plus the real-data best-fit seed); 6 was too slow for 2->3 tests
A_BOUNDS = (0.25, 2.0)  # free-alpha range (= p 1.5-5.0 uncooled, the old p bounds)
A_GRID = np.round(np.arange(0.30, 1.9001, 0.025), 4)   # alpha profile grid (= old p grid 1.6-4.8)
T_REF_JOINT = 2474.0

# Epochs: exact session phases (days). VLASS (2561) and Mutie et al. 2022 (1217) excluded by construction.
EPOCHS = {
    "1365": dict(phases=[1313.0, 1363.2, 1364.4, 1365.1, 1369.1, 1369.2], joint=False),
    "1715": dict(phases=[1688.1, 1689.9, 1702.2, 1712.0, 1720.0, 1738.0, 1758.0], joint=False),
    "2156": dict(phases=[2154.0, 2155.0, 2158.0, 2162.0], joint=False),
    "2474+2549": dict(phases=[2471.0, 2476.0, 2480.0, 2549.0], joint=True,
                      sessions={2474.0: [2471.0, 2476.0, 2480.0], 2549.0: [2549.0]}),
    "2664": dict(phases=[2659.0, 2664.0, 2668.0], joint=False),
}


def load_epochs(repo_root="."):
    data = pd.read_csv(f"{repo_root}/{DATA}")
    for name, ep in EPOCHS.items():
        sel = data[data.phase.isin(ep["phases"])].sort_values("freq")
        assert set(sel.phase) == set(ep["phases"]), name
        ep["df"] = sel.reset_index(drop=True)
    return EPOCHS


def epoch_arrays(ep):
    df = ep["df"]
    t = None
    if ep["joint"]:
        sess = {ph: s for s, phs in ep["sessions"].items() for ph in phs}
        t = df.phase.map(sess).values.astype(float)
    return df.freq.values, df.flux.values, df.flux_err.values, t


# ---------------------------------------------------------------- models
def ssa(nu, F, nup, alpha):
    # Nayana et al. 2022 form (same as functions.F_SSA_Nayana), with -expm1 for numerical stability.
    # tau = (nu/nu_p)^-(alpha + 5/2), i.e. -(p+4)/2 with the uncooled p = 2 alpha + 1.
    x = nu / nup
    return 1.582 * F * x**2.5 * (-np.expm1(-x**(-(alpha + 2.5))))


def ffa(nu, F, nuff, alpha):
    # External free-free screen (Weiler et al. 1986/2002 form at one epoch): tau = (nu/nu_ff)^-2.1;
    # intrinsic optically thin synchrotron nu^-alpha. F = unabsorbed flux at nu_ff (observed F/e there).
    x = nu / nuff
    return F * x**(-alpha) * np.exp(-x**-2.1)


KERNEL = {"S": ssa, "F": ffa}


def unpack(theta, n, joint=False, fixa=None):
    th = np.r_[fixa, theta] if fixa is not None else np.asarray(theta)
    alpha = th[0]
    F = 10**th[1:1 + n]
    nu = 10**np.cumsum(th[1 + n:1 + 2 * n])
    ab = th[1 + 2 * n:1 + 2 * n + 2] if joint else (0.0, 0.0)
    return alpha, F, nu, ab


def model(theta, nu, types, t=None, fixa=None):
    n = len(types)
    joint = t is not None
    alpha, F, nup, (a, b) = unpack(theta, n, joint, fixa)
    tr = (t / T_REF_JOINT) if joint else 1.0
    return sum(KERNEL[ty](nu, F[i] * tr**a, nup[i] * tr**b, alpha) for i, ty in enumerate(types))


def bounds(n, joint=False, fixa=None):
    lo = [A_BOUNDS[0]] + [-2.0] * n + [np.log10(0.3)] + [0.0] * (n - 1)
    hi = [A_BOUNDS[1]] + [2.5] * n + [np.log10(300.0)] + [3.0] * (n - 1)
    if joint:
        lo += [-15.0, -15.0]   # a, b
        hi += [15.0, 0.0]      # b <= 0: turnover frequencies can only move down
    lo, hi = np.array(lo), np.array(hi)
    return (lo[1:], hi[1:]) if fixa is not None else (lo, hi)


def n_params(n, joint=False, fixa=None):
    return 2 * n + (0 if fixa is not None else 1) + (2 if joint else 0)


def random_start(n, joint, rng, fixa=None):
    lognu = np.sort(rng.uniform(np.log10(0.5), np.log10(200.0), n))
    # alpha in [0.5, 1.25] (= old p start range 2.0-3.5; same draws, so same starting points)
    th = np.r_[rng.uniform(0.5, 1.25), rng.uniform(-0.5, 1.5, n), lognu[0], np.diff(lognu)]
    if joint:
        th = np.r_[th, rng.uniform(-3, 3), rng.uniform(-3, 0)]
    return th[1:] if fixa is not None else th


def fit(nu, f, e, types, t=None, fixa=None, n_start=N_START, seeds=(), rng=None):
    rng = rng if rng is not None else np.random.default_rng(1)
    n, joint = len(types), t is not None
    lo, hi = bounds(n, joint, fixa)
    starts = [np.asarray(s, float) for s in seeds] + [random_start(n, joint, rng, fixa) for _ in range(n_start)]
    best = None
    for th in starts:
        th = np.clip(th, lo + 1e-6, hi - 1e-6)
        r = least_squares(lambda x: (model(x, nu, types, t, fixa) - f) / e, th, bounds=(lo, hi), method="trf")
        if best is None or r.cost < best.cost:
            best = r
    best.chi2 = 2 * best.cost
    return best


def type_combos(n):
    return ["".join(c) for c in itertools.product("SF", repeat=n)]


def info_criteria(chi2, k, N):
    aicc = chi2 + 2 * k + (2 * k * (k + 1) / (N - k - 1) if N - k - 1 > 0 else np.nan)
    bic = chi2 + k * np.log(N)
    return aicc, bic


def param_errors(r):
    try:
        cov = np.linalg.inv(r.jac.T @ r.jac)
        return cov, np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        return None, np.full(len(r.x), np.nan)


# ---------------------------------------------------------------- bootstrap
def sim_stat(nu, f_model, e, t, n, seed, seeds_by_type, fixa):
    """One simulated Delta chi2 = min_types chi2(n) - min_types chi2(n+1).

    Takes plain arrays (not the fit objects) so the payload sent to each worker is small.
    """
    rng = np.random.default_rng(seed)
    fsim = f_model + rng.normal(0, e)
    out = []
    for m in (n, n + 1):
        out.append(min(fit(nu, fsim, e, ty, t, fixa, n_start=N_START_SIM, seeds=[seeds_by_type[ty]], rng=rng).chi2
                       for ty in type_combos(m)))
    return out[0] - out[1]


def run_variant(fixa, tag, n_sim=N_SIM, verbose=True):
    t_start = time.time()
    fits, rows = {}, []
    for name, ep in EPOCHS.items():
        nu, f, e, t = epoch_arrays(ep)
        N = len(nu)
        fits[name] = {}
        for n in [1, 2, 3]:
            k = n_params(n, ep["joint"], fixa)
            if N - k < 1:
                continue
            for ty in type_combos(n):
                r = fit(nu, f, e, ty, t, fixa)
                fits[name][ty] = r
                aicc, bic = info_criteria(r.chi2, k, N)
                p_, F_, nu_, ab_ = unpack(r.x, n, ep["joint"], fixa)
                rows.append(dict(epoch=name, n=n, types=ty, k=k, N=N, dof=N - k, chi2=r.chi2,
                                 chi2_red=r.chi2 / (N - k), AICc=aicc, BIC=bic, alpha=p_,
                                 F_mJy=";".join(f"{v:.3f}" for v in F_),
                                 nu_GHz=";".join(f"{v:.3f}" for v in nu_),
                                 a=ab_[0] if ep["joint"] else np.nan, b=ab_[1] if ep["joint"] else np.nan))
    grid = pd.DataFrame(rows)

    def best_of(name, n):
        cands = {ty: r for ty, r in fits[name].items() if len(ty) == n}
        ty = min(cands, key=lambda k: cands[k].chi2)
        return ty, cands[ty]

    selection, boot_rows = {}, []
    for name, ep in EPOCHS.items():
        nu, f, e, t = epoch_arrays(ep)
        N = len(nu)
        n = 1
        while True:
            if N - n_params(n + 1, ep["joint"], fixa) < 1:
                boot_rows.append(dict(epoch=name, test=f"{n}->{n + 1}", dchi2_obs=np.nan, p_boot=np.nan,
                                      note=f"n={n + 1} has dof < 1; cannot test"))
                break
            ty0, r0 = best_of(name, n)
            dobs = r0.chi2 - best_of(name, n + 1)[1].chi2
            f_model = model(r0.x, nu, ty0, t, fixa)
            seeds_by_type = {ty: fits[name][ty].x for ty in type_combos(n) + type_combos(n + 1)}
            t0 = time.time()
            dsim = np.array(Parallel(n_jobs=-1, batch_size=16)(
                delayed(sim_stat)(nu, f_model, e, t, n, 10_000 * n + s, seeds_by_type, fixa)
                for s in range(n_sim)))
            pb = (1 + np.sum(dsim >= dobs)) / (1 + n_sim)
            boot_rows.append(dict(epoch=name, test=f"{n}->{n + 1}", dchi2_obs=dobs, p_boot=pb,
                                  dchi2_sim_99_73=np.quantile(dsim, 1 - P_THRESH), n_sim=n_sim,
                                  note=f"{time.time() - t0:.0f} s"))
            if verbose:
                print(f"  [{tag}] {name} {n}->{n + 1}: dchi2 = {dobs:.2f}, p_boot = {pb:.4f} "
                      f"({time.time() - t0:.0f} s)", flush=True)
            if pb < P_THRESH:
                n += 1
            else:
                break
        selection[name] = n
    boot = pd.DataFrame(boot_rows)

    chosen, param_rows = {}, []
    for name, ep in EPOCHS.items():
        n, joint = selection[name], ep["joint"]
        combos = {ty: fits[name][ty] for ty in type_combos(n)}
        best_ty = min(combos, key=lambda k: combos[k].chi2)
        gain = combos["S" * n].chi2 - combos[best_ty].chi2
        ty = best_ty if gain >= DCHI2_FFA else "S" * n
        r = combos[ty]
        chosen[name] = (ty, r, gain, best_ty)
        cov, err = param_errors(r)
        lo, hi = bounds(n, joint, fixa)
        flags = np.isclose(r.x, lo, atol=1e-4) | np.isclose(r.x, hi, atol=1e-4)
        alpha, F, nup, (a, b) = unpack(r.x, n, joint, fixa)
        off = 0 if fixa is not None else 1     # index offset of the log F block
        alpha_err = np.nan if fixa is not None else err[0]
        A = np.zeros((n, len(r.x)))
        for kk in range(n):
            A[kk, off + n:off + n + kk + 1] = 1.0
        lognu_err = np.sqrt(np.diag(A @ cov @ A.T)) if cov is not None else np.full(n, np.nan)
        for kk in range(n):
            row = dict(variant=tag, epoch=name, component=kk + 1, kernel={"S": "SSA", "F": "FFA"}[ty[kk]],
                       F_mJy=F[kk], logF_err_dex=err[off + kk], nu_GHz=nup[kk], lognu_err_dex=lognu_err[kk],
                       alpha=alpha, alpha_err=alpha_err, alpha_fixed=fixa is not None,
                       p_uncooled=2 * alpha + 1, p_cooled=2 * alpha, p_err=2 * alpha_err,
                       chi2=r.chi2, dof=len(ep["df"]) - n_params(n, joint, fixa),
                       at_bound=bool((fixa is None and flags[0]) or flags[off + kk] or flags[off + n + kk]))
            if joint:
                row.update(t_ref=T_REF_JOINT, a=a, a_err=err[off + 2 * n], b=b, b_err=err[off + 2 * n + 1],
                           at_bound=row["at_bound"] or bool(flags[off + 2 * n] or flags[off + 2 * n + 1]))
            param_rows.append(row)
    params = pd.DataFrame(param_rows)
    if verbose:
        print(f"[{tag}] done in {time.time() - t_start:.0f} s; selection = {selection}", flush=True)
    return dict(tag=tag, param="alpha", fixa=fixa, fits=fits, grid=grid, boot=boot, selection=selection,
                chosen=chosen, params=params)


# ---------------------------------------------------------------- alpha profiles / global alpha
def profile_rows(nu, f, e, t, n, agrid):
    # min chi2 over kernel combinations at each fixed alpha.
    # takes arrays: worker processes import this module fresh, without the loaded epoch data
    return np.array([min(fit(nu, f, e, ty, t, av, n_start=15).chi2 for ty in type_combos(n)) for av in agrid])


def compute_profiles(agrid=A_GRID):
    jobs = [(name, n) for name, ep in EPOCHS.items() for n in [1, 2, 3]
            if len(ep["df"]) - n_params(n, ep["joint"], 1.0) >= 1]
    out = Parallel(n_jobs=-1)(delayed(profile_rows)(*epoch_arrays(EPOCHS[name]), n, agrid) for name, n in jobs)
    return dict(zip(jobs, out))


def global_alpha(profiles, counts, agrid=A_GRID):
    tot = sum(profiles[(name, counts[name])] for name in EPOCHS)
    i = int(np.argmin(tot))
    i = min(max(i, 1), len(agrid) - 2)
    c2, c1, c0 = np.polyfit(agrid[i - 1:i + 2], tot[i - 1:i + 2], 2)
    a_hat = -c1 / (2 * c2) if c2 > 0 else agrid[i]
    chi2_min = np.polyval([c2, c1, c0], a_hat)
    fine = np.linspace(agrid[0], agrid[-1], 3001)
    inside = fine[np.interp(fine, agrid, tot) <= chi2_min + 1]
    return a_hat, chi2_min, inside.min(), inside.max(), tot


# ---------------------------------------------------------------- per-epoch alpha scan (Paper I Fig. 1)
def alpha_scan_job(name, nu, f, e, t, n, types, agrid=A_GRID, n_start=15):
    """chi2(alpha) for one epoch, one kernel combination, alpha fixed on `agrid`.

    Continuation sweep: upward with `n_start` random starts plus the previous grid point's
    solution as a seed; then downward seeded only from the neighbour (and the upward
    solution at that alpha). Keeps the lower chi2 at each alpha, so the curve follows one
    branch smoothly instead of jumping between local minima.
    Returns long-form rows (epoch, n, types, alpha, chi2, nu_GHz, F_mJy).
    """
    joint = t is not None
    best = {}
    prev = None
    for av in agrid:
        r = fit(nu, f, e, types, t, av, n_start=n_start, seeds=[prev] if prev is not None else [],
                rng=np.random.default_rng(int(round(av * 1e4))))
        best[av] = r
        prev = r.x
    prev = None
    for av in agrid[::-1]:
        seeds = [best[av].x] + ([prev] if prev is not None else [])
        r = fit(nu, f, e, types, t, av, n_start=0, seeds=seeds)
        if r.chi2 < best[av].chi2:
            best[av] = r
        prev = best[av].x
    rows = []
    for av in agrid:
        r = best[av]
        _, F, nup, _ = unpack(r.x, n, joint, av)
        rows.append(dict(epoch=name, n=n, types=types, alpha=av, chi2=r.chi2, dof=len(nu) - n_params(n, joint, av),
                         nu_GHz=";".join(f"{v:.3f}" for v in nup), F_mJy=";".join(f"{v:.3f}" for v in F)))
    return rows


def alpha_scan(agrid=A_GRID, ns=(1, 2, 3)):
    """Run `alpha_scan_job` for every epoch, n (if dof >= 1 at fixed alpha) and kernel combination."""
    jobs = [(name, n, ty) for name, ep in EPOCHS.items() for n in ns
            if len(ep["df"]) - n_params(n, ep["joint"], 1.0) >= 1 for ty in type_combos(n)]
    out = Parallel(n_jobs=-1)(delayed(alpha_scan_job)(name, *epoch_arrays(EPOCHS[name]), n, ty, agrid)
                              for name, n, ty in jobs)
    return pd.DataFrame([row for rows in out for row in rows])


# ---------------------------------------------------------------- I/O
def save_variant(res, out_dir=OUT_PARAMS):
    tag = res["tag"]
    for name, g in res["params"].groupby("epoch", sort=False):
        g.drop(columns=["epoch"]).to_csv(f"{out_dir}/sed_final_{tag}_{name}_days.csv", index=False)
    res["grid"].assign(variant=tag).to_csv(f"{out_dir}/sed_final_{tag}_model_grid.csv", index=False)
    res["boot"].assign(variant=tag).to_csv(f"{out_dir}/sed_final_{tag}_bootstrap_tests.csv", index=False)
    with open(f"{out_dir}/sed_final_{tag}.pkl", "wb") as fh:
        pickle.dump(res, fh)


def load_variant(tag, out_dir=OUT_PARAMS):
    """Load a saved variant, with alpha-based fit vectors.

    Pre-2026-12-08 pickles (freep, pX.Y, pglobal_*) stored p as theta[0] / `fixp`. They are
    converted on load: alpha = (p - 1)/2, the Jacobian's first column x2 (d/dalpha = 2 d/dp),
    so `model`, `unpack` and `param_errors` work on them unchanged. Their CSVs are not touched.
    """
    with open(f"{out_dir}/sed_final_{tag}.pkl", "rb") as fh:
        res = pickle.load(fh)
    if res.get("param") == "alpha":
        return res
    fixp = res.pop("fixp", None)
    res["fixa"] = None if fixp is None else (fixp - 1) / 2
    converted = set()
    for name, fits in res["fits"].items():
        for r in fits.values():
            if fixp is None and id(r) not in converted:
                r.x = r.x.copy()
                r.x[0] = (r.x[0] - 1) / 2
                r.jac = r.jac.copy()
                r.jac[:, 0] *= 2
                converted.add(id(r))
    for k in ("p_hat", "p_lo", "p_hi"):
        if k in res:
            res["alpha" + k[1:]] = (res[k] - 1) / 2
    res["param"] = "alpha"
    res["converted_from_p"] = True
    return res
