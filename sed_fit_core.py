"""Core fitting code for the final single-epoch radio SED fits (1365-2664 d).

Used by `run_sed_fits.py` (heavy runs, one variant per call) and
`figure_notebooks/sed_fits_final.ipynb` (loads saved results, comparison, figures).
Method and decisions: CLAUDE_radio_SOP.md, "Final single-epoch SED fits".

Model: n components (SSA, Nayana et al. 2022 form, or FFA external screen), one electron
index p per epoch shared by all components. Fit vector
theta = [p, log F_1..n, log nu_1, dlog nu_2..n] (+ [a, b] for the joint 2474+2549 epoch);
the leading p is dropped when p is fixed (`fixp` not None). F in mJy, nu in GHz.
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
P_BOUNDS = (1.5, 5.0)   # free-p range
P_GRID = np.round(np.arange(1.6, 4.801, 0.05), 3)   # global-p profile grid
FIXED_P = [2.5, 3.0, 3.5]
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
def ssa(nu, F, nup, p):
    # Nayana et al. 2022 form (same as functions.F_SSA_Nayana), with -expm1 for numerical stability
    x = nu / nup
    return 1.582 * F * x**2.5 * (-np.expm1(-x**(-(p + 4) / 2)))


def ffa(nu, F, nuff, p):
    # External free-free screen: tau = (nu/nu_ff)^-2.1; intrinsic optically thin synchrotron nu^-alpha
    x = nu / nuff
    return F * x**(-(p - 1) / 2) * np.exp(-x**-2.1)


KERNEL = {"S": ssa, "F": ffa}


def unpack(theta, n, joint=False, fixp=None):
    th = np.r_[fixp, theta] if fixp is not None else np.asarray(theta)
    p = th[0]
    F = 10**th[1:1 + n]
    nu = 10**np.cumsum(th[1 + n:1 + 2 * n])
    ab = th[1 + 2 * n:1 + 2 * n + 2] if joint else (0.0, 0.0)
    return p, F, nu, ab


def model(theta, nu, types, t=None, fixp=None):
    n = len(types)
    joint = t is not None
    p, F, nup, (a, b) = unpack(theta, n, joint, fixp)
    tr = (t / T_REF_JOINT) if joint else 1.0
    return sum(KERNEL[ty](nu, F[i] * tr**a, nup[i] * tr**b, p) for i, ty in enumerate(types))


def bounds(n, joint=False, fixp=None):
    lo = [P_BOUNDS[0]] + [-2.0] * n + [np.log10(0.3)] + [0.0] * (n - 1)
    hi = [P_BOUNDS[1]] + [2.5] * n + [np.log10(300.0)] + [3.0] * (n - 1)
    if joint:
        lo += [-15.0, -15.0]   # a, b
        hi += [15.0, 0.0]      # b <= 0: turnover frequencies can only move down
    lo, hi = np.array(lo), np.array(hi)
    return (lo[1:], hi[1:]) if fixp is not None else (lo, hi)


def n_params(n, joint=False, fixp=None):
    return 2 * n + (0 if fixp is not None else 1) + (2 if joint else 0)


def random_start(n, joint, rng, fixp=None):
    lognu = np.sort(rng.uniform(np.log10(0.5), np.log10(200.0), n))
    th = np.r_[rng.uniform(2.0, 3.5), rng.uniform(-0.5, 1.5, n), lognu[0], np.diff(lognu)]
    if joint:
        th = np.r_[th, rng.uniform(-3, 3), rng.uniform(-3, 0)]
    return th[1:] if fixp is not None else th


def fit(nu, f, e, types, t=None, fixp=None, n_start=N_START, seeds=(), rng=None):
    rng = rng if rng is not None else np.random.default_rng(1)
    n, joint = len(types), t is not None
    lo, hi = bounds(n, joint, fixp)
    starts = [np.asarray(s, float) for s in seeds] + [random_start(n, joint, rng, fixp) for _ in range(n_start)]
    best = None
    for th in starts:
        th = np.clip(th, lo + 1e-6, hi - 1e-6)
        r = least_squares(lambda x: (model(x, nu, types, t, fixp) - f) / e, th, bounds=(lo, hi), method="trf")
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
def sim_stat(nu, f_model, e, t, n, seed, seeds_by_type, fixp):
    """One simulated Delta chi2 = min_types chi2(n) - min_types chi2(n+1).

    Takes plain arrays (not the fit objects) so the payload sent to each worker is small.
    """
    rng = np.random.default_rng(seed)
    fsim = f_model + rng.normal(0, e)
    out = []
    for m in (n, n + 1):
        out.append(min(fit(nu, fsim, e, ty, t, fixp, n_start=N_START_SIM, seeds=[seeds_by_type[ty]], rng=rng).chi2
                       for ty in type_combos(m)))
    return out[0] - out[1]


def run_variant(fixp, tag, n_sim=N_SIM, verbose=True):
    t_start = time.time()
    fits, rows = {}, []
    for name, ep in EPOCHS.items():
        nu, f, e, t = epoch_arrays(ep)
        N = len(nu)
        fits[name] = {}
        for n in [1, 2, 3]:
            k = n_params(n, ep["joint"], fixp)
            if N - k < 1:
                continue
            for ty in type_combos(n):
                r = fit(nu, f, e, ty, t, fixp)
                fits[name][ty] = r
                aicc, bic = info_criteria(r.chi2, k, N)
                p_, F_, nu_, ab_ = unpack(r.x, n, ep["joint"], fixp)
                rows.append(dict(epoch=name, n=n, types=ty, k=k, N=N, dof=N - k, chi2=r.chi2,
                                 chi2_red=r.chi2 / (N - k), AICc=aicc, BIC=bic, p=p_,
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
            if N - n_params(n + 1, ep["joint"], fixp) < 1:
                boot_rows.append(dict(epoch=name, test=f"{n}->{n + 1}", dchi2_obs=np.nan, p_boot=np.nan,
                                      note=f"n={n + 1} has dof < 1; cannot test"))
                break
            ty0, r0 = best_of(name, n)
            dobs = r0.chi2 - best_of(name, n + 1)[1].chi2
            f_model = model(r0.x, nu, ty0, t, fixp)
            seeds_by_type = {ty: fits[name][ty].x for ty in type_combos(n) + type_combos(n + 1)}
            t0 = time.time()
            dsim = np.array(Parallel(n_jobs=-1, batch_size=16)(
                delayed(sim_stat)(nu, f_model, e, t, n, 10_000 * n + s, seeds_by_type, fixp)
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
        lo, hi = bounds(n, joint, fixp)
        flags = np.isclose(r.x, lo, atol=1e-4) | np.isclose(r.x, hi, atol=1e-4)
        p, F, nup, (a, b) = unpack(r.x, n, joint, fixp)
        off = 0 if fixp is not None else 1     # index offset of the log F block
        p_err = np.nan if fixp is not None else err[0]
        A = np.zeros((n, len(r.x)))
        for kk in range(n):
            A[kk, off + n:off + n + kk + 1] = 1.0
        lognu_err = np.sqrt(np.diag(A @ cov @ A.T)) if cov is not None else np.full(n, np.nan)
        for kk in range(n):
            row = dict(variant=tag, epoch=name, component=kk + 1, kernel={"S": "SSA", "F": "FFA"}[ty[kk]],
                       F_mJy=F[kk], logF_err_dex=err[off + kk], nu_GHz=nup[kk], lognu_err_dex=lognu_err[kk],
                       p=p, p_err=p_err, p_fixed=fixp is not None, alpha=(p - 1) / 2, alpha_err=p_err / 2,
                       chi2=r.chi2, dof=len(ep["df"]) - n_params(n, joint, fixp),
                       at_bound=bool((fixp is None and flags[0]) or flags[off + kk] or flags[off + n + kk]))
            if joint:
                row.update(t_ref=T_REF_JOINT, a=a, a_err=err[off + 2 * n], b=b, b_err=err[off + 2 * n + 1],
                           at_bound=row["at_bound"] or bool(flags[off + 2 * n] or flags[off + 2 * n + 1]))
            param_rows.append(row)
    params = pd.DataFrame(param_rows)
    if verbose:
        print(f"[{tag}] done in {time.time() - t_start:.0f} s; selection = {selection}", flush=True)
    return dict(tag=tag, fixp=fixp, fits=fits, grid=grid, boot=boot, selection=selection,
                chosen=chosen, params=params)


# ---------------------------------------------------------------- global p
def profile_rows(nu, f, e, t, n, pgrid):
    # takes arrays: worker processes import this module fresh, without the loaded epoch data
    return np.array([min(fit(nu, f, e, ty, t, pv, n_start=15).chi2 for ty in type_combos(n)) for pv in pgrid])


def compute_profiles(pgrid=P_GRID):
    jobs = [(name, n) for name, ep in EPOCHS.items() for n in [1, 2, 3]
            if len(ep["df"]) - n_params(n, ep["joint"], 3.0) >= 1]
    out = Parallel(n_jobs=-1)(delayed(profile_rows)(*epoch_arrays(EPOCHS[name]), n, pgrid) for name, n in jobs)
    return dict(zip(jobs, out))


def global_p(profiles, counts, pgrid=P_GRID):
    tot = sum(profiles[(name, counts[name])] for name in EPOCHS)
    i = int(np.argmin(tot))
    i = min(max(i, 1), len(pgrid) - 2)
    c2, c1, c0 = np.polyfit(pgrid[i - 1:i + 2], tot[i - 1:i + 2], 2)
    p_hat = -c1 / (2 * c2) if c2 > 0 else pgrid[i]
    chi2_min = np.polyval([c2, c1, c0], p_hat)
    fine = np.linspace(pgrid[0], pgrid[-1], 3001)
    inside = fine[np.interp(fine, pgrid, tot) <= chi2_min + 1]
    return p_hat, chi2_min, inside.min(), inside.max(), tot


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
    with open(f"{out_dir}/sed_final_{tag}.pkl", "rb") as fh:
        return pickle.load(fh)
