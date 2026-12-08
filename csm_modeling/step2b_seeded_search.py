"""
Step 2b diagnostic: seeded multi-start chi2 search for the K-shell CSM radio model.

Replaces the unseeded differential-evolution search (step2b_global_chi2_check.py), which
did not converge (chi2/dof got worse as shells were added). Here each start puts the
shells where the forward shock actually is at chosen epochs (r_shock(t) from a baseline
Mdot~1e-4 wind run through the same model), jitters everything else, and runs a
two-stage bounded least-squares fit:
  stage 1: residuals in relative-log flux space (robust to the model starting orders of
           magnitude away from the data),
  stage 2: true chi2 residuals (y - model) / yerr.

Fixed: eps_e = eps_b = 0.1, p (default 2.1), mej_sn, esn, redshift, interval_sn (20 km/s
CSM at 5e16 cm). See step2b_shell_radio_fit.build_priors.

Run: conda activate 18ivc_csm && python csm_modeling/step2b_seeded_search.py \
         --n-shells 4 --epochs 300,800,1700,2500 --n-starts 48 [--p 2.1]
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from step2b_shell_radio_fit import (
    REPO_ROOT, R_MIN_AU, R_MAX_AU, W_MIN_AU, W_MAX_AU, build_priors, shell_radio_multifreq)

AU = 1.496e13
radio = pd.read_csv(REPO_ROOT / 'data' / 'radio_18ivc_data.csv')
T = radio['phase'].values
FREQ = radio['freq'].values * 1e9
Y = radio['flux'].values
YERR = radio['flux_err'].values
BAD = 1e3


def shock_radius_table():
    """r_shock(t) [days -> AU] for a baseline Mdot~1e-4 Msun/yr wind, same BPL ejecta."""
    from redback_csm.core import _get_lc_generic_4shell_csm_bpl as lc
    kw = dict(base_density=2.5e-14, base_index=-2.0, interval_sn=3e5, delta_sn=1.0,
              nn_sn=10.0, mej_sn=3.0, esn=1.2, eff=0.5, r_outer=1e19)
    for k in range(1, 5):
        kw.update({f'shell{k}_radius': 1e16, f'shell{k}_width': 1e15, f'shell{k}_density': 0.0})
    o = lc(**kw)
    return np.asarray(o.time) / 86400.0, np.asarray(o.rshock) / AU


class Problem:
    """Search-space bookkeeping: LogUniform params are searched in log10."""

    def __init__(self, n_shells, p):
        self.priors = build_priors(n_shells, p)
        self.names, self.lo, self.hi, self.is_log = [], [], [], []
        for k, v in self.priors.items():
            if not hasattr(v, 'sample'):
                continue
            lg = type(v).__name__ == 'LogUniform'
            self.names.append(k)
            self.is_log.append(lg)
            self.lo.append(np.log10(v.minimum) if lg else v.minimum)
            self.hi.append(np.log10(v.maximum) if lg else v.maximum)
        self.lo, self.hi = np.array(self.lo), np.array(self.hi)
        self.fixed = {k: v for k, v in self.priors.items() if not hasattr(v, 'sample')}

    def to_kwargs(self, x):
        kw = dict(self.fixed)
        for n, v, lg in zip(self.names, x, self.is_log):
            kw[n] = 10 ** v if lg else float(v)
        return kw

    def model(self, x, t=T, f=FREQ):
        return shell_radio_multifreq(t, frequency=f, **self.to_kwargs(x))

    def resid_log(self, x):
        try:
            pred = self.model(x)
        except Exception:
            return np.full(len(Y), BAD)
        if not np.all(np.isfinite(pred)):
            return np.full(len(Y), BAD)
        return (np.log(np.clip(pred, 1e-12, None)) - np.log(Y)) / (YERR / Y)

    def resid_chi(self, x):
        try:
            pred = self.model(x)
        except Exception:
            return np.full(len(Y), BAD)
        if not np.all(np.isfinite(pred)):
            return np.full(len(Y), BAD)
        return (Y - pred) / YERR

    def seed(self, rng, epochs, tab_t, tab_r):
        x = {}
        for k, te in enumerate(epochs, start=1):
            r0 = np.interp(te, tab_t, tab_r) * rng.uniform(0.8, 1.25)
            x[f'shell{k}_radius'] = np.log10(np.clip(r0, R_MIN_AU, R_MAX_AU))
            x[f'shell{k}_width'] = np.log10(np.clip(r0 * rng.uniform(0.15, 0.8), W_MIN_AU, W_MAX_AU))
            x[f'shell{k}_density'] = rng.uniform(-19.5, -16.5)
        # Base wind must be dense enough to light up the bright early ALMA epochs (4-56 d);
        # a zero-flux model has no gradient and the optimizer never recovers.
        x['base_density'] = rng.uniform(-15.5, -13.5)
        x['base_index'] = rng.uniform(-2.3, -1.7)
        x['delta_sn'] = rng.uniform(0.0, 2.0)
        x['nn_sn'] = rng.uniform(8.0, 40.0)
        x['eff'] = rng.uniform(0.1, 0.9)
        x0 = np.array([x[n] for n in self.names])
        return np.clip(x0, self.lo + 1e-6, self.hi - 1e-6)


def run_start(args):
    n_shells, p, epochs, seed, tab_t, tab_r = args
    prob = Problem(n_shells, p)
    rng = np.random.default_rng(seed)
    x0 = prob.seed(rng, epochs, tab_t, tab_r)
    kw = dict(bounds=(prob.lo, prob.hi), method='trf', diff_step=1e-3, x_scale=1.0)
    try:
        s1 = least_squares(prob.resid_log, x0, max_nfev=80, **kw)
        s2 = least_squares(prob.resid_chi, s1.x, max_nfev=120, **kw)
        x, chi2 = s2.x, float(np.sum(s2.fun ** 2))
    except Exception as e:
        return dict(seed=seed, chi2=float('inf'), error=repr(e))
    return dict(seed=seed, chi2=chi2, x=x.tolist(), names=prob.names, is_log=prob.is_log)


def plot_best(prob, x, chi2, dof, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    # Same rcParams as functions.set_plot_style(); not imported because functions.py
    # needs lmfit, which the 18ivc_csm env does not have.
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': 14, 'axes.labelsize': 16, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
        'axes.linewidth': 1.2, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
    })

    norm = LogNorm(vmin=1, vmax=250)
    cmap = mpl.colormaps['turbo']
    fig, ax = plt.subplots(figsize=(9, 6))
    tgrid = np.logspace(np.log10(4), np.log10(3000), 250)
    for f in np.unique(FREQ):
        c = cmap(norm(f / 1e9))
        ax.plot(tgrid, prob.model(x, t=tgrid, f=np.full_like(tgrid, f)), color=c, lw=1.4)
        m = FREQ == f
        ax.errorbar(T[m], Y[m], YERR[m], fmt='o', ms=5, color=c, elinewidth=1, capsize=0)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Time since explosion [days]')
    ax.set_ylabel('Flux density [mJy]')
    ax.set_ylim(0.05, 60)
    ax.set_title(f'{title}: chi2/dof = {chi2 / dof:.1f}', fontsize=14)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, label='Frequency [GHz]')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-shells', type=int, default=4)
    ap.add_argument('--epochs', type=str, default='15,800,1700,2500',
                    help='days at which each shell is seeded at the shock radius')
    ap.add_argument('--n-starts', type=int, default=48)
    ap.add_argument('--p', type=float, default=2.1)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    epochs = [float(e) for e in args.epochs.split(',')][:args.n_shells]
    assert len(epochs) == args.n_shells, 'need one seed epoch per shell'

    tab_t, tab_r = shock_radius_table()
    print('seed radii [AU]:', {e: round(float(np.interp(e, tab_t, tab_r))) for e in epochs}, flush=True)

    jobs = [(args.n_shells, args.p, epochs, args.seed + i, tab_t, tab_r) for i in range(args.n_starts)]
    with Pool(args.procs) as pool:
        results = list(pool.imap_unordered(run_start, jobs))
    results = sorted(results, key=lambda r: r['chi2'])

    prob = Problem(args.n_shells, args.p)
    dof = len(Y) - len(prob.names)
    tag = f'step2b_seeded_{args.n_shells}shell_p{args.p:g}'
    out = REPO_ROOT / 'csm_modeling' / 'diagnostics'
    print(f'{len(results)} starts, dof={dof}. chi2/dof of best 10:',
          [round(r['chi2'] / dof, 1) for r in results[:10]], flush=True)
    best = results[0]
    kw = prob.to_kwargs(np.array(best['x']))
    print(f'BEST chi2={best["chi2"]:.1f} chi2/dof={best["chi2"] / dof:.2f}')
    for n in prob.names:
        print(f'  {n:16s} = {kw[n]:.4g}')
    json.dump(dict(args=vars(args), dof=dof, best_params={n: kw[n] for n in prob.names},
                   all=[{k: v for k, v in r.items() if k in ('seed', 'chi2', 'x')} for r in results]),
              open(out / f'{tag}.json', 'w'), indent=1)
    plot_best(prob, np.array(best['x']), best['chi2'], dof, out / f'{tag}_best.png', tag)
    print(f'saved {out / (tag + "_best.png")}')


if __name__ == '__main__':
    main()
