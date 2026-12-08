"""
Step 2c diagnostic: seeded multi-start chi2 search for the 8-node spline CSM radio model
(`generic_spline_csm_bpl_radio`), same two-stage least-squares scheme as Step 2b's
step2b_seeded_search.py:
  stage 1: residuals in relative-log flux space (robust to starting far from the data),
  stage 2: true chi2 residuals (y - model) / yerr.

Each start seeds the 8 log-density nodes from a steady 20 km/s wind with Mdot drawn
log-uniformly in [1e-7, 1e-4] Msun/yr and a density slope drawn around -2, plus +/-0.5 dex
per-node jitter. Fixed parameters as in step2c_spline_radio_fit.build_priors.

Run: conda activate 18ivc_csm && python csm_modeling/step2c_spline_seeded_search.py \
         --n-starts 48 [--p 2.1]
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares

from step2b_seeded_search import T, FREQ, Y, YERR, BAD, plot_best
from step2c_spline_radio_fit import (
    REPO_ROOT, N_NODES, LOG_R_NODES, build_priors, spline_radio_multifreq, wind_log_rho)


class Problem:
    """All free parameters here are Uniform, so the search space is the prior box."""

    def __init__(self, p):
        self.priors = build_priors(p)
        self.names = [k for k, v in self.priors.items() if hasattr(v, 'sample')]
        self.lo = np.array([self.priors[n].minimum for n in self.names])
        self.hi = np.array([self.priors[n].maximum for n in self.names])
        self.fixed = {k: v for k, v in self.priors.items() if not hasattr(v, 'sample')}

    def to_kwargs(self, x):
        kw = dict(self.fixed)
        kw.update({n: float(v) for n, v in zip(self.names, x)})
        return kw

    def model(self, x, t=T, f=FREQ):
        return spline_radio_multifreq(t, frequency=f, **self.to_kwargs(x))

    def _pred(self, x):
        try:
            pred = self.model(x)
        except Exception:
            return None
        return pred if np.all(np.isfinite(pred)) else None

    def resid_log(self, x):
        pred = self._pred(x)
        if pred is None:
            return np.full(len(Y), BAD)
        return (np.log(np.clip(pred, 1e-12, None)) - np.log(Y)) / (YERR / Y)

    def resid_chi(self, x):
        pred = self._pred(x)
        if pred is None:
            return np.full(len(Y), BAD)
        return (Y - pred) / YERR

    def seed(self, rng):
        mdot = 10 ** rng.uniform(-7.0, -4.0)
        slope = rng.uniform(-2.5, -1.5)
        nodes = wind_log_rho(mdot)[0] + slope * (LOG_R_NODES - LOG_R_NODES[0])
        nodes += rng.uniform(-0.5, 0.5, N_NODES)
        x = {f'log_rho_{i}': nodes[i] for i in range(N_NODES)}
        x['delta_sn'] = rng.uniform(0.0, 2.0)
        x['nn_sn'] = rng.uniform(8.0, 40.0)
        x['eff'] = rng.uniform(0.1, 0.9)
        x0 = np.array([x[n] for n in self.names])
        return np.clip(x0, self.lo + 1e-6, self.hi - 1e-6)


def run_start(args):
    p, seed = args
    prob = Problem(p)
    rng = np.random.default_rng(seed)
    x0 = prob.seed(rng)
    kw = dict(bounds=(prob.lo, prob.hi), method='trf', diff_step=1e-3, x_scale=1.0)
    try:
        s1 = least_squares(prob.resid_log, x0, max_nfev=80, **kw)
        s2 = least_squares(prob.resid_chi, s1.x, max_nfev=120, **kw)
        x, chi2 = s2.x, float(np.sum(s2.fun ** 2))
    except Exception as e:
        return dict(seed=seed, chi2=float('inf'), error=repr(e))
    return dict(seed=seed, chi2=chi2, x=x.tolist())


def plot_density(prob, x, path, title):
    """Best-fit density profile vs. reference steady winds, with shock radii at data epochs."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.interpolate import PchipInterpolator
    from redback_csm.core import _get_lc_generic_spline_csm_bpl as lc

    kw = prob.to_kwargs(x)
    nodes = np.array([kw[f'log_rho_{i}'] for i in range(N_NODES)])
    lr = np.linspace(LOG_R_NODES[0], LOG_R_NODES[-1], 300)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for mdot, ls in [(1e-6, ':'), (1e-5, '--'), (1e-4, '-.')]:
        ax.plot(10 ** lr, 10 ** wind_log_rho(mdot, log_r=lr), color='gray', ls=ls, lw=1,
                label=rf'$\dot M = 10^{{{int(np.log10(mdot))}}}$ (20 km/s)')
    ax.plot(10 ** lr, 10 ** PchipInterpolator(LOG_R_NODES, nodes)(lr), 'k-', lw=2, label='best fit')
    ax.plot(10 ** LOG_R_NODES, 10 ** nodes, 'ko', ms=6)
    o = lc(**{k: v for k, v in kw.items() if k not in ('redshift', 'logepsb', 'logepse', 'p')})
    t_d, r_s = np.asarray(o.time) / 86400.0, np.asarray(o.rshock)
    for td in np.unique(T):
        ax.axvline(np.interp(td, t_d, r_s), color='tab:blue', alpha=0.25, lw=0.8)
    for td in (10, 100, 1000, 2650):
        ax.text(np.interp(td, t_d, r_s), 1.02, f'{td} d', transform=ax.get_xaxis_transform(),
                ha='center', fontsize=9, color='tab:blue')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Radius [cm]')
    ax.set_ylabel(r'$\rho_{\rm CSM}$ [g cm$^{-3}$]')
    ax.set_title(title, fontsize=13, pad=18)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-starts', type=int, default=48)
    ap.add_argument('--p', type=float, default=2.1)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    jobs = [(args.p, args.seed + i) for i in range(args.n_starts)]
    prob = Problem(args.p)
    dof = len(Y) - len(prob.names)
    results = []
    with Pool(args.procs) as pool:
        # Log each start as it finishes so a killed run still leaves its partial results.
        for r in pool.imap_unordered(run_start, jobs):
            results.append(r)
            print(f'start {len(results)}/{len(jobs)} seed={r["seed"]} chi2/dof={r["chi2"] / dof:.1f}'
                  f' {json.dumps(r.get("x"))}', flush=True)
    results = sorted(results, key=lambda r: r['chi2'])

    tag = f'step2c_spline_seeded_p{args.p:g}'
    out = REPO_ROOT / 'csm_modeling' / 'diagnostics'
    print(f'{len(results)} starts, dof={dof}. chi2/dof of best 10:',
          [round(r['chi2'] / dof, 1) for r in results[:10]], flush=True)
    best = results[0]
    kw = prob.to_kwargs(np.array(best['x']))
    print(f'BEST chi2={best["chi2"]:.1f} chi2/dof={best["chi2"] / dof:.2f}')
    for n in prob.names:
        print(f'  {n:16s} = {kw[n]:.4g}')
    json.dump(dict(args=vars(args), dof=dof, log_r_nodes=LOG_R_NODES.tolist(),
                   best_params={n: kw[n] for n in prob.names},
                   all=[{k: v for k, v in r.items() if k in ('seed', 'chi2', 'x')} for r in results]),
              open(out / f'{tag}.json', 'w'), indent=1)
    plot_best(prob, np.array(best['x']), best['chi2'], dof, out / f'{tag}_best.png', tag)
    plot_density(prob, np.array(best['x']), out / f'{tag}_density.png', f'{tag}: CSM density')
    print(f'saved {out / (tag + "_best.png")}, {out / (tag + "_density.png")}')


if __name__ == '__main__':
    main()
