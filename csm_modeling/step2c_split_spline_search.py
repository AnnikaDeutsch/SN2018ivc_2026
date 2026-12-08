"""
Step 2c split fits (CLAUDE_modelling_SOP.md): fit the 12-node spline CSM radio model
(`generic_spline12_csm_bpl_radio`) separately to the early (t <= 355 d) and late
(t >= 789 d) radio data, split at the 355-789 d data gap. Same seeded two-stage
least-squares as step2c_spline_seeded_search.py.

12 nodes, evenly spaced in log r from 14.0 to 18.0 (0.36 dex). log_r_outer = 18 because in
the full 8-node fit the shock reached the old 3.2e17 cm edge just after 2668 d. For the
full-fit shock trajectory, 355 d falls between nodes 7-8, 789 d between nodes 8-9 and
2668 d between nodes 9-10.

  --half early: nodes 0-8 free; nodes 9-11 fixed to the full-data 8-node best-fit profile
                (PCHIP-resampled). Those only touch the early data through the PCHIP slope
                at node 8.
  --half late:  nodes 0-6 fixed to the early-half best fit (--inner-from JSON); nodes 7-11
                free. Nodes 7-8 are free in both halves, which is the consistency check.
delta_sn, nn_sn and eff are free in both halves. Other fixed parameters are as in Step 2c
(mej_sn=3, esn=1.2, z, interval_sn, eps_e = eps_b = 0.1, p).

Run: conda activate 18ivc_csm && OMP_NUM_THREADS=1 python csm_modeling/step2c_split_spline_search.py \
         --half early [--n-starts 32] [--p 2.1]
     ... --half late --inner-from csm_modeling/diagnostics/step2c_split_early_p2.1.json
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
import bilby
import redback.priors
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from redback_csm.models import generic_spline12_csm_bpl_radio

from step2b_shell_radio_fit import REDSHIFT, MEJ_SN, ESN, LOG_EPS, P_DEFAULT, interval_sn_days
from step2c_spline_radio_fit import REPO_ROOT, LOG_R_NODES as LOG_R_NODES_8, wind_log_rho

N_NODES = 12
LOG_R_INNER, LOG_R_OUTER = 14.0, 18.0
LOG_R_NODES = np.linspace(LOG_R_INNER, LOG_R_OUTER, N_NODES)
LOG_RHO_MIN, LOG_RHO_MAX = -25.0, -12.0
T_EARLY_MAX, T_LATE_MIN = 400.0, 500.0  # data gap is 355-789 d
FREE_NODES = {'early': list(range(0, 9)), 'late': list(range(7, 12))}
BAD = 1e3
DIAG = REPO_ROOT / 'csm_modeling' / 'diagnostics'

radio = pd.read_csv(REPO_ROOT / 'data' / 'radio_18ivc_data.csv')
T_ALL = radio['phase'].values
FREQ_ALL = radio['freq'].values * 1e9
Y_ALL = radio['flux'].values
YERR_ALL = radio['flux_err'].values


def half_mask(half):
    return T_ALL <= T_EARLY_MAX if half == 'early' else T_ALL >= T_LATE_MIN


def spline12_radio_multifreq(time, **kwargs):
    kwargs = dict(kwargs)
    frequency = np.asarray(kwargs.pop('frequency'), dtype=float)
    time = np.asarray(time, dtype=float)
    out = np.empty_like(time)
    for f in np.unique(frequency):
        mask = frequency == f
        out[mask] = generic_spline12_csm_bpl_radio(time=time[mask], frequency=f, **kwargs)
    return out


def full_fit_nodes12():
    """Full-data 8-node best-fit profile (Step 2c, ALMA floor) resampled onto the 12 nodes."""
    d = json.load(open(DIAG / 'step2c_spline_seeded_p2.1.json'))
    nodes8 = [d['best_params'][f'log_rho_{i}'] for i in range(8)]
    out = PchipInterpolator(LOG_R_NODES_8, nodes8, extrapolate=False)(LOG_R_NODES)
    # Beyond the old 3.2e17 cm edge, continue with the outermost segment's slope.
    slope = (nodes8[-1] - nodes8[-2]) / (LOG_R_NODES_8[-1] - LOG_R_NODES_8[-2])
    beyond = LOG_R_NODES > LOG_R_NODES_8[-1]
    out[beyond] = nodes8[-1] + slope * (LOG_R_NODES[beyond] - LOG_R_NODES_8[-1])
    return out


def build_priors(half, p=P_DEFAULT, fixed_nodes=None):
    """fixed_nodes: length-12 array; entries for non-free nodes are used as fixed values."""
    priors = redback.priors.get_priors(model='generic_spline12_csm_bpl_radio')
    priors['redshift'] = REDSHIFT
    priors['mej_sn'] = MEJ_SN
    priors['esn'] = ESN
    del priors['vej_max_ratio']
    priors['logepsb'] = LOG_EPS
    priors['logepse'] = LOG_EPS
    priors['p'] = p
    priors['interval_sn'] = interval_sn_days()
    priors['log_r_inner'] = LOG_R_INNER
    priors['log_r_outer'] = LOG_R_OUTER
    for i in range(N_NODES):
        if i in FREE_NODES[half]:
            priors[f'log_rho_{i}'] = bilby.core.prior.Uniform(
                LOG_RHO_MIN, LOG_RHO_MAX, name=f'log_rho_{i}',
                latex_label=priors[f'log_rho_{i}'].latex_label)
        else:
            priors[f'log_rho_{i}'] = float(fixed_nodes[i])
    priors['delta_sn'] = bilby.core.prior.Uniform(
        0.0, 2.9, name='delta_sn', latex_label=r'$\delta_{\mathrm{SN}}$')
    priors['nn_sn'] = bilby.core.prior.Uniform(
        6.0, 100.0, name='nn_sn', latex_label=r'$n_{\mathrm{SN}}$')
    return priors


class Problem:
    def __init__(self, half, p, fixed_nodes, ref_nodes):
        self.half = half
        self.priors = build_priors(half, p, fixed_nodes)
        self.ref_nodes = np.asarray(ref_nodes)  # seeding reference profile
        self.names = [k for k, v in self.priors.items() if hasattr(v, 'sample')]
        self.lo = np.array([self.priors[n].minimum for n in self.names])
        self.hi = np.array([self.priors[n].maximum for n in self.names])
        self.fixed = {k: v for k, v in self.priors.items() if not hasattr(v, 'sample')}
        m = half_mask(half)
        self.t, self.f, self.y, self.yerr = T_ALL[m], FREQ_ALL[m], Y_ALL[m], YERR_ALL[m]

    def to_kwargs(self, x):
        kw = dict(self.fixed)
        kw.update({n: float(v) for n, v in zip(self.names, x)})
        return kw

    def nodes(self, x):
        kw = self.to_kwargs(x)
        return np.array([kw[f'log_rho_{i}'] for i in range(N_NODES)])

    def model(self, x, t=None, f=None):
        t = self.t if t is None else t
        f = self.f if f is None else f
        return spline12_radio_multifreq(t, frequency=f, **self.to_kwargs(x))

    def _pred(self, x):
        try:
            pred = self.model(x)
        except Exception:
            return None
        return pred if np.all(np.isfinite(pred)) else None

    def resid_log(self, x):
        pred = self._pred(x)
        if pred is None:
            return np.full(len(self.y), BAD)
        return (np.log(np.clip(pred, 1e-12, None)) - np.log(self.y)) / (self.yerr / self.y)

    def resid_chi(self, x):
        pred = self._pred(x)
        if pred is None:
            return np.full(len(self.y), BAD)
        return (self.y - pred) / self.yerr

    def seed(self, rng, i):
        # Even starts: jittered reference profile; odd starts: random steady wind.
        if i % 2 == 0:
            nodes = self.ref_nodes + rng.uniform(-0.5, 0.5, N_NODES)
        else:
            mdot = 10 ** rng.uniform(-7.0, -4.0)
            slope = rng.uniform(-2.5, -1.5)
            nodes = (wind_log_rho(mdot, log_r=LOG_R_NODES[:1])[0]
                     + slope * (LOG_R_NODES - LOG_R_NODES[0]) + rng.uniform(-0.5, 0.5, N_NODES))
        x = {f'log_rho_{k}': nodes[k] for k in range(N_NODES)}
        x['delta_sn'] = rng.uniform(0.0, 2.5)
        x['nn_sn'] = rng.uniform(8.0, 40.0)
        x['eff'] = rng.uniform(0.1, 0.9)
        x0 = np.array([x[n] for n in self.names])
        return np.clip(x0, self.lo + 1e-6, self.hi - 1e-6)


def make_problem(half, p, inner_from=None):
    ref = full_fit_nodes12()
    fixed = ref.copy()
    if half == 'late':
        early = json.load(open(inner_from))
        fixed[:7] = [early['best_params'][f'log_rho_{i}'] for i in range(7)]
        ref = fixed.copy()
        ref[7:] = full_fit_nodes12()[7:]
    return Problem(half, p, fixed, ref)


def run_start(args):
    half, p, inner_from, seed = args
    prob = make_problem(half, p, inner_from)
    rng = np.random.default_rng(seed)
    x0 = prob.seed(rng, seed)
    kw = dict(bounds=(prob.lo, prob.hi), method='trf', diff_step=1e-3, x_scale=1.0)
    try:
        s1 = least_squares(prob.resid_log, x0, max_nfev=80, **kw)
        s2 = least_squares(prob.resid_chi, s1.x, max_nfev=150, **kw)
        x, chi2 = s2.x, float(np.sum(s2.fun ** 2))
    except Exception as e:
        return dict(seed=seed, chi2=float('inf'), error=repr(e))
    return dict(seed=seed, chi2=chi2, x=x.tolist())


def set_style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'font.size': 14, 'axes.labelsize': 16, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
        'axes.linewidth': 1.2, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
    })
    return plt


def plot_lightcurve(prob, x, chi2, dof, path, title):
    """Model over the full time range; fitted half filled, other half open (not fit)."""
    import matplotlib as mpl
    from matplotlib.colors import LogNorm
    plt = set_style()
    norm = LogNorm(vmin=1, vmax=250)
    cmap = mpl.colormaps['turbo']
    fig, ax = plt.subplots(figsize=(9, 6))
    tgrid = np.logspace(np.log10(4), np.log10(3000), 250)
    fitted = half_mask(prob.half)
    for f in np.unique(FREQ_ALL):
        c = cmap(norm(f / 1e9))
        ax.plot(tgrid, prob.model(x, t=tgrid, f=np.full_like(tgrid, f)), color=c, lw=1.4)
        for sel, mfc in ((fitted, c), (~fitted, 'none')):
            m = (FREQ_ALL == f) & sel
            ax.errorbar(T_ALL[m], Y_ALL[m], YERR_ALL[m], fmt='o', ms=5, color=c, mfc=mfc,
                        elinewidth=1, capsize=0)
    ax.axvspan(T_EARLY_MAX, T_LATE_MIN, color='0.9', zorder=0)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Time since explosion [days]')
    ax.set_ylabel('Flux density [mJy]')
    ax.set_ylim(0.05, 60)
    ax.set_title(f'{title}: chi2/dof = {chi2 / dof:.1f} (filled = fitted)', fontsize=13)
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label='Frequency [GHz]')
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_density(prob, x, path, title):
    """Fitted 12-node profile vs. the full-data 8-node fit, free nodes filled, fixed open."""
    from redback_csm.core import _get_lc_generic_spline12_csm_bpl as lc
    plt = set_style()
    nodes = prob.nodes(x)
    lr = np.linspace(LOG_R_INNER, LOG_R_OUTER, 400)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for mdot, ls in [(1e-6, ':'), (1e-5, '--'), (1e-4, '-.')]:
        ax.plot(10 ** lr, 10 ** wind_log_rho(mdot, log_r=lr), color='gray', ls=ls, lw=1,
                label=rf'$\dot M = 10^{{{int(np.log10(mdot))}}}$ (20 km/s)')
    ref = full_fit_nodes12()
    ax.plot(10 ** lr, 10 ** PchipInterpolator(LOG_R_NODES, ref)(lr), color='tab:orange', lw=1.5,
            label='full-data fit (8 nodes)')
    ax.plot(10 ** lr, 10 ** PchipInterpolator(LOG_R_NODES, nodes)(lr), 'k-', lw=2,
            label=f'{prob.half}-half fit')
    free = np.array([i in FREE_NODES[prob.half] for i in range(N_NODES)])
    ax.plot(10 ** LOG_R_NODES[free], 10 ** nodes[free], 'o', color='k', ms=6, zorder=3,
            label='free node')
    ax.plot(10 ** LOG_R_NODES[~free], 10 ** nodes[~free], 'o', ms=6, mfc='white', mec='k',
            mew=1.3, ls='none', zorder=3, label='fixed node')
    o = lc(**{k: v for k, v in prob.to_kwargs(x).items()
              if k not in ('redshift', 'logepsb', 'logepse', 'p')})
    t_d, r_s = np.asarray(o.time) / 86400.0, np.asarray(o.rshock)
    for td in np.unique(prob.t):
        ax.axvline(np.interp(td, t_d, r_s), color='tab:blue', alpha=0.25, lw=0.8)
    for td in (10, 100, 355, 789, 2668):
        ax.text(np.interp(td, t_d, r_s), 1.02, f'{td} d', transform=ax.get_xaxis_transform(),
                ha='center', fontsize=8, color='tab:blue')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Radius [cm]')
    ax.set_ylabel(r'$\rho_{\rm CSM}$ [g cm$^{-3}$]')
    ax.set_title(title, fontsize=13, pad=18)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--half', choices=['early', 'late'], required=True)
    ap.add_argument('--inner-from', type=str, default=None)
    ap.add_argument('--n-starts', type=int, default=32)
    ap.add_argument('--p', type=float, default=2.1)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if args.half == 'late' and args.inner_from is None:
        ap.error('--half late needs --inner-from <early-half JSON>')

    prob = make_problem(args.half, args.p, args.inner_from)
    dof = len(prob.y) - len(prob.names)
    print(f'{args.half}: {len(prob.y)} points, {len(prob.names)} free ({prob.names}), dof={dof}',
          flush=True)
    jobs = [(args.half, args.p, args.inner_from, args.seed + i) for i in range(args.n_starts)]
    results = []
    with Pool(args.procs) as pool:
        for r in pool.imap_unordered(run_start, jobs):
            results.append(r)
            print(f'start {len(results)}/{len(jobs)} seed={r["seed"]} chi2/dof={r["chi2"] / dof:.2f}'
                  f' {json.dumps(r.get("x"))}', flush=True)
    results = sorted(results, key=lambda r: r['chi2'])

    tag = f'step2c_split_{args.half}_p{args.p:g}'
    best = results[0]
    x = np.array(best['x'])
    kw = prob.to_kwargs(x)
    print(f'BEST chi2={best["chi2"]:.1f} chi2/dof={best["chi2"] / dof:.2f}')
    for n in prob.names:
        print(f'  {n:16s} = {kw[n]:.4g}')
    json.dump(dict(args=vars(args), dof=dof, log_r_nodes=LOG_R_NODES.tolist(),
                   free_nodes=FREE_NODES[args.half], all_nodes=prob.nodes(x).tolist(),
                   best_params={n: kw[n] for n in prob.names},
                   all=[{k: v for k, v in r.items() if k in ('seed', 'chi2', 'x')} for r in results]),
              open(DIAG / f'{tag}.json', 'w'), indent=1)
    plot_lightcurve(prob, x, best['chi2'], dof, DIAG / f'{tag}_best.png', tag)
    plot_density(prob, x, DIAG / f'{tag}_density.png', f'{tag}: CSM density')
    print(f'saved {DIAG / (tag + "_best.png")}, {DIAG / (tag + "_density.png")}')


if __name__ == '__main__':
    main()
