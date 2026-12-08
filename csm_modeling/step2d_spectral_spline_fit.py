"""
Step 2d (CLAUDE_modelling_SOP.md): 8-node STATIC spline CSM radio fit with the optional
spectral physics added to redback-csm in v0.2 (commit 9035d0f), following N. Sarin's
2026-10 suggestions after he reproduced our Step 2c chi2/dof ~11:
  - static CSM (`static_spline_csm_bpl_radio`), not the homologous generic_* models,
  - one model call per likelihood evaluation with a per-point frequency array
    (the repeated-phase bug that made this unusable before is fixed upstream),
  - free p, synchrotron cooling break (`cooling=True`, free `log_nu_c_scale`),
    broadened SSA turnover (`ssa_alpha_thick`, `ssa_smoothing`), external free-free
    absorption (`log_tau_ff`, `ff_time_index`; tau ~ nu^-2.1 t^-delta, referenced to
    1 GHz and 100 d),
  - an extra fractional error added in quadrature to the data errors (he used ~25%),
  - a short emcee run around the best fit for credible intervals.

Two stages:
  1. seeded multistart least-squares (same two-stage scheme as Steps 2b/2c: relative-log
     residuals, then chi2 residuals), against the inflated errors;
  2. emcee around the best start, uniform priors on the search box.

Fixed (SOP decisions): mej_sn=3, esn=1.2 (Maeda et al. 2023b), z=0.003793, eps_e=0.1.
eps_B is now FREE (Nikhil's fit), U(-4, --log-epsb-max).

Run: conda activate 18ivc_csm && OMP_NUM_THREADS=1 python csm_modeling/step2d_spectral_spline_fit.py \
         [--n-starts 48] [--frac-err 0.25] [--log-epsb-max 0] [--nsteps 4000]
"""
import argparse
import sys
import json
import time as timemod
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from redback_csm.models import static_spline_csm_bpl_radio

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
import functions  # noqa: E402  (shared plot style + radio band offsets)
OUT = REPO_ROOT / 'csm_modeling' / 'diagnostics'

radio = pd.read_csv(REPO_ROOT / 'data' / 'radio_18ivc_data.csv')
T = radio['phase'].values
FREQ = radio['freq'].values * 1e9
Y = radio['flux'].values
YERR = radio['flux_err'].values
BAD = 1e3

REDSHIFT = 0.003793
N_NODES = 8
# r_outer >= 1e18 cm: Step 2c showed the shock reaches ~3e17 cm by 2668 d in low-density fits.
LOG_R_INNER, LOG_R_OUTER = 14.0, 18.0
LOG_R_NODES = np.linspace(LOG_R_INNER, LOG_R_OUTER, N_NODES)

FIXED = dict(redshift=REDSHIFT, log_r_inner=LOG_R_INNER, log_r_outer=LOG_R_OUTER,
             mej_sn=3.0, esn=1.2, logepse=-1.0, cooling=True,
             ff_nu_ref_ghz=1.0, ff_t_ref_days=100.0)

# name: (lo, hi); 'log10_ssa_smoothing' is sampled in log10 (LogUniform 0.3-30, as in
# the redback-csm default prior) and converted in to_kwargs.
def search_box(log_epsb_max):
    box = {f'log_rho_{i}': (-25.0, -12.0) for i in range(N_NODES)}
    box.update({
        'delta_sn': (0.0, 2.9),
        'nn_sn': (6.0, 100.0),
        'eff': (0.01, 1.0),
        'logepsb': (-4.0, log_epsb_max),
        'p': (2.0, 4.0),
        'log_nu_c_scale': (-3.0, 3.0),
        'ssa_alpha_thick': (0.0, 2.5),
        'log10_ssa_smoothing': (np.log10(0.3), np.log10(30.0)),
        'log_tau_ff': (-4.0, 4.0),
        'ff_time_index': (0.0, 4.0),
    })
    return box


def wind_log_rho(mdot_msun_yr, vwind_kms=20.0, log_r=LOG_R_NODES):
    mdot = mdot_msun_yr * 1.989e33 / 3.156e7
    return np.log10(mdot / (4 * np.pi * (10 ** log_r) ** 2 * vwind_kms * 1e5))


class Problem:
    def __init__(self, frac_err, log_epsb_max):
        box = search_box(log_epsb_max)
        self.names = list(box)
        self.lo = np.array([box[n][0] for n in self.names])
        self.hi = np.array([box[n][1] for n in self.names])
        self.frac_err = frac_err
        self.sigma = np.sqrt(YERR ** 2 + (frac_err * Y) ** 2)

    def to_kwargs(self, x):
        kw = dict(FIXED)
        for n, v in zip(self.names, x):
            if n == 'log10_ssa_smoothing':
                kw['ssa_smoothing'] = 10 ** float(v)
            else:
                kw[n] = float(v)
        return kw

    def model(self, x, t=T, f=FREQ):
        return static_spline_csm_bpl_radio(time=np.asarray(t, float),
                                           frequency=np.asarray(f, float), **self.to_kwargs(x))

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
        return (np.log(np.clip(pred, 1e-12, None)) - np.log(Y)) / (self.sigma / Y)

    def resid_chi(self, x):
        pred = self._pred(x)
        if pred is None:
            return np.full(len(Y), BAD)
        return (Y - pred) / self.sigma

    def log_prob(self, x):
        if np.any(x < self.lo) or np.any(x > self.hi):
            return -np.inf
        pred = self._pred(x)
        if pred is None:
            return -np.inf
        return -0.5 * np.sum(((Y - pred) / self.sigma) ** 2)

    def seed(self, rng):
        mdot = 10 ** rng.uniform(-7.0, -4.0)
        slope = rng.uniform(-2.5, -1.5)
        nodes = wind_log_rho(mdot)[0] + slope * (LOG_R_NODES - LOG_R_NODES[0])
        nodes += rng.uniform(-0.5, 0.5, N_NODES)
        x = {f'log_rho_{i}': nodes[i] for i in range(N_NODES)}
        x.update(delta_sn=rng.uniform(0.0, 2.0), nn_sn=rng.uniform(8.0, 40.0),
                 eff=rng.uniform(0.1, 0.9), logepsb=rng.uniform(-3.0, -0.5),
                 p=rng.uniform(2.1, 3.0), log_nu_c_scale=rng.uniform(-1.0, 1.0),
                 ssa_alpha_thick=rng.uniform(0.8, 2.5),
                 log10_ssa_smoothing=rng.uniform(-0.3, 1.0),
                 log_tau_ff=rng.uniform(-2.0, 1.0), ff_time_index=rng.uniform(0.5, 3.0))
        x0 = np.array([x[n] for n in self.names])
        return np.clip(x0, self.lo + 1e-6, self.hi - 1e-6)


PROB = None  # per-process, set by _init


def _init(frac_err, log_epsb_max):
    global PROB
    PROB = Problem(frac_err, log_epsb_max)


def run_start(seed):
    rng = np.random.default_rng(seed)
    x0 = PROB.seed(rng)
    kw = dict(bounds=(PROB.lo, PROB.hi), method='trf', diff_step=1e-3, x_scale=1.0)
    try:
        s1 = least_squares(PROB.resid_log, x0, max_nfev=400, **kw)
        s2 = least_squares(PROB.resid_chi, s1.x, max_nfev=600, **kw)
        x, chi2 = s2.x, float(np.sum(s2.fun ** 2))
    except Exception as e:
        return dict(seed=seed, chi2=float('inf'), error=repr(e))
    return dict(seed=seed, chi2=chi2, x=x.tolist())


def _log_prob(x):
    return PROB.log_prob(x)


# ----------------------------------------------------------------------------- plots
def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    functions.set_plot_style()
    plt.rcParams['text.usetex'] = False  # importing redback switches LaTeX rendering on
    return plt


def plot_lightcurve(prob, x, chain, path, title):
    """Band-offset light curve (CLAUDE_plotting.md): data by band x 3^k, one model curve
    and 68% band per band at the band's median observed frequency, dashed before the
    band's first data point. Data keep their own-frequency turbo color."""
    plt = _style()
    import matplotlib as mpl
    from matplotlib.colors import LogNorm
    norm, cmap = LogNorm(vmin=1, vmax=250), mpl.colormaps['turbo']
    band = np.array([functions.radio_band(f / 1e9) for f in FREQ])
    offsets = functions.band_offsets(band)
    fig, ax = plt.subplots(figsize=(9, 9))
    tgrid = np.logspace(np.log10(4), np.log10(3000), 200)
    labels = []
    for name, k in offsets.items():
        m = band == name
        sc = functions.BAND_OFFSET_FACTOR ** k
        f_rep = np.median(FREQ[m])
        c = cmap(norm(f_rep / 1e9))
        fg = np.full_like(tgrid, f_rep)
        if chain is not None:
            curves = np.array([prob.model(s, t=tgrid, f=fg) for s in chain])
            lo, hi = np.percentile(curves, [16, 84], axis=0)
        early = tgrid <= T[m].min()
        if chain is not None:  # credible band only where the band has data
            ax.fill_between(tgrid[~early], lo[~early] * sc, hi[~early] * sc, color=c, alpha=0.2, lw=0)
        mod = prob.model(x, t=tgrid, f=fg) * sc
        ax.plot(tgrid[early], mod[early], color=c, lw=1.2, ls='--')
        ax.plot(tgrid[~early], mod[~early], color=c, lw=1.6)
        for f in np.unique(FREQ[m]):
            mf = m & (FREQ == f)
            ax.errorbar(T[mf], Y[mf] * sc, YERR[mf] * sc, fmt='o', ms=6, color=cmap(norm(f / 1e9)),
                        elinewidth=1, capsize=0, zorder=3)
        labels.append((mod[-1], f'{name} ({f_rep / 1e9:.3g} GHz) {functions.offset_label(k)}', c, k))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Time since explosion [days]')
    ax.set_ylabel(functions.offset_ylabel())
    yd = np.array([Y[i] * functions.BAND_OFFSET_FACTOR ** offsets[band[i]] for i in range(len(Y))])
    ax.set_ylim(yd.min() / 5, yd.max() * 5)
    ax.set_title(title, fontsize=13)
    fig.tight_layout()
    functions.label_bands_right(ax, labels)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def sed_groups(max_dt_frac=0.02):
    """Diagnostic grouping of consecutive phases with dt/t < 2% (plot only, not a SED fit)."""
    phases = np.unique(T)
    groups, cur = [], [phases[0]]
    for ph in phases[1:]:
        if (ph - cur[0]) / cur[0] < max_dt_frac:
            cur.append(ph)
        else:
            groups.append(cur)
            cur = [ph]
    groups.append(cur)
    out = []
    for g in groups:
        m = np.isin(T, g)
        if np.unique(FREQ[m]).size >= 3:
            out.append((float(np.mean(T[m])), m))
    return out


def plot_seds(prob, x, chain, path, title):
    plt = _style()
    groups = sed_groups()
    ncol = 4
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.3 * nrow), sharex=True)
    nu = np.geomspace(1e9, 3e11, 120)
    for ax, (tm, m) in zip(axes.flat, groups):
        tt = np.full_like(nu, tm)
        if chain is not None:
            curves = np.array([prob.model(s, t=tt, f=nu) for s in chain])
            lo, hi = np.percentile(curves, [16, 84], axis=0)
            ax.fill_between(nu / 1e9, lo, hi, color='tab:blue', alpha=0.25, lw=0)
        ax.plot(nu / 1e9, prob.model(x, t=tt, f=nu), color='tab:blue', lw=1.4)
        ax.errorbar(FREQ[m] / 1e9, Y[m], YERR[m], fmt='ko', ms=4, capsize=0)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(f'{tm:.0f} d', fontsize=12)
        ymax = max(Y[m].max(), 1e-3) * 3
        ax.set_ylim(min(Y[m].min(), ymax) / 10, ymax)
    for ax in axes.flat[len(groups):]:
        ax.axis('off')
    for ax in axes[-1]:
        ax.set_xlabel('Frequency [GHz]')
    for ax in axes[:, 0]:
        ax.set_ylabel('Flux [mJy]')
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_density(prob, x, chain, path, title):
    plt = _style()
    from scipy.interpolate import PchipInterpolator
    from redback_csm.core import _get_lc_static_spline_csm_bpl as lc
    lr = np.linspace(LOG_R_INNER, LOG_R_OUTER, 300)
    idx = [prob.names.index(f'log_rho_{i}') for i in range(N_NODES)]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for mdot, ls in [(1e-6, ':'), (1e-5, '--'), (1e-4, '-.')]:
        ax.plot(10 ** lr, 10 ** wind_log_rho(mdot, log_r=lr), color='gray', ls=ls, lw=1,
                label=rf'$\dot M = 10^{{{int(np.log10(mdot))}}}$ (20 km/s)')
    if chain is not None:
        prof = np.array([PchipInterpolator(LOG_R_NODES, s[idx])(lr) for s in chain])
        lo, hi = np.percentile(prof, [16, 84], axis=0)
        ax.fill_between(10 ** lr, 10 ** lo, 10 ** hi, color='k', alpha=0.2, lw=0, label='68%')
    ax.plot(10 ** lr, 10 ** PchipInterpolator(LOG_R_NODES, x[idx])(lr), 'k-', lw=2, label='best fit')
    ax.plot(10 ** LOG_R_NODES, 10 ** x[idx], 'ko', ms=6)
    kw = prob.to_kwargs(x)
    core_kw = {k: v for k, v in kw.items()
               if k in ('log_r_inner', 'log_r_outer', 'delta_sn', 'nn_sn', 'mej_sn', 'esn', 'eff')
               or k.startswith('log_rho_')}
    o = lc(**core_kw)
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
    return t_d, r_s


def plot_corner(prob, flat, path):
    _style()
    import corner
    keep = [n for n in prob.names if not n.startswith('log_rho_')]
    idx = [prob.names.index(n) for n in keep]
    fig = corner.corner(flat[:, idx], labels=keep, quantiles=[0.16, 0.5, 0.84],
                        show_titles=True, title_kwargs={'fontsize': 9}, label_kwargs={'fontsize': 10})
    fig.savefig(path, dpi=120)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-starts', type=int, default=48)
    ap.add_argument('--frac-err', type=float, default=0.25)
    ap.add_argument('--log-epsb-max', type=float, default=0.0)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--nwalkers', type=int, default=64)
    ap.add_argument('--nsteps', type=int, default=4000)
    ap.add_argument('--tag', type=str, default=None)
    ap.add_argument('--init-from', type=str, default=None,
                    help='tag of a previous run: skip the multistart and start the walkers from '
                         'draws of its saved posterior chain (no burn-in from a point)')
    ap.add_argument('--moves', choices=('stretch', 'de'), default='stretch',
                    help="'de' = 80%% DEMove + 20%% DESnookerMove, usually much shorter tau than "
                         "the default stretch move in ~20 dimensions")
    ap.add_argument('--checkpoint-every', type=int, default=5000)
    args = ap.parse_args()
    tag = args.tag or f'step2d_spectral_spline_f{args.frac_err:g}_epsbmax{args.log_epsb_max:g}'

    prob = Problem(args.frac_err, args.log_epsb_max)
    dof = len(Y) - len(prob.names)
    print(f'{len(prob.names)} free params, {len(Y)} points, dof={dof}: {prob.names}', flush=True)
    rng = np.random.default_rng(args.seed)

    if args.init_from:
        prev = json.load(open(OUT / f'{args.init_from}.json'))
        assert prev['names'] == prob.names, 'parameter set differs from --init-from run'
        results = prev['multistart']
        best = np.array(prev['best'])
        prev_chain = np.load(OUT / f'{args.init_from}_chain.npy')
        p0 = prev_chain[rng.choice(len(prev_chain), size=args.nwalkers, replace=False)]
        print(f'init from {args.init_from}: {len(prev_chain)} posterior draws, best chi2 '
              f'{prev["chi2_inflated"]:.1f}', flush=True)
    else:
        # ---- stage 1: multistart least squares
        t0 = timemod.time()
        results = []
        with Pool(args.procs, initializer=_init, initargs=(args.frac_err, args.log_epsb_max)) as pool:
            for r in pool.imap_unordered(run_start, range(args.seed, args.seed + args.n_starts)):
                results.append(r)
                print(f'start {len(results)}/{args.n_starts} seed={r["seed"]} chi2/dof={r["chi2"] / dof:.2f}',
                      flush=True)
        results = sorted(results, key=lambda r: r['chi2'])
        print(f'multistart done in {(timemod.time() - t0) / 60:.1f} min. best 10 chi2/dof:',
              [round(r['chi2'] / dof, 2) for r in results[:10]], flush=True)
        best = np.array(results[0]['x'])
        scale = 1e-3 * (prob.hi - prob.lo)
        p0 = np.clip(best + scale * rng.standard_normal((args.nwalkers, best.size)),
                     prob.lo + 1e-9, prob.hi - 1e-9)

    # ---- stage 2: emcee
    import emcee
    moves = None
    if args.moves == 'de':
        moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    t0 = timemod.time()
    with Pool(args.procs, initializer=_init, initargs=(args.frac_err, args.log_epsb_max)) as pool:
        sampler = emcee.EnsembleSampler(args.nwalkers, best.size, _log_prob, pool=pool, moves=moves)
        for _ in sampler.sample(p0, iterations=args.nsteps, progress=False):
            it = sampler.iteration
            if it % args.checkpoint_every == 0 or it == args.nsteps:
                tau_now = sampler.get_autocorr_time(tol=0)
                np.save(OUT / f'{tag}_rawchain.npy', sampler.get_chain())
                print(f'step {it}/{args.nsteps} ({(timemod.time() - t0) / 60:.1f} min): '
                      f'tau max {np.max(tau_now):.0f} median {np.median(tau_now):.0f} '
                      f'-> {it / np.max(tau_now):.0f} x tau_max, acceptance '
                      f'{np.mean(sampler.acceptance_fraction):.2f}', flush=True)
    print(f'emcee done in {(timemod.time() - t0) / 60:.1f} min, '
          f'acceptance {np.mean(sampler.acceptance_fraction):.2f}', flush=True)
    try:
        tau = sampler.get_autocorr_time(tol=0)
        print(f'autocorr time: max {np.max(tau):.0f}, median {np.median(tau):.0f} steps '
              f'(chain {args.nsteps}; want > 50x tau)', flush=True)
    except Exception as e:
        tau = None
        print('autocorr failed:', e)
    # Walkers already start on the posterior with --init-from; discard a few tau regardless.
    burn = args.nsteps // 2 if tau is None else int(min(args.nsteps // 2, 5 * np.max(tau)))
    flat = sampler.get_chain(discard=burn, thin=10, flat=True)
    lp = sampler.get_log_prob(discard=burn, thin=10, flat=True)
    # Best point overall (emcee may improve on the optimizer)
    all_lp = sampler.get_log_prob(flat=True)
    all_x = sampler.get_chain(flat=True)
    if -2 * all_lp.max() < float(np.sum(prob.resid_chi(best) ** 2)):
        best = all_x[np.argmax(all_lp)]

    # ---- report
    pred = prob.model(best)
    chi2_tot = float(np.sum(((Y - pred) / prob.sigma) ** 2))
    chi2_stat = float(np.sum(((Y - pred) / YERR) ** 2))
    print(f'BEST chi2 (with {args.frac_err:.0%} frac err) = {chi2_tot:.1f}, chi2/dof = {chi2_tot / dof:.2f}')
    print(f'     chi2 (stat errors only)       = {chi2_stat:.1f}, chi2/dof = {chi2_stat / dof:.2f}')
    q = np.percentile(flat, [16, 50, 84], axis=0)
    summary = {}
    for i, n in enumerate(prob.names):
        summary[n] = dict(best=float(best[i]), p16=float(q[0, i]), p50=float(q[1, i]), p84=float(q[2, i]))
        print(f'  {n:20s} best {best[i]:8.3f}   median {q[1, i]:8.3f}  [{q[0, i]:8.3f}, {q[2, i]:8.3f}]')
    contrib = ((Y - pred) / prob.sigma) ** 2
    order = np.argsort(contrib)[::-1]
    print('Largest chi2 contributions (inflated errors):')
    for k in order[:12]:
        print(f'  {T[k]:7.1f} d {FREQ[k] / 1e9:6.1f} GHz  data {Y[k]:7.3f}  model {pred[k]:7.3f}  '
              f'ratio {pred[k] / Y[k]:5.2f}  chi2 {contrib[k]:6.1f}')

    # Derived: nu_c at a few epochs isn't returned by the model; report B-free quantities only.
    json.dump(dict(args=vars(args), names=prob.names, dof=dof, log_r_nodes=LOG_R_NODES.tolist(),
                   fixed={k: v for k, v in FIXED.items()},
                   chi2_inflated=chi2_tot, chi2_stat=chi2_stat, best=best.tolist(), summary=summary,
                   autocorr=None if tau is None else tau.tolist(),
                   acceptance=float(np.mean(sampler.acceptance_fraction)), burn=burn,
                   multistart=[{k: v for k, v in r.items() if k in ('seed', 'chi2', 'x')} for r in results]),
              open(OUT / f'{tag}.json', 'w'), indent=1)
    np.save(OUT / f'{tag}_chain.npy', flat)

    draws = flat[rng.choice(len(flat), size=min(200, len(flat)), replace=False)]
    title = f'{tag}: chi2/dof = {chi2_tot / dof:.2f} ({args.frac_err:.0%} err), {chi2_stat / dof:.1f} (stat)'
    plot_lightcurve(prob, best, draws, OUT / f'{tag}_lightcurve.png', title)
    plot_seds(prob, best, draws, OUT / f'{tag}_seds.png', tag)
    t_d, r_s = plot_density(prob, best, draws, OUT / f'{tag}_density.png', f'{tag}: CSM density')
    plot_corner(prob, flat, OUT / f'{tag}_corner.png')
    print('shock radius [cm]: ' + ', '.join(f'{td} d {np.interp(td, t_d, r_s):.2e}'
                                             for td in (17, 200, 355, 789, 1365, 2668)))
    print(f'saved {OUT}/{tag}_{{lightcurve,seds,density,corner}}.png, .json, _chain.npy')


if __name__ == '__main__':
    main()
