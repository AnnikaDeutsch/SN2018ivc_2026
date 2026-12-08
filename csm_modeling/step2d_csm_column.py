"""
Column density of unshocked CSM ahead of the forward shock, predicted by the Step 2d
static-spline radio fit (dynesty posterior), for comparison with the Chandra intrinsic
N_H upper limits (CLAUDE_xray_SOP.md, "Intrinsic N_H upper limits").

rho_CSM(r) is the same PCHIP log-log interpolation of the 8 density nodes that redback-csm
uses (create_static_spline_csm_density); R_sh(t) is the forward-shock radius from the same
redback-csm core call the light-curve model uses.

The radio data only probe the CSM the shock has swept by the last radio epoch,
R_max = R_sh(t_last). Beyond R_max the nodes are prior-dominated (the log r = 18 node is
unconstrained, U(-25, -12)), so integrating to the model boundary r_outer = 1e18 cm would
just return the prior. Two columns are computed instead, per posterior draw:

    N_con(t) = (X_sun / m_p) * int_{R_sh(t)}^{R_max} rho dr      (radio-constrained part; a
                                                                 lower limit on the total)
    N_wind(t) = N_con(t) + (X_sun / m_p) * rho(R_max) * R_max   (r^-2 wind continuation
                                                                 beyond R_max, to infinity)

Conversion: X-ray "N_H" is an equivalent H column for solar abundances (photoelectric
absorption is by metals). For CSM with a solar metal mass fraction, the X-ray-equivalent
column is rho * X_sun / m_p whatever the actual H/He split, so X_sun = 0.70 is used
throughout. The model column is the total column; the X-ray limits only apply to gas that
is not fully ionized.

Run: conda activate 18ivc_csm && python csm_modeling/step2d_csm_column.py [--n-draws 500]
Outputs: csm_modeling/diagnostics/step2d_csm_column_{timeseries,epochs}.csv
(nhcon_* = N_con, nhwind_* = N_wind; best = max-L sample, pXX = posterior percentiles)
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

import step2d_spectral_spline_fit as s2d
from step2d_spectral_spline_fit import OUT, T, LOG_R_NODES, LOG_R_INNER, LOG_R_OUTER, N_NODES, Problem
from redback_csm.core import _get_lc_static_spline_csm_bpl as lc

TAG = 'step2d_dynesty_f0.25_epsbmax0_nlive1000'
M_P = 1.67262192e-24
X_SUN = 0.70
XRAY_EPOCHS = {'20306': 12.694, '29071_29072': 1868.729, '31211_31996': 2550.338}
T_GRID = np.logspace(0, np.log10(3500), 400)
LOG_R_FINE = np.linspace(LOG_R_INNER, LOG_R_OUTER, 4000)


def column_vs_time(prob, x, t_days):
    """Returns R_sh [cm], N_con, N_wind [cm^-2], rho at R_sh [g cm^-3] at t_days, and R_max."""
    kw = prob.to_kwargs(x)
    core_kw = {k: v for k, v in kw.items()
               if k in ('log_r_inner', 'log_r_outer', 'delta_sn', 'nn_sn', 'mej_sn', 'esn', 'eff')
               or k.startswith('log_rho_')}
    o = lc(**core_kw)
    td, rs = np.asarray(o.time) / 86400.0, np.asarray(o.rshock)
    r_sh = 10 ** np.interp(np.log10(t_days), np.log10(td), np.log10(rs))
    r_max = 10 ** np.interp(np.log10(T.max()), np.log10(td), np.log10(rs))

    idx = [prob.names.index(f'log_rho_{i}') for i in range(N_NODES)]
    log_rho = PchipInterpolator(LOG_R_NODES, x[idx])(LOG_R_FINE)
    r = 10 ** LOG_R_FINE
    n_eq = 10 ** log_rho * X_SUN / M_P
    # cumulative integral from r out to the grid edge (trapezoid in r)
    seg = 0.5 * (n_eq[1:] + n_eq[:-1]) * np.diff(r)
    cum_out = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])
    at = lambda rr, y: np.interp(np.log10(np.clip(rr, r[0], r[-1])), LOG_R_FINE, y)
    n_con = np.clip(at(r_sh, cum_out) - at(r_max, cum_out), 0.0, None)
    n_wind = n_con + 10 ** at(r_max, log_rho) * X_SUN / M_P * r_max
    rho_sh = 10 ** at(r_sh, log_rho)
    return r_sh, n_con, n_wind, rho_sh, r_max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-draws', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    meta = json.load(open(OUT / f'{TAG}.json'))
    prob = Problem(meta['args']['frac_err'], meta['args']['log_epsb_max'])
    assert prob.names == meta['names']
    best = np.array(meta['best'])
    post = np.load(OUT / f'{TAG}_chain.npy')
    rng = np.random.default_rng(args.seed)
    draws = post[rng.choice(len(post), size=min(args.n_draws, len(post)), replace=False)]

    t_ep = np.array(list(XRAY_EPOCHS.values()))
    t_all = np.concatenate([T_GRID, t_ep])
    r_best, ncon_best, nwind_best, rho_best, rmax_best = column_vs_time(prob, best, t_all)
    R, NC, NW, RHO, RMAX = [], [], [], [], []
    for i, x in enumerate(draws):
        r, nc, nw, rho, rmax = column_vs_time(prob, x, t_all)
        R.append(r), NC.append(nc), NW.append(nw), RHO.append(rho), RMAX.append(rmax)
        if (i + 1) % 100 == 0:
            print(f'{i + 1}/{len(draws)} draws', flush=True)
    R, NC, NW, RHO, RMAX = map(np.array, (R, NC, NW, RHO, RMAX))
    PCTS = (5, 16, 50, 84, 95)
    q = lambda a: np.percentile(a, PCTS, axis=0)
    qR, qNC, qNW, qRHO = q(R), q(NC), q(NW), q(RHO)
    print(f'R_max = R_sh({T.max():.0f} d): best {rmax_best:.3g} cm, posterior median {np.median(RMAX):.3g} cm')

    ng = len(T_GRID)
    ts = pd.DataFrame(dict(t_days=T_GRID, r_sh_best=r_best[:ng], nhcon_best=ncon_best[:ng],
                           nhwind_best=nwind_best[:ng]))
    for j, p in enumerate(PCTS):
        ts[f'r_sh_p{p}'] = qR[j, :ng]
        ts[f'nhcon_p{p}'] = qNC[j, :ng]
        ts[f'nhwind_p{p}'] = qNW[j, :ng]
    ts['t_last_radio'] = T.max()
    ts.to_csv(OUT / 'step2d_csm_column_timeseries.csv', index=False)

    xr = pd.read_csv(s2d.REPO_ROOT / 'data/Chandra/spectral_fitting/fits/xray_intrinsic_nh_pyxspec.csv',
                     dtype={'epoch': str})
    xr = xr[xr.adopted]
    rows = []
    for k, (ep, td) in enumerate(XRAY_EPOCHS.items()):
        c = ng + k
        lim = {a: xr[(xr.epoch == ep) & (xr.abund == a)].nH_intr_hi90_1e22.item() * 1e22
               for a in ('angr', 'wilm')}
        rows.append(dict(epoch=ep, t_days=td,
                         r_sh_best=r_best[c], r_sh_p16=qR[1, c], r_sh_p50=qR[2, c], r_sh_p84=qR[3, c],
                         rho_sh_best=rho_best[c], rho_sh_p50=qRHO[2, c],
                         **{f'nhcon_p{p}': qNC[j, c] for j, p in enumerate(PCTS)}, nhcon_best=ncon_best[c],
                         **{f'nhwind_p{p}': qNW[j, c] for j, p in enumerate(PCTS)}, nhwind_best=nwind_best[c],
                         xray_ul90_angr=lim['angr'], xray_ul90_wilm=lim['wilm'],
                         frac_wind_below_wilm_ul=float(np.mean(NW[:, c] < lim['wilm'])),
                         frac_con_below_wilm_ul=float(np.mean(NC[:, c] < lim['wilm']))))
    ep_df = pd.DataFrame(rows)
    ep_df.to_csv(OUT / 'step2d_csm_column_epochs.csv', index=False)
    pd.set_option('display.width', 200)
    print(ep_df.to_string(float_format=lambda v: f'{v:.3g}'))
    print(f'saved {OUT}/step2d_csm_column_{{timeseries,epochs}}.csv')


if __name__ == '__main__':
    main()
