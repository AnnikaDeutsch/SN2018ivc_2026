"""
Step 2c (CLAUDE_modelling_SOP.md): radio-only fit with a spline CSM density profile
(`generic_spline_csm_bpl_radio`) for SN 2018ivc. Follows Step 2b (Gaussian shells), which
let the optimizer put narrow, unconstrained density spikes in the data gaps.

Run with: conda activate 18ivc_csm && python csm_modeling/step2c_spline_radio_fit.py \
    [--nlive N] [--label LABEL] [--p 2.1]

CSM = 8 log-density nodes, evenly spaced in log r between log_r_inner and log_r_outer,
PCHIP-interpolated in log-log space (shape-preserving, no ringing), zero density outside
[r_inner, r_outer]. The node radii are FIXED here (log r = 14.0 ... 17.5, 0.5 dex spacing)
so each node is a density at a known radius: the shock is at ~5.6e14 cm at 4 d and
~1.7e17 cm at 2650 d for an Mdot~1e-4 wind, so nodes 1-7 span the data and node 0 (1e14 cm)
only sets the profile swept up before the first epoch.

Fixed (same decisions as Steps 2/2b, see SOP): mej_sn=3, esn=1.2 (Maeda et al. 2023b),
redshift=0.003793, eps_e = eps_b = 0.1, p = 2.1, interval_sn (20 km/s CSM at 5e16 cm).
Free: log_rho_0..7, delta_sn, nn_sn, eff (11 parameters).

Same per-frequency wrapper as Steps 2/2b: the model's `frequency` kwarg broadcasts against
its internal Fortran time grid, so loop over unique frequencies; signature must be
`(time, **kwargs)` with `frequency` popped from kwargs.
"""
import argparse
import time as timemod
from pathlib import Path

import numpy as np
import pandas as pd
import bilby
import redback
import redback.priors

from redback_csm.models import generic_spline_csm_bpl_radio

from step2_radio_only_fit import build_transient
from step2b_shell_radio_fit import (
    REDSHIFT, MEJ_SN, ESN, LOG_EPS, P_DEFAULT, interval_sn_days)

REPO_ROOT = Path(__file__).resolve().parent.parent
N_NODES = 8
LOG_R_INNER, LOG_R_OUTER = 14.0, 17.5
LOG_R_NODES = np.linspace(LOG_R_INNER, LOG_R_OUTER, N_NODES)
LOG_RHO_MIN, LOG_RHO_MAX = -25.0, -12.0


def spline_radio_multifreq(time, **kwargs):
    kwargs = dict(kwargs)
    frequency = np.asarray(kwargs.pop('frequency'), dtype=float)
    time = np.asarray(time, dtype=float)
    out = np.empty_like(time)
    for f in np.unique(frequency):
        mask = frequency == f
        out[mask] = generic_spline_csm_bpl_radio(time=time[mask], frequency=f, **kwargs)
    return out


def wind_log_rho(mdot_msun_yr, vwind_kms=20.0, log_r=LOG_R_NODES):
    """log10 density of a steady wind at the node radii (for seeding/plot reference)."""
    mdot = mdot_msun_yr * 1.989e33 / 3.156e7
    return np.log10(mdot / (4 * np.pi * (10 ** log_r) ** 2 * vwind_kms * 1e5))


def build_priors(p=P_DEFAULT):
    priors = redback.priors.get_priors(model='generic_spline_csm_bpl_radio')
    priors['redshift'] = REDSHIFT
    priors['mej_sn'] = MEJ_SN
    priors['esn'] = ESN
    del priors['vej_max_ratio']  # auto-generated for BPL models, not a parameter here
    priors['logepsb'] = LOG_EPS
    priors['logepse'] = LOG_EPS
    priors['p'] = p
    priors['interval_sn'] = interval_sn_days()
    priors['log_r_inner'] = LOG_R_INNER
    priors['log_r_outer'] = LOG_R_OUTER
    # Default node prior (-22, -10) is too high at the outer nodes: an Mdot = 1e-6 wind
    # is ~1e-23 g/cm3 at 3e17 cm.
    for i in range(N_NODES):
        priors[f'log_rho_{i}'] = bilby.core.prior.Uniform(
            LOG_RHO_MIN, LOG_RHO_MAX, name=f'log_rho_{i}',
            latex_label=priors[f'log_rho_{i}'].latex_label)
    priors['delta_sn'] = bilby.core.prior.Uniform(
        0.0, 2.9, name='delta_sn', latex_label=r'$\delta_{\mathrm{SN}}$')
    priors['nn_sn'] = bilby.core.prior.Uniform(
        6.0, 100.0, name='nn_sn', latex_label=r'$n_{\mathrm{SN}}$')
    return priors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nlive', type=int, default=500)
    parser.add_argument('--p', type=float, default=P_DEFAULT)
    parser.add_argument('--label', type=str, default=None)
    parser.add_argument('--outdir', type=str, default=str(REPO_ROOT / 'csm_modeling' / 'outdir'))
    args = parser.parse_args()
    label = args.label or f'step2c_spline_radio_p{args.p:g}'

    radio = pd.read_csv(REPO_ROOT / 'data' / 'radio_18ivc_data.csv')
    transient = build_transient(radio)
    priors = build_priors(args.p)
    free_params = [k for k, v in priors.items() if hasattr(v, 'sample')]
    print(f"Free parameters ({len(free_params)}): {free_params}")

    model_kwargs = dict(frequency=radio['freq'].values * 1e9, output_format='flux_density')

    t0 = timemod.time()
    result = redback.fit_model(
        transient=transient, model=spline_radio_multifreq, model_kwargs=model_kwargs,
        prior=priors, sampler='dynesty', nlive=args.nlive, outdir=args.outdir,
        label=label, plot=False, clean=True,
    )
    dt = timemod.time() - t0
    print(f"Done in {dt/60:.1f} min. log Z = {result.log_evidence:.2f} +/- {result.log_evidence_err:.2f}")

    result.plot_corner(filename=f"{args.outdir}/{label}_corner.png", show=False)
    ax = result.plot_lightcurve(model=spline_radio_multifreq, save=False, show=False,
                                legend_cols=3, fontsize_legend=7)
    ax.legend(*ax.get_legend_handles_labels(), title='Frequency [Hz]', loc='upper left',
              bbox_to_anchor=(1.02, 1.0), fontsize=6, title_fontsize=7, ncol=2,
              borderaxespad=0.)
    ax.figure.savefig(f"{args.outdir}/{label}_lightcurve.png", dpi=200, bbox_inches='tight')
    print(f"Saved corner + lightcurve to {args.outdir}/{label}_*.png")


if __name__ == '__main__':
    main()
