"""
Step 2b (CLAUDE_modelling_SOP.md): radio-only fit with a free-form, shell-based CSM
density profile (`generic_4shell_csm_bpl_radio`) for SN 2018ivc, motivated by Step 2's
finding that a single smooth wind (`wind_bpl_radio`) cannot fit the light-curve shape.

Run with: conda activate 18ivc_csm && python csm_modeling/step2b_shell_radio_fit.py \
    [--nlive N] [--label LABEL] [--n-shells K]

CSM = power-law base wind (base_density, base_index) + up to 4 Gaussian shells, each
with its own radius/width/peak density. A shell whose density is 0 is disabled by
redback-csm, so `--n-shells K` (1..4) fixes shells K+1..4 to density 0 and drops their
radius/width/density from the sampled parameters -- lets us build up from 1 shell
instead of jumping straight to ~21 free parameters against 63 data points.

Fixed (same decision as Step 2, see SOP): mej_sn=3, esn=1.2 (Maeda et al. 2023b),
redshift=0.003793. Data: data/radio_18ivc_data.csv, all 63 points.

Reuses Step 2's per-frequency wrapper trick (see step2_radio_only_fit.py docstring for
why): the model's `frequency` kwarg broadcasts against its internal Fortran time grid,
not the caller's `time`, so the wrapper loops over unique frequencies, and must have
signature `(time, **kwargs)` with `frequency` popped from kwargs.
"""
import argparse
import time as timemod
from pathlib import Path

import numpy as np
import pandas as pd
import bilby
import redback
import redback.priors

from redback_csm.models import generic_4shell_csm_bpl_radio

from step2_radio_only_fit import build_transient

REPO_ROOT = Path(__file__).resolve().parent.parent
REDSHIFT = 0.003793
MEJ_SN = 3.0   # M_sun, Maeda et al. 2023b
ESN = 1.2      # foe, Maeda et al. 2023b
LOG_EPS = -1.0   # eps_e = eps_b = 0.1 (equipartition), user decision 2026-09-18
P_DEFAULT = 2.1  # fixed electron index; see SOP Step 2b for why 2.1
VWIND_KMS = 20.0
R_VWIND_CM = 5e16  # radius at which the homologous CSM velocity r/interval_sn = VWIND_KMS
# The shock is at ~1e16 cm (100 d) to ~2e17 cm (2650 d), i.e. ~650-13000 AU; shells outside
# that range are either swept up before the data start or never reached.
R_MIN_AU, R_MAX_AU = 10.0, 2.0e4
W_MIN_AU, W_MAX_AU = 10.0, 1.0e4


def interval_sn_days(r_ref_cm=R_VWIND_CM, v_kms=VWIND_KMS):
    """interval_sn such that the model's CSM velocity v(r)=r/interval_sn is v_kms at r_ref."""
    return r_ref_cm / (v_kms * 1e5) / 86400.0


def shell_radio_multifreq(time, **kwargs):
    kwargs = dict(kwargs)
    frequency = np.asarray(kwargs.pop('frequency'), dtype=float)
    time = np.asarray(time, dtype=float)
    out = np.empty_like(time)
    for f in np.unique(frequency):
        mask = frequency == f
        out[mask] = generic_4shell_csm_bpl_radio(time=time[mask], frequency=f, **kwargs)
    return out


def build_priors(n_shells, p=P_DEFAULT):
    priors = redback.priors.get_priors(model='generic_4shell_csm_bpl_radio')
    priors['redshift'] = REDSHIFT
    priors['mej_sn'] = MEJ_SN
    priors['esn'] = ESN
    # Auto-generated for any BPL-ejecta model but not a real parameter of this function.
    del priors['vej_max_ratio']
    # Fixed microphysics (user decision 2026-09-18): eps_e = eps_b = 0.1, fixed p.
    priors['logepsb'] = LOG_EPS
    priors['logepse'] = LOG_EPS
    priors['p'] = p
    # Fixed so the CSM velocity is a 20 km/s wind at ~5e16 cm (matches Step 2's fixed
    # vwind). Left free, the fit put the CSM at ~shock speed or faster (unphysical).
    priors['interval_sn'] = interval_sn_days()
    # delta_sn=3 makes the model return nothing (3-delta singularity).
    priors['delta_sn'] = bilby.core.prior.Uniform(
        0.0, 2.9, name='delta_sn', latex_label=r'$\delta_{\mathrm{SN}}$')
    # nn_sn widened as in Step 2 (interior optimum found beyond the old auto-prior wall).
    priors['nn_sn'] = bilby.core.prior.Uniform(
        6.0, 100.0, name='nn_sn', latex_label=r'$n_{\mathrm{SN}}$')
    for k in range(1, 5):
        priors[f'shell{k}_radius'] = bilby.core.prior.LogUniform(
            R_MIN_AU, R_MAX_AU, name=f'shell{k}_radius',
            latex_label=priors[f'shell{k}_radius'].latex_label)
        priors[f'shell{k}_width'] = bilby.core.prior.LogUniform(
            W_MIN_AU, W_MAX_AU, name=f'shell{k}_width',
            latex_label=priors[f'shell{k}_width'].latex_label)
    for k in range(n_shells + 1, 5):
        # Density 0 disables the shell, but the function still requires radius/width
        # arguments -- fix them to harmless placeholders rather than deleting them.
        priors[f'shell{k}_density'] = 0.0
        priors[f'shell{k}_radius'] = 1000.0
        priors[f'shell{k}_width'] = 100.0
    return priors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nlive', type=int, default=500)
    parser.add_argument('--n-shells', type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument('--label', type=str, default=None)
    parser.add_argument('--outdir', type=str, default=str(REPO_ROOT / 'csm_modeling' / 'outdir'))
    args = parser.parse_args()
    label = args.label or f'step2b_{args.n_shells}shell_radio'

    radio = pd.read_csv(REPO_ROOT / 'data' / 'radio_18ivc_data.csv')
    transient = build_transient(radio)
    priors = build_priors(args.n_shells)
    free_params = [k for k, v in priors.items() if hasattr(v, 'sample')]
    print(f"Free parameters ({len(free_params)}): {free_params}")

    model_kwargs = dict(frequency=radio['freq'].values * 1e9, output_format='flux_density')

    t0 = timemod.time()
    result = redback.fit_model(
        transient=transient, model=shell_radio_multifreq, model_kwargs=model_kwargs,
        prior=priors, sampler='dynesty', nlive=args.nlive, outdir=args.outdir,
        label=label, plot=False, clean=True,
    )
    dt = timemod.time() - t0
    print(f"Done in {dt/60:.1f} min. log Z = {result.log_evidence:.2f} +/- {result.log_evidence_err:.2f}")

    result.plot_corner(filename=f"{args.outdir}/{label}_corner.png", show=False)
    ax = result.plot_lightcurve(model=shell_radio_multifreq, save=False, show=False,
                                legend_cols=3, fontsize_legend=7)
    ax.legend(*ax.get_legend_handles_labels(), title='Frequency [Hz]', loc='upper left',
              bbox_to_anchor=(1.02, 1.0), fontsize=6, title_fontsize=7, ncol=2,
              borderaxespad=0.)
    ax.figure.savefig(f"{args.outdir}/{label}_lightcurve.png", dpi=200, bbox_inches='tight')
    print(f"Saved corner + lightcurve to {args.outdir}/{label}_*.png")


if __name__ == '__main__':
    main()
