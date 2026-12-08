"""
Diagnostic (not a Step): global chi2 minimization for the K-shell CSM radio model
against the full 63-point radio dataset -- the same cheap yes/no test that
step2_global_chi2_check.py did for wind_bpl_radio (best chi2/dof ~156). Question: does
adding free density shells let the model fit the light-curve shape at all?

Run: conda activate 18ivc_csm && python csm_modeling/step2b_global_chi2_check.py --n-shells K
Bounds come straight from step2b_shell_radio_fit.build_priors (LogUniform params
searched in log10 space).
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from step2b_shell_radio_fit import (
    REPO_ROOT, REDSHIFT, MEJ_SN, ESN, build_priors, shell_radio_multifreq)

radio = pd.read_csv(REPO_ROOT / 'data' / 'radio_18ivc_data.csv')
T = radio['phase'].values
FREQ = radio['freq'].values * 1e9
Y = radio['flux'].values
YERR = radio['flux_err'].values


def setup(n_shells):
    priors = build_priors(n_shells)
    names, bounds, is_log = [], [], []
    for k, v in priors.items():
        if not hasattr(v, 'sample'):
            continue
        log = type(v).__name__ == 'LogUniform'
        lo, hi = (np.log10(v.minimum), np.log10(v.maximum)) if log else (v.minimum, v.maximum)
        names.append(k); bounds.append((lo, hi)); is_log.append(log)
    fixed = {k: v for k, v in priors.items() if not hasattr(v, 'sample')}
    return names, bounds, is_log, fixed


class Chi2:
    """Picklable callable (differential_evolution's multiprocessing can't pickle closures)."""

    def __init__(self, names, is_log, fixed):
        self.names, self.is_log, self.fixed = names, is_log, fixed

    def __call__(self, x):
        kw = dict(self.fixed)
        for n, v, lg in zip(self.names, x, self.is_log):
            kw[n] = 10 ** v if lg else v
        try:
            pred = shell_radio_multifreq(T, frequency=FREQ, **kw)
        except Exception:
            return 1e12
        if not np.all(np.isfinite(pred)):
            return 1e12
        return float(np.sum(((Y - pred) / YERR) ** 2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-shells', type=int, default=2)
    ap.add_argument('--maxiter', type=int, default=200)
    ap.add_argument('--popsize', type=int, default=15)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    names, bounds, is_log, fixed = setup(args.n_shells)
    print(f"{len(names)} free params: {names}", flush=True)
    result = differential_evolution(
        Chi2(names, is_log, fixed), bounds, seed=args.seed, maxiter=args.maxiter,
        popsize=args.popsize, tol=1e-8, mutation=(0.5, 1.5), recombination=0.7,
        polish=False, workers=-1, updating='deferred', disp=True)
    dof = len(Y) - len(names)
    print(f"\nn_shells={args.n_shells}: best chi2 = {result.fun:.1f}, dof = {dof}, "
          f"chi2/dof = {result.fun / dof:.2f}")
    for n, v, lg in zip(names, result.x, is_log):
        print(f"  {n:16s} = {10 ** v if lg else v:.4g}")
