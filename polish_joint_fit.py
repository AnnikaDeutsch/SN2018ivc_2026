#!/usr/bin/env python3
"""Find the true best-fit (minimum chi2) point of each saved joint-fit run.

Nested sampling explores the posterior bulk, whose chi2 sits roughly ndim/2 above the
minimum, so a run's highest-likelihood sample is not the best fit (2026-10-06: K=4 const
sampler max-L chi2 67-79 vs polished 58.3). This refines the top-N likelihood samples of
each run with bounded least squares and keeps the best.

Usage (repo root, 18ivc_clean): python polish_joint_fit.py [TAG ...] [--top 50]
Writes model_params/joint_fit/<TAG>_polished.json (chi2_min, dof, BIC, parameters).
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import least_squares

import joint_fit_core as jc

JF = "model_params/joint_fit"


def box_bounds(K, pmode, a_max=None):
    a_hi = jc.A_RISE[1] if a_max is None else a_max
    a_lo = jc.A_DEC_MIN if a_max is None else -a_max
    lo = [jc.P0[0]] + ([jc.C_EVOL[0]] if pmode == "evol" else [])
    hi = [jc.P0[1]] + ([jc.C_EVOL[1]] if pmode == "evol" else [])
    lo += [jc.LOGF_PK[0], jc.LOGT_PK[0], jc.A_RISE[0], a_lo, jc.LOGNU_PK[0], jc.B[0]] * K
    hi += [jc.LOGF_PK[1], jc.LOGT_PK[1], a_hi, a_hi, jc.LOGNU_PK[1], jc.B[1]] * K
    return np.array(lo), np.array(hi)


def polish_one(x0, K, pmode, nu, f, e, t, a_max=None):
    lo, hi = box_bounds(K, pmode, a_max)
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    r = least_squares(lambda x: (jc.model(x, nu, t, K, pmode) - f) / e, x0, bounds=(lo, hi), max_nfev=5000)
    # keep the prior's constraints (a_dec < a_rise; t_pk ordered) so the result is a valid model point
    p0, c, comps = jc.unpack(r.x, K, pmode)
    valid = bool(np.all(comps[:, 3] < comps[:, 2]) and np.all(np.diff(comps[:, 1]) >= 0))
    return 2 * r.cost, r.x, valid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags", nargs="*")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--dir", default=JF, help="run directory (e.g. model_params/joint_fit/amax3)")
    args = ap.parse_args()
    JFD = args.dir
    tags = args.tags or sorted(os.path.basename(p).replace("_summary.json", "")
                               for p in glob.glob(f"{JFD}/K*_summary.json"))
    w = jc.load_data()
    nu, f, e, t = w.freq.values, w.flux.values, w.flux_err.values, w.phase.values
    for tag in tags:
        s = json.load(open(f"{JFD}/{tag}_summary.json"))
        a_max = s.get("a_max")
        K, pmode = s["K"], s["pmode"]
        with open(f"{JFD}/{tag}_results.pkl", "rb") as fh:
            res = pickle.load(fh)
        idx = np.argsort(-res.logl)[:args.top]
        out = Parallel(n_jobs=-1)(delayed(polish_one)(res.samples[i], K, pmode, nu, f, e, t, a_max) for i in idx)
        out_valid = [o for o in out if o[2]] or out
        chi2, x, valid = min(out_valid, key=lambda o: o[0])
        ndim = jc.n_dim(K, pmode)
        names = jc.param_names(K, pmode)
        summ = dict(tag=tag, chi2_min=float(chi2), dof=int(len(nu) - ndim), ndim=ndim,
                    BIC=float(chi2 + ndim * np.log(len(nu))), AIC=float(chi2 + 2 * ndim),
                    valid_constraints=valid, n_valid=sum(o[2] for o in out), n_polished=len(out),
                    sampler_maxL_chi2=s["chi2_maxL"], params={n: float(v) for n, v in zip(names, x)})
        with open(f"{JFD}/{tag}_polished.json", "w") as fh:
            json.dump(summ, fh, indent=1)
        print(f"{tag}: sampler max-L chi2 {s['chi2_maxL']:.1f} -> polished {chi2:.1f} / {summ['dof']} dof "
              f"(valid: {valid}, {summ['n_valid']}/{len(out)} valid)", flush=True)


if __name__ == "__main__":
    main()
