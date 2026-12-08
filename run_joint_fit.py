#!/usr/bin/env python3
"""Run one joint frequency-time nested-sampling fit (dynesty) and save it.

Usage (from the repo root, 18ivc_clean env):
    python run_joint_fit.py K PMODE [--nlive 1000] [--dlogz 0.5] [--sample rslice] [--a_max A] [--out DIR] [--resume]
      K:      number of components (e.g. 2-5)
      PMODE:  const (one p) or evol (p = p0 (t/1000 d)^c)

Outputs to model_params/joint_fit/: K<K>_<PMODE>.save (checkpoint, for --resume),
K<K>_<PMODE>_results.pkl (dynesty results), K<K>_<PMODE>_summary.json (log-evidence,
max-likelihood chi2, posterior medians and 68% intervals). Model/priors: joint_fit_core.py.
"""
import argparse
import json
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np
import dynesty
from dynesty import utils as dyfunc

import joint_fit_core as jc

OUT = "model_params/joint_fit"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("K", type=int)
    ap.add_argument("pmode", choices=["const", "evol"])
    ap.add_argument("--nlive", type=int, default=2000)
    ap.add_argument("--dlogz", type=float, default=0.5)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample", default="rslice", help="dynesty sampling method (rwalk was too weak for K >= 4)")
    ap.add_argument("--out", default=None, help="output dir (default model_params/joint_fit, or .../amax<A> with --a_max)")
    ap.add_argument("--a_max", type=float, default=None,
                    help="limit rise/decay indices: a_rise in (0.1, a_max], a_dec in [-a_max, a_rise)")
    args = ap.parse_args()

    OUTD = args.out or (OUT if args.a_max is None else f"{OUT}/amax{args.a_max:g}")
    os.makedirs(OUTD, exist_ok=True)
    tag = f"K{args.K}_{args.pmode}"
    w = jc.load_data()
    nu, f, e, t = w.freq.values, w.flux.values, w.flux_err.values, w.phase.values
    ndim = jc.n_dim(args.K, args.pmode)
    loglike = jc.LogLike(nu, f, e, t, args.K, args.pmode)
    ptform = jc.PriorTransform(args.K, args.pmode, args.a_max)
    ckpt = f"{OUTD}/{tag}.save"
    print(f"[{tag}] N = {len(nu)}, ndim = {ndim}, nlive = {args.nlive}", flush=True)

    t0 = time.time()
    with Pool(os.cpu_count()) as pool:
        if args.resume and os.path.exists(ckpt):
            sampler = dynesty.NestedSampler.restore(ckpt, pool=pool)
            sampler.run_nested(resume=True, dlogz=args.dlogz, checkpoint_file=ckpt, print_progress=False)
        else:
            sampler = dynesty.NestedSampler(loglike, ptform, ndim, nlive=args.nlive, bound="multi",
                                            sample=args.sample, pool=pool, queue_size=os.cpu_count(),
                                            rstate=np.random.default_rng(args.seed))
            sampler.run_nested(dlogz=args.dlogz, checkpoint_file=ckpt, print_progress=False)
    res = sampler.results
    with open(f"{OUTD}/{tag}_results.pkl", "wb") as fh:
        pickle.dump(res, fh)

    weights = res.importance_weights()
    samples = dyfunc.resample_equal(res.samples, weights)
    names = jc.param_names(args.K, args.pmode)
    q = np.percentile(samples, [16, 50, 84], axis=0)
    imax = int(np.argmax(res.logl))
    best = res.samples[imax]
    chi2_best = float(np.sum(((jc.model(best, nu, t, args.K, args.pmode) - f) / e)**2))
    summary = dict(tag=tag, K=args.K, pmode=args.pmode, N=int(len(nu)), ndim=ndim, nlive=args.nlive,
                   sample=args.sample, a_max=args.a_max,
                   logZ=float(res.logz[-1]), logZ_err=float(res.logzerr[-1]), logL_max=float(res.logl[imax]),
                   chi2_maxL=chi2_best, BIC_maxL=chi2_best + ndim * np.log(len(nu)), ncall=int(np.sum(res.ncall)),
                   runtime_s=time.time() - t0,
                   maxL={n: float(v) for n, v in zip(names, best)},
                   posterior={n: dict(p16=float(a), p50=float(b), p84=float(c)) for n, a, b, c in zip(names, *q)})
    with open(f"{OUTD}/{tag}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"[{tag}] logZ = {summary['logZ']:.2f} +/- {summary['logZ_err']:.2f}, chi2(maxL) = {chi2_best:.1f}, "
          f"{summary['ncall']} calls, {summary['runtime_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
