"""
Step 2d (CLAUDE_modelling_SOP.md): nested sampling (dynesty) of the static-spline +
spectral-physics radio fit, replacing the emcee runs, whose autocorrelation time kept
growing with chain length (not converged at 50k steps).

Same model, fixed parameters, free parameters (18), uniform prior box and likelihood as
step2d_spectral_spline_fit.py (Problem): Gaussian with sigma^2 = err^2 + (frac_err * F)^2,
frac_err fixed (default 0.25). Since sigma doesn't depend on the parameters, the
normalisation term is a constant, but it is included so log Z is a proper evidence and
comparable with later runs where frac_err is free.

Run: conda activate 18ivc_csm && OMP_NUM_THREADS=1 caffeinate -i python -u \
         csm_modeling/step2d_spectral_spline_dynesty.py [--nlive 500] [--frac-err 0.25]
Resumes from the checkpoint file if one exists for the same tag (--resume).
"""
import argparse
import json
import time as timemod
from multiprocessing import Pool

import numpy as np

import step2d_spectral_spline_fit as s2d
from step2d_spectral_spline_fit import OUT, T, FREQ, Y, YERR, Problem

PROB = None
LOG_NORM = None
BAD_LOGL = -1e100  # dynesty wants finite log-likelihoods


def _init(frac_err, log_epsb_max):
    global PROB, LOG_NORM
    PROB = Problem(frac_err, log_epsb_max)
    LOG_NORM = -0.5 * np.sum(np.log(2 * np.pi * PROB.sigma ** 2))


def loglike(x):
    pred = PROB._pred(x)
    if pred is None:
        return BAD_LOGL
    return -0.5 * np.sum(((Y - pred) / PROB.sigma) ** 2) + LOG_NORM


def prior_transform(u):
    return PROB.lo + u * (PROB.hi - PROB.lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nlive', type=int, default=500)
    ap.add_argument('--dlogz', type=float, default=0.1)
    ap.add_argument('--sample', type=str, default='rslice')
    ap.add_argument('--frac-err', type=float, default=0.25)
    ap.add_argument('--log-epsb-max', type=float, default=0.0)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', type=str, default=None)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--compare-to', type=str, default='step2d_spectral_spline_f0.25_epsbmax0_long',
                    help='emcee run (json tag) to compare the posterior summary against')
    args = ap.parse_args()
    tag = args.tag or (f'step2d_dynesty_f{args.frac_err:g}_epsbmax{args.log_epsb_max:g}'
                       f'_nlive{args.nlive}')
    ckpt = OUT / f'{tag}.save'

    import dynesty
    _init(args.frac_err, args.log_epsb_max)  # also in this process, for the report below
    prob, dof = PROB, len(Y) - len(PROB.names)
    print(f'{len(prob.names)} free params, {len(Y)} points, nlive={args.nlive}, '
          f'sample={args.sample}, dlogz={args.dlogz}', flush=True)

    t0 = timemod.time()
    with Pool(args.procs, initializer=_init, initargs=(args.frac_err, args.log_epsb_max)) as pool:
        if args.resume and ckpt.exists():
            print(f'resuming from {ckpt}', flush=True)
            sampler = dynesty.NestedSampler.restore(str(ckpt), pool=pool)
            sampler.run_nested(resume=True, dlogz=args.dlogz, checkpoint_file=str(ckpt),
                               print_progress=False)
        else:
            sampler = dynesty.NestedSampler(
                loglike, prior_transform, len(prob.names), nlive=args.nlive, sample=args.sample,
                pool=pool, queue_size=args.procs, rstate=np.random.default_rng(args.seed))
            # Log progress ourselves (print_progress writes \r lines, unreadable in a log file).
            for it, res in enumerate(sampler.sample(dlogz=args.dlogz)):
                if it % 2000 == 0 and it > 0:
                    print(f'iter {it}: logz {res.logz:.2f}  dlogz_remaining {res.delta_logz:.2f}  '
                          f'ncall {sampler.ncall}  ({(timemod.time() - t0) / 60:.1f} min)', flush=True)
                if it % 20000 == 0 and it > 0:
                    sampler.save(str(ckpt))
            sampler.add_live_points()
            sampler.save(str(ckpt))
    res = sampler.results
    print(f'dynesty done in {(timemod.time() - t0) / 60:.1f} min: niter {res.niter}, '
          f'ncall {int(np.sum(res.ncall))}', flush=True)
    logz, logz_err = float(res.logz[-1]), float(res.logzerr[-1])
    print(f'log Z = {logz:.2f} +/- {logz_err:.2f}', flush=True)

    # Equal-weight posterior samples
    w = np.exp(res.logwt - res.logz[-1])
    from dynesty.utils import resample_equal
    post = resample_equal(res.samples, w / w.sum(), rstate=np.random.default_rng(args.seed))
    best = res.samples[np.argmax(res.logl)]
    n_eff = float(np.sum(w) ** 2 / np.sum(w ** 2))
    print(f'posterior: {len(post)} equal-weight samples, Kish n_eff {n_eff:.0f}', flush=True)

    pred = prob.model(best)
    chi2_tot = float(np.sum(((Y - pred) / prob.sigma) ** 2))
    chi2_stat = float(np.sum(((Y - pred) / YERR) ** 2))
    print(f'MAX-L chi2 (with {args.frac_err:.0%} frac err) = {chi2_tot:.1f}, chi2/dof = {chi2_tot / dof:.2f}')
    print(f'      chi2 (stat errors only)       = {chi2_stat:.1f}, chi2/dof = {chi2_stat / dof:.2f}')

    cmp = None
    cmp_path = OUT / f'{args.compare_to}.json'
    if cmp_path.exists():
        cmp = json.load(open(cmp_path))['summary']
        print(f'comparison: emcee run {args.compare_to}')
    q = np.percentile(post, [16, 50, 84], axis=0)
    summary = {}
    print(f'  {"param":20s} {"dynesty median [16, 84]":>32s}' + ('   emcee median [16, 84]' if cmp else ''))
    for i, n in enumerate(prob.names):
        summary[n] = dict(maxl=float(best[i]), p16=float(q[0, i]), p50=float(q[1, i]), p84=float(q[2, i]))
        line = f'  {n:20s} {q[1, i]:9.3f} [{q[0, i]:8.3f}, {q[2, i]:8.3f}]'
        if cmp and n in cmp:
            c = cmp[n]
            line += f'   {c["p50"]:9.3f} [{c["p16"]:8.3f}, {c["p84"]:8.3f}]'
        print(line)

    json.dump(dict(args=vars(args), names=prob.names, dof=dof, log_r_nodes=s2d.LOG_R_NODES.tolist(),
                   fixed=dict(s2d.FIXED), logz=logz, logz_err=logz_err, n_eff=n_eff,
                   niter=int(res.niter), ncall=int(np.sum(res.ncall)),
                   chi2_inflated=chi2_tot, chi2_stat=chi2_stat, best=best.tolist(), summary=summary),
              open(OUT / f'{tag}.json', 'w'), indent=1)
    np.save(OUT / f'{tag}_chain.npy', post)

    rng = np.random.default_rng(args.seed)
    draws = post[rng.choice(len(post), size=min(200, len(post)), replace=False)]
    title = f'{tag}: chi2/dof = {chi2_tot / dof:.2f} ({args.frac_err:.0%} err), {chi2_stat / dof:.1f} (stat)'
    s2d.plot_lightcurve(prob, best, draws, OUT / f'{tag}_lightcurve.png', title)
    s2d.plot_seds(prob, best, draws, OUT / f'{tag}_seds.png', tag)
    s2d.plot_density(prob, best, draws, OUT / f'{tag}_density.png', f'{tag}: CSM density')
    s2d.plot_corner(prob, post, OUT / f'{tag}_corner.png')
    print(f'saved {OUT}/{tag}_{{lightcurve,seds,density,corner}}.png, .json, _chain.npy, .save')


if __name__ == '__main__':
    main()
