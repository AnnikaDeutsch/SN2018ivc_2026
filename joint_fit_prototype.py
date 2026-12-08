"""PROTOTYPE (2026-10-06) joint frequency-time fit of all radio data >= 190 d (VLASS excluded).

K SSA components (Nayana form) sharing one p; each component has F_p, nu_p at t0 = 1000 d
evolving as F_p ~ t^a, nu_p ~ t^b (b <= 0), times a smooth turn-on 1/(1 + (t_on/t)^8).
Multi-start least squares. Findings and limitations: CLAUDE_radio_SOP.md,
"Joint frequency-time fit: prototype". Not the final method (the chi2 surface is too
multimodal for local multi-start optimization).

Usage: python joint_fit_prototype.py <n_starts> <K list, e.g. 2,3,4>
"""
import sys, time
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from joblib import Parallel, delayed

T0 = 1000.0
M_ON = 8.0   # sharpness of the turn-on step

d = pd.read_csv('/Users/adeutsch/SN2018ivc_2026/data/radio_18ivc_data.csv')
w = d[(d.phase >= 190) & (d.telescope != 'VLASS')].sort_values(['phase', 'freq'])
NU, F, E, T = w.freq.values, w.flux.values, w.flux_err.values, w.phase.values


def ssa(nu, Fp, nup, p):
    x = nu / nup
    return 1.582 * Fp * x**2.5 * (-np.expm1(-x**(-(p + 4) / 2)))


# theta = [p, then per component: logF0, lognu0, a, b, log t_on]
def comp_params(theta, K):
    p = theta[0]
    c = np.asarray(theta[1:]).reshape(K, 5)
    return p, c


def model(theta, nu, t, K):
    p, c = comp_params(theta, K)
    out = np.zeros_like(nu, dtype=float)
    for logF0, lognu0, a, b, logton in c:
        tr = t / T0
        Fp = 10**logF0 * tr**a
        nup = 10**lognu0 * tr**b
        on = 1.0 / (1.0 + (10**logton / t)**M_ON)
        out += on * ssa(nu, Fp, nup, p)
    return out


def bounds(K):
    lo = [1.5] + [-3, np.log10(0.3), -10, -5, np.log10(50)] * K
    hi = [5.0] + [3, np.log10(500), 10, 0, np.log10(2600)] * K
    return np.array(lo), np.array(hi)


def one_start(seed, K):
    rng = np.random.default_rng(seed)
    lo, hi = bounds(K)
    th = [rng.uniform(2.0, 4.0)]
    for _ in range(K):
        th += [rng.uniform(-0.5, 1.2), rng.uniform(np.log10(1), np.log10(100)), rng.uniform(-1, 3),
               rng.uniform(-2, 0), rng.uniform(np.log10(60), np.log10(2400))]
    th = np.clip(th, lo + 1e-6, hi - 1e-6)
    r = least_squares(lambda x: (model(x, NU, T, K) - F) / E, th, bounds=(lo, hi), method='trf', max_nfev=4000)
    return 2 * r.cost, r.x


if __name__ == '__main__':
    nstart = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    print('N =', len(NU))
    for K in [int(k) for k in sys.argv[2].split(",")]:
        t0 = time.time()
        res = Parallel(n_jobs=-1)(delayed(one_start)(s, K) for s in range(nstart))
        res.sort(key=lambda z: z[0])
        chi2s = np.array([z[0] for z in res])
        k = 1 + 5 * K
        best = res[0][1]
        p, c = comp_params(best, K)
        print(f'K={K}: best chi2 = {chi2s[0]:.1f}, dof = {len(NU) - k}, AIC = {chi2s[0] + 2 * k:.1f}, '
              f'BIC = {chi2s[0] + k * np.log(len(NU)):.1f}; #starts within 1 of best: {(chi2s < chi2s[0] + 1).sum()}/{nstart}; '
              f'{time.time() - t0:.0f} s')
        print(f'   p = {p:.2f}')
        for logF0, lognu0, a, b, logton in c[np.argsort(-c[:, 1])]:
            print(f'   F0={10**logF0:7.2f} mJy  nu0={10**lognu0:7.2f} GHz  a={a:5.2f}  b={b:5.2f}  t_on={10**logton:6.0f} d')
        resid = (model(best, NU, T, K) - F) / E
        worst = np.argsort(-np.abs(resid))[:5]
        print('   worst:', [(T[i], NU[i], round(resid[i], 1)) for i in worst])
        np.save(f"model_params/joint_prototype_best_K{K}.npy", best)
