"""Joint frequency-time fit of the SN 2018ivc radio data with nested sampling (dynesty).

Design (user decisions 2026-10-06, CLAUDE_radio_SOP.md "Joint frequency-time fit"):
- Data: all radio points at t >= T_MIN (190 d), VLASS excluded (flux-scale systematics);
  Mutie et al. 2022 points included (light-curve-style fit).
- K synchrotron self-absorbed components (Nayana et al. 2022 form, nu_p = frequency where
  tau = 1). Each component k has a peak-flux light curve that rises then decays (smoothly
  broken power law in time) and a turnover frequency that can only move down:
      F_p,k(t)  = F_pk * 2^(1/S) * [ (t/t_pk)^(-a_rise*S) + (t/t_pk)^(-a_dec*S) ]^(-1/S)
      nu_p,k(t) = nu_pk * (t/t_pk)^b,            b <= 0
  with a_rise > 0 and a_dec < a_rise (a_dec may be positive: still rising, more slowly).
  Components are ordered by t_pk (ordered-uniform prior) to remove label switching.
- Electron index shared by all components at a given time:
      "const": p(t) = p0
      "evol":  p(t) = p0 * (t / 1000 d)^c
- Gaussian likelihood on the CSV errors (VLA +10%, ALMA +5%/10% calibration terms).
- Model comparison by the dynesty log-evidence (Bayes factor between K and p treatments).
"""
import numpy as np
import pandas as pd

DATA = "data/radio_18ivc_data.csv"   # relative to the repo root
T_MIN = 190.0
S_SMOOTH = 2.0          # broken-power-law smoothness
T_REF_P = 1000.0        # reference time for evolving p

# Prior ranges
LOGF_PK = (-2.0, 2.5)                       # log10 mJy
LOGT_PK = (np.log10(50.0), np.log10(5000.0))  # log10 days
A_RISE = (0.1, 10.0)
A_DEC_MIN = -8.0                            # a_dec in [A_DEC_MIN, a_rise)
LOGNU_PK = (np.log10(0.3), np.log10(500.0))   # log10 GHz
B = (-3.0, 0.0)
P0 = (1.5, 5.0)
C_EVOL = (-0.6, 0.6)
P_CLIP = (1.2, 6.0)     # evolving p is clipped to this range inside the model
NPC = 6                 # parameters per component


def load_data(repo_root=".", t_min=T_MIN):
    d = pd.read_csv(f"{repo_root}/{DATA}")
    w = d[(d.phase >= t_min) & (d.telescope != "VLASS")].sort_values(["phase", "freq"]).reset_index(drop=True)
    return w


def ssa(nu, Fp, nup, p):
    x = nu / nup
    return 1.582 * Fp * x**2.5 * (-np.expm1(-x**(-(p + 4) / 2)))


def n_dim(K, pmode):
    return NPC * K + (1 if pmode == "const" else 2)


def unpack(theta, K, pmode):
    """theta -> (p0, c, comps[K, 6]) with comps columns
    logF_pk, logt_pk, a_rise, a_dec, lognu_pk, b."""
    theta = np.asarray(theta)
    if pmode == "const":
        p0, c, rest = theta[0], 0.0, theta[1:]
    else:
        p0, c, rest = theta[0], theta[1], theta[2:]
    return p0, c, rest.reshape(K, NPC)


def p_of_t(t, p0, c):
    return np.clip(p0 * (t / T_REF_P)**c, *P_CLIP)


def component_flux(nu, t, comp, p):
    logF, logt, a_r, a_d, lognu, b = comp
    x = t / 10**logt
    s = S_SMOOTH
    Fp = 10**logF * 2**(1 / s) * (x**(-a_r * s) + x**(-a_d * s))**(-1 / s)
    nup = 10**lognu * x**b
    return ssa(nu, Fp, nup, p)


def model(theta, nu, t, K, pmode):
    p0, c, comps = unpack(theta, K, pmode)
    p = p_of_t(t, p0, c)
    return sum(component_flux(nu, t, comp, p) for comp in comps)


def prior_transform(u, K, pmode, a_rise=A_RISE, a_dec_min=A_DEC_MIN):
    """Unit cube -> parameters. a_rise / a_dec_min are passed explicitly (not read from the
    module globals) so dynesty pool workers, which import this module fresh, use the same
    ranges as the parent process (run_joint_fit.py --a_max)."""
    u = np.asarray(u)
    x = np.empty_like(u)
    i = 0
    x[i] = P0[0] + u[i] * (P0[1] - P0[0]); i += 1
    if pmode == "evol":
        x[i] = C_EVOL[0] + u[i] * (C_EVOL[1] - C_EVOL[0]); i += 1
    uc = u[i:].reshape(K, NPC)
    xc = np.empty_like(uc)
    # ordered uniforms for t_pk (ascending): x_K = u^(1/K), x_k = x_{k+1} u^(1/k)
    ord_ = np.empty(K)
    ord_[K - 1] = uc[K - 1, 1]**(1.0 / K)
    for k in range(K - 2, -1, -1):
        ord_[k] = ord_[k + 1] * uc[k, 1]**(1.0 / (k + 1))
    for k in range(K):
        xc[k, 0] = LOGF_PK[0] + uc[k, 0] * (LOGF_PK[1] - LOGF_PK[0])
        xc[k, 1] = LOGT_PK[0] + ord_[k] * (LOGT_PK[1] - LOGT_PK[0])
        xc[k, 2] = a_rise[0] + uc[k, 2] * (a_rise[1] - a_rise[0])
        xc[k, 3] = a_dec_min + uc[k, 3] * (xc[k, 2] - a_dec_min)
        xc[k, 4] = LOGNU_PK[0] + uc[k, 4] * (LOGNU_PK[1] - LOGNU_PK[0])
        xc[k, 5] = B[0] + uc[k, 5] * (B[1] - B[0])
    x[i:] = xc.ravel()
    return x


class LogLike:
    """Picklable log-likelihood (dynesty pool workers)."""

    def __init__(self, nu, f, e, t, K, pmode):
        self.nu, self.f, self.e, self.t, self.K, self.pmode = nu, f, e, t, K, pmode
        self.norm = -0.5 * np.sum(np.log(2 * np.pi * e**2))

    def __call__(self, theta):
        m = model(theta, self.nu, self.t, self.K, self.pmode)
        if not np.all(np.isfinite(m)):
            return -1e300
        return self.norm - 0.5 * np.sum(((m - self.f) / self.e)**2)


class PriorTransform:
    def __init__(self, K, pmode, a_max=None):
        self.K, self.pmode = K, pmode
        # a_max: |rise/decay index| limit (None = default wide ranges A_RISE, A_DEC_MIN)
        self.a_rise = A_RISE if a_max is None else (A_RISE[0], a_max)
        self.a_dec_min = A_DEC_MIN if a_max is None else -a_max

    def __call__(self, u):
        return prior_transform(u, self.K, self.pmode, self.a_rise, self.a_dec_min)


def param_names(K, pmode):
    names = ["p0"] + (["c"] if pmode == "evol" else [])
    for k in range(1, K + 1):
        names += [f"logF_pk{k}", f"logt_pk{k}", f"a_rise{k}", f"a_dec{k}", f"lognu_pk{k}", f"b{k}"]
    return names
