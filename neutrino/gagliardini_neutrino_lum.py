"""
Neutrino luminosity of SN 2018ivc from the X-ray data, following the data-driven framework of
Gagliardini, Dall'Osso & Guetta (2026, arXiv:2610.08462; "G26" below), Secs. 2-3 and App. A.

Inputs (CLAUDE_xray_SOP.md):
  - N_H(t): intrinsic-absorption 90% upper limits, adopted continua
    (fits/xray_intrinsic_nh_pyxspec.csv). The limits do not decline with time (a power law
    through them has alpha = -0.11), so, per the user (2026-10-26), N_H(t) = A (t/1 d)^-alpha
    is normalized to the 12.7 d limit, the only constraining one, over a grid of alpha
    (fiducial alpha = 1, G26's steady-wind case). For alpha > 0 the later limits are then
    satisfied automatically. Since L_nu increases with A at fixed alpha, every L_nu here is an
    upper limit for its alpha.
  - v_sh(t): from the APEC temperatures at every epoch (Bostroem et al. 2020 method,
    fits/xray_apec_temperatures_pyxspec.csv, intrinsic N_H free), v = [16 kT / (3 mu m_p)]^1/2
    (G26 Eq. 15), fit with v = B (t/1 d)^-beta (G26 Eq. 16) by weighted least squares in
    log v, with each epoch's 68% interval half-width in log v as its error. 1869 d's upper
    bound is at the APEC model maximum (64 keV).

Two early-time shock parameterizations (G26 Sec. 3.2): PL (v_sh power law back to breakout)
and const+PL (v_sh = v_X between breakout and the first X-ray epoch t_X = 12.69 d).
Breakout from tau_T = c / v_sh (G26 Eqs. 21-22); R_bo = R_star + integral of v_sh from t = 0.
L_nu(t) = eps_CR f_pp L_sh (G26 Eqs. 27-28, App. A Eqs. A2/A5).

Constants: mu_e = 1.2 (G26), mu = 0.6 (fully ionized solar; G26 does not quote its value),
kappa_pp = 0.5, sigma_pp = 5e-26 cm^2, eps_CR = 0.1, R_star = 3e13 cm (G26 fiducials; R_star
also run at 1e13 and 1e14 cm, G26's range).

Run: conda activate 18ivc_clean && python neutrino/gagliardini_neutrino_lum.py
Outputs: neutrino/outputs/gagliardini_{lnu_timeseries,summary}.csv, gagliardini_vsh_fit.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
FITS = REPO / "data/Chandra/spectral_fitting/fits"
OUT = REPO / "neutrino/outputs"

M_P = 1.67262192e-24
KEV = 1.602176634e-9
C = 2.99792458e10
SIGMA_T = 6.6524587e-25
DAY = 86400.0

MU = 0.6
MU_E = 1.2
KAPPA_PP = 0.5
SIGMA_PP = 5e-26
EPS_CR = 0.1
R_STAR_FID = 3e13
R_STAR_GRID = [1e13, 3e13, 1e14]
ALPHAS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
ALPHA_FID = 1.0
T_REF = 1.0 * DAY
EPOCH_FIRST = "20306"
N_MC = 2000
T_END_D = 3000.0


def v_from_kT(kT_keV):
    return np.sqrt(16.0 * kT_keV * KEV / (3.0 * MU * M_P))


def fit_vsh(temps):
    """Weighted LSQ of log v = log B - beta log(t / 1 d). Returns (log10 B, beta, cov)."""
    x = np.log10(temps.t_days.values)
    y = np.log10(v_from_kT(temps.kT.values))
    sig = 0.5 * (np.log10(v_from_kT(temps.kT_hi68.values)) - np.log10(v_from_kT(temps.kT_lo68.values)))
    coef, cov = np.polyfit(x, y, 1, w=1.0 / sig, cov="unscaled")
    resid = (y - np.polyval(coef, x)) / sig
    # coef = [slope, intercept] -> (log10 B, beta)
    J = np.array([[0.0, 1.0], [-1.0, 0.0]])
    return coef[1], -coef[0], J @ cov @ J.T, float(np.sum(resid ** 2)), len(x) - 2


def t_breakout(A, alpha, B, beta, t_x, param):
    """G26 Eq. 21 (PL) / Eq. 22 (const+PL)."""
    if param == "PL":
        return T_REF * (MU_E * A * B * SIGMA_T / C) ** (1.0 / (alpha + beta))
    v_x = B * (t_x / T_REF) ** -beta
    return T_REF * (MU_E * A * v_x * SIGMA_T / C) ** (1.0 / alpha)


def model(t, A, alpha, B, beta, t_x, r_star, param):
    """L_nu, f_pp, L_sh, R_sh, v_sh, rho on time grid t [s] (t >= t_bo). Returns dict and t_bo, R_bo."""
    v_x = B * (t_x / T_REF) ** -beta
    t_bo = t_breakout(A, alpha, B, beta, t_x, param)
    if param == "PL":
        r_bo = r_star + B * T_REF / (1 - beta) * (t_bo / T_REF) ** (1 - beta)
        r_sh = r_bo + B * T_REF / (1 - beta) * ((t / T_REF) ** (1 - beta) - (t_bo / T_REF) ** (1 - beta))
        v = B * (t / T_REF) ** -beta
    else:
        r_bo = r_star + v_x * t_bo
        r_x = r_bo + v_x * (t_x - t_bo)
        early = t < t_x
        r_sh = np.where(early, r_bo + v_x * (t - t_bo),
                        r_x + B * T_REF / (1 - beta) * ((t / T_REF) ** (1 - beta) - (t_x / T_REF) ** (1 - beta)))
        v = np.where(early, v_x, B * (t / T_REF) ** -beta)
    dndt = alpha * A / T_REF * (t / T_REF) ** (-alpha - 1)   # -dN_H/dt
    n_h = dndt / v                                            # G26 Eq. 13
    rho = MU_E * M_P * n_h
    f_pp = 1.0 - np.exp(-KAPPA_PP * SIGMA_PP * C * r_sh / v ** 2 * dndt)   # G26 Eq. 26
    l_sh = 2 * np.pi * MU_E * M_P * r_sh ** 2 * v ** 2 * dndt            # G26 Eq. 27
    l_nu = EPS_CR * f_pp * l_sh
    return dict(L_nu=l_nu, f_pp=f_pp, L_sh=l_sh, R_sh=r_sh, v_sh=v, rho=rho), t_bo, r_bo


def time_grid(t_bo):
    return np.unique(np.concatenate([t_bo * np.logspace(0, 0.3, 50)[:-1],
                                     np.logspace(np.log10(t_bo), np.log10(T_END_D * DAY), 600)]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nh = pd.read_csv(FITS / "xray_intrinsic_nh_pyxspec.csv", dtype={"epoch": str})
    nh = nh[nh.adopted]
    temps = pd.read_csv(FITS / "xray_apec_temperatures_pyxspec.csv", dtype={"epoch": str})
    temps = temps[temps.nh_intr == "free"].copy()
    flux = pd.read_csv(FITS / "xray_flux_luminosity_pyxspec_0p3_10kev.csv", dtype={"epoch": str})
    temps["t_days"] = temps.epoch.map(dict(zip(flux.epoch, flux.phase_days)))
    t_x = temps.loc[temps.epoch == EPOCH_FIRST, "t_days"].item() * DAY

    log_b, beta, cov, chi2, dof = fit_vsh(temps)
    B = 10 ** log_b
    print(f"v_sh fit: B = {B / 1e5:.0f} km/s at 1 d, beta = {beta:.3f} +/- {np.sqrt(cov[1, 1]):.3f}, "
          f"chi2/dof = {chi2:.2f}/{dof}")
    json.dump(dict(log10_B_cms=log_b, B_kms=B / 1e5, beta=beta, cov_log10B_beta=cov.tolist(), chi2=chi2,
                   dof=dof, mu=MU, epochs=temps.epoch.tolist(), t_days=temps.t_days.tolist(),
                   kT=temps.kT.tolist(), v_kms=(v_from_kT(temps.kT.values) / 1e5).tolist()),
              open(OUT / "gagliardini_vsh_fit.json", "w"), indent=1)

    rng = np.random.default_rng(0)
    draws = rng.multivariate_normal([log_b, beta], cov, size=N_MC)
    draws = draws[draws[:, 1] < 0.95]   # R_sh integral needs beta < 1

    ts_rows, sum_rows = [], []
    for abund in ("angr", "wilm"):
        nh_ul = nh[(nh.epoch == EPOCH_FIRST) & (nh.abund == abund)].nH_intr_hi90_1e22.item() * 1e22
        for alpha in ALPHAS:
            A = nh_ul * (t_x / T_REF) ** alpha
            for r_star in R_STAR_GRID:
                for param in ("PL", "const+PL"):
                    t = time_grid(t_breakout(A, alpha, B, beta, t_x, param))
                    o, t_bo, r_bo = model(t, A, alpha, B, beta, t_x, r_star, param)
                    e_nu = np.trapezoid(o["L_nu"], t)
                    pk = np.argmax(o["L_nu"])
                    at_x = np.argmin(np.abs(t - t_x))
                    row = dict(abund=abund, alpha=alpha, R_star=r_star, param=param, A_1d=A,
                               N_H_12p7d=nh_ul, t_bo_s=t_bo, R_bo=r_bo,
                               t_peak_d=t[pk] / DAY, L_nu_peak=o["L_nu"][pk], f_pp_peak=o["f_pp"].max(),
                               L_nu_12p7d=o["L_nu"][at_x], f_pp_12p7d=o["f_pp"][at_x],
                               L_sh_12p7d=o["L_sh"][at_x], rho_12p7d=o["rho"][at_x],
                               R_sh_12p7d=o["R_sh"][at_x], E_nu=e_nu,
                               E_nu_first_day=np.trapezoid(o["L_nu"][t <= t_bo + DAY], t[t <= t_bo + DAY]))

                    # (B, beta) uncertainty, fiducial abundance and R_star only
                    if abund == "angr" and r_star == R_STAR_FID:
                        e_mc, lpk_mc, tbo_mc, curves = [], [], [], []
                        tg = np.logspace(np.log10(t_bo), np.log10(T_END_D * DAY), 600)
                        for lb, bt in draws:
                            tb = t_breakout(A, alpha, 10 ** lb, bt, t_x, param)
                            tt = time_grid(tb)
                            oo, _, _ = model(tt, A, alpha, 10 ** lb, bt, t_x, r_star, param)
                            e_mc.append(np.trapezoid(oo["L_nu"], tt))
                            lpk_mc.append(oo["L_nu"].max())
                            tbo_mc.append(tb)
                            if alpha == ALPHA_FID:
                                oo, _, _ = model(np.maximum(tg, tb), A, alpha, 10 ** lb, bt, t_x, r_star, param)
                                curves.append(np.where(tg >= tb, oo["L_nu"], np.nan))
                        for k, arr in (("E_nu", e_mc), ("L_nu_peak", lpk_mc), ("t_bo_s", tbo_mc)):
                            row[f"{k}_p16"], row[f"{k}_p84"] = np.percentile(arr, [16, 84])
                        if curves:
                            lo, hi = np.nanpercentile(np.array(curves), [16, 84], axis=0)
                            ts_rows += [dict(abund=abund, alpha=alpha, param=param, t_days=tg[i] / DAY,
                                             band_L_nu_p16=lo[i], band_L_nu_p84=hi[i]) for i in range(len(tg))]
                    sum_rows.append(row)
                    if r_star == R_STAR_FID:
                        ts_rows += [dict(abund=abund, alpha=alpha, param=param, t_days=t[i] / DAY,
                                         **{k: v[i] for k, v in o.items()}) for i in range(len(t))]

    pd.DataFrame(ts_rows).to_csv(OUT / "gagliardini_lnu_timeseries.csv", index=False)
    s = pd.DataFrame(sum_rows)
    s.to_csv(OUT / "gagliardini_summary.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["abund", "alpha", "param", "t_bo_s", "R_bo", "L_nu_peak", "f_pp_peak", "L_nu_12p7d", "f_pp_12p7d",
            "R_sh_12p7d", "E_nu", "E_nu_first_day"]
    print(s[(s.R_star == R_STAR_FID)][cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print("\nR_star dependence (angr, alpha = 1): E_nu")
    print(s[(s.abund == "angr") & (s.alpha == ALPHA_FID)][["param", "R_star", "E_nu", "L_nu_peak"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"\nsaved {OUT}/gagliardini_{{lnu_timeseries,summary}}.csv, gagliardini_vsh_fit.json")


if __name__ == "__main__":
    main()
