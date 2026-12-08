# Neutrino Analysis SOP: SN 2018ivc

Standard operating procedure for estimating SN 2018ivc's high-energy neutrino output. The
goal is to assess the NGC 1068 IceCube detection in light of SN 2018ivc. Living document:
each stage is documented here once it has been done.

**Never run `git commit` (or `git push`) in this repo.** The user commits. Communication
style and plotting rules: `CLAUDE_plotting.md`. X-ray inputs: `CLAUDE_xray_SOP.md`.

**Branches: the user ALWAYS manually performs every commit and every merge, on any branch** (including `git merge`, `git rebase`, `git cherry-pick`, `git pull` that merges, and `git push`). Active work happens on the `paper1` branch, not `main`. Don't switch or create branches unless the user asks.

## Method (user decisions, 2026-10-26)

- **Framework:** Gagliardini, Dall'Osso & Guetta (2026, arXiv:2610.08462; "G26"). The
  user handles the caveats of the methodology in the paper, so they aren't re-litigated
  here.
- **Absorbing column:** the X-ray intrinsic-N_H 90% upper limits
  (`CLAUDE_xray_SOP.md`, "Intrinsic N_H upper limits"). The radio CSM column is not used.
- **Temperatures:** an APEC temperature at every epoch, following Bostroem et al. 2020
  §3.3 (`CLAUDE_xray_SOP.md`, "Plasma temperature at every epoch").
- **No separate proton spectrum or maximum energy.** G26's L_nu doesn't need them.

## Implementation: `neutrino/gagliardini_neutrino_lum.py` (18ivc_clean env)

- **N_H(t) = A (t/1 d)^−α** (G26 Eq. 14). The limits don't decline: a power law through
  them gives α = −0.11, so G26's fit isn't possible.
  - User choice: normalize to the 12.7 d limit, the only constraining one, and run a
    grid α ∈ {0.5, 1, 1.5, 2, 2.5, 3}, with α = 1 (G26's steady wind) as the fiducial.
  - For α > 0 the later limits are satisfied automatically.
  - L_nu increases with A at fixed α, so **every curve is an upper limit for its α.**
  - Both the angr (fiducial) and wilm limits are run.
- **v_sh = (16 kT / 3 μ m_p)^½** with μ = 0.6. G26 doesn't quote its μ.
  - Fit as v = B (t/1 d)^−β by weighted least squares in log v.
  - Errors are each epoch's 68% half-width in log v. The 1869 d upper bound is the APEC
    64 keV maximum.
  - Result: **B = 3094 km/s, β = 0.059 ± 0.052, χ² = 3.15/1.**
  - Velocities: 2600 / 4700 / 1900 km/s, for kT = 8.1 / 26 / 4.1 keV.
- **Breakout and shock radius:**
  - PL and const+PL early-time evolutions; t_X = 12.69 d (G26 §3.2).
  - Breakout from τ_T = c/v_sh (G26 Eqs. 21–22).
  - R_bo = R_⋆ + ∫₀^t_bo v dt.
  - R_sh(t) from G26 Eqs. A1/A3.
- **Luminosity:** L_nu = ε_CR f_pp L_sh (G26 Eqs. 26–28).
  - Constants: ε_CR = 0.1, κ_pp = 0.5, σ_pp = 5e-26 cm², μ_e = 1.2.
  - R_⋆ = 3e13 cm fiducial, also run at 1e13 and 1e14 cm.
- **Uncertainty:** 2000 draws of (log B, β) from the fit covariance (β < 0.95). This gives
  16–84% ranges on E_nu, peak L_nu and t_bo, plus an L_nu(t) band for α = 1. Done for angr
  and R_⋆ = 3e13 only.
- **Outputs:** `neutrino/outputs/gagliardini_{summary,lnu_timeseries}.csv` and
  `gagliardini_vsh_fit.json`.
- **Figure (preliminary):** `figure_notebooks/neutrino_luminosity_gagliardini.ipynb` →
  `figures/neutrino_luminosity_gagliardini.{png,pdf}`.
  - Panels: L_nu(t) and f_pp(t). Curves are colored by α (cividis, since α is neither an
    epoch nor a frequency). Solid = PL, dashed = const+PL.
  - Reference line: IceCube NGC 1068.

## Results (2026-10-26, angr, R_⋆ = 3e13 cm)

| α | Param | t_bo | Peak L_nu (erg/s) | E_nu total (erg), 68% | L_nu at 12.7 d |
|---|---|---|---|---|---|
| 0.5 | PL / const+PL | 0.004 / 0.0004 s | 4.9e48 / 1.5e49 | 2.9e46 [1.0e46, 6.9e46] / 1.1e46 | 5e34 |
| **1** | **PL / const+PL** | **37 / 20 s** | **5.6e44** | **1.9e46 [9.6e45, 3.5e46] / 1.1e46** | **2e35** |
| 2 | PL / const+PL | 1.5 / 1.3 hr | 6.5e42 / 5.3e42 | 1.9e46 / 1.3e46 | 8e35 |
| 3 | PL / const+PL | 8.6 / 8.0 hr | 2.5e42 / 1.9e42 | 3.2e46 / 2.2e46 | 2e36 |

- **E_nu ≈ 1–3e46 erg for every α.** Nearly all of it comes in the first day after
  breakout, where f_pp ≈ 1.
- **wilm:** changes E_nu by less than 10%.
- **R_⋆:** E_nu scales roughly as R_⋆²: 1.3–2.1e45 erg at 1e13 cm, 1.3–2.1e47 erg at 1e14 cm.
- **Context, not a formal comparison:** IceCube's NGC 1068 isotropic L_nu(1.5–15 TeV) is
  (2.9 ± 1.1)e42 erg/s at 14.4 Mpc (IceCube Collaboration 2022, Science 378, 538;
  arXiv:2211.09972), about 1.4e42 erg/s at 10 Mpc. Over the roughly 9 yr of data that is
  about 4e50 erg, around 10⁴ times these SN upper limits. A real comparison needs the band
  fraction (E^−2 spectrum, E_min/E_max) and IceCube's effective area (G26 §4).

## Next / open

- G26 §4: event numbers with IceCube A_eff and atmospheric background, and the optimal
  search window.
  - **E_min/E_max = 1.5–15 TeV** (user, 2026-10-26). Source: IceCube Collaboration 2022
    (Science 378, 538; doi:10.1126/science.abg3395), Fig. 4, the NGC 1068 band. G26 itself
    doesn't quote E_min/E_max.
  - This is also IceCube's NGC 1068 band, so a direct comparison becomes possible.
  - With E^-2 between these limits, all of L_nu is assigned to that decade:
    E²dN/dE = L_nu / ln 10.
- Sawada, Inoue & Ashida 2026 (ApJL 1005, L70; SN 2023uqf, a Type Ibn): reviewed
  2026-10-26 for applicability. They anchor the shock to an optical radiation-hydro fit and
  run a full CR and neutrino transport calculation. Their §2.3 X-ray/radio consistency check
  is τ_bf = κ_bf Σ and τ_ff from the model CSM. The analogous check for us is the radio-CSM
  column vs. the X-ray N_H limits (`CLAUDE_modelling_SOP.md` Step 2d).
- Possibly propagate the kT uncertainty more fully, e.g. MC over kT intervals rather than a
  Gaussian (B, β).
