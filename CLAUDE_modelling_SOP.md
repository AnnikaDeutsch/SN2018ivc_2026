# CSM-Interaction Modeling SOP (`redback-csm`) — SN 2018ivc

Standard operating procedure for CSM-interaction light-curve modeling of SN 2018ivc using
`redback-csm` (Sarin & Hirai 2026, arXiv:2605.19571) on top of `redback` (Sarin et al.
2024, arXiv:2308.12806). This is a living document, built up step by step as the
modeling proceeds — each stage gets documented here once it's actually been done, not in
advance. Read this before picking the CSM modeling work back up in a new session.
Modeled on `CLAUDE_radio_SOP.md` / `CLAUDE_xray_SOP.md`, which document the parallel
data-reduction workflows this modeling work consumes.

**Never run `git commit` (or `git push`) in this repo, on any file, for any reason,
even if asked to "commit" as part of a broader task.** The user always commits
directly themselves. Editing/creating/regenerating files, running analysis, and
staging (`git add`) are all fine — just never create the commit itself. If in doubt,
stop short of committing and say so rather than asking for one-time confirmation.

**Branches: the user ALWAYS manually performs every commit and every merge, on any branch** (including `git merge`, `git rebase`, `git cherry-pick`, `git pull` that merges, and `git push`). Active work happens on the `paper1` branch, not `main`. Don't switch or create branches unless the user asks.

Host galaxy NGC 1068, z = 0.003793 (see [[project_sn2018ivc]] memory) — same
redshift/distance context as the radio and X-ray work.

**Status as of 2026-09-15 (stopped here, resume by reading Step 2 + Open items
below): Step 1 done. Step 2 (`wind_bpl_radio` baseline fit) is blocked** —
`wind_bpl_radio` cannot statistically fit the 63-point radio light curve (best
chi2/dof ~156, found via a global search over a very wide parameter volume) with
`mexp`/`eexp`/`vwind` fixed to the Maeda et al. 2023b values, regardless of
`mdot`/`delta`/`nn`/`eff`/`logepsb`/`logepse`/`p`. This isn't a prior-range or
sampler-convergence issue (ruled out via two pilot fits + a profile-likelihood scan
+ a global differential-evolution search — see Step 2 below for the full trail).
**Next session: start by deciding how to proceed** (candidates in Open items —
jump to Step 7's eruptive `gausswind_bpl` model, release `mexp`/`eexp`/`vwind`, or
investigate further) — nothing further should run against `wind_bpl_radio` with
the current fixed-parameter setup until that decision is made.

**Update 2026-10-06:** Step 2b (Gaussian shells, best chi2/dof 50) and Step 2c (8-node
spline CSM) are below. With the ALMA 5% calibration floor, the spline fit gives chi2/dof
**11.1–11.5**, reproducibly: an Mdot ~ 1e-6 Msun/yr wind out to ~3e16 cm, with a density
excess beyond that. 88% of the chi2 comes from t > 500 d.

**Agreed plan (user, 2026-10-06):**
1. Full-data rerun with the floor (done).
2. Separate spline fits to the early (≤355 d) and late (≥789 d) data (done; each half is
   still at chi2/dof ~11, see the Step 2c split results).
3. p = 2.4 on the late half.
4. Then decide on nested sampling.

Free-free absorption is on hold (user, 2026-10-06).

**Update 2026-10-14:** superseded by Step 2d. redback-csm is updated to v0.2, which has
bug fixes plus cooling, smooth SSA and FFA. The static spline with these options gives
chi2/dof 4.9 (stat errors) / 0.93 (with a 25% frac. error), reproducing N. Sarin's fit.
Next candidates: Nikhil's two-component aspherical model, a free error term, and longer
chains.

## Environments

- **`18ivc_csm`** (conda env, Python 3.11.15): the environment for all CSM modeling
  work. Confirmed 2026-09-14: `redback` 1.16.0 and `redback-csm` 0.1.0, both editable
  installs from the git-cloned `redback/` and `redback-csm/` source trees in this repo
  root; `bilby` 2.8.0 and `dynesty` 3.0.0 present for sampling; `gfortran` (Homebrew
  15.2.0) available so the Fortran extension is a real compiled build, not a stub.
  `wind_bpl_bolometric` confirmed present in `redback.model_library.all_models_dict`,
  i.e. the plugin registration works end-to-end. Activate with
  `conda activate 18ivc_csm`.
  - **Correction to earlier notes:** `CLAUDE_radio_SOP.md`'s Environments section and
    `CLAUDE_xray_SOP.md`'s Step 6 both said `redback-csm` was not installed in
    `18ivc_clean`, dated as of 2026-09-03/09-10. That's still true for `18ivc_clean`
    specifically, but a **separate, already-configured env (`18ivc_csm`) exists and
    has both packages working** — use `18ivc_csm` for all modeling in this file, not
    `18ivc_clean`.
  - One harmless warning on `import redback`: `Plugin model '_nickelcobalt_engine'
    from 'csm_models' conflicts with a built-in model. Skipping plugin model.` —
    doesn't block anything; just means that one specific ⁵⁶Ni-engine plugin isn't
    double-registered under its own name. Not investigated further; revisit only if
    a nickel-powered CSM model variant is needed and doesn't appear in
    `all_models_dict`.
- **`18ivc_clean`**: not used for this SOP — `redback-csm` isn't installed there (see
  [[feedback_notebook_kernel]] memory; that memory's "always use `18ivc_clean`"
  guidance is for plotting notebooks, not CSM model fitting).

## Model-independent parameters

`model_indep_params.yml` (repo root) holds physical constants shared across the
radio/X-ray/modeling workflows. Relevant to CSM fitting, added 2026-09-14:

| Parameter | Value | Source |
|---|---|---|
| `mexp` (ejecta mass) | 3 M☉ | Maeda et al. 2023b |
| `eexp` (explosion energy) | 1.2 foe | Maeda et al. 2023b |
| `vwind` | 20 km/s | Maeda et al. 2023b (matches the pre-existing `v_wind` entry, previously attributed to Maeda+2023a for a different formula) |
| `D` | 10.1 ± 1.8 Mpc | Maeda et al. 2023 / Boestrom et al. 2020 |

**Decision (user, 2026-09-14): `mexp`, `eexp`, and `vwind` are fixed to these literature
values in every `redback-csm` fit below, not left free.** The fits are meant to
constrain CSM properties (Ṁ, density profile), not re-derive already-published ejecta
parameters. `delta`/`nn` (the BPL ejecta density-profile inner/outer slopes) are
**not** covered by this decision — no literature value found for these for SN 2018ivc,
so they remain free unless/until a source is found (flag if one turns up).

## Data inputs

- **Radio:** `data/radio_18ivc_data.csv` — 63 rows, `phase,freq,flux,flux_err,telescope`,
  4.1–2668 days, 1.52–250 GHz. See `CLAUDE_radio_SOP.md` for full provenance. For
  `redback`, frequency must be converted GHz → Hz (`freq * 1e9`), matching the existing
  (never-run) `redback_fit_example.py` pattern.
- **X-ray:** `data/Chandra/spectral_fitting/fits/xray_flux_luminosity_pyxspec_0p3_10kev.csv`
  — **only 3 rows** (one per unique epoch: 20306 at ~12.7 d, 29071+29072 merged at
  ~1868.7 d, 31211+31996 merged at ~2550.3 d), 0.3–10 keV unabsorbed flux and
  luminosity with asymmetric statistical errors (`flux_errlo/hi`, `lum_errlo/hi`) and a
  separate distance-systematic bracket (`luminosity_dist_lower/upper`), D=10 Mpc
  central (Maeda et al. 2023b). See `CLAUDE_xray_SOP.md` Step 5 for the full derivation
  and caveats (e.g. 29071+29072's stat error is comparatively well-behaved as of the
  2026-09-08 powerlaw-only revision, but is still the faintest/least-constrained epoch).
  **Only 3 epochs is sparse for a multi-parameter light-curve fit** — see the Step 3
  caveat below.

## Step 1 — Sanity checks before fitting, done 2026-09-15

Script: `csm_modeling/step1_sanity_checks.py` (new `csm_modeling/` dir, first script for
this SOP's step-by-step work; diagnostic plots go to `csm_modeling/diagnostics/`, kept
separate from `figures/`, which is for final publication figures per `CLAUDE_plotting.md`
— this is a quick-look check, not a paper figure).

- **Env confirmed:** `18ivc_csm` resolves at `/opt/anaconda3/envs/18ivc_csm` (not under
  `~/miniconda3` — use `source /opt/anaconda3/etc/profile.d/conda.sh` if `conda
  activate` can't find it). `redback` 1.16.0, `redback-csm` 0.1.0, `wind_bpl_radio` /
  `wind_bpl_xray` both present in `redback.model_library.all_models_dict`. Only the
  already-known harmless warnings (`_nickelcobalt_engine` plugin conflict, missing
  `lalsimulation`).
- **Transient objects built**, following the `redback_fit_example.py` pattern:
  - Radio: `redback.transient.Transient(data_mode='flux_density', ...)`, all 63 points,
    freq converted GHz→Hz.
  - X-ray: `redback.transient.Supernova(data_mode='luminosity', ...)`, all 3 points.
    `Lum50_err` here is a **provisional** quadrature sum of the statistical error
    (mean of `lum_errlo/hi`) and the distance-systematic half-width (mean of the
    `luminosity_dist_lower/upper` offsets from central) — good enough for this
    sanity-check plot, but **still not the final Step 3 decision** on how to combine
    these two error sources (or whether to fit them asymmetrically).
- **Quick non-Bayesian look:** `wind_bpl_radio`/`wind_bpl_xray` called directly (not
  `redback_csm.explore.csm_lightcurve_from_density`, which wasn't needed for this) at
  fixed `mexp=3, eexp=1.2, vwind=20`, three `mdot` guesses (1e-5, 1e-4, 1e-3 M☉/yr),
  representative ejecta/microphysics values (`delta=1, nn=10, eff=0.5, logepsb=-2,
  logepse=-1, p=3` for radio; `logepsx=-1` for X-ray), plotted against real data at
  4 representative radio frequencies (6/15/33/100 GHz) and all 3 X-ray epochs.
  **Result: right ballpark.** Radio data at all four frequencies fall within/near the
  `mdot=1e-4`–`1e-3` envelope; X-ray luminosities are consistent with similar `mdot`
  values. No order-of-magnitude mismatch or wildly wrong timescale — `wind_bpl` is a
  reasonable model family to proceed to Step 2's actual fit with.
- **Styling decision (user, 2026-09-15), applies to future CSM diagnostic/light-curve
  plots in `csm_modeling/`, not just this one:**
  - Radio panel: color follows `CLAUDE_plotting.md`'s "Frequency/band → turbo color"
    rule as-is — plain `turbo` colormap through `LogNorm(vmin=1, vmax=250)` on
    frequency, **not darkened**. Darkening (via the `darken_color` helper from
    `CLAUDE_plotting.md`) was tried and explicitly rejected by the user; don't
    reintroduce it here without asking again.
  - mdot (linestyle: dashed/solid/dotted for 1e-5/1e-4/1e-3) gets its own legend
    entries with **gray** proxy `Line2D` handles, kept separate from the
    frequency-colored data-point legend entries — putting an mdot label on one
    specific frequency's colored line (the original approach) read as if that
    linestyle only applied to that frequency, which was confusing.
  - X-ray model curves use a fixed **purple** (`darkviolet`), deliberately chosen to
    sit off the radio panel's turbo scale (which runs blue→cyan→green→yellow→
    orange→red) so the two panels' curves don't read as sharing one color axis when
    viewed side by side. This is specific to the X-ray panel not being a
    multi-frequency light curve — the turbo/frequency rule doesn't apply to it in the
    first place (see the "Quick non-Bayesian look" bullet above).

**Watch item flagged from the Step 1 plot (user, 2026-09-15):** with the placeholder
`delta/nn/eff/logepsb/logepse/p` values above (not fit, just representative), a single
`wind_bpl` turnover visibly doesn't track the shape of any one frequency's light curve
well — e.g. the late-time (~700–2600 d) 6/15/33 GHz points sit on a slow, sustained
decline while the 100 GHz points rise then drop sharply by ~200 d. Expected at this
placeholder stage (only `mdot` was varied; the shape-controlling parameters weren't).
**But if Step 2's real fit (all 7 params free) still can't match the shape well, treat
that as an independent line of evidence for Step 7's eruptive/shell model**
(`gausswind_bpl`), alongside the existing HR-softening motivation — don't just chase a
better `wind_bpl` fit indefinitely if the smooth-wind shape looks fundamentally wrong.

## Step 2 — Baseline radio-only fit: `wind_bpl_radio`, blocked — see finding below (2026-09-15)

Steady wind + broken-power-law ejecta (`wind_bpl`), radio wrapper. Simplest physically
motivated starting model, per the user's explicit decision to establish this baseline
before trying an eruptive/shell model.

- **Fixed:** `mexp=3`, `eexp=1.2`, `vwind=20`, `redshift=0.003793`.
- **Free:** `mdot`, `delta`, `nn`, `eff`, `logepsb`, `logepse`, `p`.
- **Data:** `data/radio_18ivc_data.csv`, all 63 points, multi-frequency.
- **Script:** `csm_modeling/step2_radio_only_fit.py`.

**Implementation notes (corrections to this Step's original plan, found while
building the fit, not anticipated when this Step was first written):**
1. **The `redback_fit_example.py` per-point-frequency-array pattern this Step
   originally cited does NOT work for `wind_bpl_radio`.** Its `frequency` kwarg
   broadcasts against the model's own internal Fortran time grid (length ~459), not
   the caller's `time` array — passing the real 63-point mixed-frequency array
   errors with a shape mismatch. Step 1's sanity check never caught this because it
   only ever passed one scalar frequency at a time. Fixed with a wrapper,
   `wind_bpl_radio_multifreq` (in the script above), that groups data by unique
   frequency and calls `wind_bpl_radio` once per group, reassembling results in
   order. That wrapper's signature must be `(time, **kwargs)` with `frequency`
   popped from `**kwargs` inside the body, NOT a named parameter — bilby infers
   sampled-parameter names from the function signature, and a named `frequency`
   parameter collides with the `frequency` array also arriving via `model_kwargs`
   (duplicate-keyword `TypeError` when redback's `GaussianLikelihood` unpacks
   `**self.parameters, **self.kwargs` together).
2. **`redback.transient.Transient(..., active_bands=...)` must be passed `'all'`
   explicitly** — its default (`None`) crashes `fit_model` inside
   `get_filtered_data()` (`TypeError: argument of type 'NoneType' is not iterable`).
   Step 1 never hit this either, since it never called `fit_model`.

**Priors:** started from `redback.priors.get_priors('wind_bpl_radio')`, plus
`del priors['vej_max_ratio']` (auto-generated for any BPL-ejecta model regardless of
whether the specific wrapper actually uses it — confirmed via `inspect.signature`
that `wind_bpl_radio` doesn't; sampling it would waste a dimension on a flat
direction). `mdot` tightened to `LogUniform(1e-6, 1e-1)` per the Step 1 ballpark.

**Pilot fits (nlive=50, for pipeline validation + timing, not final results) —
boundary-pinning investigation:**
- First pilot: `p` and `nn` both landed pinned at their auto-prior walls (`p` →
  2.0002 against `Uniform(2,4)`'s floor; `nn` → 13.99 against `Uniform(6,14)`'s
  ceiling) across the *entire* posterior, not just poorly constrained.
- A profile-likelihood scan (holding the other 5 params at the pilot posterior
  median, `csm_modeling/step2_boundary_investigation` commands, not saved as a
  script) found this was initially a real, bounded interior optimum being clipped:
  chi2 minimized at `p ≈ 1.95` and `nn ≈ 40–50` (asymptoting flat by `nn ≈ 100+`,
  not diverging) — not a runaway. Widened priors to `p: Uniform(1.5, 4.0)`,
  `nn: Uniform(6.0, 100.0)` in the script.
- **Second pilot (widened priors): `mdot`, `p`, AND `nn` all pinned at their new
  walls again** (`mdot` → 1.2e-6 against its `1e-6` floor; `p` → 1.5005 against the
  new `1.5` floor; `nn` → 98.3 against the new `100` ceiling), with `log Z` jumping
  from -6668 to -4638 — i.e. genuinely still improving, not just re-hitting the same
  spot. This is whack-a-mole, not convergence.

**Decisive check — global chi2 minimization, not nested sampling (`scipy.optimize
differential_evolution`, `csm_modeling/step2_global_chi2_check.py`):** searched very
wide, physically generous bounds (`mdot`: 1e-8–10 Msun/yr, `nn`: 6–300, `p`: 1.1–5,
`eff`: 0.001–1, `logepsb`/`logepse`: -6–0, `delta`: 0–3), `mexp`/`eexp`/`vwind` still
fixed. **Result: best chi2/dof = 156** (`mdot`→1.6e-8, `nn`→297, `p`→1.2 — pinned near
the edges of even this very wide volume, DE plateaued rather than converging to an
interior point). Per-point residuals at this best-fit point are 5–22σ off at many
different epochs/frequencies (not one bad outlier point) — both over- and
under-predicting at different times, matching the shape mismatch flagged from the
Step 1 plot.

**Conclusion: this is not a prior-range problem.** `wind_bpl_radio`, with
`mexp`/`eexp`/`vwind` fixed to the Maeda et al. 2023b values, cannot achieve a
statistically acceptable fit (chi2/dof ~156 vs. ~1 for a good fit) to this 63-point
multi-frequency radio light curve anywhere in a very wide parameter volume. This
quantitatively confirms the Step 1 "watch item" above — a single smooth-wind
turnover really cannot reproduce this light curve's shape, not just with the
original placeholder parameters. **Step 2 is blocked pending a user decision on how
to proceed** (see Open items / TODO) — not worth spending hours on a full nlive=500
nested-sampling run that would just chase the same walls at higher resolution.

- **Would-be output (once unblocked):** Ṁ posterior (the primary science target),
  corner plot, multiband light-curve fit plot.
- **Legend fix, 2026-09-18 (`csm_modeling/step2_replot_lightcurve.py`, plot-only, no
  refit):** `step2_pilot_lightcurve.png`/`step2_pilot2_lightcurve.png`, as originally
  saved by `result.plot_lightcurve()` in `step2_radio_only_fit.py`, had their legend
  (one entry per unique frequency — 27 for this dataset — at redback's
  `fontsize_legend=18`/`legend_cols=2`/`legend_location='best'` defaults) completely
  cover the axes, obscuring the data, model curves, and x-axis label. Fixed by
  reloading the saved results (`redback.result.read_in_result`; the transient is
  reconstructed from the result's own metadata, no need to rebuild it) and
  redrawing the legend compact and outside the axes
  (`bbox_to_anchor=(1.02, 1.0)`, fontsize 6, 2 columns). Confirms visually what the
  chi2 search already showed quantitatively: the model curves are systematically
  too flat/low relative to the data's late-time rise, at every frequency.

### Step 2b — free-form shell CSM (`generic_4shell_csm_bpl_radio`), in progress (2026-09-18)

Follow-up to the Step 2 block, per user decision (2026-09-18) to let CSM density vary
along a grid instead of a single smooth wind. redback-csm already ships this (no custom
code needed): base power-law wind + up to 4 Gaussian shells (each `shellN_radius` [AU],
`shellN_width` [AU], `shellN_density` [g/cm3]); shell density 0 disables a shell;
`interval_sn` sets the homologous CSM age (v = r / interval_sn). Also available, not
tried: `generic_8shell_csm_bpl`, `generic_spline*_csm_bpl`, `generic_pspline*_csm_bpl`
(all have auto-generated `_radio`/`_xray` wrappers). Same fixed values as Step 2
(`mej_sn=3`, `esn=1.2`, z=0.003793), same `p`/`nn_sn` prior widening.

- **Scripts:** `csm_modeling/step2b_shell_radio_fit.py` (bilby/dynesty fit,
  `--n-shells K`, same per-frequency wrapper as Step 2 -- the shell model has the same
  scalar-frequency broadcast limitation), `csm_modeling/step2b_global_chi2_check.py`
  (differential-evolution chi2 search; needs a picklable callable for `workers=-1`).
  Disabled shells must still be passed `radius`/`width` placeholders (function
  signature requires them) -- deleting them from the priors makes every call fail.
- **Global chi2 results (150 DE iterations, logs in `diagnostics/step2b_global_chi2_*shell.log`),
  chi2/dof:** 1 shell 60, 2 shells 76, 3 shells 78, 4 shells 86 (vs. 156 for `wind_bpl`).
  Better than the single wind but still nowhere near an acceptable fit, and
  **non-monotonic in shell count** (nested models can't truly be worse), so the DE search
  is not converging in 15-21 dimensions -- these numbers are upper bounds on the best
  achievable chi2, not the true minima. Best-fit shells often sit at a few AU (swept up
  within ~days, long before most radio data) and `base_index` ~ -1, which looks like
  local-minimum wandering rather than physics. **Do not run nested sampling on this yet.**
- **Decisions (user, 2026-09-18) for all Step 2b fits from here:** eps_e = eps_b = 0.1
  (`logepsb = logepse = -1`), `p` fixed. **p = 2.1**: the p values in
  `sed_fit_commands.txt` (3.24 for 1300-2100 d, 1.8 for 2500/2650 d) were hand-fixed, not
  measured; the only measured values are the free-p fits at 2500/2650 d (alpha = 0.57/0.55,
  i.e. p = 1 + 2 alpha = 2.14/2.10; the 2100 d free fit is unreliable), and Step 2's
  profile likelihood also preferred p ~ 1.95. Rerun with `--p 2.4` as a sensitivity check.
- **Setup bugs found and fixed (in `step2b_shell_radio_fit.build_priors`):**
  1. `interval_sn` sets the model's CSM velocity, v(r) = r / interval_sn. Free, the fits
     drove it to 3-2700 d, i.e. CSM moving at or above the shock speed (unphysical). Now
     fixed so v = 20 km/s at 5e16 cm (`interval_sn` ~ 2.9e5 d), consistent with the fixed `vwind`.
  2. Default shell-radius prior (0.1-1e4 AU) could not reach the shock during the late
     rise: for a baseline Mdot ~ 1e-4 wind the shock is at ~83 AU (10 d), 650 AU (100 d),
     4300 AU (800 d), 10600 AU (2100 d), 13300 AU (2650 d). Now LogUniform(10, 2e4) AU.
  3. `delta_sn = 3.0` returns an empty array (3-delta singularity); capped at 2.9.
  4. `base_density` is normalized at 1e14 cm, not `r_inner` as the docstring says.
- **Seeded multi-start search** (`step2b_seeded_search.py`, shells seeded at the shock
  radius at 15/800/1700/2500 d, 24 starts, two-stage least squares): best chi2/dof = **50**
  (1 shell/unseeded DE was 60, `wind_bpl` 156). Only 4 of 24 starts got below chi2/dof
  ~131; the rest stall where the model flux is ~0 (no gradient). ~8 min per start.
  Plot: `diagnostics/step2b_seeded_4shell_p2.1_best.png`.
  **Read the best fit critically:** (a) the optimizer places narrow, dense shells in the
  data gaps (~600-700 d and ~1900 d), giving spikes of hundreds to thousands of mJy that
  nothing constrains, which is not a credible solution (four-panel explainer:
  `diagnostics/step2b_seeded_4shell_p2.1_explainer.png`, script
  `step2b_explainer_plot.py`); (b) the chi2 is dominated by the first ~20 d (model peaks at
  ~30 d and undershoots the 4-7 d ALMA points by ~10x); (c) after ~1100 d the level of the
  fit is close (within ~30% at 2500 d) but the SED shape is not.
- **Structural limit (important):** `redback_csm/radio.py` implements synchrotron with
  **self-absorption only (Chevalier 1998), no free-free absorption**. The repo's own SED
  analysis (`mass_loss_rates.csv`, tau_5GHz up to ~20) attributes the 3-21 GHz turnovers
  to free-free absorption. The SSA radius implied by the observed peaks (Chevalier &
  Fransson scaling, D = 10.1 Mpc) is 1.3e16 cm (2100 d, comp 2), 1.9e15 cm (comp 3),
  2.2e16 cm (2500 d free-p) = 100-1000 km/s, vs ~9000 km/s for the model shock. So an
  SSA-only model cannot reproduce the observed low-frequency turnovers; expect a chi2
  floor from this regardless of the density profile.
- **Next candidates:** (1) penalize/forbid the gap-exploiting spikes (e.g. width >= ~0.3 r,
  or cap the model flux in the data gaps) and add a seed with a dense inner shell for the
  4-7 d ALMA points; (2) add free-free absorption on top of the redback-csm radio flux
  (own code: tau_ff from the model's own upstream CSM density integrated ahead of the
  shock; the machinery for tau_5GHz already exists in `mass_loss_rate.py`/`functions.py`);
  (3) fit only t > ~1100 d, where the SSA-only model is already close; (4) spline models.

### Step 2c — spline CSM (`generic_spline_csm_bpl_radio`), seeded search done (2026-10-02)

User request (2026-10-01): try the spline CSM with the same setup as Step 2b. That means
`mej_sn=3`, `esn=1.2`, z=0.003793, `interval_sn` fixed (20 km/s at 5e16 cm),
eps_e = eps_b = 0.1, p = 2.1, `delta_sn` U(0, 2.9), `nn_sn` U(6, 100).

- **Model:** 8 log-density nodes, PCHIP-interpolated in log r–log rho. Density is zero
  outside [r_inner, r_outer], and the CSM is homologous with v = r / interval_sn.
  - **Node radii are fixed (Claude's choice, not a user decision):** `log_r_inner=14.0`,
    `log_r_outer=17.5`, giving nodes at log r = 14.0, 14.5, ..., 17.5. Each node is then a
    density at a known radius, matching the "density on a grid" intent.
  - Shock radius for an Mdot~1e-4 wind: 5.6e14 cm (4 d), 1.3e15 (10 d), 9.6e15 (100 d),
    5.9e16 (800 d), 1.7e17 cm (2650 d). Nodes 1–7 therefore span the data; node 0 (1e14 cm)
    is swept up before day 4 and is unconstrained.
  - Node priors are U(-25, -12). The default floor of -22 is too high at the outer nodes.
- **Free parameters (11):** `log_rho_0..7`, `delta_sn`, `nn_sn`, `eff`.
- **Scripts:**
  - `csm_modeling/step2c_spline_radio_fit.py`: per-frequency wrapper `spline_radio_multifreq`,
    `build_priors`, and a bilby/dynesty `main` (not run yet).
  - `csm_modeling/step2c_spline_seeded_search.py`: the same two-stage least-squares as Step 2b.
    Nodes are seeded from a 20 km/s wind with Mdot in 1e-7–1e-4, slope -2.5 to -1.5, and
    ±0.5 dex jitter per node. The script logs each start as it finishes.
- **Runtime:** ~2.5 min per start. Run with `OMP_NUM_THREADS=1`. 48 starts on 8 procs takes
  more than 30 min (this machine has only 4 performance cores). The first attempt was killed
  by a 30-min background limit and lost everything, which is why the script now logs per start.
- **Result (48 starts, log `diagnostics/step2c_spline_seeded_p2.1.log`, json/plots
  `diagnostics/step2c_spline_seeded_p2.1{.json,_best.png,_density.png}`):**
  - **Best chi2/dof = 28.6** (dof 52), versus 50 for 4 shells and 156 for `wind_bpl`.
  - **Highly reproducible.** About 30 of 48 starts reach chi2/dof 28.6–29.6, with nodes 1–7
    agreeing to ~0.05–0.3 dex. This is a real minimum, unlike Step 2b's scattered results.
  - A secondary minimum at 41.7 (8 starts) has node 1 pinned at the -12 ceiling; ignore it.
  - Other starts stall at hundreds or more.
  - `delta_sn`, `nn_sn` and `eff` vary freely across equally good starts, so the radio data
    don't constrain them.
- **Best-fit density profile:**
  - log rho = -17.4, -18.6, -19.8, -20.8, -21.2, -21.8 at log r = 15.0 ... 17.5.
  - From ~3e14 to ~3e16 cm it tracks an **Mdot ≈ 1e-6 Msun/yr (20 km/s) wind**.
  - Beyond ~3e16 cm it **flattens below r^-2**, rising to ~Mdot 1e-5-equivalent by 3e17 cm.
    That excess density is what produces the late (>~500 d) radio rise.
  - In 20 km/s wind lookback time, 3e16 cm is ~150 yr and 3e17 cm is ~1500 yr before explosion.
  - The profile is smooth, with none of Step 2b's gap spikes.
- **Fit quality:**
  - The early ALMA points (4–7 d) now fit (chi2 0.4 for t < 10 d). Step 2b undershot them by ~10x.
  - chi2 by epoch:

    | Epoch | chi2 |
    |---|---|
    | 10–60 d | 61 |
    | 60–400 d | 24 |
    | **400–1100 d** | **951** |
    | 1100–1500 d | 154 |
    | 1500–2200 d | 107 |
    | 2200–3000 d | 191 |

  - The 400–1100 d chi2 is mostly two ALMA points: 1000.9 d at 235 GHz (-25 sigma, model
    too bright) and 1031.9 d at 99 GHz (+15 sigma).
  - The remaining misfits are SED-shape problems, consistent with the SSA-only limitation
    noted in Step 2b:
    - ~790 d at 6/10 GHz: the model is 3–4x too faint.
    - 2664 d at 1.5 GHz and 1758 d at 3 GHz: the model is 2–2.5x too bright, because it
      has no low-frequency (free-free) absorption.
- **Rerun with the ALMA 5% calibration floor (2026-10-06).** The user added the floor to
  `data/radio_18ivc_data.csv`. The Oct 2 run above used the old errors; its outputs were
  renamed to `diagnostics/step2c_spline_seeded_p2.1_preALMAfloor*`. The new run (same
  48 starts, outputs `diagnostics/step2c_spline_seeded_p2.1{.log,.json,_best.png,_density.png}`):
  - **Best chi2/dof = 11.1.** 31 of 48 starts reach 11.5, again with nodes 1–7 agreeing to
    ~0.1 dex. The density profile is essentially unchanged from the Oct 2 run (Mdot ~ 1e-6
    wind to ~3e16 cm, flatter beyond).
  - **Late data dominate:**

    | Range | Points | chi2 | chi2 per point |
    |---|---|---|---|
    | t < 500 d | 17 | 67 | ~4 |
    | t > 500 d | 46 | 510 | ~11 |

  - The late misfit is SED shape:
    - 1.5–3 GHz at 1758–2664 d: the model is ~2x too bright (no free-free absorption).
    - 6–33 GHz at ~790 d and ~1369 d: the model is 2–3x too faint.
    - 235–250 GHz at 1000–1364 d: the model is ~1.6–2.7x too bright (spectrum too flat at
      p = 2.1).
  - **Grid-edge problem:** in these low-density fits the shock is faster than the Mdot~1e-4
    estimate above. It reaches ~4e16 cm at 355 d, 8–10e16 cm at 789 d and 2.3–3.2e17 cm at
    2668 d. The single best start (delta 2.5, nn 72) hits r_outer = 3.16e17 cm right after
    the last data point, which makes the model flux drop to zero. Its chi2 edge over the
    11.5 group is therefore not trustworthy. **Use log_r_outer ≥ 18.0 for any further
    spline fits.**
- **Split early/late fits (2026-10-06, user idea).** Script
  `csm_modeling/step2c_split_spline_search.py`; outputs
  `diagnostics/step2c_split_{early,late}_p2.1{.log,.json,_best.png,_density.png}`.
  - **Setup:** 12-node spline (`generic_spline12_csm_bpl_radio`) with log r = 14.0–18.0
    (0.36 dex spacing). The data are split at the 355–789 d gap: early is t ≤ 355 d
    (17 points), late is t ≥ 789 d (46 points).
    - **Early:** nodes 0–8 free. Nodes 9–11 are fixed to the full-data 8-node profile.
    - **Late:** nodes 0–6 are fixed to the early best fit; nodes 7–11 are free.
    - `delta`/`nn`/`eff` are free in both. Each half ran 32 starts.
    - The late fit doesn't depend on which early start supplies the inner nodes: all the
      top early starts give M(<4e16 cm) ≈ 4e-4 Msun.
  - **Early: chi2 53–57 (chi2/dof 10.6–11.4, dof 5).** That's barely better than the full
    fit's chi2 of 67 on the same 17 points.
    - Nodes 2–7 (5e14 to 3.5e16 cm) agree to ~0.1–0.2 dex across 21 converged starts and
      match the full-data profile (Mdot ~ 1e-6).
    - The dominant misfit is the **mm spectral slope**. At 17.1 d, 100 → 250 GHz goes
      9.05 → 2.49 mJy (alpha ≈ -1.4, ±3.9 sigma). At 198.6 d alpha ≈ -1.1.
    - p = 2.1 gives at most alpha = -0.55 optically thin, or about -1.05 with a cooling
      break. These slopes need p ~ 3–3.8 or cooling.
  - **Late: chi2 433 (chi2/dof 11.4, dof 38).** The full fit gives chi2 510 on the same
    46 points.
    - 26 of 32 starts land within chi2/dof 11.39–11.6. Nodes 8–10 (8e16–4e17 cm) agree to
      ~0.05 dex: -21.2, -21.5, -22.2, consistent with the full fit.
    - The residuals are the same SED-shape pattern as the full fit: 1.5–3 GHz too bright,
      22–33 GHz too faint, 235–250 GHz too bright.
  - **Tension at node 7 (3.5e16 cm, free in both halves):**
    - The late fit wants it at ≥ -20 (-17.7 to -19.7). Forcing the early value of -20.8
      costs delta chi2 = +45 to +60.
    - The early fit forbids that. Fixing node 7 at -20 costs delta chi2 = +55 to +130, and
      -19 costs +360, driven by the 199–355 d mm points.
    - Interpretation: the late fit is adding mass in the unobserved 355–789 d gap to slow
      the shock (r_shock at 789 d drops from 8–10e16 to 7e16 cm). A smaller radius pushes
      the SSA peak to higher frequency, which is the only lever an SSA-only model has
      against the late SED shape. This is the same small-radius requirement noted under
      Step 2b's structural limit.
    - The late best fit, extrapolated back in time, overshoots the 70–355 d data by
      10–100x. **Not a credible CSM feature.**
  - **Conclusion:** splitting doesn't rescue the fit. Each half on its own is still at
    chi2/dof ~11, so the limitation is the emission model, not tension between the epochs:
    - late: SSA only, no free-free absorption;
    - both halves: mm slopes steeper than p = 2.1 allows.
  - **Robust result:** the density profile is consistent between the halves and the full
    fit at 5e14–3e16 cm (Mdot ~ 1e-6 Msun/yr at 20 km/s) and at 8e16–4e17 cm (flatter than
    r^-2, ~1e-5-equivalent by 2e17 cm). The 3e16–8e16 cm region is unconstrained or in
    tension.
- **Data flag (resolved 2026-10-06; the user added a 5% ALMA calibration floor):** the 1000.9 d / 235.3 GHz point
  (0.357 ± 0.0083 mJy, 2.3%) and the 1031.9 d / 99.3 GHz point (1.072 ± 0.0081 mJy, 0.8%)
  have much smaller errors than every other ALMA row (5–48%).
  - They look statistical-only, without the ~5–10% ALMA absolute flux-calibration error.
  - Compare the nearly simultaneous 1024.4 d / 92.1 GHz point: 1.128 ± 0.069 mJy (6.1%).
  - Together they contribute ~850 of the total chi2 of 1487. Without them, chi2/dof would be ~12.
  - Provenance isn't documented in `CLAUDE_radio_SOP.md`. Check before adding an error floor.

### Step 2d — static spline + new spectral physics (`static_spline_csm_bpl_radio`), done 2026-10-14

Follows N. Sarin's 2026-10 reply: he reproduced Step 2c's chi2/dof ~11 and traced it to the
sharp SSA-only spectrum. redback-csm updated to main `9035d0f` (v0.2), which fixes:
- the repeated-phase bug (per-point frequency arrays returned one flux per phase);
- the `generic_*` radio post-processing, which overestimated late flux (x3.5 at 1000 d,
  x16 at 2600 d) and so biased the Step 2b/2c late densities low.

**All Step 2–2c fits predate these fixes.** He recommends static CSM, not the homologous
`generic_*` models.
- **Rebuilding the Fortran (2026-10-14):** `setup_fortran.sh` fails on this machine. Use
  `SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk python -m numpy.f2py -c --backend meson ...`
  from `redback_csm/`. Local np.trapz edits were stashed (superseded upstream).
- **Script:** `csm_modeling/step2d_spectral_spline_fit.py`: 48 seeded least-squares starts,
  then emcee (64 walkers x 10k steps).
  - One model call per evaluation (~3 ms) with a per-point frequency array.
  - Nodes at log r = 14.0–18.0 (8 nodes).
  - Fixed: mej 3, esn 1.2, z, eps_e = 0.1, `cooling=True`, FFA reference 1 GHz / 100 d.
  - Free (18): 8 nodes, delta_sn, nn_sn, eff, logepsb, p, log_nu_c_scale,
    ssa_alpha_thick, ssa_smoothing (log), log_tau_ff, ff_time_index.
  - Errors: sigma^2 = err^2 + (0.25 F)^2 (Nikhil's 25%).
- **Outputs:** `diagnostics/step2d_spectral_spline_f0.25_epsbmax{0,-0.5229}{.log,.json,_chain.npy,_lightcurve,_seds,_density,_corner.png}`.
  The `-0.5229` run caps eps_B <= 0.3.
- **Result:** chi2/dof = 0.93 with the 25% term. With stat errors only it is **4.9**
  (Step 2c: 11.1). The multistart is very reproducible (best 10 starts within 0.93–0.94).
  - **Capping eps_B at 0.3 changes nothing** (delta chi2 = 0.2). eps_B trades off against
    log_nu_c_scale, as Nikhil warned.
  - Medians [16, 84] for the eps_B <= 1 run:
    - p = 2.27 [2.10, 2.52];
    - log eps_B = -0.88 [-1.67, -0.27];
    - log_nu_c_scale = -1.5 [-2.4, -0.5];
    - ssa_alpha_thick = 1.2 [0.5, 1.9]; the best fit is 0.1, i.e. a very broad turnover;
    - log_tau_ff = 2.1 [1.3, 2.4];
    - ff_time_index = 1.0 [0.5, 1.2]: FFA decays much more slowly than a steady wind's t^-3.
  - **Density profile matches Nikhil's figure:**
    - ~1e-5 Msun/yr-equivalent wind from ~4e14 to 5e15 cm;
    - a steep drop to ~1e-6-equivalent by ~2e16 cm;
    - flat (rho ~ 1e-21) out to ~7e16 cm, then flattening near 1e-22 by 3e17 cm.
  - The innermost (1e14 cm) and outermost (1e18 cm) nodes are unconstrained.
- **Caveats:**
  - **The chains are not converged:** autocorrelation ~800–1000 steps, so only ~10 tau.
    Treat the intervals as indicative only, like Nikhil's "short emcee run".
  - eff's best fit sits at the 0.01 prior edge, but its posterior is broad; radio doesn't
    constrain it.
- **Remaining misfits (same points Nikhil named):**
  - mm at 199–214 d (100/92/250 GHz): the model is ~0.35x the data.
  - 41 GHz at 264 d: the model is 1.6x too bright.
  - 22–33 GHz at 1369 d and 2162 d: the model is ~0.55–0.6x the data. The SEDs there are
    flatter or curved, unlike the model.
  - 3 GHz at 2155 d: the model is 1.6x too bright.
- **Prediction:** 10–40 GHz at ~3–10 mJy between ~20 and 100 d (broad band). This is
  untested; check for early cm data or limits.
- **Long chain (2026-10-15):** 64 walkers x 50k steps (stretch move), restarted from the 10k
  posterior with `--init-from`. Outputs: `diagnostics/step2d_spectral_spline_f0.25_epsbmax0_long*`.
  It took 188 min, ~100 of them a stall at 10–15k (machine likely asleep).
  - **Still not formally converged.** The tau estimate kept growing with chain length (529 at
    5k, 984 at 10k, 1800 at 20k, 3517 at 50k), so the chain is only ~14 tau_max long.
  - tau is ~2000–2800 for every parameter, not just a few unconstrained ones. The
    stretch move is simply slow in this 18-D, curved posterior.
  - **The posterior summaries are nevertheless stable:**
    - medians moved <= 0.18 sigma between the 10–30k and 30–50k halves;
    - all medians and 68% ranges agree with the 10k run to within ~0.1 (e.g. p = 2.23
      [2.08, 2.45], log eps_B = -0.90 [-1.75, -0.27], log_tau_ff = 2.08 [1.23, 2.44]).
  - DE moves (`--moves de`) were tried and are worse: 2% acceptance.
  - **Recommendation: switch to nested sampling (dynesty)** for converged posteriors. It
    also gives an evidence to compare against the two-component model.
  - `_long_rawchain.npy` (460 MB, unthinned checkpoint) was deleted 2026-10-15; the
    thinned posterior is in `_long_chain.npy`.
- **Nested sampling (2026-10-16), the reference posterior for Step 2d:**
  - Script: `csm_modeling/step2d_spectral_spline_dynesty.py`. Setup, priors and the fixed
    25% error are identical to the emcee runs; the likelihood includes its normalisation.
  - Run: nlive 1000, rslice, dlogz 0.1. It took 146.5 min and 4.7M calls, under
    `caffeinate -i` plus `pmset disablesleep`.
  - Outputs: `diagnostics/step2d_dynesty_f0.25_epsbmax0_nlive1000{.log,.json,_chain.npy,.save,_lightcurve,_seds,_density,_corner.png}`.
  - **log Z = -129.44 +/- 0.16**, Kish n_eff = 9589.
  - **Posterior agrees with the 50k emcee run** for every density node, delta_sn, nn_sn,
    p and the cooling/FFA parameters. Medians [16, 84]:
    - p = 2.22 [2.08, 2.38];
    - log eps_B = -1.13 [-2.01, -0.38];
    - log_nu_c_scale = -1.71 [-2.54, -0.91];
    - log_tau_ff = 2.33 [1.91, 2.51];
    - ff_time_index = 1.15 [0.86, 1.27].
  - **Exception:** the SSA shape parameters, which emcee had not explored. Both are
    essentially unconstrained and pile toward the sharp/steep end of their priors:
    - ssa_alpha_thick = 1.56 [0.66, 2.24];
    - log10 ssa_smoothing = 0.75 [0.03, 1.25].

    With FFA setting the low-frequency turnover, the data don't need a broadened SSA
    peak.
  - Strong degeneracies: log_tau_ff vs ff_time_index (a near-linear ridge), and log eps_B
    vs log_nu_c_scale (as Nikhil warned).
  - **Secondary mode, 1.4% of the posterior mass:** p ~ 3.3, log eps_B ~ -3.7,
    log_nu_c_scale ~ +2, delta_sn ~ 0.4. It's the same solution the 50-live-point test
    got stuck in. Negligible weight.
  - Max-likelihood sample: chi2 = 48.7 (25% err), 273 (stat), versus 41.8 / 220 from the
    optimizer. That's delta lnL ~ 3.5. Nested sampling's highest sample normally sits a
    few lnL below the true peak in 18-D; it isn't a different mode. **Quote best-fit chi2
    from the optimizer and posteriors from dynesty.**

#### Predicted CSM column vs. X-ray absorption limits (2026-10-25, preliminary)

Script: `csm_modeling/step2d_csm_column.py` (18ivc_csm env).
- Inputs: 500 draws from the dynesty posterior plus the max-L sample.
- R_sh(t): from the same redback-csm core call as the light-curve model.
- ρ(r): the same PCHIP log-log node interpolation.
- Column: N_H,eq = (X☉/m_p)∫ρ dr with X☉ = 0.70. This is the X-ray-equivalent column for
  solar metal mass fraction, whatever the H/He split.
- Outputs: `diagnostics/step2d_csm_column_{timeseries,epochs}.csv`.
- Figure: `figure_notebooks/csm_column_density_xray_limits.ipynb` →
  `figures/csm_column_density_xray_limits.{png,pdf}`.
- The X-ray limits come from `CLAUDE_xray_SOP.md`, "Intrinsic N_H upper limits".

**Gotcha: don't integrate out to log r_outer = 18.** The shock only reaches R_max =
R_sh(2668 d) = 2.76e17 cm. The log r = 18 node is prior-dominated: posterior −18.5
[−20.8, −14.9], max-L −13.5. Integrating to r_outer gave columns of 10²⁰–10²⁷ cm⁻² at
every epoch (best fit 6e26), which reflects the prior, not the data. The script reports
two columns instead:
- **N_con:** R_sh(t) → R_max, the radio-constrained part (a lower limit).
- **N_wind:** N_con plus an r⁻² wind continuation from ρ(R_max), i.e. adding
  ρ(R_max)·R_max·X☉/m_p.

| Epoch | R_sh [cm] (median) | N_wind median [16, 84] (cm⁻²) | X-ray 90% UL angr / wilm | Draws below wilm UL |
|---|---|---|---|---|
| 12.7 d | 1.5e15 | 6.7e21 [3.0e21, 1.6e22] | 2.6e21 / 3.5e21 | 23% |
| 1869 d | 2.0e17 | 4.3e19 [1.8e19, 1.4e20] | 5.1e21 / 7.4e21 | 98% |
| 2550 d | 2.6e17 | 3.4e19 [1.5e19, 1.1e20] | 4.1e21 / 6.0e21 | 98% |

(At 12.7 d, N_con ≈ N_wind: the column is set by the dense CSM just outside the shock,
N ≈ ρ(R_sh)·R_sh·X☉/m_p.)

**Interpretation:**
- **Late epochs:** the radio CSM is about 100× below the X-ray limits. They are consistent,
  but the X-ray limits are not constraining there.
- **12.7 d: mild tension.** 77% of draws exceed the wilm limit, and the median sits about
  2× above it. The likely reason is that the X-ray limit only counts gas that isn't fully
  ionized, while the model gives the total column. Dense CSM at about 1.5e15 cm at 2 weeks
  is plausibly photoionized by the shock or SN radiation. Other possibilities: asymmetric
  CSM; the inner nodes (constrained by the 4–20 d radio data and partly by FFA, whose
  log_tau_ff is a separate free parameter not tied to ρ) running high; or a 20306 continuum
  other than a power law.
- The X-ray limits could be added to the radio likelihood as a prior on the column. Only
  worthwhile if the ionization question is settled first.
- Next (user, 2026-10-25): use these N_H limits and the plasma temperatures to estimate
  the neutrino luminosity, with implementation to be discussed first. redback-csm may also
  provide its own X-ray density constraints for this figure later.

## Step 3 — Baseline X-ray-only fit: `wind_bpl_xray`, not started

Same `wind_bpl` CSM/ejecta family, X-ray wrapper.

- **Fixed:** `mexp=3`, `eexp=1.2`, `vwind=20`, `redshift=0.003793`.
- **Free (tentative — see caveat below):** `mdot`, `delta`, `nn`, `eff`, `logepsx`
  (+ possibly `n_h_host` if absorption looks relevant at the 20306 epoch, which
  `CLAUDE_xray_SOP.md` Step 4 already flags as having a large free intrinsic N_H in
  the spectral fit).
- **Sparse-data caveat (important, unresolved):** only 3 X-ray epochs exist. A
  5-parameter fit against 3 data points is badly underconstrained on its own. Two
  options to consider once Step 2 is done, not yet decided:
  1. Fix `delta`/`nn` to the posterior median from the Step 2 radio-only fit (both
     wrappers share the same ejecta-profile parameters physically, so this is a
     legitimate informative-prior transfer, not just a computational shortcut) and
     fit only `mdot`, `eff`, `logepsx` against the 3 X-ray points.
  2. Treat the X-ray-only fit explicitly as a qualitative/exploratory step (e.g. wide
     priors, report that the posterior is prior-dominated) rather than a fully
     independent constraint, and lean on the Step 5 joint fit for the real
     constraining power.
  Revisit and pick one once Step 2's results exist.
- **Error handling:** resolve the `Lum50_err` question flagged in Step 1 (combining
  statistical + distance-systematic error, or fitting with asymmetric errors) before
  running this fit.
- **Output:** Ṁ posterior from X-ray alone, to compare against Step 2's radio-only Ṁ
  (Step 4).

## Step 4 — Compare radio-only vs. X-ray-only Ṁ (sanity check), not started

Per the user's explicit "separate fits first, then combine once each behaves sensibly"
plan: before building a joint fit, check that the independent radio and X-ray Ṁ
posteriors from Steps 2–3 are at least order-of-magnitude consistent. If they disagree
substantially, investigate (wrong band-specific microphysics parameter, a bad prior, an
error-bar problem in one dataset) before combining — a joint fit built on top of two
inconsistent per-band results would just average away a real discrepancy rather than
resolve it.

## Step 5 — Joint radio+X-ray fit: `wind_bpl`, not started

Depends on Step 4 showing the two bands are broadly consistent. The physical rationale
(from the `redback-csm` README): `_radio` and `_xray` wrappers for the same base CSM
scenario share the same underlying shock solution (`rshock`, shock velocity, upstream
CSM density) — so a joint fit ties Ṁ/CSM density to *both* datasets simultaneously
through one physical model, rather than reconciling two independently-fit numbers by
eye.

- **Fixed:** same `mexp`/`eexp`/`vwind`/`redshift` as Steps 2–3.
- **Free:** the union of Steps 2–3's free parameters — `mdot`, `delta`, `nn`, `eff`
  (shared, since both bands trace the same shock/CSM), plus `logepsb`/`logepse`/`p`
  (radio-specific) and `logepsx` (X-ray-specific).
- **Implementation — not yet worked out:** `redback.fit_model` is built around a
  single `Transient`/single-band likelihood. A combined radio+X-ray likelihood needs
  either (a) a `bilby.core.likelihood.JointLikelihood`-style sum of two per-band
  Gaussian likelihoods built directly from `redback`'s internal likelihood classes
  (one on the flux-density transient calling `wind_bpl_radio`, one on the luminosity
  transient calling `wind_bpl_xray`, both taking the shared free parameters), or
  (b) checking whether a newer `redback` version has multi-band/multi-instrument
  joint-fit support built in already. **Needs investigation before this step can
  start** — not just a parameter/prior choice like Steps 2–3.
- **Priors:** seed from Steps 2–3's marginal posteriors (as a cross-check that the
  joint posterior is consistent with, not just a compromise between, the two
  single-band fits) rather than starting from the raw auto-generated priors again.

## Step 6 — CSM mass from the `wind_bpl` fit, not started

Per the user's explicit interest in CSM mass (not just Ṁ), using
`redback_csm.analysis` once Step 5 (or, as a fallback, Step 2's radio-only posterior)
gives a CSM density/Ṁ posterior:

- Translate the fitted `mdot`/`vwind` into a CSM density profile (steady wind:
  ρ(r) = Ṁ / (4π r² v_wind)) over the radius range actually probed by the shock
  during the fitted epochs.
- `csm_mass_from_density_grid` (or the direct wind-mass integral, since a steady wind's
  enclosed mass has a closed form — check whether `analysis.py` has a dedicated
  steady-wind helper or whether this needs `cumulative_csm_mass_profile` on a
  manually-built grid) for the spherical-equivalent mass.
- `sample_geometry_corrected_mass` with covering-fraction and volume-filling-factor
  priors — **no covering-fraction/filling-factor prior has been chosen yet**, this
  needs a decision (uniform on [some range], informed by any disk/torus geometry
  evidence for this system, or a conservative wide default) before running.

## Step 7 — Eruptive/shell model: `gausswind_bpl`, not started

Per the user's explicit follow-up plan, after Steps 2–6 establish the steady-wind
baseline: refit with `gausswind_bpl` (Gaussian wind-history CSM + BPL ejecta) to test
whether a discrete mass-loss episode is preferred over a smooth wind. Motivated by
existing evidence already in `CLAUDE_xray_SOP.md` (Step 5.5: HR decreases
monotonically with phase, i.e. the X-ray spectrum softens over time — not on its own
proof of an eruption, but a spectral-evolution signature worth testing against a
shell-encounter model) and any bump/plateau structure in the radio light curve.

- Same fixed `mexp`/`eexp`/`vwind`/`redshift` as the wind_bpl fits.
- New free parameters replace `mdot`: `t_peak`, `t_width`, `mdot_baseline`,
  `mdot_peak`, plus `vwind` stays fixed (it's still a wind-history model, just
  time-variable in `mdot`, not `vwind`).
- Repeat the same sequence as `wind_bpl` — radio-only, X-ray-only, consistency check,
  joint — once the `wind_bpl` baseline (Steps 2–5) is actually done; not worth
  parallelizing before the baseline model's behavior on this data is understood.
- **Model comparison:** use the nested-sampling log-evidence (`log Z`) from both fits
  (`wind_bpl` vs. `gausswind_bpl`, same dataset) to compute a formal Bayes factor —
  don't just eyeball which fits "look better," per standard nested-sampling practice
  and consistent with how `05_simulation_and_inference.py` reports `log_evidence`.

## Step 8 — CSM mass under the eruptive model, not started

Same as Step 6, but for whichever of `wind_bpl`/`gausswind_bpl` the Step 7 Bayes factor
actually favors — a shell/eruption CSM mass is a genuinely different physical quantity
(mass ejected in one discrete event) from a steady wind's Ṁ integrated over an
assumed duration, so don't report both as if they were the same "CSM mass" without
being clear which model they came from.

## Figures

Once fits produce posterior/light-curve figures worth keeping, follow
`CLAUDE_plotting.md` / the `18ivc-plotting` skill's project-wide conventions (canonical
epoch→color mapping, one-notebook-per-figure under `figure_notebooks/`, `.png`+`.pdf`
output to `figures/`) rather than the raw `matplotlib` styling in `redback-csm`'s own
example scripts — those examples are for the package's own documentation, not this
project's figure conventions.

## Open items / TODO

- Step 1 done 2026-09-15 (see above). **Step 2 is blocked** (see its section above) —
  `wind_bpl_radio` cannot statistically fit the radio light curve shape (chi2/dof ~156
  at the best point found across a very wide parameter search) regardless of `mdot`,
  `delta`, `nn`, `eff`, `logepsb`, `logepse`, `p`, with `mexp`/`eexp`/`vwind` fixed.
  Needs a user decision on how to proceed before any further fitting — candidates
  raised but not decided: (a) move to Step 7's eruptive/shell model
  (`gausswind_bpl`) now, ahead of finishing the `wind_bpl` baseline sequence, since
  the smooth-wind shape problem is already conclusively demonstrated; (b) revisit the
  2026-09-14 decision to fix `mexp`/`eexp`/`vwind` (releasing them might let the
  ejecta/wind shock timing shift enough to match the light curve, at the cost of no
  longer independently constraining just CSM properties); (c) something else (e.g.
  re-examine whether the radio dataset itself is right for this comparison, given it
  spans many telescopes/epochs). Steps 3–8 are still "not started" and are downstream
  of this decision.
- Step 3's sparse-X-ray-data handling (fix `delta`/`nn` from radio, vs. treat as
  exploratory) is an open decision, to be made once Step 2 has results.
- Step 5's joint-likelihood implementation mechanism (custom `bilby` joint likelihood
  vs. built-in `redback` support) needs investigation before that step can start.
- Step 6/8's covering-fraction and volume-filling-factor priors for
  `sample_geometry_corrected_mass` are undecided.
- No literature value found yet for `delta`/`nn` (BPL ejecta profile slopes) — these
  stay free in every fit above; flag if a source is found so they can be fixed too,
  consistent with how `mexp`/`eexp`/`vwind` were fixed.
- `CLAUDE_radio_SOP.md` and `CLAUDE_xray_SOP.md` both still describe `redback-csm` as
  "not installed" (true only for `18ivc_clean`) — worth a small correcting edit in
  both pointing here, so a future session doesn't re-derive the same stale conclusion
  (done here 2026-09-14, see this file's Environments section for the correction
  itself).
