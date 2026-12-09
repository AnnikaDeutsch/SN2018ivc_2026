# Radio (VLA/ALMA) Analysis SOP — SN 2018ivc

Standard operating procedure for the radio analysis of SN 2018ivc. This is a living
document, built up step by step as the analysis proceeds — each stage gets documented
here once it's actually been done, not in advance. Read this before picking the radio
analysis back up in a new session. Modeled on `CLAUDE_xray_SOP.md`, which documents the
parallel Chandra/X-ray workflow for this same object.

**Never run `git commit` (or `git push`) in this repo, on any file, for any reason,
even if asked to "commit" as part of a broader task.** The user always commits
directly themselves. Editing/creating/regenerating files, running analysis, and
staging (`git add`) are all fine — just never create the commit itself. If in doubt,
stop short of committing and say so rather than asking for one-time confirmation.

**Branches: the user ALWAYS manually performs every commit and every merge, on any branch** (including `git merge`, `git rebase`, `git cherry-pick`, `git pull` that merges, and `git push`). Active work happens on the `paper1` branch, not `main`. Don't switch or create branches unless the user asks.

Data lives under `data/` (not a dedicated `data/Radio/` subdirectory the way Chandra
data does — see inventory below). Host galaxy NGC 1068, z = 0.003793 (see
[[project_sn2018ivc]] memory) — same redshift/distance context as the X-ray work.

For plotting conventions specific to this project (color scheme, canonical epoch list,
marker shapes, file organization), see `CLAUDE_plotting.md` / the `18ivc-plotting`
skill — it already has a detailed, actively-maintained section on radio SED/light-curve
conventions (see "Existing plotting conventions" below for a pointer into it). Don't
duplicate that content here; this document is about data provenance and modeling code.

## Environments

- **`18ivc_clean`** (conda env): the environment used for all radio work — plotting
  notebooks, `functions.py`-based fitting scripts, and `redback`. Has `redback` 1.16.0
  installed (`pip show`/`import redback` confirmed working). `redback-csm` (the CSM
  Fortran model-extension package cloned into `redback-csm/`, see below) is **not**
  installed in this env — `import redback_csm` fails. Activate with
  `conda activate 18ivc_clean`. Same env used for X-ray notebooks — see
  [[feedback_notebook_kernel]] memory, notebooks in this repo run under `18ivc_clean`,
  not `18ivc`.
- **`18ivc_csm`** (conda env): a separate, already-configured environment where
  `redback-csm` **is** installed and working (confirmed 2026-09-14) — use this env,
  not `18ivc_clean`, for any CSM-interaction light-curve modeling. See
  `CLAUDE_modelling_SOP.md` for the full modeling plan and environment details.
- No CIAO/Sherpa-equivalent special environment is needed for radio — everything here
  is plain Python (numpy/scipy/pandas/astropy/matplotlib) plus `redback`.

## Radio data inventory

### Primary dataset: `data/radio_18ivc_data.csv`

The master flux-density table for SN 2018ivc, 63 rows, columns `phase` (days
post-explosion), `freq` (GHz), `flux` (mJy), `flux_err` (mJy), `telescope`. Built up by
hand in `SN2018ivc-data-readin.ipynb` (hardcoded arrays per epoch/source, concatenated
and written out) — that notebook is the provenance record for where each point came
from; not something to re-run casually since it's hand-transcribed literature +
proposal data, not a live query.

- **Telescopes:** VLA (41 rows), ALMA (21 rows), VLASS (1 row).
- **Phase coverage:** 4.1 to 2668.0 days post-explosion (~7.3 years).
- **Frequency coverage:** 1.52–250 GHz (L band through ALMA mm-wave). VLA rows span
  the classic bands (S/C/X/Ku/K/Ka, ~1.5–33 GHz); ALMA rows are ~92–250 GHz.
- **Data sources by epoch** (per `sed_epoch_grid.ipynb`'s `SOURCE_LABEL` mapping):
  ALMA points are from Maeda et al. 2023a,b. Per the user (2026-10-06), the
  "Poonam early ALMA" block in `SN2018ivc-data-readin.ipynb` (56, 305.2, 355, 1000.9,
  1031.9 d) and the VLA points at 263.5 d (24-41 GHz) and 789/795.9 d (6/10 GHz) are all
  from **Maeda et al. 2023b**. The 1217 d VLA points are Mutie et al. 2022 (ATel 15521).
  The **five late-time epochs (~1300, 1700, 2100, 2500, 2650
  days) are this project's own VLA monitoring campaign** (proposal 19A-219 era, W.
  Cotton) and get special marker treatment (see plotting conventions below) and are
  the epochs with actual SED model fits (see below).

### Shareable copy: `data/SN2018ivc_radio_withheader.csv` (2026-10-06)

A one-off copy of the primary CSV made for sending to an outside collaborator (the
redback-csm developer). Same 63 rows, sorted by phase then frequency, with errors rounded
to 3 significant figures. It adds a `#` comment header (units, explosion epoch
MJD 58445.0, error convention, and a note that this work's late VLA epochs are
unpublished) and a `source` column. It is not regenerated automatically: rebuild it if
`radio_18ivc_data.csv` changes.

### Comparison sample: `data/SN*_radio_data.csv`

Literature radio light curves for other stripped-envelope (mostly Type IIb/Ib) SNe,
used for comparison plots (e.g. `radio_lc_IIb_comparison_Xband.ipynb`). Same
`phase,freq,flux,flux_err,telescope` schema as the 2018ivc file. Covers: SN 1993J,
SN 2001gd, SN 2001ig, SN 2003bg, SN 2008ax, SN 2010P, SN 2011dh, SN 2011hs, SN 2013df,
SN 2016bas, SN 2016gkg — a fairly standard IIb/Ib radio comparison sample, various
telescopes (VLA/EVLA/JVLA, ATCA, MERLIN, Ryle).

### `data/vla_imgs/` — VLA imaging products

CASA-style `.image` directories (not flat FITS), organized by epoch phase and band:
`phase-1300/{C,Ku,Ka}-band/`, `phase-1700/{C,Ku,S}-band/`, `phase-2100/{C,Ku,K,S,X}-band/`,
`phase-2400/*.image` (flat, e.g. `2018ivc_S_2529d_final.image`,
`2018ivc_X_2476d_final.image`), plus `18ivc_circular_region` (a saved CASA region file,
presumably the photometry aperture used to extract the flux densities in
`radio_18ivc_data.csv`). These are the underlying VLA images the late-time flux
densities were measured from — not themselves inputs to the SED-fitting/plotting code
below, which all works from the already-extracted `radio_18ivc_data.csv` table.

## Existing plotting conventions (pointer, not duplicated here)

`CLAUDE_plotting.md` already documents, in detail, the project-wide radio plotting
conventions — read it before making or editing any radio figure:

- **Canonical epoch → viridis color mapping** (11-epoch list spanning 4–2650 days,
  radio epochs interleaved with the 3 X-ray epochs on one shared color axis).
  `sed_epoch_grid.ipynb` hardcodes each epoch's `x` position from this table via a
  `CANONICAL_X` dict — don't recompute `linspace` locally over a figure's own epoch
  subset (that's what produced the "known inconsistency" the doc describes).
- **Frequency → turbo color mapping** for light curves (`LogNorm(vmin=1, vmax=250)`,
  matching this dataset's 1.52–250 GHz range).
- **Marker shape by data source**: circle = ALMA (Maeda+2023a,b), square = VLA (Bill
  Cotton / literature), **star = "this work"** — specifically the five late canonical
  epochs (1300/1700/2100/2500/2650 days), regardless of which `telescope` value the
  row has.
- **Known, deliberate inconsistency**: `figures/vlba_proposal_sed.png/pdf`,
  `sed_all_epochs_one_plot.png`, and `sed_subplots.png` use an older 5-epoch-only
  viridis mapping and were intentionally left unregenerated when the epoch list grew
  — their colors don't match newer figures. Don't "fix" this without asking first,
  since one of those feeds an existing proposal document.
- **One notebook per figure**, saved under `figure_notebooks/`, self-contained,
  outputs both `.png` and `.pdf` to `figures/`. Several root-level notebooks
  (`all_sed_plot.ipynb`, `vlba_proposal_figures.ipynb`, etc. — see below) predate this
  convention and are not where new figures should be added.

## SED / light-curve modeling code

### `functions.py` — shared model + fitting library

The central module nearly everything else imports. Radio-relevant contents:

- **Absorption models** (frequency-domain, single epoch):
  - `F_SSA(freq, K1, K2, p, freq_scale=10)` — synchrotron self-absorption model,
    `tau = K2*(freq/freq_scale)^-((p+4)/2)`, `F = K1*(freq/freq_scale)^(5/2)*(1-exp(-tau))`
    (based on Chandra 2018 formalism).
  - `F_FFA(freq, K1, K2, alpha, freq_scale=10)` — free-free absorption model, same
    Chandra 2018-based formalism, absorption index `alpha` in place of SSA's `p`.
  - `F_SSA_time(...)` / `F_FFA_time(...)` — time-dependent generalizations of the
    above (add power-law time evolution indices `a`, `b`/`beta`, `delta`), for
    lightcurve-style (freq, time) joint fitting rather than one epoch at a time.
  - `find_peak_SSA` / `find_peak_FFA` — grid-search the peak frequency/flux of a
    single-component curve given its K1/K2/index parameters.
- **Single/multi-component SSA fitting (Nayana et al. 2022 parameterization)** — the
  formulation actually used by the current per-epoch fitting workflow (see
  `chi2_comp.py` below), parameterized directly by peak flux/frequency rather than the
  K1/K2 constants above:
  - `F_SSA_Nayana(nu, F_p, nu_p, p)`, plus `_2comp`/`_3comp` variants that sum 2 or 3
    independent `F_SSA_Nayana` components.
  - `one_comp_ls_fit` / `two_comp_ls_fit` / `three_comp_ls_fit` — `scipy.optimize.curve_fit`
    wrappers that fit 1/2/3-component SSA models to a phase-windowed slice of a radio
    data table, with support for fixing the electron index `p` per component
    (`fix_p`), returning best-fit params and (optionally) chi².
- **MCMC scaffolding**: `lnlike`/`lnprob` (emcee-style log-likelihood/log-posterior)
  built around `F_SSA_time` — present in `functions.py` but no driver script currently
  calls them; appears to be infrastructure for a not-yet-built time-dependent MCMC fit,
  not part of the active per-epoch workflow.
- **Physical parameter conversions** (from best-fit SSA peak params to physical
  quantities), eqns following Chandra 2018:
  - `B_peak_SSA(p, F_p, D, nu_p, ...)` — magnetic field at the SSA photosphere.
  - `R_peak_SSA(p, F_p, D, nu_p, ...)` — shock/emission-region radius.
  - `Mdot_peak_SSA(m_H, B, t, v_wind, ...)` — mass-loss rate from B and radius.
- `functions.set_plot_style()` — shared matplotlib rcParams setup used by every figure
  notebook (per `CLAUDE_plotting.md`).

### `chi2_comp.py` — current, active per-epoch SED fitting script

The primary tool actually used to fit the late-time SEDs. CLI script: reads a
`phase,freq,flux,flux_err` CSV, restricts to a phase window (`--phase_lower`/
`--phase_upper`), fits 1-, 2-, and 3-component `F_SSA_Nayana` models via
`functions.{one,two,three}_comp_ls_fit`, and **picks whichever component-count has χ²
closest to 1** as the best-supported model for that epoch. Supports fixing the
electron index `p` per component (`--fix_p1/2/3`). Prints best-fit peak flux/frequency/
electron-index per component plus the derived **spectral index α = (p−1)/2**, and
writes:
- `model_params/best_fit_params_<avg_phase>_days.csv` — component-by-component
  F_p/nu_p/p/alpha table for that epoch.
- (with `--plot`) `figures/best_fit_model_<avg_phase>_days.png` — data + best-fit
  curve(s) SED plot for that single epoch (not styled to the project's
  `CLAUDE_plotting.md` conventions — uses fixed `blue`/`pink` colors, not viridis).

**`sed_fit_commands.txt`** is the log of the exact `chi2_comp.py` invocations run for
the five canonical late-time epochs (1300/1700/2100/2400/2700-day phase windows,
matching the ~2500/2650-day bins in the canonical epoch table once you account for
window vs. bin-center rounding), including the specific initial-guess and fixed-index
choices used per epoch — **this file is the reproducibility record for how the current
`model_params/best_fit_params_*.csv` files were generated**, not just a scratch note.

Current `model_params/` contents (all from `chi2_comp.py`, dated Apr 29–May 21 2026):
`best_fit_params_{1300,1700,2100,2500,2650}.0_days.csv` — one file per canonical
late-time epoch, each holding the fitted component parameters (including `alpha`) for
whichever component-count `chi2_comp.py` selected as best for that epoch. **No
early-epoch (~4–1000 day) SED fits exist** — those epochs are data-points-only in
`sed_epoch_grid.ipynb` (per `CLAUDE_plotting.md`'s open-items note).

### `mass_loss_rate.py` — Ṁ from fitted SSA peak parameters

Takes the per-epoch/per-component `nu_p`/`p` values (from the `model_params/` fits
above) and derives progenitor mass-loss rate via **Weiler et al. (1986) eq. 16**,
converting SSA peak frequency to an assumed free-free optical depth at 5 GHz
(`tau_5GHz = (nu_p/5)^2.1`) and then to Ṁ. Two `tau` derivation methods implemented
(`tau_at_5GHz(..., method="ff"|"ssa")` — free-free vs. synchrotron-self-absorption
optical-depth scaling). Output: `mass_loss_rates.csv` — one row per
(phase, component), with `nu_p`, `p`, `tau_5GHz`, and `Mdot (Msun/yr)`. Currently
populated for the five canonical late-time epochs' 2nd/3rd components (the epochs
where a distinct FFA-turnover component was identified), Ṁ values order
~6×10⁻⁴–4×10⁻³ M☉/yr. `plot_mass_loss.py` presumably visualizes this table (not
inspected in depth here — flag for a closer look if mass-loss trends become relevant).

### `rvb_calc.py` / `tffa_calc.py` — standalone physical-parameter calculators

Small argparse CLI utilities built on `functions.py`, not epoch-fitting pipelines:
- `rvb_calc.py` — given an SSA peak frequency/flux (or K1/K2/p to derive them via
  `find_peak_SSA`), electron index `p`, and observation time, computes shock radius
  R, velocity v (via `model_indep_params.yml`'s adopted distance `D`), and magnetic
  field B (`R_peak_SSA`/`B_peak_SSA`).
- `tffa_calc.py` — given ejecta temperature, mass, velocity, and a target frequency,
  estimates the time for the ejecta to become optically thin to free-free absorption
  (`functions.t_ffa_optically_thin`).

Both read shared physical constants/scale factors from `model_indep_params.yml`
(distance `D`, unit-conversion scales) rather than hardcoding them — the same config
file `rvb_calc.py` depends on for `D`/scale values.

### Earlier exploratory notebooks — superseded by the `chi2_comp.py` workflow

`SN2018ivc_FFA_fitting.ipynb` and `SN2018ivc_SSA_fitting.ipynb` (both dated Feb 2026,
i.e. before `chi2_comp.py`/`functions.py`'s current fitting helpers were built):
hand-tuned, "by-eye" single/two-epoch fits with hardcoded K1/K2 guesses, notes like
"Determine peak flux and frequency" via a manual max-finding loop, and at least one
`savefig` call to an absolute path outside this repo
(`/Users/adeutsch/Desktop/UVA/.../SN2018ivc_lightcurve.pdf`). These correspond to the
`figures/sed-18ivc-fitbyeye-{1300,1700,2100,2400}.png` outputs (dated Mar 18 2026).
**Treat these as historical/exploratory, not the current fitting method** — the
active, reproducible workflow is `chi2_comp.py` + `sed_fit_commands.txt` +
`model_params/`. Don't extend these notebooks; if by-eye fitting is ever needed again,
it should go through `functions.py`'s existing fit helpers in a new notebook instead.

### `redback/` and `redback-csm/` — Bayesian transient-fitting packages (present, mostly unused so far)

Both are full git-cloned source trees (not just pip installs) living in the repo root:

- **`redback/`** — the general-purpose `redback` package (Sarin et al. 2024,
  arXiv:2308.12806) for Bayesian inference (via `bilby`) on transient light
  curves/SEDs across many event types. **Installed and importable in `18ivc_clean`**
  (`redback` 1.16.0, confirmed via `import redback`).
- **`redback-csm/`** — a companion package (Sarin & Hirai 2026, arXiv:2605.19571)
  adding Fortran-based circumstellar-medium (CSM) interaction models as plug-ins to
  redback's model library ("once installed, all CSM models are automatically
  available in redback's model library"). **Not installed in `18ivc_clean`**
  — `import redback_csm` fails there (`ModuleNotFoundError`) — **but is installed and
  working in a separate `18ivc_csm` env** (confirmed 2026-09-14, `wind_bpl_bolometric`
  present in `all_models_dict`). See `CLAUDE_modelling_SOP.md` for the CSM-modeling
  plan; use `18ivc_csm` for that work.
- **`redback_fit_example.py`** — a short example script (not yet run, no output
  files/logs from it found in the repo) showing the intended usage: load
  `data/radio_18ivc_data.csv` into a `redback.transient.Transient` (flux-density mode,
  frequency in Hz), fix `redshift=0.003793`, and run `redback.fit_model(...)` with the
  **`synchrotron_massloss`** model (confirmed present in
  `redback.model_library.all_models_dict` even without `redback-csm`) via `dynesty`
  nested sampling. This is the most promising path toward a **physically-motivated,
  uncertainty-quantified fit across all epochs simultaneously** (vs. `chi2_comp.py`'s
  per-epoch independent least-squares fits), but **has not actually been run/fit yet**
  — no corner plot, posterior, or fit-result files exist for it anywhere in the repo.

## Radio figure notebooks (`figure_notebooks/`)

- **`full_radio_lightcurve.ipynb`** (2026-08-27) — full multi-band light curve, all
  data in `radio_18ivc_data.csv`, frequency-as-color (turbo) legend by band. Outputs
  `figures/full_radio_lightcurve.png/.pdf`.
- **`late_time_lightcurve_zoom.ipynb`** (2026-08-27) — same style, zoomed to the
  late-time (this-work) epochs. Outputs `figures/late_time_lightcurve_zoom.png/.pdf`.
- **`radio_lc_IIb_comparison_Xband.ipynb`** (2026-08-27) — 3-panel comparison of
  SN 2018ivc's X-band (8–12 GHz) light curve against the IIb/Ib comparison sample
  (`data/SN*_radio_data.csv`), plus a combined single-panel version. Outputs
  `figures/radio_lc_IIb_comparison_Xband.png/.pdf`.
- **`sed_epoch_grid.ipynb`** (2026-09-01, most recently touched) — **the current
  reference SED figure**: 3×3 grid, one panel per canonical epoch (4/20/200/1300/
  1700/2100/2500/2650 days) plus an "all epochs" panel, log-log flux vs. frequency,
  colored by the canonical 11-epoch viridis mapping, marker shape by data source
  (circle=ALMA, square=literature VLA, star=this-work VLA per the five late epochs).
  **Data points only — no model curves overlaid** (the `chi2_comp.py` fits aren't
  plotted here). Reads `data/radio_18ivc_data.csv` directly (not the `model_params/`
  fit files). Outputs `figures/sed_epoch_grid.png/.pdf`. This is the notebook
  `CLAUDE_plotting.md` treats as canonical for the epoch→color mapping and hardcodes
  `CANONICAL_X` from — likely the right starting point/template for a new JWST-proposal
  SED figure that does need model curves and a spectral-index annotation.

## Other radio-relevant notebooks (repo root, pre-`figure_notebooks/` convention)

These predate the "one notebook per figure in `figure_notebooks/`" convention and are
not where new figures should be added (per `CLAUDE_plotting.md`) — listed here for
awareness, not as active workflow:

- **`SN2018ivc-data-readin.ipynb`** — builds `data/radio_18ivc_data.csv` from
  hand-transcribed per-epoch arrays (see "Primary dataset" above). Provenance record,
  not a live pipeline.
- **`vlba_proposal_figures.ipynb`** (2026-08-07) — SED + light curve for a past VLBA
  proposal, marking requested U-band coverage/phases. Outputs
  `figures/vlba_proposal_{sed,lightcurve}.png/.pdf` — these use the **old 5-epoch
  viridis mapping**, one of the "known inconsistency" figures flagged in
  `CLAUDE_plotting.md` (don't regenerate without asking, feeds an existing proposal).
- **`all_sed_plot.ipynb`** — another catch-all SED plotting notebook (large, 3.3 MB);
  outputs include `figures/sed_all_epochs_one_plot.png` and `figures/sed_subplots.png`
  — also on the old 5-epoch mapping, also flagged as deliberately un-regenerated.
- **`vla_IIb_prop.ipynb`**, **`sn_comp_18ivc.ipynb`** — data loading + comparison-sample
  plotting, likely earlier drafts of what became `radio_lc_IIb_comparison_Xband.ipynb`.
- **`earlier_epochs_comp.ipynb`** — comparison focused on the early epochs
  (~4–1000 days); not closely inspected, worth a look if early-epoch modeling starts.
- **`SNeIIb-radio-Poonam-plotting.ipynb`** — plotting using the comparison-sample data,
  likely tied to the same collaborator (Poonam Chandra) whose Chandra proposal work
  appears in the X-ray SOP.
- **`vla_imaging_parameter_calc.ipynb`** — VLA observation/imaging parameter
  calculations (sensitivity, integration time, etc.) — imaging-setup planning, not SED
  analysis.

## Investigation — why component count differs between 2100 and 2500/2650 days (2026-09-10)

Prompted by wanting to compare fitted spectral index α across the last 3 late-time
epochs (2100/2500/2650 days) for the planned JWST-proposal figure: 2100 days'
`model_params/best_fit_params_2100.0_days.csv` has 2 components, while 2500 and 2650
days each have only 1. Reproduced all three fits from `sed_fit_commands.txt` exactly
(bit-for-bit identical best-fit params to the existing CSVs — done in an isolated
scratch copy of `chi2_comp.py`/`functions.py`, not by rerunning in place, to avoid
touching `model_params/`) and inspected the chi2 values `chi2_comp.py` doesn't
normally print for the non-selected models:

| Epoch | 1-comp reduced χ² | 2-comp reduced χ² | 3-comp reduced χ² | Selected |
|---|---|---|---|---|
| 2100 days | 7.92 (bad) | **1.26** | 2.54 | 2-component |
| 2500 days | **0.99** | 1.39 | 4.12 | 1-component |
| 2650 days | **1.14** | 1.71 | 9.99 | 1-component |

**This is not a fitting artifact or bug — it's the "closest to χ²=1" selection
criterion correctly responding to a real change in SED shape.** At 2100 days, a
single SSA component fits terribly (reduced χ²=7.92): the 8 data points (3–22 GHz)
have a shape that genuinely needs two absorbed components (turnovers at
nu_p≈4.2 GHz and ≈21 GHz) to describe. By 2500 and 2650 days, a single component
already fits close to perfectly (reduced χ²≈1) — adding a second component doesn't
capture any new structure, it just overfits: in both epochs the fitted "component 2"
collapses to a near-duplicate of component 1 (same nu_p, amplitude pinned at the
`--amp_lower` floor of 1.0 mJy), which is why its χ² gets *worse*, not better, than
the 1-component fit. So the physical read is that the higher-frequency
(~9–21 GHz-turnover) absorbed component visible at 2100 days is no longer
distinguishable from the data by 2500/2650 days — consistent with, and supportive
of, the spectral-shallowing story (the SED is simplifying to a single, less
absorbed/optically-thinner component at the same time α is dropping).

**Reproducibility gotcha found along the way:** `sed_fit_commands.txt`'s commands
for the 1300/1700/2100-day epochs use a bare `--fix_p` flag, which **no longer runs
on the current `chi2_comp.py`** (`error: ambiguous option: --fix_p could match
--fix_p1, --fix_p2, --fix_p3`) — that single flag was split into per-component
`--fix_p1/2/3` in commit `38d2e5f` (2026-05-12), fixing *all* components' p when
set (there was no way to fix only some). The 1300/1700/2100 fits (`model_params/`
dated May 4–5) predate that commit; the 2500/2650 fits (dated May 21) postdate it
and already use the new `--fix_p1 --fix_p2` form. To rerun the three older commands
verbatim today, substitute `--fix_p1 --fix_p2 --fix_p3` for the bare `--fix_p` —
confirmed this reproduces the existing 2100-day CSV exactly. Consider updating
`sed_fit_commands.txt` itself to the runnable form next time it's touched, so it
stays a true reproducibility record.

## `sed_spectral_shallowing.ipynb` — JWST proposal figure (2026-09-10)

`figure_notebooks/sed_spectral_shallowing.ipynb` -> `figures/sed_spectral_shallowing.png/.pdf`.
Single-panel SED overlaying data + best-fit `chi2_comp.py` curve for the 3 most
recent epochs (2100/2500/2650 days), all on one plot in their canonical viridis
epoch colors (data star markers + darkened-shade fit curves, per
`CLAUDE_plotting.md`'s model-curve-color convention), with an inset showing fitted
α vs. phase across the same 3 epochs.

Notable build issues found and fixed (all by rendering and inspecting the actual
PNG each time, not guessed):
- **Inset background must be fully opaque (`alpha=1.0`)**, not `0.9` — at 0.9 the
  main SED curves visibly bled through the inset, corrupting it into what looked
  like a stray glyph and ghost curves.
- **Inset placement must avoid real data, not just "look empty."** An
  upper-right inset covered several real 10-24 GHz data points; an upper-left
  legend covered the one 1.52 GHz point. Checked numerically (not by eye): every
  real data point across all 3 epochs sits above y-axis-fraction ~0.78 (because
  the curves' extrapolated low/high-frequency tails stretch the log y-range far
  below the data), so the bottom ~75% of the panel is safe for both the inset
  (bottom-left) and legend (bottom-right), as long as they're kept apart in x and
  each inset/legend's own tick labels are given clearance from the main panel's
  axis labels at the panel edges.
- **`freq_range` extended to 45 GHz** (past the ~24 GHz data max) so the 2100-day
  epoch's 2-component fit fully shows its second SSA turnover (nu_p≈21 GHz)
  instead of being cut off mid-rise, which otherwise reads as a broken curve.
- Explicit x-ticks (`[2,3,5,10,20,40]`) needed — default log-axis tick locator
  only draws one major tick over this narrow (~1.5 decade) range.

The double-peaked shape of the 2100-day curve (visible in the figure) is real,
not a rendering artifact — see the "Investigation" section above: it's the
2-component fit's second, higher-frequency SSA component, which the χ² selection
found necessary at 2100 days but not at 2500/2650 days.

### Free-*p* sanity check (2026-09-10) and figure revision to 4 epochs

Prompted by the fact that every one of the 5 late-time `model_params/` fits has
`p` **fixed by hand** (3.24 for 1300/1700/2100 days; 1.8 for 2500/2650 days, per
`sed_fit_commands.txt`), not fit freely — so the "shallowing" in the original
3-epoch figure was partly an assumed input, not purely a measurement. Checked by
re-running the fits with `fix_p=None` (bounds p∈[1.5, 5.0]), same phase windows
and initial guesses as `sed_fit_commands.txt`, for 2100/2500/2650 days:

| Epoch | Best free-*p* model | reduced χ² | Free-fit α | Fixed-*p* α |
|---|---|---|---|---|
| 2100 | 1-comp | 3.98 (bad fit) | 0.35 (unreliable — bad fit) | 1.12 |
| 2100 | 2-comp | 0.31 | **both p pegged at the upper bound (5.0)** — dof=2, underconstrained, not trustworthy | 1.12 |
| 2500 | 1-comp | 0.63 (good, no pegging) | **0.57** | 0.40 |
| 2650 | 1-comp | 0.26 (good, no pegging) | **0.55** | 0.40 |

**Conclusion: the shallowing survives a free fit and is not an artifact of the
fixed-*p* choice** — 2500 and 2650 days each independently converge, via a
well-behaved single-component fit with no parameters pegged at bounds, on
α≈0.55–0.57, distinctly shallower than the early epochs. 2100 days can't be
checked the same way: a single component doesn't fit at all (confirming the
2-component finding above), and the free 2-component fit pegs both components'
`p` at the imposed upper bound with only 8 data points and 6 free parameters
(dof=2) — genuinely underconstrained, not a number to trust, though if anything
it points toward 2100 being *at least* as steep as the fixed value, not
shallower.

**Decision (user, 2026-09-10): update `sed_spectral_shallowing.ipynb` to use
the free-*p* α at 2500/2650 days (not the fixed-*p*=1.8 `model_params/`
values), keep the fixed-*p* value at 2100 days (and add 1700 days, also
fixed-*p*, per the same "one epoch further back" discussion) since neither has
a trustworthy free-fit alternative.** Implementation:
- The free-*p* fit is computed **inline in the notebook** (calling
  `functions.one_comp_ls_fit(..., fix_p=None)` directly), not pasted numbers,
  so the notebook stays self-contained/reproducible.
- Results are also saved to `model_params/best_fit_params_{2500,2650}.0_days_freep.csv`
  — a **new file per epoch, alongside** (not overwriting) the original
  fixed-*p* `best_fit_params_{2500,2650}.0_days.csv`, which remains the
  `chi2_comp.py`/`sed_fit_commands.txt` record.
- The figure now has 4 epochs (1700/2100/2500/2650 days) instead of 3. The
  1700-day epoch's data pulled the real-data flux floor down to ~3 mJy (a
  33 GHz VLA point) and ~5.9 mJy within the left half of the panel, versus
  ~6.2 mJy before adding it — the legend/inset placement logic (data-driven,
  not eyeballed, see the earlier build-issues note above) was recomputed
  against the new floor, not just carried over.
- Inset originally marked the two free-*p* epochs with a small `*` next to
  their marker plus a one-line in-panel footnote — **removed at the user's
  request 2026-09-10** (an unexplained asterisk with no footnote would be
  confusing, so both were dropped together, not just the footnote text). The
  mixed fixed-*p*/free-*p* methodology is documented here and in the notebook
  markdown/comments, but is no longer visible on the figure itself — the user
  is handling that explanation in the proposal's figure caption instead.

Updated shallowing sequence shown in the figure: α = 1.12 → 1.12 → 0.57 → 0.55
(1700 → 2100 → 2500 → 2650 days).

## `radio_sed_jwst_extrapolation.ipynb` — 2650-day SED extrapolated to NIRSpec/MIRI (2026-09-18)

`figure_notebooks/radio_sed_jwst_extrapolation.ipynb` -> `figures/radio_sed_jwst_extrapolation.png/.pdf`.
Extrapolates the free-*p* single-component 2650-day SSA fit (F_p=16.0 mJy,
ν_p=2.18 GHz, p=2.10, α=0.55±0.06; the same fit as `sed_spectral_shallowing.ipynb`) to
NIRSpec (0.6–5.3 µm) and MIRI MRS (4.9–27.9 µm) frequencies, shaded and labeled on the
plot, with a wavelength axis on top and a 68% band from 20,000 draws of the fit's
covariance (`curve_fit`, refit in the notebook and checked against
`best_fit_params_2650.0_days_freep.csv`). Predictions at band edges/centers:
`model_params/jwst_extrapolation_2650.0_days_freep.csv`.

- Predicted flux densities are ~28 µJy (0.6 µm) to ~230 µJy (27.9 µm), with 68% fit
  uncertainties of roughly −45%/+70% (the slope error is amplified over ~4.5 decades).
- The fixed-*p*=1.8 (α=0.4) fit extrapolates ~3–4x higher (e.g. 319 vs. 90 µJy at
  5 µm), so the extrapolation depends strongly on which 2650-day fit is used.
- `functions.F_SSA_Nayana` underflows to exactly 0 above ~3×10⁵ GHz (`1 - exp(-x)`
  with x < 1e-16); the notebook uses a `-expm1` version. `functions.py` is unchanged.
- Assumes an unbroken power law (no cooling break, no dust/host contribution).
- **JWST point overlaid 2026-09-21:** NIRCam F187N, 50 µJy at ~2000 days (user-supplied,
  no uncertainty given; pivot 1.874 µm, drawn as a diamond in the 2100-day epoch's
  viridis color). The free-*p* extrapolation predicts 52 µJy there (68%: 29–94 µJy),
  measured/predicted = 0.96; the fixed-*p* (α=0.4) fit predicts 216 µJy, ~4× too high.
  The rest of the ~2000-day NIRCam+MIRI photometry is not in the repo, so the full
  comparison is not done. Epoch mismatch to account for: 2650-day SED vs. ~2000-day
  JWST data.

## `radio_lc_IIL_comparison_Cband.ipynb` — SN 2018ivc vs. SNe II-L (2026-09-22)

`figure_notebooks/radio_lc_IIL_comparison_Cband.ipynb` ->
`figures/radio_lc_IIL_comparison_Cband.png/.pdf` ($L_\nu$) and `_nuLnu.png/.pdf`
($\nu L_\nu$). Compares SN 2018ivc to three SNe II-L (PTF11iqb, an intermediate
SN IIn/II-L per Kilpatrick et al. 2026; SN 1979C; SN 1980K) at C-band
(4.86–6.2 GHz, matching Kilpatrick et al. 2026's own Figure 2 band and the band
with the best simultaneous coverage across all four objects). Upper limits
excluded (crowded the plot); x-axis restricted to phase > 500 days. Colors
deliberately avoid every tab10 index used by the SN IIb comparison figures
(`radio_lc_IIb_comparison_{Sband,Xband}.ipynb`) to prevent cross-figure color
confusion, even though the samples don't overlap.

**New `sn_reference_crosswalk.xlsx` rows** (2026-09-22): SN 1986J, PTF11iqb,
SN 1980K, SN 1979C — see each row's Notes column for full sourcing; summarized
below for the two with multi-paper radio-data merges.

**`data/PTF11iqb_radio_data.csv`** (11 rows): Kilpatrick et al. 2026, ApJ, 1008,
25 (arXiv:2605.16546), Table A.1 — 7 VLA C/X-band detections + 4 VLASS 2.988 GHz
upper limits (flagged via an `upper_limit` column, same convention used for
`SN1986J_radio_data.csv`). Phase is days since discovery (2011 Jul 24) — no
explosion date is given in the source paper, so PTF11iqb's phase axis is not on
the same footing as the other three objects. Host NGC 151 (per user; not stated
in the paper). Distance 50 Mpc, EDD (Tully et al. 2009), per that paper's Table 1.

**`data/SN1979C_radio_data.csv`** (152 rows) and **`data/SN1980K_radio_data.csv`**
(128 rows) — each merged from **three literature sources**, via
`data/compile_SN1979C_radio_data.py` / `compile_SN1980K_radio_data.py`:

- SN 1979C: (a) 15 rows from user-supplied `data/Type_IIbSupernovae.numbers`
  (2001–2020, done 2026-09-18); (b) 102 rows from Weiler, Sramek, Panagia, van der
  Hulst & Salvati 1986, ApJ, 301, 790 ("Radio Supernovae"), Table 4 (1979–1984);
  (c) 35 rows from Montes, Weiler, Van Dyk, Panagia, Lacey, Sramek & Park 1999
  (arXiv:astro-ph/9911399), Table 2 (1991–1998). No overlap between the three.
  Explosion date 1979 Apr 4, agreed by (b) and (c) and consistent with (a)'s
  implied date. Distance 16.1±1.3 Mpc, Ferrarese et al. 1996 (Cepheid, M100/
  NGC 4321), as adopted (not derived) in Marcaide et al. 2009, A&A, 505, 927 —
  confirmed by reading that paper directly ("M 100, at a distance of
  16.1±1.3 Mpc (Ferrarese et al. 1996)"), matching the ~17.1 Mpc implied by (a)'s
  own unsourced luminosity column.
- SN 1980K: (a) 19 rows from Montes et al. 1998, ApJ, 506, 874
  (arXiv:astro-ph/9802296), Table 2 (done 2026-09-21) — **revises/reinterprets 12
  specific (date, band) values** originally published in (b)/(c) (8 reinterpreted
  from <3σ detections to 3σ upper limits, 4 remeasured), the rest of (a) being 7
  new 1994–1996 points; (b) 81 rows from Weiler et al. 1986, Table 5 (1980–1984);
  (c) 28 rows from Weiler, Van Dyk, Panagia & Sramek 1992, ApJ, 398, 248 ("Full
  Evolution of the 6 and 20 Centimeter Radio Emission from SN 1980K"), Table 3
  (1984–1990). Supersession is per (date, band), not per date — several dates
  have both a 20 cm and 6 cm value where only one band was revised; the other is
  kept from (b)/(c) unrevised. Distance 7 Mpc, Zsiros et al. 2024, MNRAS, 529, 155
  (arXiv:2310.03448, "Serendipitous detection of the dusty Type IIL SN 1980K with
  JWST/MIRI", "D~7 Mpc" for NGC 6946) — none of the three radio-data papers gives
  a distance.

**Transcription method for (b)/(c) in both cases:** the source PDFs are old
scans with no usable OCR text layer for the data tables (confirmed — `pdftotext`
returns garbage for these specific pages even though running prose elsewhere in
the same PDFs has a real text layer). Tables were rendered at 300 dpi
(`pdftoppm`), read directly from the page image, and cross-checked against
zoomed crops of every row before transcribing into the compile scripts — same
method used earlier for `SN1986J_radio_data.csv` (Weiler et al. 1990). Both
compile scripts use the exact wavelength→frequency conversion (c/λ) for the
"20/6/2 cm"-labeled columns (1.499/4.996/14.990 GHz) rather than a rounded
literature convention, since neither 1986-vintage paper gives a per-row
frequency — this matches the Weiler-series papers' own "6 cm ≡ 5 GHz" model
normalization. Both scripts are idempotent (pre-existing rows are hardcoded in
the script, not read back from the CSV they write), so rerunning either
reproduces the same file rather than duplicating rows.

**Effect on the figure:** before this merge, SN 1979C and SN 1980K contributed
only 4 and 3 in-band points respectively, all from late-time-only literature
compilations, with SN 1979C contributing nothing before ~9500 days — no overlap
at all with SN 2018ivc/PTF11iqb's 500–2700 day cluster. After the merge, C-band
in-band coverage is 69 points for SN 1979C (23–15202 days) and 69 for SN 1980K
(31–5855 days, 8 flagged as upper limits), densely spanning the same 500–3000
day window as SN 2018ivc/PTF11iqb — a substantially more informative comparison.

**Not done:** SN 1979C has a ~1985–1991 gap (would need Weiler et al. 1991, not
in hand) and a smaller ~1991–2001 gap before the late-time literature points
begin. SN 1988Z was set aside by the user (looks like a Type IIP/IIn, not II-L).
SNe 2000dc, 2001do, 2009hd, 2009kr, 2010jp (from Kilpatrick et al. 2026's IIL
sample) were non-detections in that paper and are not included, per user
decision — mentioned as non-detections in the paper's own text instead.

## Status review: multi-component single-epoch SSA fits, 1300-2650 d (2026-10-05)

Snapshot before finalizing the analytical SED modeling. All five
`sed_fit_commands.txt` fits were re-run from a scratch script calling
`functions.{one,two,three}_comp_ls_fit` directly (not `chi2_comp.py`, so
`model_params/` was not touched); every saved `model_params/best_fit_params_*.csv`
reproduces exactly. Model: sum of 1-3 `F_SSA_Nayana` components; selection =
reduced χ² closest to 1.

### Current fits (fixed *p*, as saved by `chi2_comp.py`)

| Epoch file | Window (d) | N | Data phases (d) | χ²_r 1/2/3-comp | Selected | Components (F_p mJy, ν_p GHz) | p (fixed) |
|---|---|---|---|---|---|---|---|
| 1300 | 1200-1400 | 9 | 1217-1369 | 4.39 / **2.25** / 3.74 | 2 | (8.14, 6.35), (2.21, 16.59) | 3.24 |
| 1700 | 1600-1800 | 7 | 1688-1758 | 6.24 / **0.94** / 0.54 | 2 | (7.62, 3.91), (2.41, 16.51) | 3.24 |
| 2100 | 2000-2200 | 8 | 2094-2162 | 7.92 / **1.26** / 2.54 | 2 | (11.35, 4.25), (5.51, 21.08) | 3.24 |
| 2500 | 2400-2600 | 9 | 2471-2561 | **0.99** / 1.39 / 4.12 | 1 | (14.02, 2.25) | 1.8 |
| 2650 | 2600-2700 | 8 | 2659-2668 | **1.14** / 1.71 / 9.99 | 1 | (12.84, 1.86) | 1.8 |

Free-*p* single-component fits also exist for 2500/2650 d
(`best_fit_params_{2500,2650}.0_days_freep.csv`: p=2.15, 2.10; α=0.57, 0.55),
used in `sed_spectral_shallowing.ipynb` and `radio_sed_jwst_extrapolation.ipynb`.
Free *p* has not been tried at 1300/1700 d; at 2100 d it is unconstrained (see
the free-*p* section above).

### Issues to resolve before these are paper-final

1. **Model selection.** "χ²_r closest to 1" has no penalty for extra
   parameters and doesn't account for small dof (2-6 here). Examples: 1300 d's
   selected fit has χ²_r=2.25 (nothing fits well); 1700 d's 3-comp
   (χ²_r=0.54) has its third component pinned at the ν_p=40 GHz bound. Replace
   with an F-test / AIC / BIC, and report χ² and dof for every model.
2. **Fixed *p* chosen by hand, and it changes between epochs.** p=3.24
   (α=1.12) for 1300-2100 d and p=1.8 (α=0.4) for 2500/2650 d. p<2 is
   physically unusual (the electron energy integral diverges), and free fits
   prefer p≈2.1 at 2500/2650 d. The p step between 2100 and 2500 d is
   partly an input, not a result.
3. **No parameter uncertainties saved.** `curve_fit` covariance is discarded
   by `chi2_comp.py`; `model_params/` has point values only (the JWST
   extrapolation notebook is the one place a covariance was propagated).
4. **Bounds depend on the order the epochs were fit.** Each component's ν_p upper bound is
   the previous epoch's ν_p (`--nu*last`, "peak never moves up"), passed by
   hand. Component identity across epochs is not tracked consistently
   (labels "Component 1/2" at 1300/1700 d vs. "Component 2/3" from 2100 d),
   and the 2650-d command's `--nu1last 3.46 --nu2last 11.49` come from an
   older 2-component 2500-d fit that is no longer the saved one.
5. **`mass_loss_rates.csv` is out of date.** Its 2500/2650-d rows use 2-comp
   p=3.24 fits (ν_p = 3.46/11.49 and 2.36/10.60 GHz) that match no current
   `model_params/` file. It also converts SSA ν_p into a free-free τ(5 GHz)
   via Weiler et al. 1986 eq. 16, which mixes SSA and FFA interpretations
   (the earlier note in this file calls these "FFA-turnover components", but
   every fitted component is SSA).
6. **ν_p and F_p are not the SED peak.** In `F_SSA_Nayana`, ν_p is where
   τ=1. The true peak is at 1.10ν_p, 1.02F_p (p=3.24); 1.37ν_p, 1.11F_p
   (p=2.1); 1.53ν_p, 1.16F_p (p=1.8). Matters for R/B/Ṁ derived from
   peak values (`rvb_calc.py`, `B_peak_SSA`/`R_peak_SSA`).
7. **Data entering the windows** (no frequency or telescope filter: `xmin`/
   `xmax` in the fit helpers are plot limits only):
   - 1300 d includes ALMA 100 and 250 GHz (1364 d) and two rows labelled
     `ALMA` at 6.3/6.5 GHz (1217 d, ~100 d before the rest). ALMA cannot
     observe at 6 GHz, so the telescope label (and possibly provenance) of
     those two rows needs checking.
   - (Fixed 2026-10-05: the two 1217-d rows are VLA, Mutie et al. 2022; 2529 → 2549 d.
     See "Data fixes" below.)
   - Windows span 70-150 d and merge separate sessions with repeated bands
     (1700 d: 6 GHz twice; 2100 d: 6 and 10 GHz twice; 2500 d: two VLA
     sessions plus VLASS at 2561 d). The SED is changing on that timescale
     (e.g. 3 GHz 16.2→17.8 mJy, 2471→2529 d).
   - The "2529 d" S/C/X session is 2025-11-15 = **2549 d** per the X-band FITS
     DATE-OBS (user: trust the header, 2026-10-02). `radio_18ivc_data.csv` not
     yet corrected; does not change which window the points fall in.
8. **`sed_fit_commands.txt` not runnable as written** for 1300/1700/2100 d
   (bare `--fix_p`; see the Investigation section above).

## Data fixes to `radio_18ivc_data.csv` (2026-10-05)

Both made in `SN2018ivc-data-readin.ipynb` (cell 1), with the CSV regenerated from
its cells 1-3 and copied to `data/`. Before editing, confirmed the notebook still
reproduces the old CSV byte-for-byte; afterwards the diff was exactly these 5 rows.
Note `data/` is gitignored: the CSV is not version-controlled, the notebook is.

- **1217 d, 6.5/6.3 GHz rows relabelled `ALMA` → `VLA`.** They are serendipitous
  VLA detections from Mutie, Williams, Beswick & Baki 2022, ATel 15521 (user,
  2026-10-05). Kept in the ALMA array block (row order unchanged), with a per-element
  telescope label and a comment. Side effect: as VLA rows they now get the 10%
  systematic in quadrature (cell 3), so errors 0.9 → 1.28 and 1.3 → 1.56 mJy.
- **2529 d → 2549 d** for the S/C/X session (2025-11-15 per the X-band FITS
  DATE-OBS; user: trust the header). VLASS row (2561 d) unchanged.

Figures built from the CSV (light curves, `sed_epoch_grid`, band comparisons,
`sed_spectral_shallowing`) have not been regenerated since these fixes.

## Epoch grouping analysis (2026-10-05)

Question: how to group sessions into SED epochs without merging points across
real evolution. Compared every same-band repeat (after the 2549-d fix), using
the CSV errors (stat + 10% systematic). Effective local power-law index
β = d ln F / d ln t.

- **Repeats inside the current windows all agree within 1σ:** 6 GHz 1720 vs 1738 d
  (−0.7σ); 6 and 10 GHz 2094 vs 2154 d (+0.5σ, +0.6σ); 3/6/10 GHz 2471-2476 vs
  2549 d (+0.6σ, +0.3σ, −0.1σ). Changes are 2-11% over 60-80 d.
- **The real evolution is between windows:** 1700 → 2150 d (K +139%, Ku +79%),
  and the low-frequency rebrightening 2155 → 2471 d (S +160%, X +75%; β up to 4-7).
- **VLASS 2561 d** is 24% (−1.6σ) below the VLA 3 GHz flux 12 d earlier.
- **Mutie 1217 d** (6.3/6.5 GHz, 8.7-9.1 mJy) is 96-150 d before the rest of the
  1300-d window and higher than the 1313-d 4.92 GHz point (6.1 mJy, −1.7σ); part
  of that may be spectral shape (optically thick side), not time.

Proposed criterion: include a session in an epoch only if
|β| Δt/t ≲ 0.05 (expected evolution less than about half the typical 10% error),
with β from the bracketing sessions. Proposed epochs (not yet adopted):

| Epoch | Sessions | Bands (GHz) | Change vs. current |
|---|---|---|---|
| ~1365 d | 1313 + 1363-1369 VLA; ALMA 1364 | 4.92, 10, 15.1, 22, 33 (+100, 250) | drop Mutie 1217 d from the fit |
| ~1715 d | 1688-1758 | 3, 6 (×2), 10, 15.1, 22, 33 | none |
| ~2156 d | 2154-2162 | 3, 4.92, 6, 10, 15.1, 22 | drop 2094 d (6, 10 GHz repeats) |
| ~2474 d | 2471-2480 | 3, 6, 10, 15.1, 22 | split from 2549 d |
| ~2549 d | 2549 | 3, 6, 10 | new, 3 points only |
| ~2664 d | 2659-2668 | 1.52-24 (8 pts) | none |

VLASS excluded from SED fits.

**Decisions (user, 2026-10-05):**
- **Adopt the six epochs above** for the SED fits.
- **The |β|Δt/t ≲ 0.05 grouping rule is standing policy:** apply it to any new
  data when assigning sessions to SED epochs.
- **2549 d is fit jointly with 2474 d** (not on its own).
- **Mutie et al. 2022 (1217 d) points: excluded from SED fitting, kept for
  light-curve fitting.** They stay in the CSV; filter them out in the SED code.
- **ALMA 100/250 GHz at 1365 d: let the model-selection test decide** whether
  they need their own component, rather than dropping them by hand.
- Component-count selection to be replaced (F-test suggested by user; method under
  discussion, see below).

## Final single-epoch SED fits: `sed_fits_final.ipynb` (2026-10-05)

`figure_notebooks/sed_fits_final.ipynb` → `figures/sed_fits_final.png/.pdf`,
`model_params/sed_final_{1365,1715,2156,2474+2549,2664}_days.csv`,
`model_params/sed_final_model_grid.csv` (every n/kernel combination: χ², dof, AICc,
BIC, best-fit p/F/ν), `model_params/sed_final_bootstrap_tests.csv`. Supersedes
`chi2_comp.py` + `best_fit_params_*` for the paper (those files are kept, untouched).
Full run ≈ 6 min (joblib, 8 cores).

**Method (user decisions 2026-10-05):** epochs per the grouping section above; Mutie
1217 d and VLASS excluded; ALMA 100/250 GHz kept at 1365 d. One *p* per epoch shared by
all components (free, [1.5, 5]). Each component SSA (Nayana form) or FFA (external
screen, τ = (ν/ν_ff)^−2.1, same *p*); all ordered kernel combinations fit. Components
ordered in ν within an epoch; no previous-epoch bound. 2474+2549 joint: per-component
F, ν at 2474 d with shared F ∝ t^a, ν ∝ t^b, b ≤ 0. 40-start least squares. Component
count by parametric-bootstrap LRT (Protassov et al. 2002), 2000 sims, minimizing over
kernel combinations in data and sims; add only if p_boot < 0.0027; candidates need
dof ≥ 1. FFA adopted only if Δχ² ≥ 4 over all-SSA (never happened). 1σ errors from
the Jacobian (log parameters).

**Results:**

| Epoch | N | Model | p | F_p (mJy) | ν_p (GHz) | χ²/dof | p_boot (1→2) |
|---|---|---|---|---|---|---|---|
| 1365 | 7 | SSA+SSA | 3.87 ± 0.22 | 7.5, 4.7 | 6.34, 20.4 | 0.42/2 | 0.0020 |
| 1715 | 7 | SSA | 2.07 ± 0.18 | 6.54 | 3.40 | 1.04/4 | 0.97 |
| 2156 | 6 | SSA | 1.77 ± 0.26 | 9.4 | 3.63 | 9.76/3 | 0.0065 |
| 2474+2549 | 8 | SSA (joint) | 2.09 ± 0.22 | 15.5 | 2.82 | 1.13/3 | 0.83 |
| 2664 | 8 | SSA | 2.10 ± 0.13 | 16.0 | 2.18 | 1.28/5 | 0.86 |

- **1715 d needs only one component** once *p* is free; the old 16.5 GHz component came
  from fixing p = 3.24.
- **1365 d:** the ALMA points are explained by the steep (p ≈ 3.9) optically thin tail
  of a second SSA component at 20 GHz. FFA kernels fit no better (FS χ² 0.48 vs SS
  0.42). A 3rd component can't be tested (dof 0).
- **2156 d is borderline:** 2nd component at 2.7σ (ΔBIC = 6.1; 1-comp fit p(χ²) = 0.02).
  **Decision (user): keep 1 component under the 3σ rule**, footnote the SSA+SSA
  alternative (p = 4.63, near the bound; ν = 4.88, 19.2 GHz; χ² 0.07/1).
- **Joint 2474+2549:** a = 2.3 ± 3.1, b = −1.7 ± 6.4: evolution unconstrained over 75 d.
- **Cross-epoch check** (allowing 1σ): every turnover continues from an earlier, higher
  one; 2156 d's 3.63 GHz is 0.3σ above 1715 d's 3.40 GHz (consistent). The 1365-d
  20 GHz component is not seen afterwards.
- `mass_loss_rates.csv` and `sed_spectral_shallowing.ipynb` still use the old fits.

### Free vs. fixed *p* comparison and restructure (2026-10-05/06)

User (2026-10-05) questioned free *p* ("not enough data to allow p to be free") and asked
to save the free-*p* results and redo with fixed *p*, then compare before choosing. Chose
"run several": variants `freep`, `p2.5`, `p3.0`, `p3.5` (fixed for every epoch) and
`pglobal` (one fitted *p* for all epochs: counts from `p3.0` → *p* minimizing total χ²
over epochs on a 1.6-4.8 grid → bootstrap at that *p* → repeat until counts are stable;
1σ from Δχ²_total = 1). Fixed-*p* errors are conditional on that *p*.

- **Restructured** after a single-notebook run of all variants hit the 2 h background
  limit and saved nothing (bootstrap workers defined in the notebook had to receive
  the full fit dictionaries for every simulation). Now: `sed_fit_core.py` (all
  model/fit/bootstrap code, workers receive only arrays), `run_sed_fits.py <variant>`
  (one variant per call, from the repo root; `p3.0` before `pglobal`; one background
  job per variant, since a fixed-*p* 2→3 test took ~34 min with 6 starts per simulated fit,
  now 3), outputs
  `model_params/sed_final_<variant>_*.csv` + `sed_final_<variant>.pkl`.
  `figure_notebooks/sed_fits_final.ipynb` now only loads the pickles: bootstrap
  tables, global-*p* profile, variant comparison (`sed_final_variant_comparison.csv`),
  2156-d kernel table, cross-epoch check, one figure per variant
  (`figures/sed_fits_final_<variant>.png/.pdf`). Runtime ≈ 200 s per 2000-sim test.
- The pre-restructure free-*p* outputs (`sed_final_<epoch>_days.csv`, no variant tag,
  and `figures/sed_fits_final.png`) are superseded by the `freep` files; the paper
  table notebook still reads the untagged names until a variant is chosen.
- Early signal (30-sim test run): with *p* fixed at 2.5-3.5, single components fit
  most epochs poorly (χ² ≈ 14-76), so fixed-*p* variants should select more components;
  FFA kernels also gain Δχ² > 4 over SSA at several epochs when *p* is fixed.

### Free vs. fixed *p*: results (2026-10-06)

All variants run on the CSV with ALMA calibration terms. Selected component counts
(1365/1715/2156/2474+2549/2664) and totals over the five epochs (N = 36; k = free
parameters, a fitted global *p* counts as 1; χ² from the adopted kernels, i.e. SSA
unless FFA wins by Δχ² ≥ 4):

| Variant | Counts | χ²_tot | k | ΔAIC | ΔBIC |
|---|---|---|---|---|---|
| freep | 2/1/1/1/1 | 13.6 | 19 | 0 | 0 |
| p2.5 | 1/1/2/1/1 | 72.2 | 14 | 48.6 | 40.7 |
| p3.0 | 1/2/2/1/2 | 37.7 | 18 | 22.0 | 20.5 |
| p3.5 | 2/2/2/2/2 | 15.7 | 22 | 8.1 | 12.9 |
| pglobal_from_p3.0 (p = 3.09 ± 0.11) | 1/2/2/1/2 | 39.0 | 19 | 25.4 | 25.4 |
| pglobal_from_p3.5 (p = 3.70 ± 0.20) | 2/2/2/2/2 | 16.0 | 23 | 10.4 | 16.8 |

- **Global-*p* iteration has more than one fixed point.** Started from p3.0's counts it
  converged at p = 3.09 (1365 d and 2474+2549 d poorly fit, χ² 19.6/5 and 12.3/4);
  started from p3.5's counts it converged at p = 3.70 with every epoch well fit and every
  1→2 test at the p_boot floor (0.0005). Profile totals: 33.1 vs 8.5 (min over kernels).
  Use `pglobal_from_p3.5` as the global-*p* result; `run_sed_fits.py pglobal --start`.
- **2156 d has two components whenever *p* is fixed** (2.5-3.7, p_boot ≤ 0.0025). Only free
  *p* makes it one component, by flattening that single component to p = 1.77. FFA vs SSA
  makes no difference there (FFA never wins by Δχ² ≥ 4 at the selected n).
- **Two consistent pictures, not distinguishable by these data alone:** (a) free *p*, *p*
  falling 3.9 → 2.1 → 1.8 → 2.1 → 2.1 with one component after 1365 d (preferred by
  ΔAIC ≈ 8-10, ΔBIC ≈ 13-17, but 2156 d is a poor fit, χ² 9.8/3); (b) constant p ≈ 3.7
  with two components at every epoch: a low one at 6.2 → 4.1 → 4.6 → 3.6 → 2.5 GHz and a
  high one at 19 → 18 → 20 → 13 → 12 GHz (each step down or within 1σ except the low
  component's 4.1 → 4.6 GHz, 1.1σ up). (b) matches the 1365-d ALMA slope (free p = 3.9
  there) and the 200-d evolution test (p ≈ 3.6-3.8). The late epochs only reach 24 GHz, so
  "one shallow component" and "two steep components" fit them almost equally well.
- Recommended arbiter: the joint frequency-time fit, which can test constant vs. evolving
  *p* with time continuity built in. Variant not yet chosen for the paper table.

### Feasibility: 200 d → 1365 d (2026-10-05)

User question: the ~200 d data look 2-component already; can that SED evolve into the
1365-d one? Script `sed_evolution_200_to_1365.py` (repo root): all data 190-1370 d
(N = 23, including the Mutie 1217-d points since this is a light-curve-style fit),
2 components (SSA/FFA), F_p ∝ t^a and ν_p ∝ t^b per component (b ≤ 0), t_ref = 600 d.

- **Data:** at 263.5 d the VLA spectrum falls steeply from 24 to 41 GHz (α ≈ 1.5) but
  the ALMA ~100 GHz flux (0.26-0.34 mJy, 199-355 d) is above the 41-GHz value, and
  100 → 250 GHz falls again (α ≈ 1.1 at 199 d): two components, the upper one peaking
  ~40-100 GHz.
- **Simple power-law evolution does not fit:** best χ²/dof = 83/14 (shared *p*, ALMA errors
  as in the CSV); 71/14 and 55/14 with 5% and 10% ALMA calibration terms; 42/13 with
  separate *p* per component (and that fit pegs the lower component at p = 5). Worst
  residuals: 263.5-d 24/41 GHz, 198.6-d 100 GHz, 789/796-d 6/10 GHz.
- **The upper component evolves consistently:** ν_p ≈ 80 GHz at 263 d → ≈ 25 GHz at
  1365 d (b ≈ −0.65 to −0.75), flux rising (a ≈ 1.3-1.5): plausibly the 1365-d ~20 GHz
  component.
- **The lower component cannot be traced back:** b pegs at 0 in every variant (its
  turnover wants to stay at ~6-7 GHz or rise), i.e. it is not a smoothly evolving
  continuation of anything in the 200-d data. Suggests emission that turns on between
  ~263 and ~789 d (the rebrightening), which the joint frequency-time fit should model
  with a turn-on time.
- **ALMA errors had no calibration term** (some < 1%, e.g. 1.072 ± 0.0081 mJy at 1032 d),
  unlike VLA (+10%). **Fixed 2026-10-06 (user decision):** `SN2018ivc-data-readin.ipynb`
  cell 3 now adds 5% (Band 3, 84-116 GHz) and 10% (Bands 6/7, 211-373 GHz) in quadrature
  to ALMA rows; CSV regenerated, diff = errors of the 19 ALMA rows only (e.g. 1032 d
  99.3 GHz: 0.0081 → 0.054 mJy; 1364 d 100/250 GHz: 0.093/0.067 → 0.105/0.073 mJy).
  The χ² values quoted above for this test used the pre-fix errors (the 5%/10% runs
  approximate the fix). All `run_sed_fits.py` variants were restarted after the fix so
  every variant uses the same data (the 1365-d epoch includes ALMA).

## Paper table: `paper_tables.ipynb` (2026-10-05)

`figure_notebooks/paper_tables.ipynb` → `tables/radio_sed_fits.{csv,tex}` and
`tables/xray_spectral_fits.{csv,tex}` (AASTeX `deluxetable*`, 1σ errors, footnotes
generated from the saved numbers). Reads saved outputs only; rerun it after
`sed_fits_final.ipynb` or the X-ray scripts change. X-ray side documented in
`CLAUDE_xray_SOP.md` ("Paper table").

## Single-epoch table adopted: global p = 3.70 (2026-10-06)

User decision: the single-epoch result kept alongside the joint fit is `pglobal_from_p3.5`
(two SSA components per epoch, p = 3.70 +0.20/−0.19 shared by all epochs). Table:
`tables/radio_sed_fits_single_epoch.{csv,tex}` via `figure_notebooks/paper_tables.ipynb`
(the earlier free-*p* `tables/radio_sed_fits.*` were removed). Five-panel figure:
`figures/sed_fits_final_pglobal_from_p3.5.png/.pdf`. Every 1→2 test p_boot < 0.001;
2→3: 1365 d 0.95, 1715 d 0.10, 2664 d 0.12 (untestable at 2156 d and 2474+2549 d).

## Joint frequency-time fit: prototype (2026-10-06)

User proposal (2026-10-05): fit all data in frequency and time with a fixed set of ~3-4
components, each always present (detectable or not), with every ν_p moving only down;
a component appearing at higher ν is a new component.

Prototype `joint_fit_prototype.py` (repo root): all data ≥ 190 d, VLASS excluded,
N = 54. K SSA components sharing one *p*; each has F_p, ν_p at 1000 d with F_p ∝ t^a,
ν_p ∝ t^b (b ≤ 0) and a smooth turn-on 1/(1 + (t_on/t)^8). 5K + 1 parameters,
multi-start `least_squares` (200-800 starts, joblib).

| K | χ²/dof | AIC | BIC | p |
|---|---|---|---|---|
| 2 | 214.9/43 | 236.9 | 258.8 | 2.69 |
| 3 | 97.1/38 | 129.1 | 160.9 | 3.64 |
| 4 | 59.6/33 | 101.6 | 143.3 | 3.70 |
| 5 | 37.1/28 | 89.1 | 140.8 | 3.74 |

- **p ≈ 3.6-3.7 for every K ≥ 3**, independently matching the single-epoch global p = 3.70.
- **A high-frequency component present from the start** is found at K = 3 and 4: ν_p ≈ 29 GHz
  at 1000 d with ν_p ∝ t^−0.71 (≈ 75 GHz at 263 d, 24 GHz at 1365 d, 14 GHz at 2664 d),
  F_p ∝ t^1.25. Same component the 200 → 1365 d test traced.
- **K = 4 best:** plus a component turning on at ~980 d with ν_p pinned at ~7.7 GHz (b at the 0
  bound) and fading as t^−3.8; one turning on at ~2370 d (≈ 3.9 GHz at 2474 d, ν_p ∝ t^−0.70;
  the late low-frequency rebrightening); and a ~0.4 GHz component below the band.
- **Not reliable yet: the χ² surface is very multimodal.** The K = 5 best has one
  near-zero component, i.e. it is effectively a 4-component solution with χ² = 37.1, far
  below the 59.6 the K = 4 search found with 800 starts; re-seeding K = 4 from it wandered
  to χ² = 124. Only 31/800 (K = 4) and 8/800 (K = 5) starts land within Δχ² = 1 of the
  best. Several parameters sit at bounds (b = 0, t_on at the 50-d floor). The bootstrap
  component test is not feasible on top of this.
- Next-step options (awaiting user decision): a global sampler (dynesty nested sampling,
  already in the redback/bilby stack: posteriors + Bayesian evidence for K); a more
  physical per-component time profile (rise to a peak then decay, as a shock crossing a
  shell) instead of power law + sharp turn-on; fixing p = 3.70; seeding from the
  single-epoch tracks. Early data (4-56 d ALMA) not yet included.

## Joint frequency-time fit: nested sampling, first round (2026-10-06/08)

User decisions (2026-10-06): dynesty nested sampling with Bayesian evidence for K; each
component's peak flux rises then decays (smoothly broken power law, S = 2) with
ν_p ∝ (t/t_pk)^b, b ≤ 0; test constant vs evolving *p* (p = p0 (t/1000 d)^c).

**Code:** `joint_fit_core.py` (model, ordered-t_pk priors, likelihood),
`run_joint_fit.py K PMODE` (dynesty, default rslice sampling, 2000 live points, dlogz 0.5,
checkpoints; outputs `model_params/joint_fit/K<K>_<PMODE>_{results.pkl,summary.json}`),
`polish_joint_fit.py` (least-squares refinement of the top-50 samples → true best fit,
`*_polished.json`; the sampler's max-L sample sits ~ndim/2 above the minimum),
`figure_notebooks/joint_fit_results.ipynb` (evidence table `evidence_table.csv`, light
curves, component tracks, SED snapshots, p(t); figures `figures/joint_fit_*`).
Data: N = 54 (≥ 190 d, no VLASS). Runtime 4-32 min per run. The default rwalk sampler
(1000 live) under-explored K ≥ 4 (K = 5 max-L χ² worse than K = 4); archived in
`model_params/joint_fit/rwalk_nlive1000/`. rslice vs rwalk ln Z differed by ~2 at K = 4-5
(quoted errors ~0.3), so treat ΔlnZ < ~3 as unresolved.

| K | ln Z const | ln Z evol | χ²_min/dof const | χ²_min/dof evol | BIC const | BIC evol |
|---|---|---|---|---|---|---|
| 2 | −154.0 | −109.4 | 203.3/41 | 98.8/40 | 255.1 | 154.6 |
| 3 | −121.0 | −101.8 | 85.5/35 | 62.6/34 | 161.3 | **142.4** |
| 4 | −106.8 | −105.1 | 60.1/29 | 48.0/28 | 159.8 | 151.7 |
| 5 | −103.1 | −97.5 | 27.5/23 | 29.5/22 | 151.2 | 157.1 |
| 6 | −98.6 | **−88.5** | 19.4/17 | 14.8/16 | 167.0 | 166.4 |
| 7 | −92.3 | | 7.8/11 | | 179.4 | |

**Findings:**
- **The evidence never turns over** (still rising at K = 6-7). Component peak times are
  not stable between K and many sit in data gaps (355-789 d, 1032-1217 d); the best-evidence
  model (K6_evol) swings by orders of magnitude between sessions (e.g. a ~30 mJy 6-10 GHz
  spike near 950 d with no data there) and its posterior bands span decades. With ~9
  distinct observing times, a free rise/decay per component lets each component fit a few
  sessions on its own: the model is too flexible for the sampling. **Not usable as is.**
- **BIC (from the polished minima) is minimized at K = 3 with evolving *p*** (142.4; next
  best 151).
- **Evolving *p* is preferred at every K** (ΔlnZ +45, +19, +1.7, +5.6, +10 for K = 2-6), with
  **c ≈ −0.3 to −0.5 in every run** and p0 ≈ 3.1-3.7 at 1000 d: p falls from ≳ 4-5 at ~300 d
  to ≈ 2.1-2.6 at 2664 d, matching the free-*p* single-epoch sequence (3.9 → 2.1). This is the
  one robust result of this round.
- Options for the next round (user to choose): narrower, physically typical priors on the
  rise/decay indices (stops gap-filling transients) and rerun K = 2-5; a physically tied
  model per component (Chevalier self-similar: F_p, ν_p from R ∝ t^m and CSM index s); or
  treat the redback-csm spline-CSM fit (`CLAUDE_modelling_SOP.md`, Step 2c) as the physical
  joint model and keep this one descriptive at K = 3 evolving *p*.

## Spectral-index convention and α-based refit (2026-12-08)

**User decision: work in the optically thin spectral index α throughout, not p.** Convention
F_ν ∝ ν^(−α). The α–p relation depends on cooling: α = (p − 1)/2 below the cooling break,
α = p/2 above it. The paper must state which relation is used wherever p appears.

**Code (item 1 of the Paper I SED plan, done):** `sed_fit_core.py` and `run_sed_fits.py`
now fit α directly. Fit vector `[alpha, log F..., log nu_1, dlog nu...]`; `fixa` replaces
`fixp`; `A_BOUNDS = (0.25, 2.0)` and `A_GRID` (0.30–1.90, step 0.025) are the old p bounds and
grid mapped with the uncooled relation. Kernels:
- SSA (Nayana et al. 2022 form): F = 1.582 F_p x^(5/2) [1 − exp(−x^−(α+5/2))], x = ν/ν_p. The
  τ exponent −(α + 5/2) is the uncooled −(p + 4)/2, so the shape near the peak assumes no cooling.
- FFA (homogeneous external screen, Weiler et al. 1986/2002 single-epoch form):
  F = F_ff x^(−α) exp(−x^−2.1), x = ν/ν_ff. F_ff is the unabsorbed flux at ν_ff (the observed
  flux there is F_ff/e); the FFA peak is at x = (2.1/α)^(1/2.1).

Variants: `freea` (α free per epoch), `aX.XX` (α fixed), `aglobal --start <variant>`. Param
CSVs give `alpha`, `alpha_err`, `alpha_fixed`, `p_uncooled` = 2α + 1, `p_cooled` = 2α,
`p_err` = 2σ_α. The model grid CSV has an `alpha` column.

**Verified:** refitting every epoch × kernel combination in α reproduces the saved `freep` grid
exactly (max |Δχ²| = 4e−10, max |α − (p − 1)/2| = 1e−6; identical starting points by
construction). `core.load_variant` converts the pre-2026-12-08 p-based pickles (`freep`,
`pX.Y`, `pglobal_*`) to α on load (θ₀ → (p − 1)/2, Jacobian column ×2, `fixa` = (fixp − 1)/2);
recomputed χ² match the stored values. Their CSVs are unchanged (still p columns).

**Not yet updated:** `figure_notebooks/sed_fits_final.ipynb` (reads `res["fixp"]` and labels
`unpack()`'s first value as p) and `paper_tables.ipynb` (reads the p-based CSVs). Both are
superseded by the Paper I hypothesis-comparison notebook (`CLAUDE_to-do.md`); don't rerun
them without updating.

Note from the freep grid (unchanged): several 2- and 3-component fits at 2156 and 2664 d run α
to the 2.0 upper bound (old p = 5); those are not the selected models.

## Independent vs. tied α: fits (2026-12-08)

Paper I plan item 2. `run_sed_fits.py freea`, `a1.44`, `a1.32`, `a1.55` (2000 bootstrap sims
each). Launcher and logs: `model_params/logs/run_alpha_variants.sh`, `model_params/logs/*.log`;
runtimes 16 / 34 / 55 / 53 min (run two at a time). Tied value from the 1365 d free fit:
α = 1.4386 ± 0.1141, so ±1σ = 1.32 / 1.55.

**`freea` reproduces `freep`** (same selection, α, χ²; bootstrap p agrees to MC noise, e.g.
2664 d 0.856 vs 0.850).

| Epoch | H_ind (freea): n, kernels, α, χ²/dof, BIC | H_tied (a1.44): n, kernels, χ²/dof, BIC | ΔBIC (tied − ind) |
|---|---|---|---|
| 1365 | 2 SS, 1.44 ± 0.11, 0.39/2 | (the reference epoch) | — |
| 1715 | 1 S, 0.54 ± 0.09, 1.04/4, 6.9 | 2 SS, 5.32/3, 13.1 | +6.2 |
| 2156 | 1 S, 0.38 ± 0.13, 9.76/3, 15.1 | 2 SS, 0.58/2, 7.8 | **−7.4** |
| 2474+2549 | 1 S, 0.55 ± 0.11, 1.13/3, 11.5 | 2 SS, 3.28/2, 15.8 | +4.2 |
| 2664 | 1 S, 0.55 ± 0.06, 1.28/5, 7.5 | 2 **FF**, 4.07/4, 12.4 | +4.9 |
| **Total (1715–2664)** | χ² 13.21, k 14, **BIC 41.1** | χ² 13.25, k 18, **BIC 49.0** | **+7.9** |

- **Independent α preferred overall, ΔBIC = 7.9** ("strong" on the Kass & Raftery scale).
  Robust to the tied value: ΔBIC = 8.8 (a1.32; 8.85) and 11.0 (a1.55).
- **The total χ² is the same** (13.2 vs 13.3). Tied α fits the late epochs just as well, but
  only by adding a second component at every epoch (all 1→2 p_boot = 0.0005), i.e. 4 extra
  parameters. The preference comes from the parameter penalty, not from fit quality.
- **Per epoch:** independent wins at 1715, 2474+2549, 2664 d (ΔBIC 4–7); **tied wins at
  2156 d** (ΔBIC −7.4), the epoch whose one-component fit is poor (χ² 9.8/3). Same pattern for
  a1.32 and a1.55.
- **2→3 never selected** under tied α (lowest p_boot 0.036, a1.55 at 2664 d).
- **FFA:** under free α never adopted (max gain 0.45). Under tied α, 2664 d adopts FF at
  a1.44 (Δχ² = 4.56) and a1.55 (5.51), not at a1.32 (3.56): marginal, right at the threshold.
  FF is the best combination at 1715 and 2474+2549 d too (gains 1.2–2.8, below 4).
- Tied-α late SEDs: a low component at 4.1 → 4.6 → 3.7 → 2.2 GHz and a high one at 18 → 20
  → 13 → 10 GHz (a1.44).

## Per-epoch χ²(α) scan (2026-12-09)

Paper I plan item 3. `python run_sed_fits.py ascan` (71 s) → `model_params/sed_final_alpha_scan.csv`,
long form: one row per (epoch, n, kernel combination, α) with χ², dof, ν_p, F_p. α grid
`core.A_GRID` (0.30–1.90, step 0.025); n = 1–3 wherever dof ≥ 1 at fixed α (n = 3 only at
1365, 1715, 2664 d). Code: `core.alpha_scan` / `alpha_scan_job`: continuation sweep up (15 random
starts + previous point as seed) then down (seeded only), keeping the lower χ². Take the min
over kernel combinations for the Figure 1 curves.

**Validated:** for every epoch and n, the scan minimum equals the free-α fit to within the
grid step (largest gap 0.035, 1365 d n = 1; 2156 d n = 2 free α is at the 2.0 bound, beyond the
grid). The only concave kinks (1365 n = 1, 2664 n = 1) are where the best kernel switches
between S and F, which is expected from taking the min over combinations.

Δχ² at α = 1.45 (grid point nearest 1.44) relative to each curve's own minimum:

| Epoch | n = 1: min at α, Δχ²(1.45) | n = 2: min at α, Δχ²(1.45), Δχ² ≤ 1 range |
|---|---|---|
| 1715 | 0.58, **45.7** | 0.60, 2.2, 0.48–1.15 |
| 2156 | 0.38, **32.2** | 1.63, 0.1, 1.13–1.90 |
| 2474+2549 | 0.60, **38.7** | 0.73, 1.1, 0.48–1.38 |
| 2664 | 0.60, **93.8** | 0.80, 3.7, 0.55–1.13 |

- With **one component**, the 1365 d α is excluded at every later epoch (Δχ² 32–94).
- With **two components**, α = 1.45 is allowed or only mildly disfavoured (Δχ² 0.1–3.7), and
  the α constraint becomes broad. So the late data can accommodate the steep 1365 d slope only
  by adding a second component; whether that component is needed is what the BIC comparison
  above decides (independent preferred, ΔBIC = 7.9).

## Figure notebook: `sed_alpha_independent_vs_tied.ipynb` (2026-12-09)

Paper I plan item 4. `figure_notebooks/sed_alpha_independent_vs_tied.ipynb` reads only saved
outputs (variant pickles/CSVs and `sed_final_alpha_scan.csv`); rerun it after any
`run_sed_fits.py` change. Generated by a script, but edit the notebook directly from now on.
- **Fig. 1** `figures/sed_alpha_chi2_scan.{png,pdf}`: Δχ²(α) per epoch (1365 + 4 later),
  n = 1 solid / n = 2 dashed, min over kernels, zero = epoch's lowest χ² over n ≤ 2; 1365 d
  α ± 1σ band; Δχ² = 1/4/9 lines; bottom tick = adopted independent α.
- **Fig. 2** `figures/sed_alpha_ind_vs_tied.{png,pdf}`: 2×3 grid, SED + residual panel per
  epoch; independent solid, tied dashed, components dotted (tied model; 1365 d model there);
  2549 d session points open; legend in the 6th panel.
- **Fig. 3** `figures/sed_alpha_vs_time.{png,pdf}`: independent α vs t, 1365 d band, right
  axis uncooled p = 2α + 1.
- **Tables** (`tables/`): `sed_alpha_comparison.{csv,tex}` (Table 1: both hypotheses per epoch,
  totals, ±1σ sensitivity and FFA notes), `sed_alpha_components.{csv,tex}` (component F_p, ν_p
  with errors, both hypotheses; errors from the dex errors), `sed_alpha_to_p.{csv,tex}`
  (Table 2: α → p uncooled/cooled). The .tex files are simple drafts; the final layout will
  follow the paper text.
- Style: `set_plot_style()` plus a local `mathtext.fontset = "stix"`, because
  `set_plot_style` leaves maths in DejaVu Sans (true in every existing figure).
- Data markers: VLA star, ALMA circle (as in `sed_fits_final.ipynb`).

## Open items / not yet done

- No SED model fits exist for the three early epochs (4/20/200 days) or any epoch
  beyond ~2650 days.
- `redback`/`synchrotron_massloss` Bayesian fit (`redback_fit_example.py`) has never
  actually been run — no posterior/corner-plot output exists yet. Could supersede the
  per-epoch `chi2_comp.py` approach with a single global fit, but that's a larger
  undertaking than the current per-epoch method.
- `redback-csm` is installed and working in the `18ivc_csm` env (not `18ivc_clean`,
  where it's still absent) — see `CLAUDE_modelling_SOP.md` for the CSM light-curve
  modeling plan, which is underway as of 2026-09-14.
- No figure currently overlays `chi2_comp.py`'s fitted SED curves on the
  `sed_epoch_grid.ipynb`-style multi-epoch panel layout, and no figure computes or
  displays how the fitted spectral index changes across epochs — this is the gap the
  planned JWST-proposal spectral-shallowing figure will need to fill.
