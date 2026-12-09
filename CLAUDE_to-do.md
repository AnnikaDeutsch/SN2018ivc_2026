# SN 2018ivc — To-do list

The project to-do list. **When an item is finished, don't delete it: move it to
"Completed" below, with the date.** Details live in the SOPs (`CLAUDE_radio_SOP.md`,
`CLAUDE_xray_SOP.md`, `CLAUDE_modelling_SOP.md`, `CLAUDE_neutrino_SOP.md`,
`CLAUDE_plotting.md`). This file only tracks what's left.

**Never run `git commit` (or `git push`) in this repo.** **Branches: the user ALWAYS
manually performs every commit and every merge, on any branch** (including `git merge`,
`git rebase`, `git cherry-pick`, `git pull` that merges, and `git push`). Active work
happens on the `paper1` branch (created 2026-12-08), not `main`. Don't switch or create
branches unless the user asks.

## Paper I scope (user, 2026-12-08)

Paper I is radio + X-ray only:
1. The radio data with **manual, epoch-by-epoch SSA fits**, showing that they don't
   really explain the emission.
2. The X-ray spectral modeling.
3. **ρ and Ṁ derived from the radio and from the X-ray, and compared.**
4. **SN 2018ivc on a Chevalier diagram**, showing where it lands and how it moves with
   time.
5. A statement that everything else (CSM modeling, neutrinos, joint SED fit) is left to
   a subsequent paper.

Anything outside this scope goes under "Deferred to Paper II".

---

## To do — Paper I

### Housekeeping
- (nothing open)

### Radio: epoch-by-epoch SSA fits
- [ ] **Independent vs. tied-α test (user plan, 2026-12-08).** Work in α (F_ν ∝ ν^−α), never
  p; state the α–p relation (uncooled α = (p−1)/2, cooled α = p/2). FFA kernels stay in; if
  never preferred, say so, with the caveat that the data can't really distinguish SSA from
  FFA. Hypotheses, each epoch fit on its own with bootstrap component counts:
  H_ind = α free per epoch; H_tied = α fixed at the 1365 d value (1.44 ± 0.11) at later
  epochs. Replaces the global p = 3.70 table for Paper I.
  - [ ] Review the figures and tables (`figure_notebooks/sed_alpha_independent_vs_tied.ipynb`).
- [ ] Check whether any earlier cm data exist. This is from the email list, and you
  expect there isn't any. The Step 2d model predicts 10–40 GHz at ~3–10 mJy between
  ~20 and 100 d, so any data or limits there would matter.
- [ ] Decide whether the early epochs (4 / 20 / 200 d) get SSA fits in Paper I. None
  exist yet, though the raw points are plotted in `sed_epoch_grid.ipynb`. Also check
  whether any data exist beyond ~2650 d.
- [ ] Build the "SSA doesn't really explain the emission" case: one figure or table plus
  text. Evidence already in hand:
  - the adopted fits need two components at every epoch and a steep p = 3.70;
  - free p gives a different picture (p falling 3.9 → 2.1, one component after 1365 d),
    and the data can't tell the two apart;
  - 2156 d fits poorly with one component (χ² 9.8/3);
  - the 200 d → 1365 d power-law evolution fails (χ²/dof ≈ 55–83/14), and the lower
    component can't be traced back, i.e. it turns on between ~263 and ~789 d.
- [ ] Correct ν_p and F_p to the true SED peak before deriving R, B and Ṁ. In
  `F_SSA_Nayana`, ν_p is the τ = 1 point (at p = 3.24 the true peak is at 1.10 ν_p,
  1.02 F_p; recompute for p = 3.70).
  This affects `rvb_calc.py` and `B_peak_SSA`/`R_peak_SSA`.
- [ ] Derive R, B, v_sh, ρ and Ṁ per epoch from the adopted fits (`pglobal_from_p3.5`),
  with uncertainties.
- [ ] Regenerate `mass_loss_rates.csv`. It still uses the old 2-component p = 3.24
  fits, and it mixes SSA and FFA by converting SSA ν_p into a free-free τ(5 GHz) with
  Weiler et al. 1986 eq. 16. Fix or drop that conversion.
- [ ] `sed_spectral_shallowing.ipynb` still uses the old fits. Update it if it goes in
  Paper I; otherwise leave it as a proposal figure.
- [ ] Cleanup: `sed_fit_commands.txt` isn't runnable as written for 1300/1700/2100 d,
  and `run_sed_fits.py` supersedes it. Mark it obsolete.
- [ ] Figures that still use the old 5-epoch viridis colours (`vlba_proposal_sed`,
  `sed_all_epochs_one_plot`, `sed_subplots`): regenerate only if any go in Paper I.

### X-ray
- [ ] Pick one paper table: the notebook-generated `tables/xray_spectral_fits.tex` or
  the hand-kept `tables/xray_spec_bestfits.tex`.
- [ ] Fix the guessed `\citet{Bostroem2020}` key to match the bib.
- [ ] The per-model comparison figures (`xray_spectra_{apec,powerlaw,bremss,bremss_powerlaw}_fit`,
  `xray_spectra_31211_31996_gauss_fit`) still show the Sherpa Step 4 fits. Regenerate
  them from PyXspec, or leave them out of the paper.
- [ ] Text and captions still to write:
  - the pegged 12.7 d thermal fits (the "kT at model max" label was removed from the HR
    figure);
  - the ~2σ significance of the 2.96 keV line (footnote);
  - 20306 is still a poor fit (rstat 2.4);
  - at 12.7 d the APEC fit needs N_H,int = 2.3e22, which conflicts with the adopted
    power law's N_H,int < 0.26e22;
  - the 8–10 keV part of the flux is model extrapolation.
- [ ] **Derive ρ and Ṁ from the X-ray luminosity** (thermal emission measure, e.g.
  L_x ∝ Ṁ²/(v_w² v_sh t)), using the measured kT where it's constrained. Not started.

### Radio vs. X-ray, and the Chevalier diagram
- [ ] Compare the radio and X-ray ρ/Ṁ at each epoch, and as a function of radius.
- [ ] **Chevalier diagram:** L_ν,peak vs. t_peak × ν_peak, with SN 2018ivc's track
  through time and a comparison sample (check `comparison_data/` and
  `data/SN*_radio_data.csv`). Not started.

### Writing
- [ ] Draft Paper I, including the paragraph saying that the CSM modeling, neutrinos and
  joint SED fit will be presented in a subsequent paper.

---

## Deferred to Paper II

### redback-csm modeling (all of it; `CLAUDE_modelling_SOP.md`)
- [ ] Nikhil's two-component model: steady wind + dense equatorial structure. Email
  Nikhil to ask how to implement it. Compare its evidence with Step 2d (log Z = −129.44).
- [ ] Step 2d follow-ups: a free error term instead of the fixed 25%; the remaining
  misfits (199–214 d mm, 264 d 41 GHz, 1369/2162 d 22–33 GHz, 2155 d 3 GHz).
- [ ] The 12.7 d tension: the predicted CSM column is ~2× the X-ray N_H limit. Settle the
  ionization question, then consider using the X-ray limits as a prior on the column.
  Also, redback-csm may give its own X-ray density constraints for the column figure.
- [ ] Free-free absorption options (on hold since 2026-10-06).
- [ ] Step 3: X-ray-only fit; decide how to handle 3 sparse X-ray points (fix δ/n from
  radio, or treat as exploratory).
- [ ] Step 4: compare radio-only and X-ray-only Ṁ.
- [ ] Step 5: joint radio + X-ray fit; work out the joint-likelihood mechanism (custom
  bilby likelihood or built-in redback).
- [ ] Step 6: CSM mass; decide the covering-fraction and volume-filling-factor priors.
- [ ] Step 7: eruptive `gausswind_bpl` model and a Bayes factor against the wind model.
- [ ] Step 8: CSM mass under the eruptive model.
- [ ] Literature values for δ/n (BPL ejecta slopes); they're free in every fit so far.

### Neutrinos (`CLAUDE_neutrino_SOP.md`)
- [ ] G26 §4: IceCube event numbers with A_eff and atmospheric background, and the
  optimal search window (E^−2 over 1.5–15 TeV).
- [ ] Propagate the kT uncertainty more fully (MC over kT intervals).
- [ ] Sawada et al. 2026-style X-ray/radio consistency check.

### Joint frequency–time SED fit (`CLAUDE_radio_SOP.md`)
- [ ] Revive the joint fit: narrower priors on rise/decay indices and rerun K = 2–5, or
  a physically tied per-component model (Chevalier self-similar, R ∝ t^m, CSM index s).
  The one robust result so far, the evolving p, could get a one-sentence mention in
  Paper I.
- [ ] The `redback` `synchrotron_massloss` fit (`redback_fit_example.py`) has never been
  run.

---

## Completed

### Paper I
- [x] Added `mathtext.fontset = "stix"` to `functions.set_plot_style()` (user decision);
  removed the local override in the α notebook. Older figures pick it up when regenerated
  (2026-12-09).
- [x] Items 4–5 of the independent-vs-tied-α plan: figure notebook
  `sed_alpha_independent_vs_tied.ipynb` (Figs. 1–3, Tables 1–2 + component table); radio SOP
  updated (2026-12-09).
- [x] Item 3 of the independent-vs-tied-α plan: per-epoch χ²(α) scan,
  `model_params/sed_final_alpha_scan.csv`; validated against the free fits (2026-12-09).
- [x] Item 2 of the independent-vs-tied-α plan: `freea`, `a1.44`, `a1.32`, `a1.55` run.
  Independent α preferred, ΔBIC = 7.9 over 1715–2664 d (8.9 / 11.0 at ±1σ); tied wins only at
  2156 d. Results in the radio SOP (2026-12-08).
- [x] SED fits reparameterized in α (`sed_fit_core.py`, `run_sed_fits.py`); exact
  reproduction of the p-based fits verified; old pickles convert on load; α convention in the
  radio SOP (2026-12-08). Item 1 of the independent-vs-tied-α plan.
- [x] Committed the 15–26 Oct work as one "cleanup" commit, ad4f84d on `paper1`
  (2026-12-08). Pushed to GitHub; `paper1` tracks `origin/paper1` (2026-12-08).
- [x] Untracked clutter handled (2026-12-08): `.gitignore` now covers `redback/`,
  `redback-csm/`, `radio_lightcurves/` (nested clones), `__pycache__/`, `.DS_Store` and
  `*.aptbackup`. The `csm_modeling/diagnostics/` outputs (~81 MB) were committed.
- [x] Light-curve figures use the canonical bands with ×3 offsets (2026-10-15; email list).
- [x] Radio single-epoch SED fits finalized: `sed_fits_final.ipynb` with free/fixed/global
  p variants, bootstrap component tests (2026-10-05/06).
- [x] Adopted single-epoch table: `pglobal_from_p3.5`, two SSA components per epoch,
  p = 3.70 (+0.20/−0.19), `tables/radio_sed_fits_single_epoch.{csv,tex}` (2026-10-06).
- [x] Radio data fixes: the 1217 d rows are VLA (Mutie et al. 2022), 2529 → 2549 d; ALMA
  calibration terms (5% / 10%) added (2026-10-05/06).
- [x] Epoch-grouping rule |β|·Δt/t ≲ 0.05 adopted (2026-10-05).
- [x] X-ray reduction, extraction and merging for all five ObsIDs, giving three epochs
  (2026-09-01).
- [x] X-ray spectral fits; adopted models: power law (12.7 d, 1869 d), bremss + Gaussian
  (2550 d) (2026-09-08).
- [x] X-ray Gaussian line significance: bootstrap p = 0.039, ≈ 2.1σ; kept with a footnote
  (2026-10-05).
- [x] Soft-bin grouping bug fixed; flux, luminosity, HR and paper table redone
  (2026-10-25).
- [x] Hardness ratio vs. time, including HR for every continuum model (2026-09-09,
  2026-10-26).
- [x] Intrinsic N_H 90% upper limits at every epoch (2026-10-16).
- [x] Plasma temperature at every epoch, Bostroem et al. 2020 method (2026-10-26).
- [x] Best-model X-ray spectrum figure switched to the PyXspec fits (2026-10-26).
- [x] Figure 1 radio/X-ray images; Chandra and VLA astrometry agree to < 0.4"
  (2026-10-02).

### Paper II (done before it was deferred)
- [x] Switched to the static redback-csm models (email list).
- [x] Read and followed the `20_multifrequency_radio_fit.py` example (email list).
- [x] Modeling path 1: `static_spline_csm_bpl_radio` with free p, cooling, smooth SSA and
  FFA; χ²/dof = 0.93 with a 25% error term; dynesty reference posterior (2026-10-14/16).
- [x] Predicted CSM column vs. X-ray N_H limits, preliminary figure (2026-10-25).
- [x] Neutrino luminosity, first pass with G26: E_ν ≈ 1–3e46 erg (2026-10-26).
- [x] Joint frequency–time SED fit, first nested-sampling round. Not usable as is; robust
  result: p evolves (2026-10-06/08).
