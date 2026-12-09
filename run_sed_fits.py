#!/usr/bin/env python3
"""Run one variant of the final single-epoch radio SED fits and save it.

Fits are parameterized in the optically thin spectral index alpha (F_nu ∝ nu^-alpha), not p,
since 2026-12-08; see the sed_fit_core docstring.

Usage (from the repo root, 18ivc_clean env):
    python run_sed_fits.py freea      # alpha free per epoch (independent epochs)
    python run_sed_fits.py a1.44      # alpha fixed at 1.44 at every epoch (any aX.XX)
    python run_sed_fits.py aglobal --start a1.25  # one fitted alpha for all epochs, iteration
                                                  # started from a1.25's component counts
    python run_sed_fits.py ascan      # per-epoch chi2(alpha) scan on core.A_GRID, every n and
                                      # kernel combination -> model_params/sed_final_alpha_scan.csv
Optional: --n_sim N (default sed_fit_core.N_SIM = 2000); --start <variant> (default a1.00).

The global iteration is a fixed-point search, and different starting component counts
can converge to different self-consistent solutions (2026-10-06, p-based: starting from p3.0
gave p = 3.09 with chi2_tot = 33.1; all-2-component counts gave p = 3.70 with chi2_tot = 8.5).
Run it from several starts (tag aglobal_from_<start>) and compare total chi2 / BIC.
Results saved before 2026-12-08 (freep, pX.Y, pglobal_*) are p-based; core.load_variant
converts them to alpha on load.

Outputs (model_params/): sed_final_<tag>_<epoch>_days.csv, sed_final_<tag>_model_grid.csv,
sed_final_<tag>_bootstrap_tests.csv, sed_final_<tag>.pkl (full results, read by the
figure notebooks). aglobal also writes sed_final_<tag>_profile.csv and
sed_final_<tag>_history.csv. Method: CLAUDE_radio_SOP.md, "Final single-epoch SED fits".
"""
import argparse
import time

import numpy as np
import pandas as pd

import sed_fit_core as core


def run_global(n_sim, start, tag):
    """Iterate: counts from `start` -> a_hat minimizing total chi2 -> bootstrap at a_hat -> repeat."""
    t0 = time.time()
    profiles = core.compute_profiles()
    print(f"profiles in {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame({f"{name}_n{n}": v for (name, n), v in profiles.items()}, index=core.A_GRID).rename_axis(
        "alpha").to_csv(f"{core.OUT_PARAMS}/sed_final_{tag}_profile.csv")

    counts = dict(core.load_variant(start)["selection"])
    history = []
    for it in range(4):
        a_hat, chi2_min, a_lo, a_hi, tot = core.global_alpha(profiles, counts)
        history.append(dict(iteration=it, **{f"n_{k}": v for k, v in counts.items()},
                            alpha_hat=a_hat, alpha_lo=a_lo, alpha_hi=a_hi, chi2_tot=chi2_min))
        print(f"iteration {it}: counts {counts} -> alpha_hat = {a_hat:.3f} "
              f"(+{a_hi - a_hat:.3f}/-{a_hat - a_lo:.3f}), chi2_tot = {chi2_min:.2f}", flush=True)
        res = core.run_variant(round(float(a_hat), 4), tag, n_sim=n_sim)
        if res["selection"] == counts:
            break
        counts = dict(res["selection"])
    else:
        print("WARNING: component counts did not converge in 4 iterations", flush=True)
    res["params"]["alpha_err_global_lo"] = a_hat - a_lo
    res["params"]["alpha_err_global_hi"] = a_hi - a_hat
    res.update(alpha_hat=a_hat, alpha_lo=a_lo, alpha_hi=a_hi, profile_total=tot, history=history)
    pd.DataFrame(history).to_csv(f"{core.OUT_PARAMS}/sed_final_{tag}_history.csv", index=False)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variant", help="freea, aX.XX (fixed alpha), aglobal, or ascan")
    ap.add_argument("--n_sim", type=int, default=core.N_SIM)
    ap.add_argument("--start", default="a1.00", help="variant whose component counts start the aglobal iteration")
    args = ap.parse_args()

    core.load_epochs()
    t0 = time.time()
    if args.variant == "ascan":
        scan = core.alpha_scan()
        scan.to_csv(f"{core.OUT_PARAMS}/sed_final_alpha_scan.csv", index=False)
        print(f"saved sed_final_alpha_scan.csv ({len(scan)} rows) in {time.time() - t0:.0f} s", flush=True)
        return
    if args.variant == "freea":
        res = core.run_variant(None, "freea", n_sim=args.n_sim)
    elif args.variant == "aglobal":
        res = run_global(args.n_sim, args.start, f"aglobal_from_{args.start}")
    elif args.variant.startswith("a"):
        af = float(args.variant[1:])
        res = core.run_variant(af, f"a{af:.2f}", n_sim=args.n_sim)
    elif args.variant == "freep" or args.variant.startswith("p"):
        ap.error("p-based variants were retired 2026-12-08; use freea / aX.XX / aglobal "
                 "(alpha = (p - 1)/2 for the old uncooled p values)")
    else:
        ap.error(f"unknown variant {args.variant}")
    core.save_variant(res)
    print(f"saved {res['tag']} in {time.time() - t0:.0f} s total", flush=True)


if __name__ == "__main__":
    main()
