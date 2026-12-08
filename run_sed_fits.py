#!/usr/bin/env python3
"""Run one variant of the final single-epoch radio SED fits and save it.

Usage (from the repo root, 18ivc_clean env):
    python run_sed_fits.py freep      # p free per epoch
    python run_sed_fits.py p2.5       # p fixed at 2.5 (also p3.0, p3.5, any pX.Y)
    python run_sed_fits.py pglobal --start p3.5   # one fitted p for all epochs, iteration started
                                                  # from p3.5's component counts (needs p3.5 saved)
Optional: --n_sim N (default sed_fit_core.N_SIM = 2000); --start <variant> (default p3.0).

The global-p iteration is a fixed-point search, and different starting component counts
can converge to different self-consistent solutions (2026-10-06: starting from p3.0 gave
p = 3.09 with chi2_tot = 33.1; all-2-component counts give p = 3.70 with chi2_tot = 8.5).
Run it from several starts (tag pglobal_from_<start>) and compare total chi2 / BIC.

Outputs (model_params/): sed_final_<tag>_<epoch>_days.csv, sed_final_<tag>_model_grid.csv,
sed_final_<tag>_bootstrap_tests.csv, sed_final_<tag>.pkl (full results, read by
figure_notebooks/sed_fits_final.ipynb). pglobal also writes sed_final_<tag>_profile.csv and
sed_final_<tag>_history.csv. Method: CLAUDE_radio_SOP.md, "Final single-epoch SED fits".
"""
import argparse
import time

import numpy as np
import pandas as pd

import sed_fit_core as core


def run_global(n_sim, start, tag):
    """Iterate: counts from `start` -> p_hat minimizing total chi2 -> bootstrap at p_hat -> repeat."""
    t0 = time.time()
    profiles = core.compute_profiles()
    print(f"profiles in {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame({f"{name}_n{n}": v for (name, n), v in profiles.items()}, index=core.P_GRID).rename_axis(
        "p").to_csv(f"{core.OUT_PARAMS}/sed_final_{tag}_profile.csv")

    counts = dict(core.load_variant(start)["selection"])
    history = []
    for it in range(4):
        p_hat, chi2_min, p_lo, p_hi, tot = core.global_p(profiles, counts)
        history.append(dict(iteration=it, **{f"n_{k}": v for k, v in counts.items()},
                            p_hat=p_hat, p_lo=p_lo, p_hi=p_hi, chi2_tot=chi2_min))
        print(f"iteration {it}: counts {counts} -> p_hat = {p_hat:.3f} "
              f"(+{p_hi - p_hat:.3f}/-{p_hat - p_lo:.3f}), chi2_tot = {chi2_min:.2f}", flush=True)
        res = core.run_variant(round(float(p_hat), 3), tag, n_sim=n_sim)
        if res["selection"] == counts:
            break
        counts = dict(res["selection"])
    else:
        print("WARNING: component counts did not converge in 4 iterations", flush=True)
    res["params"]["p_err_global_lo"] = p_hat - p_lo
    res["params"]["p_err_global_hi"] = p_hi - p_hat
    res.update(p_hat=p_hat, p_lo=p_lo, p_hi=p_hi, profile_total=tot, history=history)
    pd.DataFrame(history).to_csv(f"{core.OUT_PARAMS}/sed_final_{tag}_history.csv", index=False)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variant", help="freep, pX.Y (fixed p), or pglobal")
    ap.add_argument("--n_sim", type=int, default=core.N_SIM)
    ap.add_argument("--start", default="p3.0", help="variant whose component counts start the pglobal iteration")
    args = ap.parse_args()

    core.load_epochs()
    t0 = time.time()
    if args.variant == "freep":
        res = core.run_variant(None, "freep", n_sim=args.n_sim)
    elif args.variant == "pglobal":
        res = run_global(args.n_sim, args.start, f"pglobal_from_{args.start}")
    elif args.variant.startswith("p"):
        pf = float(args.variant[1:])
        res = core.run_variant(pf, f"p{pf:.1f}", n_sim=args.n_sim)
    else:
        ap.error(f"unknown variant {args.variant}")
    core.save_variant(res)
    print(f"saved {res['tag']} in {time.time() - t0:.0f} s total", flush=True)


if __name__ == "__main__":
    main()
