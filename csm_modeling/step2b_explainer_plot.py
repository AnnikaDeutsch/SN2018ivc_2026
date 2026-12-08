"""
Explainer figure for the best seeded 4-shell fit (diagnostics/step2b_seeded_4shell_p2.1.json):
four panels, one per claim in the Step 2b notes of CLAUDE_modelling_SOP.md.

Run: conda activate 18ivc_csm && python csm_modeling/step2b_explainer_plot.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from redback_csm.core import _get_lc_generic_4shell_csm_bpl as core_lc
from step2b_shell_radio_fit import REPO_ROOT, build_priors, shell_radio_multifreq

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 13, 'axes.labelsize': 14, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'axes.linewidth': 1.2, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
})
AU = 1.496e13
DAY = 86400.0
TAG = 'step2b_seeded_4shell_p2.1'

radio = pd.read_csv(REPO_ROOT / 'data' / 'radio_18ivc_data.csv')
best = json.load(open(REPO_ROOT / 'csm_modeling' / 'diagnostics' / f'{TAG}.json'))['best_params']
kw = {k: v for k, v in build_priors(4, 2.1).items() if not hasattr(v, 'sample')}
kw.update(best)

turbo, norm = mpl.colormaps['turbo'], LogNorm(vmin=1, vmax=250)
viridis = mpl.colormaps['viridis']
# canonical epoch colors from CLAUDE_plotting.md (11-epoch list)
EPOCH_X = {2100: 0.3, 2500: 0.2}


def lc(t, f_hz):
    return shell_radio_multifreq(t, frequency=np.full_like(t, f_hz), **kw)


fig, axs = plt.subplots(2, 2, figsize=(14, 10.5))

# A: full light curve at two frequencies, data gaps shaded
ax = axs[0, 0]
tg = np.logspace(np.log10(4), np.log10(3000), 1500)
for fg in (6.0, 100.0):
    c = turbo(norm(fg))
    ax.plot(tg, lc(tg, fg * 1e9), color=c, lw=1.6, label=f'model, {fg:g} GHz')
    m = np.isclose(radio.freq, fg)
    ax.errorbar(radio.phase[m], radio.flux[m], radio.flux_err[m], fmt='o', ms=6, color=c)
for lo, hi in [(355, 789), (1758, 2094)]:
    ax.axvspan(lo, hi, color='0.85', zorder=0)
    ax.text(np.sqrt(lo * hi), 2e3, 'no data', ha='center', va='top', fontsize=11, bbox=dict(fc='0.85', ec='none', pad=1))
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(0.05, 3e3)
ax.set_xlabel('Time since explosion [days]'); ax.set_ylabel('Flux density [mJy]')
ax.set_title('A. Model spikes to 100s-1000s of mJy inside the data gaps', fontsize=13)
ax.legend(loc='lower right', frameon=False, fontsize=11)

# B: early epochs
ax = axs[0, 1]
te = np.linspace(3, 70, 400)
for fg in (100.0, 250.0):
    c = turbo(norm(fg))
    ax.plot(te, lc(te, fg * 1e9), color=c, lw=1.8, label=f'model, {fg:g} GHz')
    m = np.isclose(radio.freq, fg) & (radio.phase < 70)
    ax.errorbar(radio.phase[m], radio.flux[m], radio.flux_err[m], fmt='o', ms=7, color=c)
ax.set_xlabel('Time since explosion [days]'); ax.set_ylabel('Flux density [mJy]')
ax.set_title('B. First 70 days: model peaks late and undershoots at 4-7 d', fontsize=13)
ax.legend(loc='upper right', frameon=False, fontsize=11)

# C: SEDs at two late epochs
ax = axs[1, 0]
fgrid = np.logspace(np.log10(1.0), np.log10(50), 120)
for t0, (lo, hi) in {2100: (2000, 2200), 2500: (2400, 2600)}.items():
    c = viridis(EPOCH_X[t0])
    mod = shell_radio_multifreq(np.full_like(fgrid, float(t0)), frequency=fgrid * 1e9, **kw)
    ax.plot(fgrid, mod, color=c, lw=2, label=f'model, {t0} d')
    s = radio[(radio.phase >= lo) & (radio.phase <= hi)]
    ax.errorbar(s.freq, s.flux, s.flux_err, fmt='*', ms=12, color=c, label=f'data, {t0} d')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('Frequency [GHz]'); ax.set_ylabel('Flux density [mJy]')
ax.set_title('C. Data flatten or turn over at low frequency; model keeps rising', fontsize=13)
ax.legend(loc='lower left', frameon=False, fontsize=11)

# D: radius vs time
ax = axs[1, 1]
ckw = {k: v for k, v in kw.items() if k not in ('redshift', 'logepsb', 'logepse', 'p')}
for k in range(1, 5):
    ckw[f'shell{k}_radius'] *= AU
    ckw[f'shell{k}_width'] *= AU
ckw['r_outer'] = 1e19
o = core_lc(**ckw)
t_d, r_cm = np.asarray(o.time) / DAY, np.asarray(o.rshock)
ax.plot(t_d, r_cm, color='k', lw=2, label='shock radius in the model')
tt = np.logspace(0, np.log10(3500), 50)
for v in (100, 1000, 10000):
    ax.plot(tt, v * 1e5 * tt * DAY, color='0.6', ls='--', lw=1)
    ax.text(3500, v * 1e5 * 3500 * DAY * (0.55 if v == 10000 else 1.5), f'{v} km/s',
            color='0.35', fontsize=10, ha='right', bbox=dict(fc='white', ec='none', pad=1))
D, a, f = 10.1, 0.1, 0.5
ssa = [(2100, 11.35, 4.25), (2100, 5.51, 21.1), (2500, 15.85, 3.0)]
Rs = [4.0e14 * (a / 0.1) ** (-1 / 19) * (f / 0.5) ** (-1 / 19) * Fp ** (9 / 19) * D ** (18 / 19) * (nu / 5.0) ** -1
      for _, Fp, nu in ssa]
ax.plot([s[0] for s in ssa], Rs, 's', color=viridis(0.25), ms=10,
        label='radius implied by observed peaks\nif they were self-absorption')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(3, 4000); ax.set_ylim(1e14, 1e18)
ax.set_xlabel('Time since explosion [days]'); ax.set_ylabel('Radius [cm]')
ax.set_title('D. Observed turnovers imply a much smaller radius', fontsize=13)
ax.legend(loc='upper left', frameon=False, fontsize=11)

fig.tight_layout()
out = REPO_ROOT / 'csm_modeling' / 'diagnostics' / f'{TAG}_explainer.png'
fig.savefig(out, dpi=170)
print('saved', out)
