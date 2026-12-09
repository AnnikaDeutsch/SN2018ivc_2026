'''
Module to hold all general use plotting, modelling, and physical parameter calculation functions.
Created September 2023

@author: Annika Deutsch
@date: 09/2023
@title: functions.py
@CPU: Apple M3
@Operating System: macOS 15.7.1 24G231
@Interpreter and version no.: Python 3.12.2
'''

import numpy as np
import matplotlib.pyplot as plt
import emcee
from astropy.io import ascii
import corner
import os
from timeit import default_timer as timer
import matplotlib.colors as colors
import matplotlib.cm as cmx
import matplotlib.lines as mlines
from scipy.optimize import least_squares, curve_fit
from scipy.stats import f
from astropy.table import Table, vstack
import pandas as pd
from matplotlib import rcParams
from matplotlib.transforms import blended_transform_factory
from scipy.interpolate import PchipInterpolator
from matplotlib.colors import LinearSegmentedColormap
import yaml
from matplotlib.colors import to_hex

# define colors used in dark mode
lime = '#e4ffba'
lemon = '#fef6c7'
bora = '#b186ce'
sky = '#b2eaf0'
strawberry = '#ff9cff'
coral = '#feb5a4'


# Set Matplotlib style parameters for dark background
rcParams['figure.facecolor'] = 'white'  # Dark background color
rcParams['axes.facecolor'] = 'white'
rcParams['axes.edgecolor'] = 'black'
rcParams['axes.labelcolor'] = 'black'
rcParams['xtick.color'] = 'black'
rcParams['ytick.color'] = 'black'
rcParams['text.color'] = 'black'
rcParams['axes.titlecolor'] = 'black'

# Other settings to set
#cmap = LinearSegmentedColormap.from_list('custom_cmap', [coral, bora], N=256)
cmap = "viridis"

#---------------Helper Functions---------------#
def insert_every_two(arr, val):
    out = []
    for i in range(0, len(arr), 2):
        out.extend(arr[i:i+2])
        if i + 1 < len(arr):  # only add if a pair exists
            out.append(val[i//2])
    return out


#---------------Plotting Functions---------------#
def set_plot_style(scale=1.0):
    """Apply the shared 18ivc paper plotting style.

    Matches the formatting reference figures/19yvr_figformat_example.png
    (serif/Times font, axes/tick sizing, inward mirrored ticks). Call this
    once at the top of any notebook cell that builds a paper figure instead
    of redefining these rcParams inline, so all figures stay in sync.

    scale: multiplier applied to every font size and axes.linewidth below.
    Default 1.0 is the standard paper style, unchanged. Use e.g. scale=1.45
    for a "proposal" rendering where the default sizes read too small at
    typical embed sizes (figures are usually placed smaller in a proposal
    than a paper, so text needs to start larger).
    """
    rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",  # Times-like math, matching the serif text
        "font.size": 14 * scale,
        "axes.labelsize": 16 * scale,
        "axes.titlesize": 20 * scale,
        "legend.fontsize": 11 * scale,
        "xtick.labelsize": 12 * scale,
        "ytick.labelsize": 12 * scale,
        "axes.linewidth": 1.2 * scale,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    })


#---------------Multifrequency radio light curves (CLAUDE_plotting.md)---------------#
# Canonical radio bands [GHz], low to high. Every multifrequency light curve groups
# points into these bands and offsets each band by a factor of 3 (see band_offsets).
RADIO_BANDS = {
    "L": (1.0, 2.0),
    "S": (2.0, 4.0),
    "C": (4.0, 8.0),
    "X": (8.0, 12.0),
    "Ku": (12.0, 18.0),
    "K": (18.0, 26.5),
    "Ka": (26.5, 40.0),
    "Q": (40.0, 50.0),
    "ALMA B3": (84.0, 116.0),
    "ALMA B6": (211.0, 275.0),
}
BAND_OFFSET_FACTOR = 3


def radio_band(freq_ghz):
    """Canonical band name (RADIO_BANDS) for a frequency in GHz, or None if in no band."""
    for name, (lo, hi) in RADIO_BANDS.items():
        if lo <= freq_ghz < hi:
            return name
    return None


def band_offsets(bands):
    """Offset exponent k for each band present in a figure.

    Numbered consecutively over the bands actually plotted (not fixed per band
    across figures): the highest-frequency band gets k=0 (x1) and each lower band
    gets k+1, so the lowest frequency sits at the top. Multiply that band's data,
    model curves and credible bands by BAND_OFFSET_FACTOR**k.
    """
    order = sorted(set(bands), key=lambda b: RADIO_BANDS[b][0], reverse=True)
    return {b: k for k, b in enumerate(order)}


def offset_label(k):
    """Text suffix for an offset exponent, e.g. r'$\\times 3^{4}$' (empty for k=0)."""
    # \mathregular keeps the factor in the figure's Times font instead of mathtext's.
    return "" if k == 0 else rf"$\mathregular{{\times\,{BAND_OFFSET_FACTOR}^{{{k}}}}}$"


def offset_ylabel(unit="mJy"):
    return rf"Flux Density $\mathregular{{\times\,{BAND_OFFSET_FACTOR}^{{k}}}}$ [{unit}]"


def plot_band_lightcurve(ax, band_data, color, scale=1.0, t_range=None, data_range=None,
                         label=None, n_smooth=300, edge_factor=0.7, **errorbar_kwargs):
    """Data points plus a PCHIP interpolating curve (log-log) for one band.

    band_data: DataFrame with phase, flux, flux_err. scale: offset multiplier.
    The interpolant is built from ALL of band_data, but the curve is drawn only inside
    t_range=(tmin, tmax) and the points only inside data_range (defaults to t_range),
    so a zoomed figure can show the curve entering from earlier, undrawn data. PCHIP (not a cubic spline): the data are
    sparse and unevenly spaced, and a cubic spline overshoots across the gaps.
    Returns (t, flux) of the right-most drawn curve/data point, for label placement.
    """
    d = (band_data[["phase", "flux", "flux_err"]]
         .replace([np.inf, -np.inf], np.nan).dropna())
    d = d[(d["phase"] > 0) & (d["flux"] > 0) & (d["flux_err"] >= 0)]
    if len(d) == 0:
        return None
    lo, hi = t_range if t_range is not None else (d["phase"].min(), d["phase"].max())

    dlo, dhi = data_range if data_range is not None else (lo, hi)
    shown = d[(d["phase"] >= dlo) & (d["phase"] <= dhi)]
    rgb = colors.to_rgb(color)
    kw = dict(fmt="o", ms=9, capsize=3, elinewidth=1.5, linestyle="none", alpha=0.85, zorder=3)
    kw.update(errorbar_kwargs)
    if len(shown):
        ax.errorbar(shown["phase"], shown["flux"] * scale, yerr=shown["flux_err"] * scale,
                    color=color, markeredgecolor=tuple(edge_factor * c for c in rgb),
                    label=label, **kw)
    end = (shown["phase"].iloc[-1], shown["flux"].iloc[-1] * scale) if len(shown) else None

    # PCHIP needs unique x: average repeated phases.
    u = d.groupby("phase", as_index=False).agg(flux=("flux", "mean")).sort_values("phase")
    if len(u) >= 2:
        lp = np.log10(u["phase"].to_numpy())
        pchip = PchipInterpolator(lp, np.log10(u["flux"].to_numpy()))
        a, b = max(lp.min(), np.log10(lo)), min(lp.max(), np.log10(hi))
        if b > a:
            t = np.logspace(a, b, n_smooth)
            f = 10 ** pchip(np.log10(t)) * scale
            ax.plot(t, f, color=color, alpha=0.85, linewidth=1.8, zorder=2)
            if end is None or t[-1] >= end[0]:
                end = (t[-1], f[-1])
    return end


def label_bands_right(ax, entries, min_sep_dex=None, fontsize=12, pad=0.015):
    """Band labels as plain text just outside the right axis, at each band's curve end.

    entries: list of (y, text, color, k), y in data units (already offset), k the
    band's offset exponent. Call after the y-limits are final. Labels stack in
    offset order (highest k on top, matching the curves' ordering) and are nudged
    apart in log space so they never overlap; min_sep_dex defaults to ~one text
    line at the current axis height.
    """
    if not entries:
        return
    y0, y1 = np.log10(ax.get_ylim())
    if min_sep_dex is None:
        height_pt = ax.get_window_extent().height * 72 / ax.figure.dpi
        min_sep_dex = 1.15 * fontsize / height_pt * (y1 - y0)
    entries = sorted(entries, key=lambda e: e[3])
    ys = np.log10([e[0] for e in entries])
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_sep_dex)
    overflow = ys[-1] - (y1 - 0.5 * min_sep_dex)
    if overflow > 0:  # shift the stack down, then re-space from the top
        ys -= overflow
        for i in range(len(ys) - 2, -1, -1):
            ys[i] = min(ys[i], ys[i + 1] - min_sep_dex)
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    for (_, text, color, _k), y in zip(entries, ys):
        ax.text(1 + pad, 10 ** y, text, transform=trans, ha="left", va="center",
                fontsize=fontsize, color=tuple(0.8 * c for c in colors.to_rgb(color)),
                clip_on=False)


def get_viridis_hex(n):
    cmap = plt.get_cmap("viridis")
    return [to_hex(cmap(i)) for i in np.linspace(0, 1, n)]


def plot_single_epoch(phase_lower, phase_upper, data, xlim, ylim,
                      comp1=None, comp2=None, comp3=None,
                      comp1_type='SSA', comp2_type='FFA', comp3_type='SSA',
                      color=None, ax=None, freq_scale=[10,10,10]):
    """Plot SED for a specific epoch, with up to 3 components fit by eye"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8,6), dpi=300)
    else:
        fig = None

    if color == None:
        avg_epoch = np.mean(data_epoch['phase'])

        # color code by telescope
        ALMA_mask = (data_epoch['telescope'] == 'ALMA')
        VLA_mask = (data_epoch['telescope'] == 'VLA')

        x_ALMA = data_epoch['freq'][ALMA_mask]
        y_ALMA = data_epoch['flux'][ALMA_mask]
        yerr_ALMA = data_epoch['flux_err'][ALMA_mask]

        x_VLA = data_epoch['freq'][VLA_mask]
        y_VLA = data_epoch['flux'][VLA_mask]
        yerr_VLA = data_epoch['flux_err'][VLA_mask]

        if (comp1 != None) or (comp2 != None) or (comp3 != None):
            if len(x_ALMA) > 0:
                ax.errorbar(x_ALMA, y_ALMA, yerr=yerr_ALMA, fmt='^', color='r', label='ALMA data')
            ax.errorbar(x_VLA, y_VLA, yerr=yerr_VLA, fmt='s', color='b', label='VLA data')
        else:
            if len(x_ALMA) > 0:
                ax.errorbar(x_ALMA, y_ALMA, yerr=yerr_ALMA, fmt='^-', color='r', label='ALMA data')
            ax.errorbar(x_VLA, y_VLA, yerr=yerr_VLA, fmt='s-', color='b', label='VLA data')

        freq_range = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 200)
        total_model = None

        if comp1 != None:
            if comp1_type == 'SSA':
                K11, K21, alpha1 = comp1
                F_by_eye_1 = F_SSA(freq_range, K11, K21, alpha1, freq_scale=freq_scale[0])
            elif comp1_type == 'FFA':
                K11, K21, alpha1 = comp1
                F_by_eye_1 = F_FFA(freq_range, K11, K21, alpha1, freq_scale=freq_scale[0])
            ax.plot(freq_range, F_by_eye_1, label=f'{comp1_type} Comp 1', color='orange', linestyle='--')
            total_model = F_by_eye_1 if total_model is None else total_model + F_by_eye_1

        if comp2 != None:
            if comp2_type == 'SSA':
                K12, K22, p2 = comp2
                F_by_eye_2 = F_SSA(freq_range, K12, K22, p2, freq_scale=freq_scale[1])
            elif comp2_type == 'FFA':
                K12, K22, p2 = comp2
                F_by_eye_2 = F_FFA(freq_range, K12, K22, p2, freq_scale=freq_scale[1])
            ax.plot(freq_range, F_by_eye_2, label=f'{comp2_type} Comp 2', color='magenta', linestyle='--')
            total_model = F_by_eye_2 if total_model is None else total_model + F_by_eye_2

        if comp3 != None:
            if comp3_type == 'SSA':
                K13, K23, p3 = comp3
                F_by_eye_3 = F_SSA(freq_range, K13, K23, p3, freq_scale=freq_scale[2])
            elif comp3_type == 'FFA':
                K13, K23, p3 = comp3
                F_by_eye_3 = F_FFA(freq_range, K13, K23, p3, freq_scale=freq_scale[2])
            ax.plot(freq_range, F_by_eye_3, label=f'{comp3_type} Comp 3', color='green', linestyle='--')
            total_model = F_by_eye_3 if total_model is None else total_model + F_by_eye_3

        if total_model is not None and ((comp1 != None) + (comp2 != None) + (comp3 != None) > 1):
            ax.plot(freq_range, total_model, label='Combined', color='cyan', linestyle='-')

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel('Frequency [GHz]')
        ax.set_ylabel('Flux Density [mJy]')
        ax.set_title(f'SN 2018ivc SED at {avg_epoch:.2f} days')
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), title="Components", title_fontsize='large')
        if fig is not None:
            fig.tight_layout()
    else:
        mask = ((data['phase'] > phase_lower) & (data['phase'] < phase_upper))
        data_epoch = data[mask]

        avg_epoch = np.mean(data_epoch['phase'])

        # color code by telescope
        ALMA_mask = (data_epoch['telescope'] == 'ALMA')
        VLA_mask = (data_epoch['telescope'] == 'VLA')

        x_ALMA = data_epoch['freq'][ALMA_mask]
        y_ALMA = data_epoch['flux'][ALMA_mask]
        yerr_ALMA = data_epoch['flux_err'][ALMA_mask]

        x_VLA = data_epoch['freq'][VLA_mask]
        y_VLA = data_epoch['flux'][VLA_mask]
        yerr_VLA = data_epoch['flux_err'][VLA_mask]
    
        if (comp1 != None) or (comp2 != None) or (comp3 != None):
            freq_range = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 200)
            total_model = None

            if comp1 != None:
                if comp1_type == 'SSA':
                    K11, K21, alpha1 = comp1
                    F_by_eye_1 = F_SSA(freq_range, K11, K21, alpha1, freq_scale=freq_scale[0])
                elif comp1_type == 'FFA':
                    K11, K21, alpha1 = comp1
                    F_by_eye_1 = F_FFA(freq_range, K11, K21, alpha1, freq_scale=freq_scale[0])
                total_model = F_by_eye_1 if total_model is None else total_model + F_by_eye_1

            if comp2 != None:
                if comp2_type == 'SSA':
                    K12, K22, p2 = comp2
                    F_by_eye_2 = F_SSA(freq_range, K12, K22, p2, freq_scale=freq_scale[1])
                elif comp2_type == 'FFA':
                    K12, K22, p2 = comp2
                    F_by_eye_2 = F_FFA(freq_range, K12, K22, p2, freq_scale=freq_scale[1])
                total_model = F_by_eye_2 if total_model is None else total_model + F_by_eye_2

            if comp3 != None:
                if comp3_type == 'SSA':
                    K13, K23, p3 = comp3
                    F_by_eye_3 = F_SSA(freq_range, K13, K23, p3, freq_scale=freq_scale[2])
                elif comp3_type == 'FFA':
                    K13, K23, p3 = comp3
                    F_by_eye_3 = F_FFA(freq_range, K13, K23, p3, freq_scale=freq_scale[2])
                total_model = F_by_eye_3 if total_model is None else total_model + F_by_eye_3

            ax.plot(freq_range, total_model, color=color, linestyle='-')
            ax.errorbar(x_ALMA, y_ALMA, yerr=yerr_ALMA, fmt='^', color=color, markersize=10)
            ax.errorbar(x_VLA, y_VLA, yerr=yerr_VLA, fmt='s', color=color, label=f'{avg_epoch:.2f}', markersize=10)
        else:
            ax.errorbar(x_ALMA, y_ALMA, yerr=yerr_ALMA, fmt='^', color=color, markersize=10)
            ax.errorbar(x_VLA, y_VLA, yerr=yerr_VLA, fmt='o-', color=color, label=f'{avg_epoch:.2f}', markersize=14)

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel('Frequency [GHz]', fontsize=14)
        ax.set_ylabel('Flux Density [mJy]', fontsize=14)
        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.tick_params(axis='both', which='minor', labelsize=12)
        if fig is not None:
            fig.tight_layout()


def plot_data(ax, sm, data, mode, scaled=False, **kwargs):
    telescope_marker_dict = {'VLA':('s', lime), 'ALMA':('o', bora), 'e-MERLIN':('d', coral)}

    for row in data:
        if mode == 'lc':
            x = row['phase']
            # set marker color based on frequency
            freq = row['freq']
            colorval = sm.to_rgba(freq)
        if mode == 'sed':
            x = row['freq']
            # set marker color based on time
            time = row['phase']
            colorval = sm.to_rgba(time)

        telescope = row['telescope']
        marker = telescope_marker_dict[telescope][0]
        
        if scaled:
            flux = row['scaled_flux']
            err = row['scaled_flux_err']
        else:
            flux = row['flux']
            err = row['flux_err']

        if colorval is None:
            colorval = telescope_marker_dict[telescope][1]

        ax.errorbar(x, flux, yerr=err, marker=marker, c=colorval)
    return


def make_plot(data, mode, title='', xlabel='', ylabel='', freq_vals=np.linspace(0, 300, 300), cbar=True, scaled=False, models=None,
            params=None, model_names=None, plot_models=False, modelcolors=None, vline=None, vlinecolors=None, ylim=None):
    fig = plt.figure(figsize=(8,6),dpi=300)
    ax = fig.add_subplot(111)
    ax.grid(False)

    if cbar:
        min_freq = np.min(freq_vals)
        max_freq = np.max(freq_vals)

        min_time = np.min(data['phase'])
        max_time = np.max(data['phase'])
        # get the scalar map, plot the data using the plot_data function
        sm = cmap_setup(mode, cmap=cmap, min_freq=min_freq, 
                        max_freq=max_freq, min_time=min_time, max_time=max_time)
        plot_data(ax, sm, data, mode, scaled=scaled)

        # set up colorbar
        if mode == 'lc':
            fig = ax.get_figure()
            cbar = fig.colorbar(sm, ax=ax, fraction=0.046, label=r'$\nu$ [GHz]')
        elif mode == 'sed':
            fig.colorbar(sm, fraction=0.046, label='time [Days]')
    else:
        sm = None
        plot_data(ax, sm, data, mode, scaled=scaled)

    # set axis scales to log
    ax.set_yscale('log')
    ax.set_xscale('log')

    #Label axes, set axis limits etc.
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    if scaled:
        ax.set_ylabel('Scaled Flux Density (mJy)')
        ax.set_title('Scaled to 3 GHz')
    else:
        ax.set_ylabel(ylabel)

    if mode == 'lc':
        x = data['phase']
    elif mode == 'sed':
        x = data['freq']

    if models!=None:
        for i, (model,param,model_name,color) in enumerate(zip(models,params,model_names,modelcolors)):
            plot_model(model, param, x, ax, model_name, color, freq_vals=freq_vals, ylim=ylim)

    if vline != None:
        for i, (line, linecolor) in enumerate(zip(vline, vlinecolors)):
            ax.axvline(x=line, color=linecolor, linestyle='--')


def cmap_setup(mode, cmap=cmap, min_freq=0, max_freq=400, min_time=1360, max_time=1370):
    '''
    color markers by frequency/time
    '''
    if mode == 'lc':
        cNorm  = colors.Normalize(vmin=min_freq, vmax=max_freq)
        scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=cmap)
        sm = scalarMap
        sm._A = []
    elif mode == 'sed':
        cNorm  = colors.Normalize(vmin=min_time, vmax=max_time)
        scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=cmap)
        sm = scalarMap
        sm._A = []
    
    return sm   


def plot_model(model, params, x, ax, label, modelcolor, freq_vals=np.linspace(0, 300, 300), ylim=None):
    '''
    define model plotting function to be incorporated into makeplot()
    '''

    sorted_indices = np.argsort(x)
    x_sorted = x[sorted_indices]

    fit = model(freq_vals, *params)
    ax.plot(freq_vals, fit, label=label, color=modelcolor)
    if ylim != None:
        ax.set_ylim(ylim)
    ax.legend()
    return


def make_chain_plot(chain, chain_cut):
    niters = chain.shape[1]
    ndim = chain.shape[2]

    fig, axes = plt.subplots(ndim, 1, sharex=True, dpi=200)
    fig.set_size_inches(7, 12)

    param_names = ['$K_1$', '$K_2$', r'$p$', r'$a$', r'$b$']

    for i, (ax, pname) in enumerate(zip(axes, param_names)):
        ax.plot(chain[:, :, i].T, linestyle='-', color='steelblue', alpha=0.3)
        ax.set_ylabel(pname)
        ax.axvline(chain_cut, color='coral', linestyle='--')
        ax.set_xlim(0, niters)

    axes[-1].set_xlabel('Iteration')
    plt.tight_layout()


def make_corner_plot(good_chain, savefile='corner.png'):
    ndim = good_chain.shape[2]
    param_names = ['$K_1$', '$K_2$', r'$p$', r'$a$', r'$b$']

    fig = corner.corner(
        good_chain.reshape((-1, ndim)),
        labels=param_names,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True
    )

    plt.savefig(savefile, dpi=300, bbox_inches='tight')

#---------------Modelling Functions---------------#
def find_peak_SSA(K1,K2,p,freqmin,freqmax,freq_scale=10):
    '''find the peak frequecny and flux of a single component SSA curve'''
    freq_range = np.logspace(np.log10(freqmin), np.log10(freqmax), 1000)
    flux = F_SSA(freq_range, K1, K2, p, freq_scale=freq_scale)
    peak_idx = np.argmax(flux)
    return freq_range[peak_idx], flux[peak_idx]


def find_peak_FFA(K1,K2,alpha,freqmin,freqmax,freq_scale=10):
    '''find the peak frequecny and flux of a single component FFA curve'''
    freq_range = np.logspace(np.log10(freqmin), np.log10(freqmax), 1000)
    flux = F_FFA(freq_range, K1, K2, alpha, freq_scale=freq_scale)
    peak_idx = np.argmax(flux)
    return freq_range[peak_idx], flux[peak_idx]


def time_slope_for_freq(data, nu_target, tol=1e-3):
    """
    Fit log F vs log t at approximately fixed frequency nu_target.
    Returns the slope d(log F) / d(log t).
    """
    mask = (np.abs(data['freq'] - nu_target) < tol) & (data['flux'] > 0)
    t = data['phase'][mask]
    F = data['flux'][mask]

    if len(t) < 2:
        raise ValueError(f"Not enough epochs at {nu_target} GHz to fit a time slope.")

    logt = np.log10(t)
    logF = np.log10(F)
    slope, intercept = np.polyfit(logt, logF, 1)
    return slope


def F_SSA(freq, K1, K2, p, freq_scale=10):
    """
    Calculate the flux density using Synchotron Self Absorption (SSA) model. (based on Chandra 2018)

    Parameters:
    freq (float or numpy.ndarray): Frequency values.
    K1 (float): Scaling factor.
    K2 (float): Scaling factor for the optical depth.
    p (float): Power-law index.
    freq_scale (float): Frequency scale for normalization (default is 10 GHz).

    Returns:
    F (numpy.ndarray): Flux density values.
    """
    tau = K2 * (freq/freq_scale)**(-(p + 4) / 2)
    F = K1 * (freq/freq_scale)**(5/2) * (1 - np.exp(-tau))
    return F


def F_SSA_time(freq, time, K1, K2, p, a, b, freq_scale=10):
    """
    Calculate the flux density using Synchotron Self Absorption (SSA) model, time dependent. (based on Chandra 2018)

    Parameters:
    freq (float or numpy.ndarray): Frequency values.
    time (float or numpy.ndarray): Time values.
    K1 (float): Scaling factor.
    K2 (float): Scaling factor for the optical depth.
    p (float): Power-law index.
    a (float): Time evolution index for the flux density.
    b (float): Time evolution index for the optical depth.
    freq_scale (float): Frequency scale for normalization (default is 10 GHz).

    Returns:
    F (numpy.ndarray): Flux density values.
    """
    tau = K2 * (freq/freq_scale)**(-(p + 4) / 2) * time**(-(a+b))
    F = K1 * (freq/freq_scale)**(5/2) * (time**a) * (1 - np.exp(-tau))
    return F    


def F_FFA(freq, K1, K2, alpha, freq_scale=10):
    """
    Calculate the flux density using Free Free Absorption (FFA) model. Based on Chandra 2018

    Parameters:
    freq (float or numpy.ndarray): Frequency values.
    K1 (float): Scaling factor.
    K2 (float): Scaling factor for the optical depth.
    alpha (float): Spectral index for the flux density.
    freq_scale (float): Frequency scale for normalization (default is 10 GHz).

    Returns:
    F (numpy.ndarray): Flux density values.
    """
    tau = K2 * (freq/freq_scale)**(-2.1)
    F = K1 * (freq/freq_scale)**(-alpha) * (np.exp(-tau))
    return F


def F_FFA_time(freq, time, K1, K2, alpha, beta, delta, freq_scale=10):
    """
    Calculate the flux density using Free Free Absorption (FFA) model. Based on Chandra 2018

    Parameters:
    freq (float or numpy.ndarray): Frequency values.
    time (float or numpy.ndarray): Time values.
    K1 (float): Scaling factor.
    K2 (float): Scaling factor for the optical depth.
    alpha (float): Spectral index for the flux density.
    beta (float): Time evolution index for the flux density.
    delta (float): Time evolution index for the optical depth.
    freq_scale (float): Frequency scale for normalization (default is 10 GHz).

    Returns:
    F (numpy.ndarray): Flux density values.
    """
    tau = K2 * (freq/freq_scale)**(-2.1) * time**(-delta)
    F = K1 * (freq/freq_scale)**(-alpha) * (time**(-beta)) * (np.exp(-tau))
    return F


def F_SSA_Nayana(nu, F_p, nu_p, p):
    """Calculate the flux density using the SSA, single epoch model from Nayana et al. 2022
    Parameters: 
    nu (float or numpy.ndarray): Frequency values.
    F_p (float): Peak flux density.
    nu_p (float): Peak frequency.
    p (float): electron energy index for the flux density.
    """
    alpha = (p-1)/2 # convert from electron energy to spectral index
    atten = (1 - np.exp(-(nu/nu_p)**(-(5-2*(-alpha))/2)))
    F = 1.582 * F_p * (nu/nu_p)**(5/2) * atten
    return F


def F_SSA_Nayana_2comp(nu, F_p1, nu_p1, p1, F_p2, nu_p2, p2):
    """Calculate the flux density using the SSA, single epoch model from Nayana et al. 2022
    Parameters: 
    nu (float or numpy.ndarray): Frequency values.
    F_p1 (float): Peak flux density of component 1.
    nu_p1 (float): Peak frequency of component 1.
    p1 (float): electron energy index for the flux density of component 1.
    F_p2 (float): Peak flux density of component 2.
    nu_p2 (float): Peak frequency of component 2.
    p2 (float): electron energy index for the flux density of component 2.
    """
    F1 = F_SSA_Nayana(nu, F_p1, nu_p1, p1)
    F2 = F_SSA_Nayana(nu, F_p2, nu_p2, p2)
    return F1 + F2


def F_SSA_Nayana_3comp(nu, F_p1, nu_p1, p1, F_p2, nu_p2, p2, F_p3, nu_p3, p3):
    """Calculate the flux density using the SSA, single epoch model from Nayana et al. 2022
    Parameters: 
    nu (float or numpy.ndarray): Frequency values.
    F_p1 (float): Peak flux density of component 1.
    nu_p1 (float): Peak frequency of component 1.
    p1 (float): electron energy index for the flux density of component 1.
    F_p2 (float): Peak flux density of component 2.
    nu_p2 (float): Peak frequency of component 2.
    p2 (float): electron energy index for the flux density of component 2.
    F_p3 (float): Peak flux density of component 3.
    nu_p3 (float): Peak frequency of component 3.
    p3 (float): electron energy index for the flux density of component 3.
    """
    F1 = F_SSA_Nayana(nu, F_p1, nu_p1, p1)
    F2 = F_SSA_Nayana(nu, F_p2, nu_p2, p2)
    F3 = F_SSA_Nayana(nu, F_p3, nu_p3, p3)
    return F1 + F2 + F3


def one_comp_ls_fit(data, phase_lower, phase_upper, xmin, xmax, comp1_guess, nu1last, offset=0.0, amp_lower=3.0, plot=True,
                    label1='Component 1', color1='orange', chi2=False, fix_p=None):    
    '''Perform a single component least squares fit assuming SSA from Nayana et al. 2022

    Parameters:
    data: astropy table containing the data to fit
    phase_lower: lower bound of phase to fit
    phase_upper: upper bound of phase to fit
    comp1_guess: initial guess for component 1 parameters [F_p, nu_p, alpha]
    nu1last: peak frequency of component 1 from previous epoch
    offset: frequency offset to allow for peak frequencies to shift down (default=0.0)
    amp_lower: lower bound on amplitude of each component (default=3.0 mJy)
    fix_p (arr): if not None, fix the spectral index to this value (default=None, i.e. free to vary)

    Returns:
    parameters_epoch: best fit parameters for the epoch [F_p1, nu_p1, alpha1, F_p2, nu_p2, alpha2]
    '''
    data_epoch = data[((data['phase']>phase_lower)&(data['phase']<phase_upper))]
    freq = data_epoch['freq']
    flux = data_epoch['flux']

    p1_fixed = fix_p[0] if fix_p is not None else None

    # provide good initial guesses
    comp1_g = list(comp1_guess[:2]) if p1_fixed is not None else list(comp1_guess)
    init_guess = comp1_g

    # define peak frequencies of previous epoch
    offset = offset
    nu_p1_last = nu1last + offset

    # use BOUNDS to enforce that peak never moves up in frequency
    if p1_fixed is not None:
        lower_bounds = [amp_lower, min(freq)*0.5]
        upper_bounds = [np.inf, nu_p1_last]
    else:
        lower_bounds = [amp_lower, min(freq)*0.5, 1.5]
        upper_bounds = [np.inf, nu_p1_last, 5.0]
    bounds = (lower_bounds, upper_bounds)

    # now use curvefit to perform the linear least squared fitting!
    if p1_fixed is not None:
        def _model(nu, F_p, nu_p):
            return F_SSA_Nayana(nu, F_p, nu_p, p1_fixed)
        raw, covariance = curve_fit(_model, freq, flux, p0=init_guess, bounds=bounds, sigma=data_epoch['flux_err'], absolute_sigma=True)
        parameters_epoch = np.array([raw[0], raw[1], p1_fixed])
    else:
        parameters_epoch, covariance = curve_fit(F_SSA_Nayana, freq, flux, p0=init_guess, bounds=bounds, sigma=data_epoch['flux_err'], absolute_sigma=True)

    if plot:
        # plot the data and the fit
        fig, ax = plt.subplots(dpi=300, figsize=(8,6))
        # plot data with error bars
        ax.errorbar(freq, flux, yerr=data_epoch['flux_err'], fmt='o', label='Data', color='blue')
        # plot best fit curve
        freq_range = np.logspace(np.log10(min(freq)*0.5), np.log10(max(freq)*1.5), 200)
        best_fit = F_SSA_Nayana(freq_range, *parameters_epoch)
        ax.plot(freq_range, best_fit, label='Best Fit', color='red')
        # plot component curves
        comp1_curve = F_SSA_Nayana(freq_range, parameters_epoch[0], parameters_epoch[1], parameters_epoch[2])
        ax.plot(freq_range, comp1_curve, label=label1, color=color1, linestyle='--')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(xmin, xmax)
        #ax.set_ylim(min(flux)*0.5, max(flux)*2)
        ax.set_xlabel('Frequency (GHz)')
        ax.set_ylabel('Flux Density (mJy)')
        ax.legend()
    print("Single component best fit parameters:", parameters_epoch)

    if chi2:
        model = F_SSA_Nayana(freq, *parameters_epoch)
        chi2 = np.sum(((flux-model)/(data_epoch['flux_err']))**2)
        dof = len(freq) - len(init_guess)
        red_chi2 = chi2/dof
        print(f"Chi-squared: {chi2:.2f}, Reduced Chi-squared: {red_chi2:.2f}")
        return parameters_epoch, red_chi2
    return parameters_epoch


def two_comp_ls_fit(data, phase_lower, phase_upper, xmin, xmax, comp1_guess, comp2_guess, nu1last, nu2last, offset=0.0, amp_lower=3.0, plot=True,
                    label1='Component 1', label2='Component 2', color1='orange', color2='green', chi2=False, fix_p=None):    
    '''Perform a two component least squares fit assuming SSA from Nayana et al. 2022

    Parameters:
    data: astropy table containing the data to fit
    phase_lower: lower bound of phase to fit
    phase_upper: upper bound of phase to fit
    comp1_guess: initial guess for component 1 parameters [F_p, nu_p, alpha]
    comp2_guess: initial guess for component 2 parameters [F_p, nu_p, alpha]
    nu1last: peak frequency of component 1 from previous epoch
    nu2last: peak frequency of component 2 from previous epoch
    offset: frequency offset to allow for peak frequencies to shift down (default=0.0)
    amp_lower: lower bound on amplitude of each component (default=3.0 mJy)
    fix_p (arr): if not None, fix the spectral index of each component to the specified value (default=None, i.e. free to vary)

    Returns:
    parameters_epoch: best fit parameters for the epoch [F_p1, nu_p1, alpha1, F_p2, nu_p2, alpha2]
    '''
    data_epoch = data[((data['phase']>phase_lower)&(data['phase']<phase_upper))]
    freq = data_epoch['freq']
    flux = data_epoch['flux']

    if fix_p is None:
        fix_p = [None, None]
    p1_fixed, p2_fixed = fix_p[0], fix_p[1]

    # provide good initial guesses
    comp1_g = list(comp1_guess[:2]) if p1_fixed is not None else list(comp1_guess)
    comp2_g = list(comp2_guess[:2]) if p2_fixed is not None else list(comp2_guess)
    init_guess = comp1_g + comp2_g

    # define peak frequencies of previous epoch
    offset = offset
    nu_p1_last = nu1last + offset
    nu_p2_last = nu2last + offset

    # use BOUNDS to enforce that components don't swap/ever move up in frequency
    lower_bounds = (
        ([amp_lower, min(freq)*0.5] if p1_fixed is not None else [amp_lower, min(freq)*0.5, 1.5]) +
        ([amp_lower, min(freq)*0.5] if p2_fixed is not None else [amp_lower, min(freq)*0.5, 1.5])
    )
    upper_bounds = (
        ([np.inf, nu_p1_last] if p1_fixed is not None else [np.inf, nu_p1_last, 5.0]) +
        ([np.inf, nu_p2_last] if p2_fixed is not None else [np.inf, nu_p2_last, 5.0])
    )
    bounds = (lower_bounds, upper_bounds)

    # now use curvefit to perform the linear least squared fitting!
    if p1_fixed is not None or p2_fixed is not None:
        _fp = [p1_fixed, p2_fixed]
        def _model(nu, *free_params):
            full, fi = [], 0
            for pf in _fp:
                full.append(free_params[fi]); fi += 1
                full.append(free_params[fi]); fi += 1
                if pf is None:
                    full.append(free_params[fi]); fi += 1
                else:
                    full.append(pf)
            return F_SSA_Nayana_2comp(nu, *full)
        raw, covariance = curve_fit(_model, freq, flux, p0=init_guess, bounds=bounds, sigma=data_epoch['flux_err'], absolute_sigma=True)
        full_params, fi = [], 0
        for pf in [p1_fixed, p2_fixed]:
            full_params.append(raw[fi]); fi += 1
            full_params.append(raw[fi]); fi += 1
            if pf is None:
                full_params.append(raw[fi]); fi += 1
            else:
                full_params.append(pf)
        parameters_epoch = np.array(full_params)
    else:
        parameters_epoch, covariance = curve_fit(F_SSA_Nayana_2comp, freq, flux, p0=init_guess, bounds=bounds, sigma=data_epoch['flux_err'], absolute_sigma=True)

    if plot:
        # plot the data and the fit
        fig, ax = plt.subplots(dpi=300, figsize=(8,6))
        # plot data with error bars
        ax.errorbar(freq, flux, yerr=data_epoch['flux_err'], fmt='o', label='Data', color='blue')
        # plot best fit curve
        freq_range = np.logspace(np.log10(min(freq)*0.5), np.log10(max(freq)*1.5), 200)
        best_fit = F_SSA_Nayana_2comp(freq_range, *parameters_epoch)
        ax.plot(freq_range, best_fit, label='Best Fit', color='red')
        # plot component curves
        comp1_curve = F_SSA_Nayana(freq_range, parameters_epoch[0], parameters_epoch[1], parameters_epoch[2])
        comp2_curve = F_SSA_Nayana(freq_range, parameters_epoch[3], parameters_epoch[4], parameters_epoch[5])
        ax.plot(freq_range, comp1_curve, label=label1, color=color1, linestyle='--')
        ax.plot(freq_range, comp2_curve, label=label2, color=color2, linestyle='--')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(xmin, xmax)
        #ax.set_ylim(min(flux)*0.5, max(flux)*2)
        ax.set_xlabel('Frequency (GHz)')
        ax.set_ylabel('Flux Density (mJy)')
        ax.legend()
    print("Two component best fit parameters:", parameters_epoch)

    if chi2:
        model = F_SSA_Nayana_2comp(freq, *parameters_epoch)
        chi2 = np.sum(((flux-model)/(data_epoch['flux_err']))**2)
        dof = len(freq) - len(init_guess)
        red_chi2 = chi2/dof
        print(f"Chi-squared: {chi2:.2f}, Reduced Chi-squared: {red_chi2:.2f}")
        return parameters_epoch, red_chi2
    return parameters_epoch


def three_comp_ls_fit(data, phase_lower, phase_upper, xmin, xmax, comp1_guess, comp2_guess, comp3_guess, nu1last, nu2last, nu3last, offset=0.0, amp_lower=3.0, plot=True,
                    label1='Component 1', label2='Component 2', label3='Component 3', color1='orange', color2='green', color3='purple', chi2=False, fix_p=None):    
    '''Perform a three component least squares fit assuming SSA from Nayana et al. 2022

    Parameters:
    data: astropy table containing the data to fit
    phase_lower: lower bound of phase to fit
    phase_upper: upper bound of phase to fit
    xmin: x limit for plotting
    xmax: x limit for plotting
    comp1_guess: initial guess for component 1 parameters [F_p, nu_p, alpha]
    comp2_guess: initial guess for component 2 parameters [F_p, nu_p, alpha]
    comp3_guess: initial guess for component 3 parameters [F_p, nu_p, alpha]
    nu1last: peak frequency of component 1 from previous epoch
    nu2last: peak frequency of component 2 from previous epoch
    nu3last: peak frequency of component 3 from previous epoch
    offset: frequency offset to allow for peak frequencies to shift down (default=0.0)
    amp_lower: lower bound on amplitude of each component (default=3.0 mJy)
    plot: whether to plot the data and the fit (default=True)
    label1: label for component 1 in the plot legend (default='Component 1')
    label2: label for component 2 in the plot legend (default='Component 2')
    label3: label for component 3 in the plot legend (default='Component 3')
    color1: color for component 1 in the plot (default='orange')
    color2: color for component 2 in the plot (default='green')
    color3: color for component 3 in the plot (default='purple')
    chi2: whether to calculate and print chi-squared and reduced chi-squared (default=False)
    fix_p (arr): if not None, fix the spectral index of all components to this value (default=None, i.e. free to vary)

    Returns:
    parameters_epoch: best fit parameters for the epoch [F_p1, nu_p1, alpha1, F_p2, nu_p2, alpha2]
    '''
    data_epoch = data[((data['phase']>phase_lower)&(data['phase']<phase_upper))]
    freq = data_epoch['freq']
    flux = data_epoch['flux']

    if fix_p is None:
        fix_p = [None, None, None]
    p1_fixed, p2_fixed, p3_fixed = fix_p[0], fix_p[1], fix_p[2]

    # provide good initial guesses
    comp1_g = list(comp1_guess[:2]) if p1_fixed is not None else list(comp1_guess)
    comp2_g = list(comp2_guess[:2]) if p2_fixed is not None else list(comp2_guess)
    comp3_g = list(comp3_guess[:2]) if p3_fixed is not None else list(comp3_guess)
    init_guess = comp1_g + comp2_g + comp3_g

    # define peak frequencies of previous epoch
    offset = offset
    nu_p1_last = nu1last + offset
    nu_p2_last = nu2last + offset
    nu_p3_last = nu3last + offset

    # use BOUNDS to enforce that components don't swap/ever move up in frequency
    lower_bounds = (
        ([amp_lower, min(freq)*0.5] if p1_fixed is not None else [amp_lower, min(freq)*0.5, 1.5]) +
        ([amp_lower, min(freq)*0.5] if p2_fixed is not None else [amp_lower, min(freq)*0.5, 1.5]) +
        ([amp_lower, min(freq)*0.5] if p3_fixed is not None else [amp_lower, min(freq)*0.5, 1.5])
    )
    upper_bounds = (
        ([np.inf, nu_p1_last] if p1_fixed is not None else [np.inf, nu_p1_last, 5.0]) +
        ([np.inf, nu_p2_last] if p2_fixed is not None else [np.inf, nu_p2_last, 5.0]) +
        ([np.inf, nu_p3_last] if p3_fixed is not None else [np.inf, nu_p3_last, 5.0])
    )
    bounds = (lower_bounds, upper_bounds)

    # now use curvefit to perform the linear least squared fitting!
    if p1_fixed is not None or p2_fixed is not None or p3_fixed is not None:
        _fp = [p1_fixed, p2_fixed, p3_fixed]
        def _model(nu, *free_params):
            full, fi = [], 0
            for pf in _fp:
                full.append(free_params[fi]); fi += 1
                full.append(free_params[fi]); fi += 1
                if pf is None:
                    full.append(free_params[fi]); fi += 1
                else:
                    full.append(pf)
            return F_SSA_Nayana_3comp(nu, *full)
        raw, covariance = curve_fit(_model, freq, flux, p0=init_guess, bounds=bounds, sigma=data_epoch['flux_err'], absolute_sigma=True)
        full_params, fi = [], 0
        for pf in [p1_fixed, p2_fixed, p3_fixed]:
            full_params.append(raw[fi]); fi += 1
            full_params.append(raw[fi]); fi += 1
            if pf is None:
                full_params.append(raw[fi]); fi += 1
            else:
                full_params.append(pf)
        parameters_epoch = np.array(full_params)
    else:
        parameters_epoch, covariance = curve_fit(F_SSA_Nayana_3comp, freq, flux, p0=init_guess, bounds=bounds, sigma=data_epoch['flux_err'], absolute_sigma=True)

    if plot:
        # plot the data and the fit
        fig, ax = plt.subplots(dpi=300, figsize=(8,6))
        # plot data with error bars
        ax.errorbar(freq, flux, yerr=data_epoch['flux_err'], fmt='o', label='Data', color='blue')
        # plot best fit curve
        freq_range = np.logspace(np.log10(min(freq)*0.5), np.log10(max(freq)*1.5), 200)
        best_fit = F_SSA_Nayana_3comp(freq_range, *parameters_epoch)
        ax.plot(freq_range, best_fit, label='Best Fit', color='red')
        # plot component curves
        comp1_curve = F_SSA_Nayana(freq_range, parameters_epoch[0], parameters_epoch[1], parameters_epoch[2])
        comp2_curve = F_SSA_Nayana(freq_range, parameters_epoch[3], parameters_epoch[4], parameters_epoch[5])
        comp3_curve = F_SSA_Nayana(freq_range, parameters_epoch[6], parameters_epoch[7], parameters_epoch[8])
        ax.plot(freq_range, comp1_curve, label=label1, color=color1, linestyle='--')
        ax.plot(freq_range, comp2_curve, label=label2, color=color2, linestyle='--')
        ax.plot(freq_range, comp3_curve, label=label3, color=color3, linestyle='--')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(xmin, xmax)
        #ax.set_ylim(min(flux)*0.5, max(flux)*2)
        ax.set_xlabel('Frequency (GHz)')
        ax.set_ylabel('Flux Density (mJy)')
        ax.legend()
    print("Three component best fit parameters:", parameters_epoch)

    if chi2:
        model = F_SSA_Nayana_3comp(freq, *parameters_epoch)
        chi2 = np.sum(((flux-model)/(data_epoch['flux_err']))**2)
        dof = len(freq) - len(init_guess)
        red_chi2 = chi2/dof
        print(f"Chi-squared: {chi2:.2f}, Reduced Chi-squared: {red_chi2:.2f}")
        return parameters_epoch, red_chi2
    return parameters_epoch


def calc_params_curvefit(data, model, initial_guess, bounds, n_components=1):
    """
    Find the best fit parameters for either SSA or FFA (optionally time dependent) model using curve_fit.
    These will be supplied as the inital guess for the MCMC fitting. Optionally additive sum of identical
    model components.

    Parameters
    ----------
    data : astropy table or pandas dataframe
        Must contain columns 'freq', 'phase', 'flux', and 'flux_err'.
    model : function
        Model function to fit. Supported forms are either:
          - model(freq, K1, K2, p)
          - model(freq, time, K1, K2, p, a, b)
    initial_guess : tuple/list
        Flattened initial guess for all components.
        Example for 2 time-dependent components:
          (K1_1, K2_1, p_1, a_1, b_1, K1_2, K2_2, p_2, a_2, b_2)
    bounds : tuple
        Tuple of (lower_bounds, upper_bounds), flattened in the same order as initial_guess.
    n_components : int, optional
        Number of additive components to fit.

    Returns
    -------
    results : dict
        Dictionary with one entry per component:
          {
            "component_1": {"K1": (val, err), "K2": (val, err), ...},
            "component_2": {"K1": (val, err), "K2": (val, err), ...},
            ...
          }
    """
    freq = np.asarray(data['freq'], dtype=float)
    time = np.asarray(data['phase'], dtype=float)
    flux = np.asarray(data['flux'], dtype=float)
    flux_err = np.asarray(data['flux_err'], dtype=float)

    initial_guess = np.asarray(initial_guess, dtype=float)
    lower_bounds = np.asarray(bounds[0], dtype=float)
    upper_bounds = np.asarray(bounds[1], dtype=float)

    if len(initial_guess) != len(lower_bounds) or len(initial_guess) != len(upper_bounds):
        raise ValueError("initial_guess and bounds must all have the same flattened length.")

    if len(initial_guess) % n_components != 0:
        raise ValueError(
            f"Length of initial_guess ({len(initial_guess)}) must be divisible by "
            f"n_components ({n_components})."
        )

    n_params_per_component = len(initial_guess) // n_components

    # Choose parameter names based on params/component
    if n_params_per_component == 3:
        param_names = ['K1', 'K2', 'p']
    elif n_params_per_component == 5:
        param_names = ['K1', 'K2', 'p', 'a', 'b']
    else:
        param_names = [f'param_{i+1}' for i in range(n_params_per_component)]

    def call_model(freq, time, params):
        """
        Try time-dependent form first, then non-time-dependent form.
        """
        try:
            return model(freq, time, *params)
        except TypeError:
            return model(freq, *params)

    def wrapped_model(freq, *all_params):
        """
        Sum n_components identical model components additively.
        """
        total = np.zeros_like(freq, dtype=float)

        for i in range(n_components):
            start = i * n_params_per_component
            stop = (i + 1) * n_params_per_component
            comp_params = all_params[start:stop]
            total += call_model(freq, time, comp_params)

        return total

    params, covariance = curve_fit(
        wrapped_model,
        freq,
        flux,
        p0=initial_guess,
        bounds=(lower_bounds, upper_bounds),
        sigma=flux_err,
        absolute_sigma=True
    )

    param_errs = np.sqrt(np.diag(covariance))

    # Unpack results by component
    results = {}
    for i in range(n_components):
        start = i * n_params_per_component
        stop = (i + 1) * n_params_per_component

        comp_params = params[start:stop]
        comp_errs = param_errs[start:stop]

        results[f'component_{i+1}'] = {
            name: (val, err)
            for name, val, err in zip(param_names, comp_params, comp_errs)
        }

    return results


def lnprior(theta):
    # uniform prior
    K1, K2, p, a, b = theta

    if not (0 < K1 < 1e5):
        return -np.inf
    if not (0 < K2 < 1e5):
        return -np.inf
    if not (1.0 < p < 4.0):
        return -np.inf
    if not (-10 < a < 10):
        return -np.inf
    if not (-10 < b < 10):
        return -np.inf

    return 0.0


def lnlike(theta, nu, time, F, F_err, model_type=F_SSA_time):
    K1, K2, p, a, b = theta

    model = model_type(nu, time, K1, K2, p, a, b)
    inv_sigma2 = 1.0/F_err**2

    return -0.5*(np.sum((F-model)**2*inv_sigma2 - np.log(inv_sigma2)))


def lnprob(theta, nu, time, F, F_err, model_type=F_SSA_time):
    K1, K2, p, a, b = theta

    lp = lnprior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + lnlike(theta, nu, time, F, F_err, model_type)


def get_starting_pos(params, nwalkers, ndim=5):
    pos = [np.asarray(params) + 1e-4*np.random.randn(ndim) for i in range(nwalkers)]
    return pos


def run_mcmc(params, data, niters=1000, nthreads=1, nwalkers=200, ndim=5):
    nu = data['freq']
    F = data['flux']
    F_err = data['flux_err']
    time = data['phase']
    
    pos = get_starting_pos(params, nwalkers, ndim=ndim)
    
    sampler = emcee.EnsembleSampler(nwalkers, ndim, lnprob, args=(nu, time, F, F_err),threads=nthreads)
    
    start = timer()
    sampler.run_mcmc(pos, niters)
    end = timer()
    
    print("Computation time: %f s"%(end-start))
    
    return sampler


def get_best_params(chain):
    ndim = chain.shape[2] # 3 in this case
    chain = chain.reshape((-1, ndim))
    # median, +1σ, –1σ
    percentiles = np.percentile(chain, [16, 50, 84], axis=0)
    vals = [(p50, p84 - p50, p50 - p16)
            for p16, p50, p84 in zip(*percentiles)]
    param_names = ['$K_1$', '$K_2$','$p$', '$a$', '$b$']
    param_dict = dict(zip(param_names,vals))
    return param_dict


def load_model_indep_params(config_path):
    """
    Load in model independent parameters from the config file in the directory
    Parameters:
      config_path (str): Path to the config file, should be in the same directory as the data file and the notebook.
    Returns:
      D (float): Distance to the supernova in cm.
      D_scale (float): Distance scale for normalization, in cm.
      nu_p_scale (float): Peak frequency scale for normalization, in GHz.
      F_p_scale (float): Peak flux density scale for normalization, in mJy.
      vel_conv (float): Velocity conversion factor from cm/day to km/s.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        D = config["physical"]["D"]["value"]
        D_scale = config["scales"]["D_scale"]["value"]
        nu_p_scale = config["scales"]["nu_p_scale"]["value"]
        F_p_scale = config["scales"]["F_p_scale"]["value"]
        vel_conv = config["conversion"]["cmday_to_kmsec"]["value"]
    return D, D_scale, nu_p_scale, F_p_scale, vel_conv

#---------------Physical Parameter Calculations---------------#
def B_peak_SSA(p, F_p, D, nu_p, F_p_scale, D_scale, nu_p_scale):
    '''B field calculation for SSA dominated absorption, as from eqn 11 from Chandra 2018'''
    power = (-4 / ((2 * p) + 13))
    B = 0.58 * ((p - 2)**power) * ((F_p/F_p_scale)**(power/2)) * ((D/D_scale)**power) * (nu_p/nu_p_scale)
    return B

def R_peak_SSA(p, F_p, D, nu_p, F_p_scale, D_scale, nu_p_scale):
    '''shock radius for SSA dominated absorption'''
    R = 8.8*10**15 * ((p - 2)**(-1 / ((2 * p) + 13))) * ((F_p/F_p_scale)**((p + 6)/((2 * p) + 13))) * ((D/D_scale)**(((2 * p) + 12)/((2 * p) + 13))) * ((nu_p/nu_p_scale)**(-1))
    return R

def Mdot_peak_SSA(m_H, B, t, v_wind, B_scale, t_scale, v_wind_scale):
    '''mass loss rate at a given epoch for SSA dominated absorption'''
    Mdot = ((6*10**(-7))/(m_H**2)) * ((B/B_scale)**2) * ((t/t_scale)**2) * ((v_wind/v_wind_scale))
    return Mdot

def Mdot_peak_FFA(tau, v_ej, t, T_e, v_wind, v_ej_scale, t_scale, T_e_scale, v_wind_scale):
    '''mass loss rate at a given epoch for FFA dominated absorption, assuming fully, singly ionized wind'''
    Mdot = (4.76 * 10**(-5)) * (tau**(0.5)) * ((v_ej/v_ej_scale)**1.5) * ((t/t_scale)**1.5) * ((T_e/T_e_scale)**0.675) * (v_wind/v_wind_scale)
    return Mdot

def Mdot_peak_mult(nu_p, T_e, v_ej, t):
    '''Mass loss rate considering multiple absorption components from Chandra et al. 2020'''
    vw1 = 2
    Mdot_scale = 10**-3
    Mdot = Mdot_scale * vw1 * (7.5*10**-2) * ((nu_p)**1.06) * ((T_e/(10**4))**0.67) * (v_ej/(10**4)) * ((t/1000)**1.5)
    return Mdot 

def nu_syn(epsilon_B, Mdot, v_wind, t, epsilon_B_scale, Mdot_scale, v_wind_scale):
    '''frequency if synchrotron cooling is dominant at a given epoch'''
    nu_syn = 240.0 * ((epsilon_B/epsilon_B_scale)**(-3.0/2.0)) * ((Mdot/Mdot_scale)**(-3.0/2.0)) * ((v_wind/v_wind_scale)**(3.0/2.0)) * (t/60.0)
    return nu_syn

def t_syn_ratio(epsilon_B, Mdot, v_wind, nu, t, epsilon_B_scale, Mdot_scale, v_wind_scale, nu_scale):
    '''cooling timescale if synchrotron cooling dominant'''
    t_syn_ratio = 2.0 * ((epsilon_B/epsilon_B_scale)**(-3.0/4.0)) * ((Mdot/Mdot_scale)**(-3.0/4.0)) * ((v_wind/v_wind_scale)**(3.0/4.0)) * ((nu/nu_scale)**(-0.5)) * ((t/10.0)**(0.5))
    return t_syn_ratio

def nu_IC(epsilon_B, Mdot, v_wind, v_ej, L_bol, t, epsilon_B_scale, Mdot_scale, v_wind_scale, v_ej_scale, L_bol_scale):
    '''frequency if inverse Compton cooling is dominant at a given epoch'''
    nu_IC = 8.0 * ((epsilon_B/epsilon_B_scale)**(0.5)) * ((Mdot/Mdot_scale)**(0.5)) * ((v_wind/v_wind_scale)**(-0.5)) * ((v_ej/v_ej_scale)**(4.0)) * (L_bol/L_bol_scale) * (t/60.0)
    return nu_IC

def t_IC_ratio(L_bol, epsilon_B, Mdot, v_wind, v_ej, nu, t, L_bol_scale, epsilon_B_scale, Mdot_scale, v_wind_scale, v_ej_scale, nu_scale):
    '''cooling timescale if inverse Compton cooling dominant'''
    t_IC_ratio = 0.18 * ((L_bol/L_bol_scale)**(-1.0)) * ((epsilon_B/epsilon_B_scale)**(1.0/4.0)) * ((Mdot/Mdot_scale)**(1.0/4.0)) * ((v_wind/v_wind_scale)**(-1.0/4.0)) * ((v_ej/v_ej_scale)**(2.0)) * ((nu/nu_scale)**(-0.5)) * ((t/10.0)**(0.5))
    return t_IC_ratio

def t_ffa_optically_thin(t, m, v, nu):
    """timescale for ejecta to become optically thin to FFA, from Lazda et al. 2026 eqn 7
    Parameters:
    t (float): temperature of the ejecta in K, scaled by 10^4 K
    m (float): ejecta mass in solar masses, scaled by 2 solar masses
    v (float): ejecta velocity in km/s, scaled by 300 km/s
    nu (float): frequency in GHz
    Returns:
    t_ffa (float): timescale for ejecta to become optically thin to FFA in years
    """
    temp = (t/10**4)**(-3/10)
    mass = (m/2)**(-1/5)
    velocity = (v/300)**(-1)
    frequency = (nu/1)**(-2/5)
    t_ffa = 470 * temp * mass * velocity * frequency
    return t_ffa