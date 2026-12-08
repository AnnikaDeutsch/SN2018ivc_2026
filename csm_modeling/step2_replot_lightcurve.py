"""
Step 2 diagnostic (CLAUDE_modelling_SOP.md): reformat the pilot/pilot2 lightcurve
plots' legend without rerunning either fit.

Problem: redback's built-in Result.plot_lightcurve() -> Transient.plot_lightcurve()
draws one legend entry per unique frequency band (27 for this dataset) at its
defaults (fontsize_legend=18, legend_cols=2, legend_location='best'). For a
27-frequency dataset that legend block is taller than the axes and completely
covers the plot (data, model curves, and x-axis label all obscured) -- confirmed
by inspecting the existing step2_pilot_lightcurve.png / step2_pilot2_lightcurve.png.

Fix: reload the saved bilby/redback results (posterior + reconstructed transient
come from the saved JSON, per RedbackResult.transient's metadata-reconstruction --
no refit), get the axes back with save=False, strip the built-in in-axes legend,
and redraw it compact and outside the axes (small font, multi-column, anchored to
the right of the plot) so it doesn't overlap the data. Run with:
    conda activate 18ivc_csm && python csm_modeling/step2_replot_lightcurve.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import redback

from step2_radio_only_fit import wind_bpl_radio_multifreq, REPO_ROOT

OUTDIR = REPO_ROOT / 'csm_modeling' / 'outdir'
LABELS = ['step2_pilot', 'step2_pilot2']


def main():
    for label in LABELS:
        result = redback.result.read_in_result(outdir=str(OUTDIR), label=label)
        ax = result.plot_lightcurve(
            model=wind_bpl_radio_multifreq, save=False, show=False,
            # Keep these modest too -- the real fix is moving the legend outside
            # the axes below, but a smaller in-axes legend before that removal
            # avoids briefly rendering the giant one at fontsize 18.
            legend_cols=3, fontsize_legend=7, legend_location='upper left',
        )
        fig = ax.figure

        legend = ax.get_legend()
        handles, labels_ = ax.get_legend_handles_labels()
        if legend is not None:
            legend.remove()
        # Redraw compact, anchored outside the right edge of the axes so it can't
        # overlap the data/model curves or the x-axis label.
        ax.legend(
            handles, labels_, title='Frequency [Hz]', loc='upper left',
            bbox_to_anchor=(1.02, 1.0), fontsize=6, title_fontsize=7, ncol=2,
            frameon=True, borderaxespad=0.,
        )

        filename = str(OUTDIR / f'{label}_lightcurve.png')
        fig.savefig(filename, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved: {filename}")


if __name__ == '__main__':
    main()
