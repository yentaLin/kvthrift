"""Paper figure style: Times serif, 8 pt, column widths 3.25 in (single) and 6.75 in (double)."""

import os

COL1, COL2 = 3.25, 6.75
FORMAT = os.environ.get("FIG_FORMAT", "png")     # png (300 dpi) or pdf (vector)


def paper_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.2, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": True, "grid.color": "#e4e2dc", "grid.linewidth": 0.5,
        "axes.axisbelow": True})
    return plt


def save(fig, out, name):
    fig.savefig(os.path.join(out, f"{name}.{FORMAT}"), dpi=300)


def log_axis(ax, axis="y"):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
