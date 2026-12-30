"""Shared figure helpers of the example scripts (house journal style, PDF only).

Every example figure is drawn at its printed size (full AIAA text width) with
``figstyle`` from the repository root, and saved as a vector PDF in
``example/figures/``.  Colours keep one meaning in every figure:

    Rust (reference integrator)   BLUE        solid
    scipy DOP853 (cross-check)    VERMILLION  dashed
    x / y / z components          VIOLET / GREEN / OLIVE
    position-type errors          GREEN,  velocity-type errors  ORANGE
"""

import logging
import os

import matplotlib

matplotlib.use("Agg")  # the examples only write files
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter

from paths import FIG_DIR, REPO_ROOT  # also puts the repository root on sys.path

import figstyle as FIG  # noqa: E402  (applies the style on import)

# CMU Serif registers as weight 500: silence matplotlib's per-glyph notice.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

W = FIG.AIAA_TW  # full text width of the AIAA journal class [in]

CASE_COLOR = {"Rust": FIG.BLUE, "scipy": FIG.VERMILLION}
CASE_LS = {"Rust": "-", "scipy": "--"}
XYZ = (FIG.VIOLET, FIG.GREEN, FIG.OLIVE)
POS, VEL = FIG.GREEN, FIG.ORANGE
SERIES = (FIG.BLUE, FIG.VERMILLION, FIG.GREEN, FIG.PURPLE, FIG.ORANGE, FIG.SKY,
          FIG.VIOLET, FIG.OLIVE)

# Blocks of the 30-element GUBAS state, for matrix axes.
STATE_EDGES = (3, 6, 9, 12, 21)
STATE_TICKS = (1, 4, 7, 10, 16, 25)
STATE_LABELS = (r"$r$", r"$v$", r"$\omega_A$", r"$\omega_B$", r"$C_c$", r"$C$")


def savefig(fig, name, width=W):
    """Crop to the printed width and write ``example/figures/<name>`` as a PDF (OneDrive-safe)."""
    FIG.fit_width(fig, width)
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    FIG.save(fig, path, bbox_inches="tight")
    plt.close(fig)
    print(f"Plot saved to {os.path.relpath(path, REPO_ROOT)}")


def grid_figure(mosaic, height, width=W, **kw):
    """Constrained-layout figure of a ``subplot_mosaic`` layout."""
    fig, axs = plt.subplot_mosaic(mosaic, figsize=(width, height), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.04, hspace=0.04)
    return fig, axs


def panel_title(ax, text):
    ax.set_title(text, fontsize=FIG.FS_TEXT, loc="left")


def value_grid(ax, log=False):
    """Log or linear value axis with the faint grid below the data."""
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())  # no labels on short log ranges
    else:
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
        ax.yaxis.get_offset_text().set_fontsize(FIG.FS_SMALL)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)


def positive(y):
    """Zero → NaN so that exact agreement leaves a gap on a log axis instead of a spike."""
    y = np.asarray(y, float)
    return np.where(y > 0, y, np.nan)


def state_axes(ax, rows=True, cols=True, color="w", narrow=False):
    """Block ticks and thin separators of the 30-state layout on a matrix image.

    ``narrow`` turns the column labels upright, for panels too narrow to hold
    them side by side.
    """
    if cols:
        ax.set_xticks(STATE_TICKS, STATE_LABELS, rotation=90 if narrow else 0)
        for e in STATE_EDGES:
            ax.axvline(e - 0.5, color=color, lw=0.4)
    if rows:
        ax.set_yticks(STATE_TICKS, STATE_LABELS)
        for e in STATE_EDGES:
            ax.axhline(e - 0.5, color=color, lw=0.4)
    ax.tick_params(length=0, labelsize=FIG.FS_SMALL)


def _power_label(label, v):
    """(scale, label) that keep colour-bar numbers between 0.1 and 1000."""
    e = int(np.floor(np.log10(v))) if v > 0 else 0
    if -1 <= e <= 2:
        return 1.0, label
    return 10.0 ** e, rf"{label}  [$\times 10^{{{e}}}$]"


def matrix(ax, M, label, log=False):
    """A matrix as an image: diverging with symmetric limits, or |M| on a log scale."""
    M = np.asarray(M, float)
    if log:
        A = np.abs(M)
        pos = A[A > 0]
        lo, hi = (pos.min(), pos.max()) if pos.size else (1e-30, 1.0)
        lo = max(lo, hi * 1e-16)
        im = ax.imshow(np.where(A > 0, A, np.nan), cmap=FIG.CMAP_SEQ,
                       norm=LogNorm(vmin=lo, vmax=hi), aspect="auto", interpolation="nearest")
    else:
        v = np.abs(M).max() or 1.0
        scale, label = _power_label(label, v)
        im = ax.imshow(M / scale, cmap=FIG.CMAP_DIV, vmin=-v / scale, vmax=v / scale,
                       aspect="auto", interpolation="nearest")
    cb = ax.figure.colorbar(im, ax=ax, pad=0.02, fraction=0.06)
    cb.set_label(label, fontsize=FIG.FS_NOTE)
    cb.ax.tick_params(labelsize=FIG.FS_SMALL, length=2.0, width=0.4)
    cb.outline.set_linewidth(0.4)
    return im


def time_panel(ax, hours, log=False, xlabel=True):
    """x range and label of a panel over the propagation time."""
    ax.set_xlim(hours[0], hours[-1])
    if xlabel:
        ax.set_xlabel("Time  [h]")
    value_grid(ax, log=log)


def case_key(ax):
    """Handles of the Rust/scipy line styles (neutral colour), for composite legends."""
    return [ax.plot([], [], color="0.35", lw=1.1, ls=CASE_LS[k])[0] for k in ("Rust", "scipy")]


def sensitivity_panel(ax, hours, rust, sci, labels, prefix=""):
    """Per-coefficient sensitivity norms: Rust solid, scipy dashed, one colour per label."""
    handles = []
    for j, lbl in enumerate(labels):
        c = SERIES[j % len(SERIES)]
        handles.append(ax.plot(hours, positive(rust[:, j]), color=c, lw=1.1, zorder=3)[0])
        ax.plot(hours, positive(sci[:, j]), color=shade(c), lw=0.7, ls=CASE_LS["scipy"], zorder=4)
    key = case_key(ax)
    FIG.legend_above(ax, handles + key, [prefix + tex_cs(l) for l in labels] + ["Rust", "scipy"],
                     ncol=4, fontsize=FIG.FS_NOTE, columnspacing=0.8,
                     handlelength=1.4)
    time_panel(ax, hours, log=True)


def shade(c):
    return FIG.shade(c, 0.35)


def tex_cs(label):
    """'C21' → '$C_{21}$'."""
    return rf"${label[0]}_{{{label[1:]}}}$"
