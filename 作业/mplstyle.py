"""Matplotlib style for single-column (3.5 in) engineering data figures.
Usage:  from mplstyle import *;  fig, ax = plt.subplots(figsize=(3.5, 2.4));  ...;  savefig(fig, 'out/name')"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# fill / edge pairs: edge is ~30-40 % darker than fill. Distinct in grayscale.
FILL = {"ours": "#5E7B9E", "ref1": "#CDB690", "ref2": "#9DB3A6", "ref3": "#C3C9D1", "ref4": "#C2A4A8"}
EDGE = {"ours": "#2F4866", "ref1": "#8A7149", "ref2": "#5C7769", "ref3": "#7F8893", "ref4": "#8F7479"}
MARK = ["o", "s", "^", "D", "v"]
HATCH = ["//", "xx", "..", "\\\\", "++"]     # one hatch per series so bars stay distinct in grayscale
AXC = "#2b3440"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.4, "axes.labelsize": 7.4, "axes.titlesize": 7.8, "axes.titleweight": "bold",
    "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, 
    "axes.edgecolor": "#4a525c", "axes.linewidth": .7, "grid.linewidth": .5, "grid.color": "#b8bec6", "grid.linestyle": ":",
    "legend.fontsize": 6.6, "legend.frameon": True, "legend.fancybox": True, "legend.edgecolor": "#9aa1ab", "legend.framealpha": .95,
    "savefig.facecolor": "white", "pdf.fonttype": 42, "hatch.linewidth": .5, "axes.spines.top": True, "axes.spines.right": True,
})

def savefig(fig, stem):
    fig.savefig(stem + ".pdf", bbox_inches="tight", pad_inches=.05)
    fig.savefig(stem + ".png", dpi=450, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)

def bars(ax, x, series, width=.26, labels=True, fs=5.2, fmt="{:.2f}", rotate=None):
    """series: [(key, label, values)] -> grouped bars (fill + darker edge + hatch) with value labels.
    rotate=None: labels turn vertical (90 deg) when there are >= 3 series, so neighbouring labels never collide."""
    n = len(series); rot = (90 if n >= 3 else 0) if rotate is None else rotate
    for j, (k, lab, v) in enumerate(series):
        pos = x + (j - (n - 1) / 2) * width
        ax.bar(pos, v, width, label=lab, color=FILL[k], edgecolor=EDGE[k], linewidth=.7, hatch=HATCH[j % len(HATCH)], zorder=3)
        if labels:
            for p, val in zip(pos, v):
                ax.text(p, val * 1.02, fmt.format(val), ha="center", va="bottom", fontsize=fs, rotation=rot, zorder=4)
    ax.grid(axis="y", zorder=0)

def lines(ax, x, series, band=None, ms=3.8):
    """series: [(key, label, y)]; marker per series, translucent min-max band optional: band={key:(lo,hi)}."""
    for i, (k, lab, y) in enumerate(series):
        if band and k in band:
            ax.fill_between(x, *band[k], color=FILL[k], alpha=.28, linewidth=0, zorder=2)
        ax.plot(x, y, color=EDGE[k], marker=MARK[i % 5], ms=ms, lw=1.5, mfc=FILL[k], mec=EDGE[k], mew=.8, label=lab, zorder=3)
    ax.grid(True, zorder=0)

def ref_line(ax, y=1, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(y, color=AXC, lw=.8, ls="--", zorder=2)

def legend_in(ax, loc="upper left", ncol=1):
    ax.legend(loc=loc, ncol=ncol, columnspacing=.9, handlelength=1.2, borderpad=.4)


def grid(nrows, ncols, h=None, **kw):
    """Single-column multi-panel figure (3.5 in wide). Compact spacing; panels sit side by side, not in a tall strip.
    1x2 -> h 1.75, 1x3 -> 1.6, 2x2 -> 3.3 (default heights). Returns fig, axes (2-D array)."""
    h = h or {(1, 2): 1.75, (1, 3): 1.6, (2, 2): 3.3, (1, 4): 1.5, (2, 3): 3.0}.get((nrows, ncols), 1.7 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5, h), squeeze=False,
                             gridspec_kw={"wspace": .42, "hspace": .62})
    return fig, axes

def headroom(ax, frac=.35, log=False):
    """Raise the upper y limit so bars/curves stay low and the legend and labels have free space above them."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi ** (1 + frac) if log else hi + (hi - lo) * frac)

def subcaption(ax, text, dy=-.30, fs=7.2):
    """'(a) Name' below the panel (not a bare '(a)'). dy is in axes units; make room with grid(hspace) or tick labels."""
    ax.text(.5, dy, text, transform=ax.transAxes, ha="center", va="top", fontsize=fs)

def tag(ax, text, loc="upper left"):
    """Small boxed note inside the frame, e.g. 'higher is better'. Place only where it covers no data."""
    xy = {"upper left": (.03, .96, "left", "top"), "upper right": (.97, .96, "right", "top")}[loc]
    ax.text(xy[0], xy[1], text, transform=ax.transAxes, ha=xy[2], va=xy[3], fontsize=5.8,
            bbox=dict(boxstyle="square,pad=.25", fc="white", ec="#9aa1ab", lw=.5), zorder=6)

def legend_top(ax, ncol=2, **kw):
    """Boxed legend inside the frame, top. For a single-panel figure always keep the legend inside the plot frame."""
    ax.legend(loc="upper center", ncol=ncol, columnspacing=.8, handlelength=1.1, borderpad=.3, **kw)

def legend_fig(fig, ax, ncol=3, gap=.02):
    """One boxed legend directly above the top row of panels (handles from ax). Use when panels are too narrow for their own legend."""
    h, l = ax.get_legend_handles_labels()
    top = max(a.get_position().y1 for a in fig.axes)
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(.5, top + gap), ncol=ncol, columnspacing=.9, handlelength=1.2, borderpad=.4)

def check_overlap(fig):
    """Report overlaps: legend or boxed tag vs bars/lines, legend vs tag, rotated/plain value labels vs other bars. [] = none found.
    Does not replace looking at the rendered PNG."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); bad = []
    for ax in fig.axes:
        lg = ax.get_legend()
        tags = [t for t in ax.texts if t.get_bbox_patch() is not None]
        vals = [t for t in ax.texts if t.get_bbox_patch() is None and t.get_text()]
        arts = [p.get_window_extent(r) for p in ax.patches] + [l.get_window_extent(r) for l in ax.lines if len(l.get_xdata()) > 2]
        boxes = ([("legend", lg.get_window_extent(r))] if lg else []) + [("tag:" + t.get_text()[:14], t.get_window_extent(r)) for t in tags]
        for name, b in boxes:
            if any(b.overlaps(a) for a in arts):
                bad.append((name, "covers data"))
        if lg:
            for t in tags:
                if lg.get_window_extent(r).overlaps(t.get_window_extent(r)):
                    bad.append(("legend", "overlaps tag " + t.get_text()[:14]))
        own = {id(p) for p in ax.patches}
        for t in vals:
            tb = t.get_window_extent(r)
            for p in ax.patches:
                pb = p.get_window_extent(r)
                if tb.overlaps(pb) and tb.y0 < pb.y1 - 1.5 and tb.x0 < pb.x1 - 1.5 and tb.x1 > pb.x0 + 1.5:
                    bad.append(("value label " + t.get_text(), "covers a bar")); break
    return bad
