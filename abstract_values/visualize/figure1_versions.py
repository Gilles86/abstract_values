"""Figure 1 (task and theory): several design versions to choose from.

    PYTHONPATH=. ~/mambaforge/envs/pycortex2/bin/python \
        -m abstract_values.visualize.figure1_versions --version all

Versions
  A  Rendered inflated left hemisphere (pycortex, real fsaverage ROI labels) with the
     population code of each station floating next to it, Cisek (2007) style.
  B  Drawn lateral brain (NIAID NIH BioArt 60, public domain, recoloured) with soft
     coloured regions, one broad dorsal-stream arrow and the insets. The most Cisek-like.
  C  Pipeline: three stations side by side (brain thumbnail -> large code panel), one
     example Gabor tracked through all three, predictions aligned under their station.
  D  Wiring: the ring of V1 units is cut at 0/180 deg and laid onto the value line; the
     lines from each V1 unit to the IPS unit it drives differ between the two mappings.

Inputs (all cached; nothing is recomputed here)
  notes/data/project_status_behaviour_cells.tsv     mapping curves (mean over subjects)
  notes/data/extended_cogmodel_prior_curves.tsv     fitted orientation prior (V1 density)
  notes/data/figure1_predictions.tsv                model predictions (figure1_theory.py)
  notes/figures/fig1_assets/brain_lat128.png/.json  pycortex render (figure1_brain_render
                                                    .main, camera az 128 / alt 72, whole-
                                                    precentral M1 label dropped)
  notes/figures/fig1_assets/brain_svg/              drawn brains + SOURCE.txt (licences)

Outputs: notes/figures/fig1_version_<X>.pdf and .png (200 dpi).
All tuning curves are schematic; unit positions follow the real prior / mapping tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import (Circle, FancyArrowPatch, FancyBboxPatch, Polygon,
                                Rectangle)
from matplotlib.path import Path as MPath

REPO = Path(__file__).resolve().parents[2]
FIGDIR = REPO / "notes/figures"
ASSETS = FIGDIR / "fig1_assets"
CELLS = REPO / "notes/data/project_status_behaviour_cells.tsv"
PRIOR = REPO / "notes/data/extended_cogmodel_prior_curves.tsv"
PRED = REPO / "notes/data/figure1_predictions.tsv"
RENDER = ASSETS / "brain_lat128.png"
NIH = ASSETS / "brain_svg/brain_lateral_nih_bioart60_2400px.png"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Helvetica Neue", "TeX Gyre Heros", "Arial"],
    "font.size": 6.5, "axes.labelsize": 6.5, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.labelpad": 1.5,
    "lines.linewidth": 1.0, "lines.markersize": 3,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
BOLD = dict(fontfamily="Arial", fontweight="bold")
MAPS = ("cdf", "inverse_cdf")
MAP_COL = {"cdf": "#E76F51", "inverse_cdf": "#2A9D8F"}
MAP_LABEL = {"cdf": "Misaligned", "inverse_cdf": "Aligned"}
C_V1 = "#3B5BA5"
C_IPS = {"IPS0": "#E2B3D2", "IPS1-2": "#C064A0", "IPS3-5": "#8A2C6E"}
C_IPS_MAIN = "#8172B2"
C_IPSL = "#A3468A"
C_M1 = "#5D8C3F"
GREY = "0.45"
LGREY = "0.75"
W = 7.25
EX_ORI = 60.0          # example Gabor tracked through the stations


# =============================================================================== data
def mapping_curves():
    """Orientation -> value per mapping: mean over subjects of the per-cell value, plus
    the fixed endpoints (0 deg -> 2 CHF, 180 deg -> 42 CHF)."""
    d = pd.read_csv(CELLS, sep="\t")
    g = d.groupby(["mapping", "orientation"]).value.mean()
    out = {}
    for m in MAPS:
        s = g.loc[m]
        out[m] = (np.r_[0, s.index.to_numpy(float), 180], np.r_[2, s.to_numpy(float), 42])
    return out


def ori_to_val(m, th, curves):
    o, v = curves[m]
    return np.interp(th, o, v)


def prior_curve():
    p = pd.read_csv(PRIOR, sep="\t")
    return p.orientation.to_numpy(), p["median"].to_numpy()


def v1_units(n=20):
    """Preferred orientations at equal-probability quantiles of the fitted prior, and a
    tuning width proportional to the local spacing (deg)."""
    th, pr = prior_curve()
    cdf = np.cumsum(pr)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    q = (np.arange(n) + 0.5) / n
    mu = np.interp(q, cdf, th)
    dens = np.interp(mu, th, pr / np.trapz(pr, th))
    width = 1.0 / (n * dens)           # deg between neighbours
    return mu, width


def ips_units(m, curves, n=14):
    """Preferred values at equal-probability quantiles of the session's value distribution
    (orientations are uniform, so quantile q -> value f(180 q)); log-space width
    proportional to the local spacing."""
    q = (np.arange(n) + 0.5) / n
    mu = ori_to_val(m, 180 * q, curves)
    eps = 0.5 / n
    lo = ori_to_val(m, 180 * np.clip(q - eps, 0, 1), curves)
    hi = ori_to_val(m, 180 * np.clip(q + eps, 0, 1), curves)
    dlog = np.log(np.maximum(hi, 2)) - np.log(np.maximum(lo, 2))
    return mu, np.maximum(dlog, 0.02)


# ============================================================================ helpers
class Canvas:
    """Figure + a full-size axes in inch coordinates for free drawing."""

    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1], zorder=0)
        self.ax.set(xlim=(0, W), ylim=(0, h))
        self.ax.axis("off")
        self.top = self.fig.add_axes([0, 0, 1, 1], zorder=50)
        self.top.set(xlim=(0, W), ylim=(0, h))
        self.top.axis("off")
        self.top.patch.set_alpha(0)

    def axes(self, x, y, w, h, z=10, **kw):
        a = self.fig.add_axes([x / W, y / self.h, w / W, h / self.h], **kw)
        a.set_zorder(z)
        return a

    def graph(self, x, y, w, aspect=0.75, z=10):
        """A data plot with box height = aspect * width (4:3 by default)."""
        a = self.axes(x, y, w, w * aspect, z=z)
        a.set_box_aspect(aspect)
        for s in ("left", "bottom"):
            a.spines[s].set_position(("outward", 2.5))
        return a

    def letter(self, s, x, y):
        self.top.text(x, y, s, fontsize=8, va="top", ha="left", **BOLD)

    def title(self, x, y, s, col="k", ha="left", size=7, ax=None):
        (ax or self.top).text(x, y, s, fontsize=size, va="top", ha=ha, color=col, **BOLD)

    def save(self, name):
        pdf = FIGDIR / f"fig1_version_{name}.pdf"
        self.fig.savefig(pdf, dpi=600)     # rasters (brain) at 600 dpi, not the 100 dpi default
        self.fig.savefig(pdf.with_suffix(".png"), dpi=200)
        plt.close(self.fig)
        print("wrote", pdf)


def blank(ax, xlim, ylim):
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax.axis("off")


def grating(n=200, ori=EX_ORI, sf=4.5, phase=0.4):
    """Gabor as in the task (PsychoPy: ori clockwise, 0 deg = vertical bars)."""
    y, x = np.mgrid[1:-1:n * 1j, -1:1:n * 1j]
    t = np.deg2rad(ori)
    u = x * np.cos(t) - y * np.sin(t)
    env = np.exp(-(x ** 2 + y ** 2) / (2 * 0.38 ** 2))
    g = 0.5 + 0.45 * env * np.sin(2 * np.pi * sf * u / 2 + phase)
    a = np.clip((1 - np.hypot(x, y)) / 0.04, 0, 1)
    return g, a


def ori_glyph(ax, x, y, theta, L, **kw):
    """Short bar at orientation theta (deg; 0 = vertical, clockwise)."""
    t = np.deg2rad(theta)
    dx, dy = 0.5 * L * np.sin(t), 0.5 * L * np.cos(t)
    ax.plot([x - dx, x + dx], [y - dy, y + dy], solid_capstyle="round", **kw)


def gradient_line(ax, xs, ys, cols, lw, z=5, white=True, alpha=1.0):
    seg = np.stack([np.c_[xs[:-1], ys[:-1]], np.c_[xs[1:], ys[1:]]], 1)
    if white:
        ax.plot(xs, ys, color="white", lw=lw + 1.6, solid_capstyle="round", zorder=z - 0.1)
    ax.add_collection(LineCollection(seg, colors=cols[:-1], lw=lw, capstyle="round",
                                     zorder=z, alpha=alpha))


def colour_ramp(stops, n):
    rgb = np.array([to_rgb(c) for c in stops])
    u = np.linspace(0, 1, len(stops))
    uu = np.linspace(0, 1, n)
    return np.stack([np.interp(uu, u, rgb[:, i]) for i in range(3)], 1)


def spline(P, n=300, s=0):
    from scipy.interpolate import splprep, splev
    P = np.asarray(P, float)
    tck, _ = splprep(P.T, s=s, k=min(3, len(P) - 1))
    return np.array(splev(np.linspace(0, 1, n), tck)).T


def fat_arrow(ax, P, w0, w1, stops, alpha=0.55, head=2.2, headlen=0.22, z=4):
    """Broad, tapering, colour-graded arrow along a spline through P (Cisek-style)."""
    c = spline(P, 400)
    d = np.gradient(c, axis=0)
    L = np.cumsum(np.r_[0, np.hypot(*np.diff(c, axis=0).T)])
    cut = np.searchsorted(L, L[-1] - headlen)
    nrm = np.c_[-d[:, 1], d[:, 0]] / np.hypot(d[:, 0], d[:, 1])[:, None]
    w = np.linspace(w0, w1, len(c))[:, None] / 2
    left, right = c + nrm * w, c - nrm * w
    cols = colour_ramp(stops, len(c))
    polys = [np.array([left[i], left[i + 1], right[i + 1], right[i]]) for i in range(cut)]
    ax.add_collection(PolyCollection(polys, facecolors=cols[:cut], edgecolors=cols[:cut],
                                     lw=0.3, alpha=alpha, zorder=z))
    base = c[cut]
    u = d[cut] / np.hypot(*d[cut])
    tip = base + u * headlen
    hn = np.array([-u[1], u[0]])
    hw = w1 * head / 2
    ax.add_patch(Polygon([base + hn * hw, tip, base - hn * hw],
                         fc=cols[-1], ec=cols[-1], lw=0.3, alpha=alpha, zorder=z))


def leader(ax, p0, p1, col="0.55", z=6, dot=True):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=col, lw=0.5, zorder=z)
    if dot:
        ax.plot(*p0, "o", ms=2.2, mfc="white", mec=col, mew=0.6, zorder=z + 0.1)


# ======================================================================= code insets
def draw_ring(ax, n=20, R=1.0, h=0.5, stim=EX_ORI, glyphs=True, show_stim=True,
              col=C_V1, labels=True, lw=0.6):
    """V1: von Mises tuning curves standing radially on a ring (doubled angle, 0 deg top,
    clockwise). Units dense at the cardinals (prior quantiles). Units responding to the
    example stimulus are filled darker."""
    mu, wdt = v1_units(n)
    ax.add_patch(Circle((0, 0), R, fill=False, lw=0.6, ec="0.6", zorder=1))
    srad = np.deg2rad(2 * stim)
    for m_, w_ in zip(mu, wdt):
        c = np.deg2rad(2 * m_)
        kap = 1.0 / np.deg2rad(2 * 0.42 * w_) ** 2
        phi = c + np.linspace(-np.pi, np.pi, 721)
        f = np.exp(kap * (np.cos(phi - c) - 1))
        keep = f > 0.01
        r = R + h * f
        ang = np.pi / 2 - phi          # 0 deg at top, clockwise
        xs, ys = r * np.cos(ang), r * np.sin(ang)
        x0, y0 = R * np.cos(ang), R * np.sin(ang)
        resp = np.exp(kap * (np.cos(srad - c) - 1)) if show_stim else 0
        poly = np.r_[np.c_[xs[keep], ys[keep]], np.c_[x0[keep], y0[keep]][::-1]]
        ax.add_patch(Polygon(poly, fc=col, ec="none", alpha=0.07 + 0.55 * resp, zorder=2))
        ax.plot(xs[keep], ys[keep], color=col, lw=lw, zorder=3)
    if glyphs:
        for t in (0, 45, 90, 135):
            a = np.pi / 2 - np.deg2rad(2 * t)
            rr = R + h + 0.32
            ori_glyph(ax, rr * np.cos(a), rr * np.sin(a), t, 0.28, color="0.35", lw=1.0)
    if labels:
        ax.text(0, 0.12, "0° = 180°", ha="center", va="center", fontsize=5.5, color=GREY)
        ax.text(0, -0.12, "Circular", ha="center", va="center", fontsize=5.5, color=GREY)
    if show_stim:
        a = np.pi / 2 - srad
        ax.plot(0.86 * R * np.cos(a), 0.86 * R * np.sin(a), marker=(3, 0, -np.rad2deg(a) + 90 + 180),
                ms=4, color="k", zorder=5)


def draw_line(ax, m, curves, y0=0.0, h=1.0, n=14, stim=EX_ORI, show_stim=True, lw=0.6,
              label=True, fill_alpha=0.07):
    """IPS: log-Gaussian tuning curves on an ordered value line; units at quantiles of the
    session's value distribution (dense where values are frequent)."""
    mu, dlog = ips_units(m, curves, n)
    v = np.linspace(1.5, 42.5, 600)
    sv = ori_to_val(m, stim, curves)
    col = MAP_COL[m]
    ax.plot([2, 42], [y0, y0], color="0.6", lw=0.6, zorder=1)
    for m_, d_ in zip(mu, dlog):
        s = 0.55 * d_
        f = np.exp(-(np.log(v) - np.log(m_)) ** 2 / (2 * s ** 2))
        keep = f > 0.01
        resp = np.exp(-(np.log(sv) - np.log(m_)) ** 2 / (2 * s ** 2)) if show_stim else 0
        ax.fill_between(v[keep], y0, y0 + h * f[keep], color=col, lw=0,
                        alpha=fill_alpha + 0.5 * resp, zorder=2)
        ax.plot(v[keep], y0 + h * f[keep], color=col, lw=lw, zorder=3)
    if show_stim:
        ax.plot(sv, y0 - 0.12 * h, marker="^", ms=3.5, color="k", zorder=5, clip_on=False)
    if label:
        ax.text(0.5, y0 + 0.45 * h, MAP_LABEL[m], ha="right", va="center", color=col,
                fontsize=6.5)


def value_axis(ax, y, ticks=(2, 22, 42), label="Value (CHF)", tick=0.08, fs=6):
    ax.plot([2, 42], [y, y], color="k", lw=0.6, clip_on=False)
    for t in ticks:
        ax.plot([t, t], [y, y - tick], color="k", lw=0.6, clip_on=False)
        ax.text(t, y - tick - 0.04, f"{t}", ha="center", va="top", fontsize=fs)
    if label:
        ax.text(22, y - tick - 0.3, label, ha="center", va="top", fontsize=6.5)


def draw_slider(ax, bids=None, y=0.0, x0=0.0, x1=1.0, ticks=True, knob=None):
    """Horizontal BDM slider; optional bid markers per mapping (value in CHF)."""
    ax.add_patch(FancyBboxPatch((x0, y - 0.04), x1 - x0, 0.08,
                                boxstyle="round,pad=0,rounding_size=0.04", fc="0.6",
                                ec="none", zorder=2))
    to_x = lambda v: x0 + (v - 2) / 40 * (x1 - x0)
    if ticks:
        for v in (2, 22, 42):
            ax.text(to_x(v), y - 0.14, f"{v}", ha="center", va="top", fontsize=5.5,
                    color=GREY)
        ax.text(x1 + 0.09, y - 0.14, "CHF", ha="left", va="top", fontsize=5.5, color=GREY)
    if knob is not None:
        ax.add_patch(FancyBboxPatch((to_x(knob) - 0.018, y - 0.16), 0.036, 0.32,
                                    boxstyle="round,pad=0,rounding_size=0.01", fc="0.15",
                                    ec="none", zorder=3))
    if bids:
        for k, (m, b) in enumerate(bids.items()):
            ax.plot(to_x(b), y + 0.14, marker="v", ms=4.5, color=MAP_COL[m], zorder=4)


# ============================================================================== task
def draw_task(ax, sw=1.0, sh=0.72, gap=0.32, ori=EX_ORI, fs=6.5, caption=True):
    """Two screens: Gabor, then the bid slider. Inch-like units; returns width used."""
    g, a = grating(ori=ori)
    for k in range(2):
        x = k * (sw + gap)
        ax.add_patch(FancyBboxPatch((x, 0), sw, sh, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="0.5", ec="0.3", lw=0.5, zorder=1))
    d = sh * 0.86
    rgba = np.dstack([g, g, g, a])
    ax.imshow(rgba, extent=(sw / 2 - d / 2, sw / 2 + d / 2, sh / 2 - d / 2, sh / 2 + d / 2),
              zorder=2, interpolation="bilinear")
    x = sw + gap
    ax.add_patch(Rectangle((x + 0.12, sh / 2 - 0.018), sw - 0.24, 0.036, fc="0.78", lw=0,
                           zorder=2))
    ax.add_patch(Rectangle((x + 0.12 + 0.3 * (sw - 0.24) - 0.012, sh / 2 - 0.08), 0.024,
                           0.16, fc="0.12", lw=0, zorder=3))
    ax.text(x + 0.12, sh / 2 - 0.1, "2", ha="center", va="top", fontsize=5, color="0.9")
    ax.text(x + sw - 0.12, sh / 2 - 0.1, "42", ha="center", va="top", fontsize=5,
            color="0.9")
    ax.add_patch(FancyArrowPatch((sw + 0.05, sh / 2), (x - 0.05, sh / 2), arrowstyle="-|>",
                                 mutation_scale=7, lw=0.7, color="k"))
    if caption:
        ax.text(sw / 2, -0.06, "Gabor (0–180°)", ha="center", va="top", fontsize=fs)
        ax.text(x + sw / 2, -0.06, "Bid its value (CHF)", ha="center", va="top", fontsize=fs)
    return 2 * sw + gap


def draw_mappings(ax, curves, rug=True, ex=True, labels=True):
    for m in MAPS:
        o, v = curves[m]
        ax.plot(o, v, color=MAP_COL[m], lw=1.0, zorder=3)
        ax.plot(o[1:-1], v[1:-1], "o", ms=1.6, color=MAP_COL[m], zorder=3)
    if rug:
        for k, m in enumerate(MAPS):
            vv = curves[m][1][1:-1]
            xr = 186 + 7 * k
            ax.hlines(vv, xr, xr + 5, color=MAP_COL[m], lw=0.6, clip_on=False)
    if ex:
        for m in MAPS:
            sv = ori_to_val(m, EX_ORI, curves)
            ax.plot([EX_ORI, EX_ORI, 0], [0, sv, sv], color=MAP_COL[m], lw=0.5,
                    ls=(0, (2, 1.5)), zorder=2)
    if labels:
        ax.text(4, 36, "Misaligned", color=MAP_COL["cdf"], fontsize=6.3)
        ax.text(176, 6, "Aligned", color=MAP_COL["inverse_cdf"], fontsize=6.3, ha="right")
    ax.set(xlim=(0, 180), ylim=(0, 44), xticks=[0, 90, 180], yticks=[2, 22, 42],
           xlabel="Orientation (deg)", ylabel="Value (CHF)")


def draw_predictions(axs, compact=False):
    pred = pd.read_csv(PRED, sep="\t")
    th, pr = prior_curve()
    kap = pred.kappa_r_median.iloc[0]
    sd = np.rad2deg(1 / np.sqrt(kap)) / 2 / pr
    d1, d2, d3 = axs
    d1.plot(th, sd, color=C_V1, lw=1.0)
    d1.set(ylabel="Orientation SD (deg)", xlim=(0, 180), xticks=[0, 90, 180], ylim=(0, 7),
           yticks=[0, 3, 6])
    d1.text(90, 7.6, "Same for both", color=C_V1, fontsize=5.8, ha="center", va="bottom")
    v = pred[pred.condition == "value_only"]
    for m in MAPS:
        g = v[v.mapping == m].sort_values("orientation")
        d2.plot(g.orientation, g.predicted_sd, color=MAP_COL[m], lw=1.0)
        g3 = g[(g.orientation >= 65) & (g.orientation <= 115)]
        d3.plot(g3.orientation, g3.bias, "-o", ms=1.6, color=MAP_COL[m], lw=1.0)
    d2.set(ylabel="Bid SD (CHF)", xlim=(0, 180), xticks=[0, 90, 180], ylim=(0, 3.6),
           yticks=[0, 1, 2, 3])
    d3.axhline(0, color="0.75", lw=0.5, ls="--", zorder=0)
    d3.set(ylabel="Bias (CHF)", xlim=(62, 118), xticks=[65, 90, 115], yticks=[-0.5, 0, 0.5],
           ylim=(-0.8, 0.8))
    for a in axs:
        a.set_xlabel("Orientation (deg)")


def mapping_key(ax, x, y, dy=0.13, fs=6.3, lw=1.0):
    for k, m in enumerate(MAPS):
        yy = y - k * dy
        ax.plot([x, x + 0.16], [yy, yy], color=MAP_COL[m], lw=lw)
        ax.text(x + 0.21, yy, MAP_LABEL[m], color=MAP_COL[m], fontsize=fs, va="center")


# ============================================================================ brains
def load_render(path=RENDER):
    """Cached pycortex render, with a clean anti-aliased silhouette and a thin outline
    (the render's semi-transparent rim pixels are noisy)."""
    from scipy.ndimage import binary_erosion, gaussian_filter
    img = plt.imread(path).copy()
    a = img[..., 3]
    inside = a > 0.5
    rim = inside & ~binary_erosion(inside, iterations=3)
    rgb = img[..., :3]
    rgb[rim] = 0.42
    alpha = np.clip(gaussian_filter(inside.astype(float), 0.7) * 1.6 - 0.3, 0, 1)
    img = np.dstack([rgb, alpha])
    c = json.loads(path.with_suffix(".json").read_text())
    pts = {k: (v["x"], v["y"]) for k, v in c.items()
           if isinstance(v, dict) and v.get("x") is not None}
    return img, pts


def example_key(ax, x, y, fs=5.8, text="Example Gabor (60°)"):
    for k, m in enumerate(MAPS):
        ax.plot(x + 0.05 + 0.1 * k, y, marker="v", ms=4, color=MAP_COL[m], ls="none")
    ax.text(x + 0.28, y, text, fontsize=fs, color=GREY, va="center")


# drawn brain (NIH BioArt 60) landmarks, in image fractions (x right, y up, y in 0..H/W)
NIH_PTS = {"V1": (0.962, 0.385), "IPS0": (0.845, 0.585), "IPS1-2": (0.765, 0.645),
           "IPS3-5": (0.680, 0.672), "M1 hand": (0.468, 0.735)}


def drawn_brain(shade="cool"):
    """NIH BioArt brain, recoloured to a neutral grey line drawing, with soft coloured
    regions multiplied in (so the gyri stay visible through the colour)."""
    from scipy.ndimage import gaussian_filter
    im = plt.imread(NIH)
    im = im[::2, ::2]
    H, Wd = im.shape[:2]
    a = im[..., 3]
    lum = im[..., :3] @ np.array([0.3, 0.59, 0.11])
    lo, hi = np.percentile(lum[a > 0.5], [1, 99])
    t = np.clip((lum - lo) / (hi - lo), 0, 1) ** 0.8
    dark = np.array(to_rgb("#5E6470"))
    light = np.array(to_rgb("#F4F4F2"))
    rgb = dark + t[..., None] * (light - dark)
    yy, xx = np.mgrid[0:H, 0:Wd]
    X, Y = xx / Wd, (H - yy) / Wd

    def blob(cx, cy, rx, ry, ang=0, sig=6):
        ca, sa = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        u = ((X - cx) * ca + (Y - cy) * sa) / rx
        v = (-(X - cx) * sa + (Y - cy) * ca) / ry
        return gaussian_filter((u ** 2 + v ** 2 <= 1).astype(float), sig)

    regions = [
        (blob(0.985, 0.38, 0.05, 0.10, 0), C_V1, 0.85),
        (blob(0.845, 0.585, 0.042, 0.028, -40, 4), "#D79BC4", 0.95),
        (blob(0.765, 0.645, 0.048, 0.026, -18, 4), C_IPS["IPS1-2"], 0.9),
        (blob(0.678, 0.672, 0.048, 0.025, -5, 4), C_IPS["IPS3-5"], 0.9),
        (blob(0.468, 0.735, 0.026, 0.05, -25), C_M1, 0.85),
    ]
    shade = (0.6 + 0.4 * t)[..., None]          # keep the drawing's grooves
    for m, c, s in regions:
        w_ = s * m[..., None]
        rgb = (1 - w_) * rgb + w_ * np.array(to_rgb(c)) * shade
    return np.dstack([np.clip(rgb, 0, 1), a]), Wd, H


def place_image(ax, img, x, y, w, z=2):
    """imshow into inch-coordinate axes; returns the image height in inches."""
    h = w * img.shape[0] / img.shape[1]
    ax.imshow(img, extent=(x, x + w, y, y + h), zorder=z, interpolation="antialiased")
    return h, None

# ================================================ versions A and B, read left to right
def top_strip(cv, curves, T):
    ax = cv.ax
    cv.letter("a", 0.0, T)
    cv.title(0.16, T - 0.01, "Task")
    at = cv.axes(0.12, T - 1.08, 1.85, 0.8)
    blank(at, (-0.02, 2.36), (-0.32, 0.76))
    draw_task(at)
    at.text(1.17, -0.33, "BDM auction: bidding the true value pays best", ha="center",
            va="top", fontsize=5.6, color=GREY)
    cv.letter("b", 2.3, T)
    cv.title(2.46, T - 0.01, "Two value mappings, one per session")
    ab = cv.graph(2.78, T - 1.15, 1.05)
    draw_mappings(ab, curves)
    ax.text(4.42, T - 0.3, "Both rise from 2 to 42 CHF with 90° = 22 CHF.\n"
            "They differ in where values are dense\n(ticks at right): at the obliques "
            "(Misaligned)\nor at the cardinals (Aligned).", fontsize=6, color=GREY,
            va="top", linespacing=1.25)
    mapping_key(ax, 4.42, T - 1.0)
    example_key(ax, 5.62, T - 1.0)


def left_to_right(kind):
    """Brain mirrored so the occipital pole is on the left: stimulus -> V1 -> IPS -> M1 ->
    bid runs left to right, the order the figure is read in."""
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=1.7, foreground="white")]
    cv = Canvas(5.5)
    ax = cv.ax
    curves = mapping_curves()
    T = cv.h - 0.03
    top_strip(cv, curves, T)
    top = 3.97
    cv.letter("c", 0.0, top)
    cv.title(0.16, top - 0.01, "Each station codes its own space efficiently: a ring in V1 "
             "becomes a line in IPS")

    if kind == "A":
        img, pts = load_render()
        img = img[:, ::-1]
        bw, bx, by = 2.9, 2.35, 0.05
        bh, _ = place_image(ax, img, bx, by, bw)
        P = {k: np.array((bx + (1 - v[0]) * bw, by + v[1] * bh)) for k, v in pts.items()}
        P["V1"] = np.array((bx + 0.025 * bw, by + 0.2 * bh))
        path = [P["V1"] + (0.03, 0.02), P["IPS0"] + (0.12, -0.05),
                P["IPS1-2"] + (0.2, -0.03), P["IPS3-5"] + (0.4, -0.1),
                P["M1 hand"] + (-0.15, -0.18)]
        fat_arrow(ax, path, 0.05, 0.14, [C_V1, C_IPS["IPS1-2"], C_IPS["IPS3-5"], C_M1],
                  alpha=0.85, headlen=0.17, head=1.9, z=5)
        for k in ("IPS0", "IPS1-2", "IPS3-5"):
            ax.text(P[k][0] - 0.14, P[k][1], k.replace("-", "–"), fontsize=5.5,
                    color=C_IPS[k] if k != "IPS0" else "#B46A9C", va="center", ha="right",
                    zorder=7, path_effects=halo, **BOLD)
        note = "Left hemisphere, mirrored;\ninflated (fsaverage)"
    else:
        img, Wd, H = drawn_brain()
        img = img[:, ::-1]
        bw, bx, by = 3.3, 2.3, 0.05
        bh, _ = place_image(ax, img, bx, by, bw)
        P = {k: np.array((bx + (1 - v[0]) * bw, by + v[1] * bw)) for k, v in NIH_PTS.items()}
        path = [P["V1"] + (0.04, 0.14), P["IPS0"] + (-0.06, 0.24), P["IPS1-2"] + (0.0, 0.27),
                P["IPS3-5"] + (0.15, 0.24), P["M1 hand"] + (-0.08, 0.08)]
        fat_arrow(ax, path, 0.05, 0.15, [C_V1, C_IPS["IPS0"], C_IPS["IPS1-2"],
                                         C_IPS["IPS3-5"], C_M1],
                  alpha=0.6, headlen=0.2, head=1.7, z=5)
        lab = dict(fontsize=5.5, zorder=7, path_effects=halo, ha="center", va="top", **BOLD)
        ax.text(P["IPS0"][0] - 0.12, P["IPS0"][1] - 0.06, "IPS0", color="#B46A9C", **lab)
        ax.text(P["IPS1-2"][0], P["IPS1-2"][1] - 0.08, "IPS1–2", color=C_IPS["IPS1-2"], **lab)
        ax.text(P["IPS3-5"][0] + 0.1, P["IPS3-5"][1] - 0.08, "IPS3–5", color=C_IPS["IPS3-5"],
                **lab)
        note = "Drawing: NIAID NIH BioArt (public domain)"

    # stimulus (far left) -> V1
    g, a = grating()
    gx, gy = 0.55, 0.42
    ax.imshow(np.dstack([g, g, g, a]), extent=(gx - 0.2, gx + 0.2, gy - 0.2, gy + 0.2),
              zorder=6)
    ax.text(gx + 0.26, gy, "Gabor", ha="left", va="center", fontsize=6)
    ax.add_patch(FancyArrowPatch((gx + 0.62, gy), P["V1"] + (-0.05, -0.04),
                                 arrowstyle="-|>", mutation_scale=7, lw=0.7, color="k",
                                 connectionstyle="arc3,rad=0.15", zorder=6))

    # V1 inset (left)
    a1 = cv.axes(0.2, 0.95, 1.4, 1.4, z=12)
    blank(a1, (-1.95, 1.95), (-1.95, 1.95))
    draw_ring(a1)
    cv.title(0.9, 2.82, "V1: orientation", col=C_V1, ha="center")
    ax.text(0.9, 2.66, "A ring; units dense\nat the cardinals", ha="center", va="top",
            fontsize=6, color=C_V1, linespacing=1.15)
    leader(ax, P["V1"], (1.5, 1.45))

    # IPS inset (above the brain, middle)
    a2 = cv.axes(2.45, 2.83, 2.1, 0.92, z=12)
    a2.set(xlim=(-11, 44), ylim=(-0.85, 2.4))
    a2.axis("off")
    draw_line(a2, "cdf", curves, y0=1.25, h=0.95)
    draw_line(a2, "inverse_cdf", curves, y0=0.0, h=0.95)
    value_axis(a2, -0.35, label=None, tick=0.1, fs=5.8)
    a2.text(43.5, -0.5, "CHF", ha="left", va="top", fontsize=5.8)
    cv.title(4.85, 3.7, "IPS: value", col=C_IPSL, ha="left")
    ax.text(4.85, 3.53, "An ordered line; units\ndense where the session's\nvalues are dense",
            ha="left", va="top", fontsize=6, color=C_IPSL, linespacing=1.15)
    leader(ax, P["IPS1-2"], (3.55, 2.86))

    # M1 inset (right): the bid
    a3 = cv.axes(5.6, 1.85, 1.45, 0.58, z=12)
    blank(a3, (-0.1, 1.3), (-0.4, 0.4))
    draw_slider(a3, bids={m: ori_to_val(m, EX_ORI, curves) for m in MAPS})
    cv.title(6.3, 2.88, "M1 hand: the bid", col=C_M1, ha="center")
    ax.text(6.3, 2.72, "Moves the slider", ha="center", va="top", fontsize=6, color=C_M1)
    leader(ax, P["M1 hand"], (5.62, 2.2))
    ax.text(W - 0.03, 0.04, note, fontsize=4.8, color="0.55", ha="right", va="bottom",
            linespacing=1.15)
    cv.save(kind)


def version_A():
    left_to_right("A")



# =========================================================================== version B
# Drawn brain (NIH BioArt, vector source rasterised at 2400 px). Region centres were
# checked against the drawing's sulci and MNI proportions (2026-12-17):
#   central sulcus = the sulcus through (0.585, 0.70) -> (0.52, 0.58); hand knob on the
#   precentral gyrus just in front of it (MNI y = -22 -> x ~ 0.53).
#   IPS = the sulcus leaving the postcentral sulcus at (0.64, 0.665) and running back to
#   the transverse occipital sulcus; Wang IPS3-5 anterior (MNI y ~ -55), IPS1-2 middle
#   (y ~ -70), IPS0 at the posterior end next to V3A (y ~ -80).
#   V1 = the occipital pole; on a lateral view only its tip is visible.
NIH_HI = ASSETS / "brain_svg/brain_lateral_nih_bioart60_2400px.png"
NIH_REG = {   # name: (cx, cy, rx, ry, angle) in image-width fractions, occipital pole right
    "V1": (0.985, 0.375, 0.045, 0.09, 0),
    "IPS0": (0.865, 0.603, 0.040, 0.020, -22),
    "IPS1-2": (0.785, 0.640, 0.042, 0.020, -20),
    "IPS3-5": (0.703, 0.668, 0.042, 0.020, -4),
    "M1 hand": (0.530, 0.680, 0.020, 0.042, -30),
}
REG_COL = {"V1": C_V1, "IPS0": "#D79BC4", "IPS1-2": C_IPS["IPS1-2"],
           "IPS3-5": C_IPS["IPS3-5"], "M1 hand": C_M1}


def drawn_brain_hi():
    from scipy.ndimage import gaussian_filter
    im = plt.imread(NIH_HI)
    H, Wd = im.shape[:2]
    a = im[..., 3]
    lum = im[..., :3] @ np.array([0.3, 0.59, 0.11])
    lo, hi = np.percentile(lum[a > 0.5], [1, 99])
    t = np.clip((lum - lo) / (hi - lo), 0, 1) ** 0.8
    dark, light = np.array(to_rgb("#6B717C")), np.array(to_rgb("#F6F6F4"))
    rgb = dark + t[..., None] * (light - dark)
    yy, xx = np.mgrid[0:H, 0:Wd]
    X, Y = xx / Wd, (H - yy) / Wd
    s = Wd / 1200
    shade = (0.62 + 0.38 * t)[..., None]
    for k, (cx, cy, rx, ry, ang) in NIH_REG.items():
        ca, sa = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        u = ((X - cx) * ca + (Y - cy) * sa) / rx
        v = (-(X - cx) * sa + (Y - cy) * ca) / ry
        m = gaussian_filter((u ** 2 + v ** 2 <= 1).astype(float), 4 * s)[..., None]
        if k == "V1":
            m = m * a[..., None]
        rgb = (1 - 0.9 * m) * rgb + 0.9 * m * np.array(to_rgb(REG_COL[k])) * shade
    return np.dstack([np.clip(rgb, 0, 1), a]), Wd, H


def ring_code(ax, n=16, R=1.0, h=0.5, stim=EX_ORI):
    """V1: one von Mises tuning curve per unit, standing on a ring (doubled angle, 0 deg
    at the top, clockwise). Preferred orientations at quantiles of the orientation prior,
    so units are dense at the cardinals; each width follows the local spacing."""
    mu, wdt = v1_units(n)
    srad = np.deg2rad(2 * stim)
    ax.add_patch(Circle((0, 0), R, fc="white", ec="0.55", lw=0.6, zorder=1))
    order = np.argsort([np.exp(np.cos(srad - np.deg2rad(2 * m)) - 1) for m in mu])
    for i in order:
        c = np.deg2rad(2 * mu[i])
        kap = 1.0 / np.deg2rad(2 * 0.3 * wdt[i]) ** 2
        phi = c + np.linspace(-np.pi, np.pi, 721)
        f = np.exp(kap * (np.cos(phi - c) - 1))
        keep = f > 0.02
        ang = np.pi / 2 - phi
        r = R + h * f
        xs, ys = r * np.cos(ang), r * np.sin(ang)
        x0, y0 = R * np.cos(ang), R * np.sin(ang)
        resp = np.exp(kap * (np.cos(srad - c) - 1))
        poly = np.r_[np.c_[xs[keep], ys[keep]], np.c_[x0[keep], y0[keep]][::-1]]
        ax.add_patch(Polygon(poly, fc=C_V1, ec="none", alpha=0.05 + 0.5 * resp, zorder=2))
        ax.plot(xs[keep], ys[keep], color=C_V1, lw=0.5, zorder=2)
    # Bars every 22.5 deg of orientation (45 deg around the ring): the bar turns half as
    # fast as the ring, so one full turn of the ring is one half turn of the bar.
    rr = R + h + 0.27
    for t in np.arange(0, 180, 22.5):
        a = np.pi / 2 - np.deg2rad(2 * t)
        main = t % 45 == 0
        ori_glyph(ax, rr * np.cos(a), rr * np.sin(a), t, 0.24 if main else 0.17,
                  color="0.25" if main else "0.55", lw=1.0 if main else 0.7)
        if main:
            rl = rr + 0.3
            ax.text(rl * np.cos(a), rl * np.sin(a), f"{t:.0f}°", ha="center", va="center",
                    fontsize=5.2, color="0.35")
    a = np.pi / 2 - srad
    ax.plot(R * np.cos(a), R * np.sin(a), marker="o", ms=3.2, color="k", zorder=6)
    ax.text(0, 0.12, "Once around", ha="center", va="center", fontsize=5.5, color=GREY)
    ax.text(0, -0.1, "= 180° of tilt", ha="center", va="center", fontsize=5.5, color=GREY)


def half_ring_code(ax, n=16, R=1.0, h=0.5, stim=EX_ORI):
    """V1 on a half circle (a protractor): orientation theta sits at angle theta, 0 deg on
    the left, 90 deg on top, 180 deg on the right, so no angle doubling. The wrap
    (180 deg = 0 deg) is drawn as a dashed closing arc underneath. Units: von Mises in
    orientation (period 180), dense at the cardinals; a unit near 0/180 shows at both ends."""
    mu, wdt = v1_units(n)
    th = np.linspace(0, 180, 721)
    pos = np.pi - np.deg2rad(th)                     # angle on the half circle
    ax.plot(R * np.cos(pos), R * np.sin(pos), color="0.55", lw=0.6, zorder=1)
    # closing arc: 180 deg wraps back to 0 deg
    cl = np.linspace(0, -np.pi, 200)
    rc = 0.35
    ax.plot(R * np.cos(cl), rc * np.sin(cl), color="0.55", lw=0.6, ls=(0, (2, 1.5)),
            zorder=1)
    ax.text(0, -rc - 0.12, "180° = 0°", ha="center", va="top", fontsize=5.3, color=GREY)
    srad = np.deg2rad(stim)
    resp_of = lambda c, kap: np.exp(kap * (np.cos(2 * (srad - c)) - 1))
    units = []
    for i in range(n):
        c = np.deg2rad(mu[i])
        kap = 1.0 / np.deg2rad(2 * 0.3 * wdt[i]) ** 2
        units.append((resp_of(c, kap), c, kap))
    for resp, c, kap in sorted(units, key=lambda u: u[0]):
        f = np.exp(kap * (np.cos(2 * (np.deg2rad(th) - c)) - 1))
        keep = f > 0.02
        # split into contiguous runs (a unit at 0/180 has one run at each end)
        idx = np.flatnonzero(keep)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if idx.size else []
        for rn in runs:
            r = R + h * f[rn]
            xs, ys = r * np.cos(pos[rn]), r * np.sin(pos[rn])
            x0, y0 = R * np.cos(pos[rn]), R * np.sin(pos[rn])
            poly = np.r_[np.c_[xs, ys], np.c_[x0, y0][::-1]]
            ax.add_patch(Polygon(poly, fc=C_V1, ec="none", alpha=0.05 + 0.5 * resp,
                                 zorder=2))
            ax.plot(xs, ys, color=C_V1, lw=0.5, zorder=2)
    rr = R + h + 0.22
    for t in np.arange(0, 180.1, 22.5):
        a = np.pi - np.deg2rad(t)
        main = t % 45 == 0
        ori_glyph(ax, rr * np.cos(a), rr * np.sin(a), t, 0.24 if main else 0.17,
                  color="0.25" if main else "0.55", lw=1.0 if main else 0.7)
        if main:
            rl = rr + 0.27
            ax.text(rl * np.cos(a), rl * np.sin(a), f"{t:.0f}°", ha="center", va="center",
                    fontsize=5.2, color="0.35")
    a = np.pi - srad
    ax.plot(R * np.cos(a), R * np.sin(a), marker="o", ms=3.2, color="k", zorder=6)


def line_code(ax, m, curves, y0=0.0, h=1.0, n=12, stim=EX_ORI):
    """IPS: log-Gaussian tuning curves on an ordered value line; preferred values at
    quantiles of this session's value distribution (dense where values are frequent)."""
    mu, dlog = ips_units(m, curves, n)
    v = np.linspace(1.5, 42.5, 800)
    sv = ori_to_val(m, stim, curves)
    col = MAP_COL[m]
    ax.plot([2, 42], [y0, y0], color="0.55", lw=0.6, zorder=1)
    sd = np.maximum(0.5 * mu * dlog, 0.9)        # CHF; narrow where values are dense
    resp = np.exp(-(sv - mu) ** 2 / (2 * sd ** 2))
    for i in np.argsort(resp):
        f = np.exp(-(v - mu[i]) ** 2 / (2 * sd[i] ** 2))
        keep = f > 0.02
        ax.fill_between(v[keep], y0, y0 + h * f[keep], color="white", lw=0, zorder=2)
        ax.fill_between(v[keep], y0, y0 + h * f[keep], color=col, lw=0,
                        alpha=0.06 + 0.5 * resp[i], zorder=2)
        ax.plot(v[keep], y0 + h * f[keep], color=col, lw=0.5, zorder=2)
    ax.plot(sv, y0, marker="o", ms=3, color="k", zorder=5, clip_on=False)
    ax.text(0.8, y0 + 0.35 * h, MAP_LABEL[m], ha="right", va="center", color=col,
            fontsize=6.2)


def screen(ax, x, y, w, h, kind, curves=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="0.5", ec="0.3", lw=0.5, zorder=3))
    cx, cy = x + w / 2, y + h / 2
    if kind == "gabor":
        g, a = grating()
        d = h * 0.86
        ax.imshow(np.dstack([g, g, g, a]), extent=(cx - d / 2, cx + d / 2, cy - d / 2,
                                                   cy + d / 2), zorder=4)
    elif kind == "fix":
        ax.plot(cx, cy, "+", color="white", ms=4, mew=0.8, zorder=4)
    else:
        ax.add_patch(Rectangle((x + 0.08, cy - 0.012), w - 0.16, 0.024, fc="0.8", lw=0,
                               zorder=4))
        ax.add_patch(Rectangle((x + 0.08 + 0.3 * (w - 0.16) - 0.01, cy - 0.06), 0.02, 0.12,
                               fc="0.1", lw=0, zorder=5))
        ax.text(x + 0.08, cy - 0.07, "2", ha="center", va="top", fontsize=4.5, color="0.92",
                zorder=5)
        ax.text(x + w - 0.08, cy - 0.07, "42", ha="center", va="top", fontsize=4.5,
                color="0.92", zorder=5)


def version_B():
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    cv = Canvas(4.95)
    ax = cv.ax
    curves = mapping_curves()
    T = cv.h - 0.02

    # ---------------------------------------------------------------- a: design
    cv.letter("a", 0.0, T)
    cv.title(0.16, T - 0.01, "Bid on the value of an oriented grating")
    sw, sh, gap, y0 = 0.62, 0.44, 0.13, T - 0.72
    for k, (kind, lab) in enumerate([("gabor", "Grating, 1.5 s"), ("fix", "Delay, 4–5.5 s"),
                                     ("bid", "Bid, 3.5 s")]):
        x = 0.1 + k * (sw + gap)
        screen(ax, x, y0, sw, sh, kind)
        ax.text(x + sw / 2, y0 - 0.05, lab, ha="center", va="top", fontsize=6)
        if k:
            ax.add_patch(FancyArrowPatch((x - gap + 0.02, y0 + sh / 2), (x - 0.02, y0 + sh / 2),
                                         arrowstyle="-|>", mutation_scale=5, lw=0.6,
                                         color="k", zorder=5))
    ax.text(2.3, y0 + sh, "Auction (BDM):\nbidding the true\nvalue pays best",
            fontsize=5.8, color=GREY, va="top", linespacing=1.15)
    # sessions
    ys = y0 - 0.42
    ax.text(0.1, ys + 0.06, "Two days, one mapping each (order counterbalanced)",
            fontsize=6, va="bottom")
    for k, m in enumerate(MAPS):
        yy = ys - 0.2 - k * 0.24
        ax.text(0.1, yy, f"Day {k + 1}", fontsize=6, va="center")
        c = np.array(to_rgb(MAP_COL[m]))
        ax.add_patch(FancyBboxPatch((0.48, yy - 0.09), 0.95, 0.18,
                                    boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=0.25 * c + 0.75, ec="none", zorder=2))
        ax.add_patch(FancyBboxPatch((1.48, yy - 0.09), 1.12, 0.18,
                                    boxstyle="round,pad=0,rounding_size=0.03",
                                    fc=0.5 * c + 0.5, ec="none", zorder=2))
        ax.text(0.955, yy, "Learn: value shown", ha="center", va="center", fontsize=5.6,
                zorder=3)
        ax.text(2.04, yy, "fMRI: 8 runs × 23 bids", ha="center", va="center",
                fontsize=5.6, zorder=3)
        ax.text(2.65, yy, MAP_LABEL[m], color=MAP_COL[m], va="center", fontsize=6)

    # ------------------------------------------------- b: what each code adapts to
    cv.letter("b", 3.28, T)
    cv.title(3.44, T - 0.01, "Same orientations on both days; the mapping decides\n"
             "which values are common")
    gw, gy = 1.12, T - 1.55
    gc = cv.graph(3.78, gy, gw)
    draw_mappings(gc, curves, rug=False, labels=False)
    gc.text(4, 37, "Misaligned", color=MAP_COL["cdf"], fontsize=5.8)
    gc.text(178, 5, "Aligned", color=MAP_COL["inverse_cdf"], fontsize=5.8, ha="right")
    # top marginal: the 23 orientations, all equally common (uniform), on both days
    mg = cv.axes(3.78, gy + 0.75 * gw + 0.05, gw, 0.17)
    o23 = curves["cdf"][0][1:-1]
    mg.bar(o23, np.ones_like(o23), width=3.5, color="0.72", lw=0)
    mg.set(xlim=(0, 180), ylim=(0, 1.0))
    mg.axis("off")
    mg.text(182, 0.5, "Orientations:\nall equally\ncommon", fontsize=5.4, color=GREY,
            va="center", ha="left", linespacing=1.0)
    mg.set_title("Mapping", fontsize=6.3, pad=3)
    gd_ = cv.graph(5.88, gy, gw)
    vv = np.linspace(2, 42, 400)
    for m in MAPS:
        vals = curves[m][1][1:-1]
        k_ = np.exp(-(vv[:, None] - vals[None]) ** 2 / (2 * 2.2 ** 2)).sum(1)
        k_ = k_ / np.trapz(k_, vv) * 40
        gd_.fill_between(vv, 0, k_, color=MAP_COL[m], alpha=0.15, lw=0)
        gd_.plot(vv, k_, color=MAP_COL[m], lw=1.0)
    gd_.set(xlim=(2, 42), xticks=[2, 22, 42], ylim=(0, 2.6), yticks=[0, 1, 2],
            xlabel="Value (CHF)", ylabel="Relative frequency")
    gd_.set_title("Values this produces", fontsize=6.3, pad=19)

    # ------------------------------------------------------- c: the schematic
    top = 3.08
    cv.letter("c", 0.0, top)
    cv.title(0.16, top - 0.01, "The same grating, coded as an orientation in V1 and as a "
             "value in IPS")
    img, Wd, H = drawn_brain_hi()
    img = img[:, ::-1]
    bw, bx, by = 2.75, 1.8, 0.0
    bh, _ = place_image(ax, img, bx, by, bw)
    P = {k: np.array((bx + (1 - v[0]) * bw, by + v[1] * bw)) for k, v in NIH_REG.items()}
    P["V1"] = np.array((bx + 0.03 * bw, by + 0.375 * bw))
    path = [P["V1"] + (0.02, 0.11), P["IPS0"] + (-0.03, 0.16), P["IPS1-2"] + (0.0, 0.17),
            P["IPS3-5"] + (0.05, 0.16), P["M1 hand"] + (-0.08, 0.1)]
    fat_arrow(ax, path, 0.045, 0.12, [C_V1, REG_COL["IPS0"], C_IPS["IPS1-2"],
                                      C_IPS["IPS3-5"], C_M1],
              alpha=0.55, headlen=0.15, head=1.8, z=5)
    lab = dict(fontsize=5.2, zorder=7, path_effects=halo, ha="center", va="top", **BOLD)
    for k, dx in (("IPS0", -0.07), ("IPS1-2", 0.0), ("IPS3-5", 0.07)):
        ax.text(P[k][0] + dx, P[k][1] - 0.07, k.replace("-", "–"), color=REG_COL[k], **lab)
    ax.text(bx + bw - 0.05, 0.03, "Drawing: NIAID NIH BioArt", fontsize=4.5, color="0.6",
            ha="right", va="bottom")

    # stimulus -> V1
    g, a = grating()
    gx, gy = 0.25, 0.3
    ax.imshow(np.dstack([g, g, g, a]), extent=(gx - 0.16, gx + 0.16, gy - 0.16, gy + 0.16),
              zorder=6)
    ax.text(gx + 0.2, gy, "Grating\nat 60°", ha="left", va="center", fontsize=5.8,
            linespacing=1.1)
    ax.add_patch(FancyArrowPatch((gx + 0.62, gy + 0.03), P["V1"] + (-0.03, -0.05),
                                 arrowstyle="-|>", mutation_scale=6, lw=0.6, color="k",
                                 connectionstyle="arc3,rad=0.25", zorder=6))

    # V1 code (left)
    a1 = cv.axes(0.0, 0.95, 1.75, 1.75 * 3.0 / 4.3, z=12)
    blank(a1, (-2.15, 2.15), (-0.75, 2.25))
    half_ring_code(a1)
    cv.title(0.12, top - 0.3, "V1: orientation on a circle", col=C_V1)
    ax.text(0.12, top - 0.45, "Units dense at the common cardinals,\non both days; "
            "180° wraps back to 0°",
            fontsize=5.8, color=C_V1, va="top", linespacing=1.15)
    leader(ax, P["V1"], (1.6, 1.3))

    # IPS code (above the brain)
    a2 = cv.axes(1.95, 2.2, 2.3, 0.72, z=12)
    a2.set(xlim=(-10, 44), ylim=(-0.75, 2.3))
    a2.axis("off")
    line_code(a2, "cdf", curves, y0=1.25, h=0.95)
    line_code(a2, "inverse_cdf", curves, y0=0.0, h=0.95)
    value_axis(a2, -0.3, label=None, tick=0.12, fs=5.3)
    a2.text(44, -0.48, "CHF", ha="left", va="top", fontsize=5.3)
    cv.title(4.5, top - 0.3, "IPS: value on a line", col=C_IPSL)
    ax.text(4.5, top - 0.45, "Units dense where that day's values are\ndense: "
            "the code changes with the mapping", fontsize=5.8, color=C_IPSL, va="top",
            linespacing=1.15)
    leader(ax, P["IPS1-2"], (2.75, 2.2))

    # M1: the bid
    a3 = cv.axes(4.95, 1.25, 1.2, 0.45, z=12)
    blank(a3, (-0.1, 1.25), (-0.35, 0.3))
    draw_slider(a3, bids={m: ori_to_val(m, EX_ORI, curves) for m in MAPS})
    cv.title(4.5, 1.92, "M1: the bid", col=C_M1)
    ax.text(4.5, 1.77, "The hand moves the slider", fontsize=5.8, color=C_M1, va="top")
    leader(ax, P["M1 hand"], (4.97, 1.42))

    # how to read the codes (key)
    kx, ky = 4.6, 0.85
    xx = np.linspace(-1, 1, 60)
    ax.fill_between(kx + 0.1 * xx, ky, ky + 0.15 * np.exp(-xx ** 2 / 0.12), color=GREY,
                    alpha=0.35, lw=0)
    ax.plot(kx + 0.1 * xx, ky + 0.15 * np.exp(-xx ** 2 / 0.12), color="0.3", lw=0.5)
    ax.text(kx + 0.17, ky + 0.06, "One neural population's tuning curve;\n"
            "darker fill = stronger response to the grating", fontsize=5.5, color=GREY,
            va="center", linespacing=1.1)
    ax.plot(kx, ky - 0.25, "o", ms=3, color="k")
    ax.text(kx + 0.17, ky - 0.25, "The grating's orientation (V1) or value (IPS)",
            fontsize=5.5, color=GREY, va="center")
    for k, m in enumerate(MAPS):
        ax.plot(kx - 0.04 + 0.08 * k, ky - 0.47, marker="v", ms=3.5, color=MAP_COL[m])
    ax.text(kx + 0.17, ky - 0.47, "Its bid under each mapping", fontsize=5.5, color=GREY,
            va="center")
    cv.save("B")


# =========================================================================== version C
THUMBS = {"V1": ASSETS / "thumb_v1med.png", "IPS": ASSETS / "thumb_ips.png",
          "M1": ASSETS / "thumb_m1.png"}


def version_C():
    """Pipeline: three stations, each with a brain thumbnail, a large code panel and the
    prediction that belongs to it."""
    cv = Canvas(5.45)
    ax = cv.ax
    curves = mapping_curves()
    T = cv.h - 0.03
    cv.letter("a", 0.0, T)
    cv.title(0.16, T - 0.01, "Task")
    at = cv.axes(0.12, T - 1.08, 1.85, 0.8)
    blank(at, (-0.02, 2.36), (-0.32, 0.76))
    draw_task(at)
    at.text(1.17, -0.33, "BDM auction: bidding the true value pays best", ha="center",
            va="top", fontsize=5.6, color=GREY)
    cv.letter("b", 2.3, T)
    cv.title(2.46, T - 0.01, "Two mappings, one per session")
    ab = cv.graph(2.8, T - 1.15, 1.05)
    draw_mappings(ab, curves)
    kx = 4.75
    ax.text(kx, T - 0.25, "Same orientations, same range and the same\nmidpoint "
            "(90° = 22 CHF). The mappings differ\nonly in where values are dense "
            "(ticks):\nat the obliques or at the cardinals.", fontsize=6, color=GREY,
            va="top", linespacing=1.25)
    mapping_key(ax, kx, T - 0.95)
    example_key(ax, kx - 0.06, T - 1.25, text="Example Gabor (60°) under each mapping")

    # ---- stations
    top = 3.97
    cv.letter("c", 0.0, top)
    cv.title(0.16, top - 0.01, "Each station codes its own space, efficiently")
    cols = [(0.15, "V1", C_V1, "V1", "Orientation on a ring;\nunits dense at the cardinals"),
            (2.6, "IPS", C_IPSL, "IPS0–5", "Value on an ordered line;\nunits dense where "
             "values are dense"),
            (5.5, "M1", C_M1, "M1 hand", "The movement: a bid\non the slider")]
    ty = 3.08
    for x, key, col, name, sub in cols:
        img, _ = load_render(THUMBS[key])
        tw = 0.72
        th = tw * img.shape[0] / img.shape[1]
        ax.imshow(img, extent=(x, x + tw, ty, ty + th), zorder=2,
                  interpolation="antialiased")
        ax.text(x + tw + 0.08, ty + 0.58, name, color=col, fontsize=7, va="top", **BOLD)
        ax.text(x + tw + 0.08, ty + 0.42, sub, color=col, fontsize=6, va="top",
                linespacing=1.15)
    a1 = cv.axes(0.3, 1.38, 1.55, 1.55, z=12)
    blank(a1, (-1.95, 1.95), (-1.95, 1.95))
    draw_ring(a1)
    a2 = cv.axes(2.55, 1.62, 2.55, 1.3, z=12)
    a2.set(xlim=(-9, 44), ylim=(-0.85, 2.45))
    a2.axis("off")
    draw_line(a2, "cdf", curves, y0=1.3, h=0.95)
    draw_line(a2, "inverse_cdf", curves, y0=0.0, h=0.95)
    value_axis(a2, -0.36, label="Value (CHF)", tick=0.1)
    a3 = cv.axes(5.6, 1.9, 1.5, 0.7, z=12)
    blank(a3, (-0.1, 1.25), (-0.45, 0.45))
    draw_slider(a3, bids={m: ori_to_val(m, EX_ORI, curves) for m in MAPS})
    for x0, x1 in [(2.0, 2.5), (5.15, 5.5)]:
        ax.add_patch(FancyArrowPatch((x0, 2.2), (x1, 2.2), arrowstyle="-|>",
                                     mutation_scale=9, lw=0.9, color="0.3"))
    ax.text(2.25, 2.27, "Mapping", ha="center", va="bottom", fontsize=5.6, color=GREY)

    # ---- predictions aligned under their station
    cv.letter("d", 0.0, 1.27)
    cv.title(0.16, 1.26, "Predictions")
    ax.text(0.95, 1.255, "(model, one noise source at a time)", fontsize=6, color=GREY,
            va="top")
    pw = 0.72
    yb = 0.3
    d1 = cv.graph(0.75, yb, pw)
    d2 = cv.graph(2.95, yb, pw)
    d3 = cv.graph(4.3, yb, pw)
    draw_predictions([d1, d2, d3])
    d1.texts[0].set_visible(False)
    d1.set_ylabel("SD (deg)")
    for a_, t_ in zip([d1, d2, d3], ["Orientation noise", "Value noise", "Bias near 90°"]):
        a_.set_title(t_, fontsize=6.2, pad=2)
    d1.text(1.12, 0.5, "Same for\nboth\nmappings", transform=d1.transAxes, fontsize=5.8,
            color=C_V1, va="center", linespacing=1.15)
    for a_ in (d1, d2, d3):
        a_.set_xlabel("Orientation (deg)", fontsize=6)
    cv.save("C")

# =========================================================================== version D
def bezier(p0, c0, c1, p1, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t ** 2 * c1
            + t ** 3 * p1)


def version_D():
    """Wiring: the V1 ring is cut at 0/180 deg and laid onto the value line; which IPS
    unit a V1 unit drives depends on the mapping."""
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    cv = Canvas(5.0)
    ax = cv.ax
    curves = mapping_curves()
    T = cv.h - 0.03
    cv.letter("a", 0.0, T)
    cv.title(0.16, T - 0.01, "Task")
    at = cv.axes(0.12, T - 1.08, 1.85, 0.8)
    blank(at, (-0.02, 2.36), (-0.32, 0.76))
    draw_task(at)
    at.text(1.17, -0.33, "BDM auction: bidding the true value pays best", ha="center",
            va="top", fontsize=5.6, color=GREY)
    cv.letter("b", 2.3, T)
    cv.title(2.46, T - 0.01, "Two mappings, one per session")
    ab = cv.graph(2.8, T - 1.15, 1.05)
    draw_mappings(ab, curves)
    # brain with the path
    cv.letter("c", 4.6, T)
    cv.title(4.76, T - 0.01, "One path from V1 to M1")
    img, Wd, H = drawn_brain()
    bw = 2.3
    bx, by = 4.85, T - 2.05
    bh, _ = place_image(ax, img, bx, by, bw)
    Pin = {k: np.array((bx + v[0] * bw, by + v[1] / (H / Wd) * bh))
           for k, v in NIH_PTS.items()}
    path = [Pin["V1"] + (-0.03, 0.08), Pin["IPS0"] + (0.03, 0.14),
            Pin["IPS1-2"] + (0, 0.17), Pin["IPS3-5"] + (-0.05, 0.17),
            Pin["M1 hand"] + (0.3, 0.2), Pin["M1 hand"] + (0.06, 0.04)]
    fat_arrow(ax, path, 0.035, 0.1, [C_V1, C_IPS["IPS0"], C_IPS["IPS1-2"], C_IPS["IPS3-5"],
                                     C_M1], alpha=0.6, headlen=0.14, head=1.8, z=5)
    lab = dict(fontsize=6.3, zorder=7, path_effects=halo, ha="center", va="top", **BOLD)
    ax.text(*(Pin["V1"] + (-0.12, -0.2)), "V1", color=C_V1, **lab)
    ax.text(*(Pin["IPS1-2"] + (0.0, -0.08)), "IPS", color=C_IPSL, **lab)
    ax.text(*(Pin["M1 hand"] + (-0.05, -0.1)), "M1", color=C_M1, **lab)

    # ---- the wiring diagram
    top = 3.05
    cv.letter("d", 0.0, top)
    cv.title(0.16, top - 0.01, "A ring is read out onto a line: the same V1 unit drives "
             "different IPS units under each mapping")
    cx, cy, R = 1.25, 1.45, 0.62
    lx0, lx1 = 3.2, 6.6
    rows = {"cdf": 2.35, "inverse_cdf": 0.45}
    to_x = lambda v: lx0 + (v - 2) / 40 * (lx1 - lx0)
    mu, _ = v1_units(18)
    ang = np.pi / 2 - np.deg2rad(2 * mu)
    P = np.c_[cx + R * np.cos(ang), cy + R * np.sin(ang)]
    ex = np.argmin(np.abs(mu - EX_ORI))
    # wires
    for m, yv in rows.items():
        side = 1 if yv > cy else -1
        for i, th in enumerate(mu):
            v = ori_to_val(m, th, curves)
            p1 = np.array([to_x(v), yv])
            p0 = P[i]
            rad = (p0 - [cx, cy]) / R
            c0 = p0 + rad * 0.2 + [0.8, 0]
            c1 = p1 - [0, side * 0.75]
            b = bezier(p0, c0, c1, p1)
            hot = i == ex
            ax.plot(*b.T, color=MAP_COL[m] if hot else "0.8", lw=1.2 if hot else 0.4,
                    zorder=4 if hot else 2, solid_capstyle="round")
            ax.plot(*p1, "o", ms=2.6, color=MAP_COL[m], mec="white", mew=0.3, zorder=5)
        # the line
        ax.plot([lx0, lx1], [yv, yv], color="0.55", lw=0.7, zorder=1)
        for v in (2, 22, 42):
            ax.plot([to_x(v)] * 2, [yv - 0.04, yv - 0.08], color="0.55", lw=0.6)
            ax.text(to_x(v), yv - 0.1, f"{v}", ha="center", va="top", fontsize=5.6,
                    color=GREY)
        ax.text(lx1 + 0.12, yv - 0.1, "CHF", ha="left", va="top", fontsize=5.6, color=GREY)
        ax.text(lx0 - 0.08, yv, "0°", ha="right", va="center", fontsize=5.6, color=GREY)
        ax.text(lx1 + 0.08, yv, "180°", ha="left", va="center", fontsize=5.6, color=GREY)
        ax.text(lx0, yv + 0.1 if side > 0 else yv - 0.3, f"IPS under {MAP_LABEL[m]}",
                color=MAP_COL[m], fontsize=6.8, ha="left", va="bottom" if side > 0 else "top",
                zorder=6,
                path_effects=halo, **BOLD)
    # V1 ring on top of the wires
    ax.add_patch(Circle((cx, cy), R, fc="white", lw=0.7, ec="0.6", zorder=6))
    ax.scatter(*P.T, s=11, color=C_V1, ec="white", lw=0.4, zorder=7)
    ax.scatter(*P[ex], s=26, color="k", ec="white", lw=0.5, zorder=8)
    for t in (0, 45, 90, 135):
        a_ = np.pi / 2 - np.deg2rad(2 * t)
        ori_glyph(ax, cx + (R + 0.17) * np.cos(a_), cy + (R + 0.17) * np.sin(a_), t, 0.14,
                  color="0.35", lw=1.0)
    ax.text(cx, cy + 0.08, "V1", color=C_V1, ha="center", va="center", fontsize=7,
            zorder=9, **BOLD)
    ax.text(cx, cy - 0.08, "Orientation ring", color=C_V1, ha="center", va="center",
            fontsize=6, zorder=9)
    ax.text(cx, cy - R - 0.32, "Units dense at the cardinals.\nCut at 0° = 180°: neighbours "
            "on\nthe ring become the two ends\nof the line.", ha="center", va="top",
            fontsize=5.8, color=GREY, linespacing=1.2)
    # example-unit callout
    ax.annotate("Same V1 unit (60°),\ndifferent IPS targets", xy=P[ex] + (0.03, -0.03),
                xytext=(2.0, 0.62), fontsize=6, color="k", ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3",
                                connectionstyle="arc3,rad=-0.2"), zorder=9,
                path_effects=halo)
    cv.save("D")

VERSIONS = {"A": version_A, "B": version_B, "C": version_C, "D": version_D}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="all", choices=[*VERSIONS, "all"])
    v = ap.parse_args().version
    for k in (VERSIONS if v == "all" else [v]):
        VERSIONS[k]()
