"""Figure 2 prototype: behaviour and the cognitive model (2026-12-17).

    a  model schematic: Gabor -> perception -> learned mapping -> valuation -> category -> bid,
       with numbered badges for the four mechanisms the model comparison toggles
    b  bias (bid - value) by orientation, data + best-model posterior predictive band
    c  bias slope in the 65-115 deg window, per participant, both mappings
    d  bid SD by orientation, data + best-model band
    e  model comparison: which mechanisms each model has (badge matrix) + ELPD below best
    f  fitted orientation prior vs Bedi et al.'s

Inputs (cached tables only):
  talks/2026-10_update_ruff_bedi/data/ppc_subject.tsv    PPC draws (n = 34 fits)
  LOO table: --loo (default notes/data/qc_model_fits_loo_erf.tsv, the only table that holds
             the single-stage models; grid 81, older fits -- placeholder until the n = 36
             refits in derivatives/cogmodels_n36 are scored)
  notes/data/extended_cogmodel_prior_curves.tsv

    PYTHONPATH=. ~/mambaforge/envs/pycortex2/bin/python -m abstract_values.visualize.figure2_versions
-> notes/figures/fig2_prototype.pdf
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy import stats

from abstract_values.visualize import figure_extended_cogmodel as ec
from abstract_values.visualize import figure_project_status as ps
from abstract_values.visualize.figure1_versions import (C_V1, MAP_COL, MAP_LABEL, MAPS,
                                                        grating, mapping_curves, ori_to_val,
                                                        prior_curve)

REPO = ps.REPO
OUT = REPO / "notes/figures/fig2_prototype.pdf"
BOLD = dict(fontfamily="Arial", fontweight="bold")
W, H = 7.25, 5.45
C_VAL = "#8172B2"
C_CAT = "0.35"
C_BADGE = "0.2"

# code name -> (plain row label, mechanisms: orientation code, value code, boundary, prior)
LADDER = [
    ("Perception", "Perception only", (1, 0, 0, 0)),
    ("Valuation", "Valuation only", (0, 1, 0, 0)),
    ("Sequential", "Both (Bedi et al.)", (1, 1, 0, 0)),
    ("Categorical", "+ Category at 90°", (1, 1, 1, 0)),
    ("Categorical, free prior", "+ Fitted prior", (1, 1, 1, 1)),
]
MECH = ["Orientation\ncode", "Value\ncode", "Category\nat 90°", "Fitted\nprior"]


# ------------------------------------------------------------------ helpers
def ax_in(fig, x, y, w, h, **kw):
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def letter(fig, s, x, y):
    fig.text(x / W, y / H, s, fontsize=8, va="top", ha="left", **BOLD)


def despine(ax):
    for s in ("left", "bottom"):
        ax.spines[s].set_position(("outward", 3))


def badge(ax, x, y, n, r=0.9, fs=5.5, **kw):
    ax.add_patch(Circle((x, y), r, fc=C_BADGE, ec="none", zorder=8, **kw))
    ax.text(x, y - 0.05, str(n), color="w", ha="center", va="center", fontsize=fs, zorder=9,
            **BOLD)


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "n.s."


# ------------------------------------------------------------------ a: schematic
def schematic(fig):
    ax = ax_in(fig, 0.05, 4.22, 7.15, 1.12)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 16)
    ax.set_aspect("equal")
    ax.axis("off")
    curves = mapping_curves()
    yb, hb = 3.0, 11.5               # box bottom, height
    boxes = {"perc": (11.5, 19.5, "#E3E9F5", "Perception"),
             "map": (34.5, 14.0, "0.93", "Learned mapping"),
             "val": (52.0, 19.5, "#ECE8F4", "Valuation"),
             "cat": (73.8, 16.0, "0.93", "Category at 90°"),
             }
    for k, (x, w, fc, t) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, yb), w, hb, boxstyle="round,pad=0,rounding_size=1.3",
                                    fc=fc, ec="none", zorder=1))
        ax.text(x + w / 2, yb + hb - 1.4, t, ha="center", va="center", fontsize=7, **BOLD)

    # Gabor
    g, al = grating(n=120)
    ax.imshow(g, cmap="gray", alpha=al, extent=(0.5, 8.5, 4.6, 12.6), zorder=2, vmin=0, vmax=1)
    ax.text(4.5, 2.9, "Oriented\ngrating", ha="center", va="center", fontsize=6.5,
            linespacing=1.0)

    def mini(x0, y0, w, h, xs, ys, col, fill=True, lw=0.9):
        xs = np.asarray(xs, float)
        ys = np.asarray(ys, float)
        X = x0 + (xs - xs.min()) / (xs.max() - xs.min()) * w
        Y = y0 + ys / ys.max() * h
        if fill:
            ax.fill_between(X, y0, Y, color=col, alpha=0.18, lw=0, zorder=3)
        ax.plot(X, Y, color=col, lw=lw, zorder=4, solid_capstyle="round")
        ax.plot([x0, x0 + w], [y0, y0], color="0.4", lw=0.5, zorder=4)

    # perception: prior with cardinal peaks
    x, w = boxes["perc"][:2]
    th, pr = prior_curve()
    mini(x + 2.0, 6.2, w - 4.0, 4.0, th, pr, C_V1)
    for t, lab in ((0, "0°"), (90, "90°"), (180, "180°")):
        ax.text(x + 2.0 + t / 180 * (w - 4.0), 5.5, lab, ha="center", va="top", fontsize=4.8,
                color="0.35")
    ax.text(x + w / 2, 3.95, "Code dense at the cardinals", ha="center", va="center",
            fontsize=5.4)
    badge(ax, x + 1.2, yb + hb - 1.4, 1)
    badge(ax, x + w - 2.2, 10.6, 4, r=0.75, fs=4.8)

    # mapping
    x, w = boxes["map"][:2]
    for m in MAPS:
        o, v = curves[m]
        X = x + 2.0 + o / 180 * (w - 4.0)
        Y = 4.6 + (v - 2) / 40 * 6.2
        ax.plot(X, Y, color=MAP_COL[m], lw=0.9, zorder=4)
    ax.plot([x + 2.0, x + w - 2.0], [4.4, 4.4], color="0.4", lw=0.5, zorder=4)
    ax.plot([x + 2.0, x + 2.0], [4.4, 11.0], color="0.4", lw=0.5, zorder=4)
    ax.text(x + w / 2, 3.65, "Orientation to CHF", ha="center", va="center", fontsize=5.4)

    # valuation: value distribution per mapping
    x, w = boxes["val"][:2]
    vv = np.linspace(2, 42, 300)
    for m in MAPS:
        vals = curves[m][1][1:-1]
        k_ = np.exp(-(vv[:, None] - vals[None]) ** 2 / (2 * 2.2 ** 2)).sum(1)
        X = x + 2.0 + (vv - 2) / 40 * (w - 4.0)
        Y = 6.2 + k_ / 7.5 * 4.0
        ax.fill_between(X, 6.2, Y, color=MAP_COL[m], alpha=0.15, lw=0, zorder=3)
        ax.plot(X, Y, color=MAP_COL[m], lw=0.9, zorder=4)
    ax.plot([x + 2.0, x + w - 2.0], [6.2, 6.2], color="0.4", lw=0.5, zorder=4)
    for t in (2, 22, 42):
        ax.text(x + 2.0 + (t - 2) / 40 * (w - 4.0), 5.5, f"{t}", ha="center", va="top",
                fontsize=4.8, color="0.35")
    ax.text(x + w / 2, 3.95, "Code dense where values are common", ha="center",
            va="center", fontsize=5.4)
    badge(ax, x + 1.2, yb + hb - 1.4, 2)

    # category: the side of 90 deg is never confused, so the bid never crosses 22 CHF.
    # Drawn as the value distribution for a Gabor just below 90 deg: the part that would
    # land above 22 CHF is cut off.
    x, w = boxes["cat"][:2]
    X0, X1, Y0 = x + 1.6, x + w - 1.6, 6.2
    xm = (X0 + X1) / 2
    xx = np.linspace(X0, X1, 300)
    bell = Y0 + 3.6 * np.exp(-0.5 * ((xx - (xm - 1.5)) / 1.6) ** 2)
    keep = xx <= xm
    ax.fill_between(xx[keep], Y0, bell[keep], color=C_CAT, alpha=0.25, lw=0, zorder=3)
    ax.plot(xx[keep], bell[keep], color=C_CAT, lw=0.9, zorder=4)
    ax.plot(xx[~keep], bell[~keep], color="0.6", lw=0.7, ls=(0, (1.2, 1.0)), zorder=4)
    ax.plot([xm, xm], [Y0, Y0 + 4.6], color="k", lw=0.7, zorder=5)
    # the 90 deg Gabor itself: all its mass in a 0.5 CHF window at 22
    ax.add_patch(plt.Rectangle((xm - 0.3, Y0), 0.6, 4.6, fc=C_CAT, ec="none", zorder=5))
    ax.text(xm, Y0 + 5.0, "90°", ha="center", va="bottom", fontsize=4.6, color="0.2")
    ax.text(xm + 2.6, Y0 + 1.6, "Cut", fontsize=4.8, color="0.45", ha="center", va="center")
    ax.plot([X0, X1], [Y0, Y0], color="0.4", lw=0.5, zorder=4)
    ax.text(xm, Y0 - 0.7, "22", ha="center", va="top", fontsize=4.8, color="0.35")
    ax.text(X0 + 0.2, Y0 - 0.7, "<90°", ha="left", va="top", fontsize=4.6, color="0.35")
    ax.text(X1 - 0.2, Y0 - 0.7, ">90°", ha="right", va="top", fontsize=4.6, color="0.35")
    ax.text(xm, 3.95, "Never crosses 22; 90° bids 22", ha="center", va="center", fontsize=5.4)
    badge(ax, x + 1.2, yb + hb - 1.4, 3)

    # bid slider
    xs0, xs1, ys = 91.5, 99.5, 8.6
    ax.plot([xs0, xs1], [ys, ys], color="0.3", lw=1.4, solid_capstyle="round", zorder=3)
    ax.add_patch(Circle((xs0 + 0.62 * (xs1 - xs0), ys), 0.75, fc="w", ec="k", lw=0.7,
                        zorder=4))
    ax.text((xs0 + xs1) / 2, 2.9, "Bid", ha="center", va="center", fontsize=6.5)

    # arrows
    xs = [(8.9, 11.4), (31.1, 34.4), (48.6, 51.9), (71.6, 73.7), (89.9, 91.3)]
    for a, b in xs:
        ax.add_patch(FancyArrowPatch((a, 8.6), (b, 8.6), arrowstyle="-|>",
                                     mutation_scale=6, lw=0.8, color="k", zorder=5))
    # noise tags
    for xc, t, c in ((boxes["perc"][0] + boxes["perc"][1] / 2, "+ Perceptual noise", C_V1),
                     (boxes["val"][0] + boxes["val"][1] / 2, "+ Value noise", C_VAL)):
        ax.text(xc, 1.6, t, ha="center", va="center", fontsize=5.6, color=c,
                fontstyle="italic")
    # the fitted-prior badge needs a word
    x, w = boxes["perc"][:2]
    ax.text(x + w - 3.2, 10.6, "Shape\nfitted", ha="right", va="center", fontsize=4.8,
            color="0.3", linespacing=1.0)


# ------------------------------------------------------------------ b-d: behaviour + PPC
def ppc_panel(ax, g, cells, col):
    """Best-model 95% predictive band per mapping; data = group mean over all participants
    (cells), dots joined by a thin line."""
    best = ec.BEST
    obs = cells.groupby(["mapping", "orientation"])[col].mean()
    for m in MAPS:
        sim = g[(g.model == best) & (g.draw >= 0) & (g.mapping == m)]
        band = sim.groupby("orientation")[CELL2PPC[col]].quantile([0.025, 0.975]).unstack()
        ax.fill_between(band.index, band[0.025], band[0.975], color=MAP_COL[m], alpha=0.28,
                        lw=0, zorder=1)
        o = obs.loc[m]
        ax.plot(o.index, o.values, "-", lw=0.6, color=MAP_COL[m], zorder=2)
        ax.plot(o.index, o.values, "o", ms=2.6, color=MAP_COL[m], mec="k", mew=0.3,
                zorder=3)
    ax.set(xlim=(0, 180), xticks=[0, 45, 90, 135, 180], xlabel="Orientation (deg)")


CELL2PPC = {"error": "bias", "bid_sd": "sd"}


def key(ax, x, y, dx=0.17):
    t = ax.transAxes
    ax.plot([x, x + 0.05], [y, y], "-", lw=0.6, color="0.45", transform=t, clip_on=False)
    ax.plot([x + 0.025], [y], "o", ms=2.6, color="0.45", mec="k", mew=0.3, transform=t,
            clip_on=False)
    ax.text(x + 0.065, y, "Data", va="center", fontsize=6, transform=t)
    ax.add_patch(plt.Rectangle((x + dx, y - 0.03), 0.04, 0.06, color="0.45", alpha=0.3,
                               transform=t, lw=0, clip_on=False))
    ax.text(x + dx + 0.055, y, "Model", va="center", fontsize=6, transform=t)


def bias_tests(cells, q=0.05):
    """Per mapping x orientation: one-sample t-test of the participants' mean bias against
    0; Benjamini-Hochberg over all 46 tests. Returns rows with sign and significance."""
    rows = []
    for (m, o), d in cells.groupby(["mapping", "orientation"]):
        t, p = stats.ttest_1samp(d.error.dropna(), 0)
        rows.append(dict(mapping=m, orientation=o, t=t, p=p, mean=d.error.mean()))
    r = pd.DataFrame(rows)
    r["q"] = stats.false_discovery_control(r.p.values, method="bh")
    r["sig"] = r.q < q
    return r


def behaviour(fig, cells, g):
    y0, h = 2.5, 1.05
    # b bias
    ax = ax_in(fig, 0.5, y0, 2.05, h)
    ax.axvspan(65, 115, color="0.93", lw=0, zorder=0)
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    ppc_panel(ax, g, cells, "error")
    ax.set(ylabel="Bid − value (CHF)", ylim=(-3.2, 3.6), yticks=[-2, 0, 2])
    ax.text(90, -3.1, "Window in c", ha="center", va="bottom", fontsize=5.6, color="0.4")
    key(ax, 0.03, 0.95, dx=0.2)
    despine(ax)
    # strip: where the bias is reliably above / below zero (FDR q < .05)
    r = bias_tests(cells)
    st = ax_in(fig, 0.5, y0 + h + 0.03, 2.05, 0.2)
    st.set(xlim=(0, 180), ylim=(-0.6, 1.6))
    st.axis("off")
    for row, m in ((1, "inverse_cdf"), (0, "cdf")):
        d = r[(r.mapping == m) & r.sig]
        for sgn, mk in ((1, "^"), (-1, "v")):
            dd = d[np.sign(d["mean"]) == sgn]
            st.plot(dd.orientation, np.full(len(dd), row), mk, ms=3.2, color=MAP_COL[m],
                    mec="none", clip_on=False)
        st.text(-4, row, MAP_LABEL[m], color=MAP_COL[m], fontsize=5.8, ha="right",
                va="center")
    tk = ax.transAxes
    ax.plot([0.685], [0.06], "^", ms=3.2, color="0.35", mec="none", transform=tk)
    ax.plot([0.72], [0.06], "v", ms=3.2, color="0.35", mec="none", transform=tk)
    ax.text(0.745, 0.06, "Reliable bias", fontsize=5.6, va="center", transform=tk)
    fig.text(0.5 / W, (y0 + h + 0.3) / H, "Bids are biased, in opposite directions per "
             "mapping", fontsize=6.8, va="bottom")
    letter(fig, "b", 0.0, y0 + h + 0.47)
    print(r[r.sig].groupby("mapping").orientation.apply(list))

    # c slope
    ax = ax_in(fig, 3.2, y0, 1.0, h)
    rng = np.random.default_rng(1)
    w = cells[cells.orientation.between(65, 115)]
    sl = (w.groupby(["subject", "mapping"])
           .apply(lambda d: np.polyfit(d.orientation - 90, d.error, 1)[0]).unstack().dropna())
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, m in enumerate(["inverse_cdf", "cdf"]):
        ps.dots(ax, i, sl[m], MAP_COL[m], rng, alpha=0.5)
        ps.mean_sem(ax, i, sl[m], MAP_COL[m], ms=4)
    t, p = stats.ttest_rel(sl["inverse_cdf"], sl["cdf"])
    top = 0.27
    ax.plot([0, 0, 1, 1], [top - 0.02, top, top, top - 0.02], color="k", lw=0.6)
    ax.text(0.5, top + 0.005, stars(p), ha="center", va="bottom", fontsize=7)
    ax.set(xticks=[0, 1], xticklabels=["Aligned", "Misaligned"], xlim=(-0.55, 1.55),
           ylim=(-0.16, 0.32), yticks=[-0.1, 0, 0.1, 0.2], ylabel="CHF per deg")
    for lab, m in zip(ax.get_xticklabels(), ["inverse_cdf", "cdf"]):
        lab.set_color(MAP_COL[m])
    fig.text(3.2 / W, (y0 + h + 0.3) / H, "Bias slope near horizontal", fontsize=6.8,
             va="bottom")
    despine(ax)
    letter(fig, "c", 2.75, y0 + h + 0.47)

    # d bid SD
    ax = ax_in(fig, 5.0, y0, 2.1, h)
    ppc_panel(ax, g, cells, "bid_sd")
    ax.set(ylabel="Bid SD (CHF)", ylim=(0, 4.0), yticks=[0, 1, 2, 3])
    fig.text(5.0 / W, (y0 + h + 0.3) / H, "Bids are least noisy at horizontal",
             fontsize=6.8, va="bottom")
    ax.annotate("Horizontal", xy=(90, 0.45), xytext=(62, 0.25), fontsize=5.6, color="0.3",
                ha="right", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color="0.3", mutation_scale=5,
                                shrinkB=2, connectionstyle="arc3,rad=-0.2"))
    ax.text(90, 3.95, "Aligned: noisier where\nits mapping is steep", fontsize=5.6,
            color=MAP_COL["inverse_cdf"], ha="center", va="top")
    despine(ax)
    letter(fig, "d", 4.55, y0 + h + 0.47)


# ------------------------------------------------------------------ e: model comparison
def comparison(fig, loo):
    c = pd.read_csv(loo, sep="\t").set_index("model")
    y0, h = 0.42, 1.2
    n = len(LADDER)
    ys = np.arange(n)[::-1]
    # names
    axn = ax_in(fig, 0.05, y0, 1.0, h)
    axn.set(xlim=(0, 1), ylim=(-0.5, n - 0.5))
    axn.axis("off")
    for y, (_, lab, _) in zip(ys, LADDER):
        axn.text(1.0, y, lab, ha="right", va="center", fontsize=6.2)
    # mechanism matrix
    axm = ax_in(fig, 1.12, y0, 1.35, h)
    axm.set(xlim=(-0.5, 3.5), ylim=(-0.5, n - 0.5))
    axm.axis("off")
    for y, (_, _, mech) in zip(ys, LADDER):
        for j, on in enumerate(mech):
            axm.plot(j, y, "o", ms=4.2, mfc=C_BADGE if on else "w", mec=C_BADGE if on else
                     "0.75", mew=0.6, clip_on=False)
    for j, lab in enumerate(MECH):
        axm.add_patch(Circle((j, n - 0.05), 0.2, fc=C_BADGE, ec="none", clip_on=False,
                             transform=axm.transData))
        axm.text(j, n - 0.07, str(j + 1), color="w", ha="center", va="center", fontsize=5,
                 **BOLD)
        axm.text(j, n + 0.35, lab, ha="center", va="bottom", fontsize=5.2, linespacing=1.0)
    # ELPD
    ax = ax_in(fig, 2.6, y0, 2.0, h)
    best = c.elpd_diff.idxmin()
    for y, (m, _, _) in zip(ys, LADDER):
        r = c.loc[m]
        d = -r.elpd_diff
        is_best = m == best
        ax.plot([d - 2 * r.dse, d + 2 * r.dse], [y, y], color="k", lw=1.0)
        ax.plot(d, y, "o", ms=4.5, color="#1B8A80" if is_best else "0.55", mec="k", mew=0.5)
        if is_best:
            ax.text(d + 40, y, "Best", va="center", fontsize=6, color="#1B8A80")
        else:
            z = r.elpd_diff / r.dse
            ax.text(d + 2 * r.dse + 25, y, stars(2 * stats.norm.sf(z)), va="center",
                    fontsize=6.5)
    ax.axvline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    ax.set(ylim=(-0.5, n - 0.5), yticks=[], xlabel="Fit to held-out bids (ELPD)\nrelative "
           "to the best model", xlim=(-1350, 150), xticks=[-1200, -800, -400, 0])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_position(("outward", 3))
    ax.text(-1350, n + 0.35, "Worse", fontsize=5.6, color="0.4", va="bottom")
    ax.text(150, n + 0.35, "Better", fontsize=5.6, color="0.4", va="bottom", ha="right")
    ax.add_patch(FancyArrowPatch((-1000, n + 0.55), (-100, n + 0.55), arrowstyle="-|>",
                                 mutation_scale=5, lw=0.5, color="0.4", clip_on=False))
    letter(fig, "e", 0.0, y0 + h + 0.55)


# ------------------------------------------------------------------ f: prior
def prior(fig):
    pc = ec.prior_curves()
    y0, h = 0.42, 1.2
    ax = ax_in(fig, 5.15, y0, 2.0, h)
    ax.fill_between(pc.orientation, pc.lo, pc.hi, color=C_V1, alpha=0.25, lw=0)
    ax.plot(pc.orientation, pc["median"], color=C_V1, lw=1.1)
    ax.plot(pc.orientation, pc.paper, color="0.45", lw=0.9, ls=(0, (2.5, 1.5)))
    ax.text(100, pc["median"].max() * 0.98, "Fitted to the bids", color=C_V1, fontsize=6,
            va="center")
    ax.text(45, 0.95, "Bedi et al.", color="0.45", fontsize=6, ha="center")
    ax.annotate("Horizontal more\ncommon than\nvertical", xy=(90, pc["median"].max()),
                xytext=(40, 2.75), fontsize=5.6, color="0.3", ha="center", va="top",
                arrowprops=dict(arrowstyle="-|>", lw=0.5, color="0.3", mutation_scale=5,
                                shrinkB=3, connectionstyle="arc3,rad=-0.25"))
    ax.set(xlim=(0, 180), xticks=[0, 45, 90, 135, 180], ylim=(0, 3.0), yticks=[0, 1, 2, 3],
           xlabel="Orientation (deg)", ylabel="Prior density")
    ax.set_title("Orientation prior", fontsize=6.8, loc="left", pad=4)
    despine(ax)
    letter(fig, "f", 4.72, y0 + h + 0.55)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--loo", default=str(REPO / "notes/data/qc_model_fits_loo_erf.tsv"))
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    cells = ps.behaviour_cells()
    g = ec.ppc_group()
    fig = plt.figure(figsize=(W, H))
    letter(fig, "a", 0.0, H - 0.05)
    schematic(fig)
    behaviour(fig, cells, g)
    comparison(fig, a.loo)
    prior(fig)
    fig.savefig(a.out, dpi=600)
    fig.savefig(a.out.replace(".pdf", ".png"), dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
