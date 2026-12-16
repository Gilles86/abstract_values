"""Prototype main figures for the paper (2026-12-16). One page per figure, double column.

    Fig. 1  Task and theory: trial, mappings, two efficient-coding stages, predicted
            behaviour, predicted neural geometry (circle in V1, line in IPS)
    Fig. 2  Behaviour and model
    Fig. 3  From circle to line: where orientation is coded, circular vs ordered code along
            the hierarchy, pattern geometry, vertical as a category, tuning follows the quantile
    Fig. 4  Coupling from V1 follows the mapping
    Fig. 5  Neural noise reaches the bid

Prototypes: layout and content, not final styling. All inputs are cached tables (the
flatmap in Fig. 3 reads notes/data/brain_gallery_fsaverage.npz).

    PYTHONPATH=. ~/mambaforge/envs/pycortex2/bin/python -m abstract_values.visualize.paper_prototypes
-> notes/figures/paper_prototypes.pdf
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from scipy import stats

from abstract_values.visualize import figure_project_status as ps
from abstract_values.visualize import figure_extended_cogmodel as ec

REPO, DATA, A3, LOWRANK = ps.REPO, ps.DATA, ps.A3, ps.LOWRANK
MAP_COL, MAP_LABEL, BOLD = ps.MAP_COL, ps.MAP_LABEL, ps.BOLD
C_V1, C_IPS, C_CTRL = ps.C_V1, ps.C_IPS, "0.55"
W = 7.25
OUT = REPO / "notes/figures/paper_prototypes.pdf"
ORI_CMAP = plt.get_cmap("hsv")


def letter(fig, ax, s, dx=-0.045, dy=0.012):
    b = ax.get_position()
    fig.text(b.x0 + dx, b.y1 + dy, s, fontsize=8, va="bottom", ha="left", **BOLD)


def ftitle(fig, s):
    fig.text(0.01, 0.995, s, fontsize=9, va="top", **BOLD, color="0.25")


def despine(*axes):
    for a in axes:
        ps.despine(a)


def gabor(ori_deg, n=96, sf=5.0):
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    th = np.deg2rad(ori_deg)
    # orientation measured counter-clockwise from horizontal: bars run along th
    u = -x * np.sin(th) + y * np.cos(th)
    return 0.5 + 0.5 * np.cos(2 * np.pi * sf * u) * np.exp(-(x ** 2 + y ** 2) / 0.35)


# ============================================================================ Fig. 1
def fig1(pdf, cells):
    fig = plt.figure(figsize=(W, 4.6))
    ftitle(fig, "Fig. 1  Task and theory")

    # a: trial timeline
    ax = fig.add_axes([0.02, 0.70, 0.96, 0.24])
    ax.set(xlim=(0, 100), ylim=(0, 30))
    ax.axis("off")
    screens = [(2, "Fixation", "1 s"), (22, "Gabor", "1.5 s"), (42, "Delay", "4–5.5 s"),
               (62, "Bid", "3.5 s"), (82, "Outcome", "1 s")]
    for i, (x, lab, dur) in enumerate(screens):
        y0 = 4 + (4 - i) * 2.2
        ax.add_patch(FancyBboxPatch((x, y0), 15, 15, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc="0.5", ec="0.3", lw=0.6))
        cx, cy = x + 7.5, y0 + 7.5
        if lab == "Gabor":
            ax.imshow(gabor(30), cmap="gray", extent=(x + 2, x + 13, y0 + 2, y0 + 13),
                      vmin=0, vmax=1, zorder=3)
        elif lab == "Bid":
            ax.plot([x + 2, x + 13], [cy, cy], color="w", lw=1.2)
            ax.plot([x + 9.5], [cy], "o", color="#F2C14E", ms=3.5)
            ax.text(x + 2, cy - 2.5, "2", color="w", fontsize=5, ha="center")
            ax.text(x + 13, cy - 2.5, "42 CHF", color="w", fontsize=5, ha="center")
        elif lab == "Outcome":
            ax.text(cx, cy, "Bought\nfor 17 CHF", color="w", fontsize=5.5, ha="center",
                    va="center")
        else:
            ax.plot(cx, cy, "+", color="w", ms=5, mew=1)
        ax.text(cx, y0 + 16.2, lab, ha="center", fontsize=7, **BOLD)
        ax.text(cx, y0 - 2.4, dur, ha="center", fontsize=6.5, color="0.35")
    ax.text(100, -4, "BDM auction: bidding the true value is optimal", ha="right", fontsize=6.5,
            color="0.35", style="italic")
    fig.text(0.01, 0.94, "a", fontsize=8, **BOLD)

    # b: the two mappings, with the value density each induces
    ax = fig.add_axes([0.07, 0.10, 0.20, 0.44])
    m = cells.groupby(["mapping", "orientation"])["value"].mean().reset_index()
    for mp, g in m.groupby("mapping"):
        ax.plot(g.orientation, g.value, "-o", ms=2, color=MAP_COL[mp], lw=1.1)
    ax.text(12, 36, "Misaligned", color=MAP_COL["cdf"], fontsize=7)
    ax.text(100, 6, "Aligned", color=MAP_COL["inverse_cdf"], fontsize=7)
    ax.set(xlabel="Orientation (deg)", ylabel="Value (CHF)", xticks=[0, 90, 180],
           yticks=[2, 22, 42], title="One mapping per session")
    axd = fig.add_axes([0.275, 0.10, 0.04, 0.44], sharey=ax)
    x = np.linspace(2, 42, 300)
    for mp, g in m.groupby("mapping"):
        dens = np.exp(-0.5 * ((x[:, None] - g.value.to_numpy()[None]) / 2.0) ** 2).sum(1)
        axd.fill_betweenx(x, 0, dens / dens.max(), color=MAP_COL[mp], alpha=0.3, lw=0)
    axd.axis("off")
    axd.text(0.5, 43, "Value\ndensity", fontsize=6, ha="center", va="bottom", color="0.35")
    despine(ax)
    letter(fig, ax, "b", dx=-0.06)

    # c: the two stages, and the behaviour they predict
    ax = fig.add_axes([0.37, 0.33, 0.30, 0.26])
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")
    for x, t, s, col in [(0, "Perception", "Efficient code\nfor orientation", "#DCE3F2"),
                         (36, "Valuation", "Efficient code\nfor value", "#E6E1F0"),
                         (72, "Response", "Slider\nbid", "#E2EBDB")]:
        ax.add_patch(FancyBboxPatch((x, 6), 28, 28, boxstyle="round,pad=0,rounding_size=2",
                                    fc=col, ec="none"))
        ax.text(x + 14, 27, t, ha="center", fontsize=7, **BOLD)
        ax.text(x + 14, 15, s, ha="center", va="center", fontsize=6.2)
    for a_, b_ in [(28, 36), (64, 72)]:
        ax.add_patch(FancyArrowPatch((a_ + 0.5, 20), (b_ - 0.5, 20), arrowstyle="-|>",
                                     mutation_scale=7, lw=0.8))
    ax.text(50, 0, "Each stage adapts to the statistics it sees", ha="center", fontsize=6.3,
            color="0.35", style="italic")
    fig.text(0.37, 0.60, "c", fontsize=8, **BOLD)

    axp = fig.add_axes([0.42, 0.08, 0.22, 0.20])
    g = ec.ppc_group()
    g = g[(g.model == ec.BEST) & (g.draw >= 0)].groupby(["mapping", "orientation"]).bias.mean()
    for mp in ["cdf", "inverse_cdf"]:
        s = g.loc[mp]
        axp.plot(s.index, s.values, color=MAP_COL[mp], lw=1.2)
    axp.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    axp.set(xlabel="Orientation (deg)", ylabel="Bid − value", xticks=[0, 90, 180],
            yticks=[-2, 0, 2], title="Predicted bias reverses")
    despine(axp)

    # d: the predicted neural geometry
    ax = fig.add_axes([0.70, 0.06, 0.29, 0.55])
    ax.set(xlim=(-1.3, 3.6), ylim=(-1.6, 1.9), aspect="equal")
    ax.axis("off")
    oris = np.arange(7.5, 180, 7.5)
    for o in oris:                                  # V1: orientation on a circle
        a = np.deg2rad(2 * o)
        ax.plot(np.cos(a), np.sin(a), "o", ms=3.6, color=ORI_CMAP(o / 180), mec="k",
                mew=0.3)
    ax.add_patch(Circle((0, 0), 1, fill=False, lw=0.6, color="0.6", zorder=0))
    ax.text(0, 1.35, "V1", ha="center", fontsize=8, color=C_V1, **BOLD)
    ax.text(0, -1.45, "Circle: 7.5° and 172.5°\nare neighbours", ha="center", fontsize=6.2,
            va="top")
    ys = np.linspace(-1, 1, len(oris))              # IPS: ordered along the value line
    for o, y in zip(oris, ys):
        ax.plot(2.6, y, "o", ms=3.6, color=ORI_CMAP(o / 180), mec="k", mew=0.3)
    ax.plot([2.6, 2.6], [-1, 1], color="0.6", lw=0.6, zorder=0)
    ax.text(2.6, 1.35, "IPS", ha="center", fontsize=8, color=C_IPS, **BOLD)
    ax.text(2.95, 1, "42 CHF", fontsize=6, va="center")
    ax.text(2.95, -1, "2 CHF", fontsize=6, va="center")
    ax.text(2.6, -1.45, "Line: ordered like\nthe response scale", ha="center", fontsize=6.2,
            va="top")
    ax.add_patch(FancyArrowPatch((1.25, 0), (2.3, 0), arrowstyle="-|>", mutation_scale=8,
                                 lw=0.9))
    fig.text(0.70, 0.60, "d", fontsize=8, **BOLD)
    fig.text(0.725, 0.60, "Predicted geometry", fontsize=7.5, **BOLD)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================================ Fig. 2
def fig2(pdf, cells):
    fig = plt.figure(figsize=(W, 4.4))
    ftitle(fig, "Fig. 2  Efficient coding in perception and valuation, within participants")
    gs = fig.add_gridspec(2, 3, left=0.08, right=0.98, bottom=0.10, top=0.90, wspace=0.5,
                          hspace=0.75)  # row 2 uses gs2 (wider left margin for the ladder labels)
    rng = np.random.default_rng(1)

    ax = fig.add_subplot(gs[0, 0])                  # a bias
    e = cells.groupby(["mapping", "orientation"])["error"].agg(["mean", "sem"]).reset_index()
    ax.axvspan(65, 115, color="0.93", lw=0, zorder=0)
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for mp, g in e.groupby("mapping"):
        ax.fill_between(g.orientation, g["mean"] - g["sem"], g["mean"] + g["sem"],
                        color=MAP_COL[mp], alpha=0.25, lw=0)
        ax.plot(g.orientation, g["mean"], color=MAP_COL[mp], lw=1.1)
    ax.set(xlabel="Orientation (deg)", ylabel="Bid − value (CHF)", xticks=[0, 90, 180],
           title="Valuation bias")
    ax.text(0.98, 0.95, "Aligned", color=MAP_COL["inverse_cdf"], ha="right", fontsize=7,
            transform=ax.transAxes, va="top")
    ax.text(0.98, 0.83, "Misaligned", color=MAP_COL["cdf"], ha="right", fontsize=7,
            transform=ax.transAxes, va="top")
    axes = [ax]

    ax = fig.add_subplot(gs[0, 1])                  # b slopes
    w = cells[cells.orientation.between(65, 115)]
    sl = (w.groupby(["subject", "mapping"])
           .apply(lambda g: np.polyfit(g.orientation - 90, g.error, 1)[0]).unstack().dropna())
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, mp in enumerate(["inverse_cdf", "cdf"]):
        ps.dots(ax, i, sl[mp], MAP_COL[mp], rng, alpha=0.5)
        ps.mean_sem(ax, i, sl[mp], MAP_COL[mp])
    t, _ = stats.ttest_rel(sl["inverse_cdf"], sl["cdf"])
    ax.set(xticks=[0, 1], xticklabels=["Aligned", "Misaligned"], xlim=(-0.6, 1.6),
           ylabel="Bias slope 65–115° (CHF/deg)", title="Reversal within participants")
    ax.text(0.5, 0.97, f"t({len(sl) - 1}) = {t:.1f}", ha="center", va="top",
            transform=ax.transAxes, fontsize=6.5)
    axes.append(ax)

    ax = fig.add_subplot(gs[0, 2])                  # c bid noise
    s = cells.groupby(["mapping", "orientation"])["bid_sd"].agg(["mean", "sem"]).reset_index()
    for mp, g in s.groupby("mapping"):
        ax.fill_between(g.orientation, g["mean"] - g["sem"], g["mean"] + g["sem"],
                        color=MAP_COL[mp], alpha=0.25, lw=0)
        ax.plot(g.orientation, g["mean"], color=MAP_COL[mp], lw=1.1)
    ax.set(xlabel="Orientation (deg)", ylabel="Bid SD (CHF)", xticks=[0, 90, 180],
           ylim=(0, None), title="Bid noise dips at vertical")
    axes.append(ax)

    gs2 = fig.add_gridspec(1, 3, left=0.17, right=0.98, bottom=0.10, top=0.40, wspace=0.55)
    ax = fig.add_subplot(gs2[0])                    # d ladder
    ec.ladder(ax)
    ax.set_title("Model comparison")
    axes.append(ax)
    ax = fig.add_subplot(gs2[1])                    # e prior
    ec.prior_panel(ax, ec.prior_curves())
    axes.append(ax)
    ax = fig.add_subplot(gs2[2])                    # f perceptual noise in degrees
    ec.perceptual_noise_panel(ax, ec.noise_curves())
    axes.append(ax)
    despine(*axes)
    for a, l in zip(axes, "abcdef"):
        letter(fig, a, l, dx=-0.16 if l == "d" else -0.06)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================================ Fig. 3
def flat_orientation_code(fig, rect):
    import cortex  # noqa: F401
    from abstract_values.visualize import qc_flatmaps as qf
    from abstract_values.visualize.figure_brain_gallery import crop, ramp, ROIS
    from matplotlib.colors import LinearSegmentedColormap
    g = np.load(REPO / "notes/data/brain_gallery_fsaverage.npz")
    reds = LinearSegmentedColormap.from_list("r", ["#FBE3C8", "#F2A06A", "#C8412F", "#6E0F12"])
    ax = fig.add_axes(rect)
    qf.draw_flat(ax, qf.blended(g["ori_gain"], ramp(g["ori_gain"], 0.003, 0.012), 0.006, 0.032,
                                reds), rois=ROIS, labels=True)
    crop(ax)
    return ax


def fig3(pdf, cells):
    fig = plt.figure(figsize=(W, 5.2))
    ftitle(fig, "Fig. 3  From a circle in V1 to a line in IPS")
    rng = np.random.default_rng(2)

    ax0 = flat_orientation_code(fig, [-0.02, 0.48, 0.50, 0.46])
    fig.text(0.01, 0.93, "a", fontsize=8, **BOLD)
    fig.text(0.035, 0.93, "Orientation is coded from V1 to IPS", fontsize=7.5, **BOLD)

    # b: circular minus ordered code by ROI
    ax = fig.add_axes([0.52, 0.58, 0.46, 0.30])
    d = pd.read_csv(DATA / "quantile_models_per_subject.tsv", sep="\t", dtype={"subject": str})
    d = d[(~d.smoothed) & (d.selection == "All voxels")]
    d["wrap"] = (d["quantile_wrapped"] - d["quantile"]) * 10
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, (r, _) in enumerate(ps.ROIS_Q):
        v = d.loc[d.roi == r, "wrap"].to_numpy()
        col = C_V1 if v.mean() > 0 else C_IPS
        ps.dots(ax, i, v, col, rng, alpha=0.25)
        ps.mean_sem(ax, i, v, col)
    ax.set_xticks(range(len(ps.ROIS_Q)), [l for _, l in ps.ROIS_Q])
    ax.set(ylabel="cvR² difference (×10⁻³)", ylim=(-2.5, 2.5),
           title="Circular minus ordered code")
    ax.text(0.01, 0.97, "Circle fits better", transform=ax.transAxes, color=C_V1, fontsize=7,
            va="top")
    ax.text(0.99, 0.03, "Line fits better", transform=ax.transAxes, color=C_IPS, fontsize=7,
            ha="right")
    letter(fig, ax, "b", dx=-0.06)
    axes = [ax]

    # c: pattern distinctiveness
    ax = fig.add_axes([0.08, 0.10, 0.25, 0.30])
    p = pd.read_csv(A3 / "profile_rowmean.tsv", sep="\t")
    p = p[p.kind == "crossnobis"]
    for roi, col in [("V1", C_V1), ("IPS", C_IPS)]:
        g = p[p.roi == roi]
        ax.plot(g.ori_i, g.d_rel, "-o", ms=2.2, color=col, lw=1)
        ax.text(182, g.d_rel.iloc[-1], roi, color=col, fontsize=7, va="center")
    ax.axhline(1, color="0.7", lw=0.6, ls="--", zorder=0)
    ax.set(xlabel="Orientation (deg)", ylabel="Distance to all others (rel.)",
           xticks=[0, 90, 180], title="Ends apart in IPS")
    letter(fig, ax, "c", dx=-0.07)
    axes.append(ax)

    # d: vertical as a category, identical under both mappings
    ax = fig.add_axes([0.42, 0.10, 0.18, 0.30])
    ig = pd.read_csv(A3 / "index_group.tsv", sep="\t")
    ig = ig[ig.kind == "crossnobis"]
    for j, roi in enumerate(["V1", "IPS"]):
        for k, mp in enumerate(["cdf", "inverse_cdf"]):
            r = ig[(ig.roi == roi) & (ig.mapping == mp)].iloc[0]
            x = j + (k - 0.5) * 0.3
            ax.plot([x, x], [r.global_lo, r.global_hi], color=MAP_COL[mp], lw=1.2)
            ax.plot(x, r.global_ratio, "o", color=MAP_COL[mp], mec="k", mew=0.6, ms=5)
    ax.axhline(1, color="0.7", lw=0.6, ls="--", zorder=0)
    ax.set(xticks=[0, 1], xticklabels=["V1", "IPS"], xlim=(-0.6, 1.6), ylim=(0.8, 3),
           ylabel="90° vs others (ratio)", title="Vertical stands apart")
    for k, mp in enumerate(["cdf", "inverse_cdf"]):
        ax.text(0.03, 0.97 - k * 0.09, MAP_LABEL[mp], color=MAP_COL[mp], fontsize=6.5,
                va="top", transform=ax.transAxes)
    letter(fig, ax, "d", dx=-0.07)
    axes.append(ax)

    # e: tuning follows the quantile
    ax = fig.add_axes([0.70, 0.10, 0.28, 0.30])
    m = pd.read_csv(DATA / "mix_lambda_width.tsv", sep="\t")
    m = m[m.cond == "observed"]
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, (r, lab) in enumerate(ps.ROIS_M):
        v = ((m.loc[m.roi == r, "cvr2_fixed1_1"] - m.loc[m.roi == r, "cvr2_fixed0_0"])
             * 1e3).to_numpy()
        col = C_V1 if r == "V1" else C_IPS if r.startswith("IPS") else C_CTRL
        ps.mean_sem(ax, i, v, col)
    ax.set_xticks(range(len(ps.ROIS_M)), [l for _, l in ps.ROIS_M])
    ax.tick_params(axis="x", labelrotation=40)
    for t in ax.get_xticklabels():
        t.set_ha("right")
        t.set_rotation_mode("anchor")
    ax.set(ylabel="Quantile minus fixed value\n(cvR², ×10⁻³)", ylim=(0, None),
           title="Tuning follows the quantile")
    letter(fig, ax, "e", dx=-0.07)
    axes.append(ax)
    despine(*axes)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================================ Fig. 4
def fig4(pdf):
    fig = plt.figure(figsize=(W, 2.9))
    ftitle(fig, "Fig. 4  Coupling from V1 follows the mapping in force")
    rng = np.random.default_rng(3)

    # a: logic
    ax = fig.add_axes([0.06, 0.18, 0.36, 0.62])
    th = np.linspace(0, 180, 361)
    for c in np.arange(0, 180, 22.5):
        y = np.exp(2 * (np.cos(np.deg2rad(2 * (th - c))) - 1))
        ax.plot(th, y, color=ORI_CMAP(c / 180), lw=0.8, alpha=0.8)
    m = ps.behaviour_cells().groupby(["mapping", "orientation"]).value.mean()
    target = 17.0
    for mp, dy in [("cdf", 1.25), ("inverse_cdf", 1.45)]:
        g = m.loc[mp]
        o = float(np.interp(target, g.values, g.index.to_numpy()))
        ax.annotate("", xy=(o, 1.05), xytext=(o, dy), arrowprops=dict(
            arrowstyle="-|>", color=MAP_COL[mp], lw=1.0, mutation_scale=7))
        ax.text(o + 3, dy, f"{MAP_LABEL[mp]}: 17 CHF = {o:.0f}°", color=MAP_COL[mp],
                fontsize=6.5, va="center")
    ax.set(xlabel="Orientation preferred by V1 channel (deg)", xticks=[0, 90, 180], yticks=[],
           ylim=(0, 1.6), xlim=(0, 180))
    ax.spines["left"].set_visible(False)
    ax.set_title("A target voxel preferring 17 CHF should\ncouple to a different V1 channel "
                 "per mapping", fontsize=7)
    despine(ax)
    fig.text(0.01, 0.88, "a", fontsize=8, **BOLD)

    # b: data
    ax = fig.add_axes([0.53, 0.22, 0.44, 0.58])
    cc = pd.read_csv(DATA / "cf_control_targets.tsv", sep="\t", dtype={"subject": str})
    order = [("IPS0", "IPS0", C_IPS), ("IPS12", "IPS1–2", C_IPS), ("IPS345", "IPS3–5", C_IPS),
             ("V3ab", "V3a/b", C_CTRL), ("hV4", "hV4", C_CTRL), ("LO", "LO", C_CTRL),
             ("TO", "TO", C_CTRL)]
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, (t, _, col) in enumerate(order):
        v = cc.loc[cc.target == t, "score"].to_numpy() * 1e3
        ps.dots(ax, i, v, col, rng, w=0.1, alpha=0.3)
        ps.mean_sem(ax, i, v, col)
    ax.set_xticks(range(len(order)), [o[1] for o in order])
    ax.axvspan(2.5, len(order) - 0.5, color="0.95", lw=0, zorder=0)
    ax.text(0.99, 0.97, "Visual control regions", transform=ax.transAxes, ha="right",
            va="top", fontsize=6.5, color="0.4")
    ax.set(ylabel="Mapping-specific coupling (×10⁻³)",
           title=f"Coupling follows the mapping (n = {cc.subject.nunique()})")
    despine(ax)
    letter(fig, ax, "b", dx=-0.07)
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================================ Fig. 4 (v2)
TGT = [("IPS0IPS12IPS345", "IPS0–5", C_IPS), ("IPS0", "IPS0", C_IPS), ("IPS12", "IPS1–2", C_IPS),
       ("IPS345", "IPS3–5", C_IPS), ("hV4", "hV4", C_CTRL), ("LO", "LO", C_CTRL)]


def dotcol(ax, rows, col_name, rng, scale=1.0):
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, (t, _, col) in enumerate(rows[1]):
        v = rows[0].loc[rows[0].target == t, col_name].to_numpy() * scale
        ps.dots(ax, i, v, col, rng, w=0.1, alpha=0.3)
        ps.mean_sem(ax, i, v, col)
        p = stats.ttest_1samp(v, 0).pvalue
        star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
        ax.text(i, 1.0, star, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=7)
    ax.set_xticks(range(len(rows[1])), [o[1] for o in rows[1]])
    ax.tick_params(axis="x", labelrotation=40)
    for t in ax.get_xticklabels():
        t.set_ha("right")
        t.set_rotation_mode("anchor")


def fig4v2(pdf):
    fig = plt.figure(figsize=(W, 4.9))
    ftitle(fig, "Fig. 4  The same IPS voxels draw on different V1 populations under each mapping")
    rng = np.random.default_rng(3)
    al = pd.read_csv(DATA / "cf_voxel_shift_aligned.tsv", sep="\t", dtype={"subject": str})
    dm = pd.read_csv(DATA / "cf_voxel_shift_diffmap.tsv", sep="\t", dtype={"subject": str})
    su = pd.read_csv(DATA / "cf_voxel_shift_subjects.tsv", sep="\t", dtype={"subject": str})
    n = su[su.target == TGT[0][0]].subject.nunique()

    # a: aligned profiles, same voxels, two references
    ax = fig.add_axes([0.08, 0.60, 0.26, 0.26])
    g = (al.groupby(["subject", "reference", "offset"]).cf.mean().reset_index()
           .groupby(["reference", "offset"]).cf.agg(["mean", "sem"]).reset_index())
    for ref, col, lab in [("current", C_IPS, "Orientation worth its value\nunder this session's mapping"),
                          ("other", "0.6", "... under the other mapping")]:
        q = g[g.reference == ref]
        ax.fill_between(q.offset, (q["mean"] - q["sem"]) * 1e3, (q["mean"] + q["sem"]) * 1e3,
                        color=col, alpha=0.25, lw=0)
        ax.plot(q.offset, q["mean"] * 1e3, color=col, lw=1.2)
    ax.axvline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    ax.set(xlabel="V1 orientation relative to reference (deg)", xticks=[-90, -45, 0, 45, 90],
           ylabel="Coupling (×10⁻³)", title="Aligned coupling profiles")
    ax.text(0.03, 0.97, "This mapping", color=C_IPS, transform=ax.transAxes, va="top", fontsize=6.5)
    ax.text(0.03, 0.86, "Other mapping", color="0.5", transform=ax.transAxes, va="top", fontsize=6.5)
    letter(fig, ax, "a", dx=-0.07)
    axes = [ax]

    # b-c: difference map, observed and predicted, with the two mappings' ridges
    from abstract_values.connective_fields.gates import load_mappings
    ori, maps = load_mappings()
    vb = np.linspace(2, 42, 200)
    for k, (col, ttl, lt) in enumerate([("predicted", "Predicted change", "b"),
                                        ("observed", "Observed change", "c")]):
        ax = fig.add_axes([0.41 + k * 0.29, 0.60, 0.23, 0.26])
        h = dm.groupby(["value_bin", "orientation"])[col].mean().unstack()
        z = h.to_numpy()
        z = (z - z.mean(1, keepdims=True)) / np.abs(z).max()
        ax.imshow(z.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                  extent=(h.index.min() - 2, h.index.max() + 2, -2.5, 177.5))
        for mp in ["cdf", "inverse_cdf"]:
            ax.plot(vb, np.interp(vb, maps[mp], ori), color=MAP_COL[mp], lw=1.0)
        ax.set(xlabel="Preferred value of IPS voxel (CHF)", xticks=[2, 22, 42],
               yticks=[0, 90, 180], title=ttl)
        if k == 0:
            ax.set_ylabel("V1 orientation (deg)")
        letter(fig, ax, lt, dx=-0.05 if k else -0.06)
        axes.append(ax)
    fig.text(0.985, 0.895, "Misaligned minus Aligned", ha="right", fontsize=6.5, color="0.35")

    rows = (su, TGT)
    ax = fig.add_axes([0.08, 0.12, 0.26, 0.28])            # d split-half replication
    dotcol(ax, rows, "r_split", rng)
    ax.set(ylabel="Split-half r of the change", title="Each voxel's change replicates")
    letter(fig, ax, "d", dx=-0.07)
    axes.append(ax)
    ax = fig.add_axes([0.41, 0.12, 0.26, 0.28])            # e cross-half match to prediction
    su["s_half"] = (su.s_odd + su.s_even) / 2
    dotcol(ax, rows, "s_half", rng)
    ax.set(ylabel="r(change, predicted change)", title="And it is the predicted change")
    letter(fig, ax, "e", dx=-0.06)
    axes.append(ax)
    ax = fig.add_axes([0.72, 0.12, 0.26, 0.28])            # f voxel-wise score replicates
    dotcol(ax, rows, "score_replication", rng)
    ax.set(ylabel="Odd vs even runs (Fisher z)", title="Which voxels follow it replicates")
    letter(fig, ax, "f", dx=-0.06)
    axes.append(ax)
    despine(*axes)
    fig.text(0.01, 0.01, f"n = {n}; V1 orientation channels from the inverted encoding model; "
             "neighbouring trials removed", fontsize=6, color="0.5")
    pdf.savefig(fig)
    plt.close(fig)


# ============================================================================ Fig. 5
def fig5(pdf):
    fig = plt.figure(figsize=(W, 2.9))
    ftitle(fig, "Fig. 5  Trial-to-trial neural noise reaches the bid")
    rng = np.random.default_rng(4)
    bv = pd.read_csv(LOWRANK / "beyond_visual_by_subject.tsv", sep="\t")
    regions = ["V1", "V2", "V3", "IPS0", "IPS1–2", "IPS3–5"]
    col = {r: (C_V1 if r in ("V1", "V2", "V3") else C_IPS) for r in regions}

    ax = fig.add_axes([0.08, 0.22, 0.40, 0.58])
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, r in enumerate(regions):
        v = bv.loc[bv.region == r, "alone"]
        ps.dots(ax, i, v, col[r], rng, w=0.1, alpha=0.3)
        ps.mean_sem(ax, i, v, col[r])
    ax.set_xticks(range(len(regions)), regions)
    ax.set(ylabel="Partial r with bid\n(beyond true value)",
           title="Decoded value predicts the bid (n = 36)")
    despine(ax)
    letter(fig, ax, "a", dx=-0.07)

    ax = fig.add_axes([0.58, 0.22, 0.40, 0.58])
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, r in enumerate(regions):
        g = bv[bv.region == r]
        ps.mean_sem(ax, i - 0.12, g["alone"], "0.75", ms=4)
        ps.mean_sem(ax, i + 0.12, g["beyond_visual"], col[r])
    ax.set_xticks(range(len(regions)), regions)
    ax.set(ylabel="Partial r with bid", title="Beyond the other visual areas' decodes")
    ax.plot(0.03, 0.95, "o", color="0.75", mec="k", mew=0.6, ms=4, transform=ax.transAxes)
    ax.text(0.06, 0.95, "Alone", transform=ax.transAxes, va="center", fontsize=6.5)
    ax.plot(0.22, 0.95, "o", color=C_IPS, mec="k", mew=0.6, ms=4, transform=ax.transAxes)
    ax.text(0.25, 0.95, "Controlling V1–V3", transform=ax.transAxes, va="center", fontsize=6.5)
    ax.set_ylim(0, 0.1)
    despine(ax)
    letter(fig, ax, "b", dx=-0.07)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    cells = ps.behaviour_cells()
    with PdfPages(OUT) as pdf:
        fig1(pdf, cells)
        fig2(pdf, cells)
        fig3(pdf, cells)
        fig4(pdf)
        if (DATA / 'cf_voxel_shift_subjects.tsv').exists():
            fig4v2(pdf)
        fig5(pdf)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
