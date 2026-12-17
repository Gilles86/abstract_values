"""Figure 3 prototype: the orientation code changes shape along the pathway (2026-12-17).

    a  where orientation is coded (group cvR² of the orientation model over the null)
    b  circular minus ordered (line) code per ROI + all of IPS; smoothed betas (primary);
       bracket: V1-V3 vs IPS
    c  each orientation's pattern distance to all others (crossnobis), V1 vs IPS: the two ends
       (7.5 and 172.5 deg) stand apart in IPS -- the code does not wrap
    d  90 deg stands apart from all other orientations, more in IPS; equal under both mappings

Inputs: notes/data/quantile_models_per_subject.tsv, notes/data/brain_gallery_fsaverage.npz,
/data/ds-abstractvalue/derivatives/followup_2026-10/a3_categorical_90/ (per-subject crossnobis
RDMs, index_group.tsv, ips_vs_v1.tsv). The ends index is cached in
notes/data/fig3_ends_profile.tsv.

    PYTHONPATH=. ~/mambaforge/envs/pycortex2/bin/python -m abstract_values.visualize.figure3_versions
-> notes/figures/fig3_prototype.pdf
"""
from __future__ import annotations

import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy import stats

from abstract_values.visualize import figure_project_status as ps
from abstract_values.visualize import figure_extended_cogmodel as ec  # noqa: F401  (rcParams)
from abstract_values.visualize.figure2_versions import ax_in as _ax_in, stars

REPO = ps.REPO
DATA = REPO / "notes/data"
A3 = ps.A3
OUT = REPO / "notes/figures/fig3_prototype.pdf"
ENDS = DATA / "fig3_ends_profile.tsv"
BOLD = dict(fontfamily="Arial", fontweight="bold")
W, H = 7.25, 4.35
C_V1, C_IPS = "#3B5BA5", "#8172B2"
MAP_COL, MAP_LABEL = ps.MAP_COL, ps.MAP_LABEL
ROIS_Q = ps.ROIS_Q
EARLY, IPS = ["BensonV1", "BensonV2", "BensonV3"], ["IPS0", "IPS12", "IPS345"]


def ax_in(fig, x, y, w, h, **kw):
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def letter(fig, s, x, y):
    fig.text(x / W, y / H, s, fontsize=8, va="top", ha="left", **BOLD)


def title(fig, s, x, y):
    fig.text(x / W, y / H, s, fontsize=6.8, va="bottom")


def despine(ax):
    for s in ("left", "bottom"):
        ax.spines[s].set_position(("outward", 3))


def hier_col(i, n):
    """Blue (V1) to purple (IPS) along the hierarchy."""
    a = np.array(matplotlib.colors.to_rgb(C_V1))
    b = np.array(matplotlib.colors.to_rgb(C_IPS))
    return tuple(a + (b - a) * i / (n - 1))


# ------------------------------------------------------------------ a
def flatmap(fig):
    import cortex  # noqa: F401
    from matplotlib.colors import LinearSegmentedColormap
    from abstract_values.visualize import qc_flatmaps as qf
    from abstract_values.visualize.figure_brain_gallery import ramp, ROIS
    g = np.load(DATA / "brain_gallery_fsaverage.npz")
    reds = LinearSegmentedColormap.from_list("r", ["#FBE3C8", "#F2A06A", "#C8412F", "#6E0F12"])
    ax = ax_in(fig, -0.05, 2.25, 3.55, 1.75)
    qf.draw_flat(ax, qf.blended(g["ori_gain"], ramp(g["ori_gain"], 0.003, 0.012), 0.006, 0.032,
                                reds), rois=ROIS, labels=True)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_xlim(x0 + 0.22 * (x1 - x0), x0 + 0.78 * (x1 - x0))
    ax.set_ylim(y0 + 0.30 * (y1 - y0), y0 + 0.86 * (y1 - y0))
    cax = ax_in(fig, 0.35, 2.2, 0.9, 0.06)
    sm = plt.cm.ScalarMappable(cmap=reds, norm=plt.Normalize(0.6, 3.2))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0.6, 3.2])
    cb.ax.tick_params(labelsize=6, length=2)
    cb.outline.set_visible(False)
    fig.text(1.35 / W, 2.23 / H, "Orientation model, cvR² over\nthe shuffled-label null (%)",
             fontsize=5.8, va="center", color="0.3", linespacing=1.0)
    title(fig, "Orientation is coded from V1 into IPS", 0.17, 4.06)
    letter(fig, "a", 0.0, 4.3)


# ------------------------------------------------------------------ b
def circle_vs_line(fig):
    d = pd.read_csv(DATA / "quantile_models_per_subject.tsv", sep="\t", dtype={"subject": str})
    d = d[d.smoothed & (d.selection == "All voxels")].copy()
    d["wrap"] = (d["quantile_wrapped"] - d["quantile"]) * 10      # % -> x1e-3
    w = d.pivot(index="subject", columns="roi", values="wrap")
    n = d.pivot(index="subject", columns="roi", values="n")
    w["IPSall"] = (w[IPS] * n[IPS]).sum(1) / n[IPS].sum(1)
    early = w[EARLY].mean(1)
    rois = ROIS_Q + [("IPSall", "All\nIPS")]
    ax = ax_in(fig, 3.95, 2.45, 3.2, 1.35)
    rng = np.random.default_rng(3)
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    xs = list(range(len(ROIS_Q))) + [len(ROIS_Q) + 0.6]
    lo, hi = -2.6, 2.6
    for k, ((r, lab), x) in enumerate(zip(rois, xs)):
        v = w[r].dropna().to_numpy()
        col = hier_col(min(k, len(ROIS_Q) - 1), len(ROIS_Q))
        ps.dots(ax, x, np.clip(v, lo, hi), col, rng, alpha=0.22)
        ps.mean_sem(ax, x, v, col, ms=4 if r != "IPSall" else 5)
        p = stats.ttest_1samp(v, 0).pvalue
        if p < .05:
            ax.text(x, hi + 0.05, stars(p), ha="center", va="bottom", fontsize=6.5)
    ax.axvline(len(ROIS_Q) - 0.2, color="0.85", lw=0.6, zorder=0)
    ax.set_xticks(xs, [l for _, l in rois], fontsize=6.3)
    ax.set(xlim=(-1.9, xs[-1] + 0.6), ylim=(lo, hi + 0.9), yticks=[-2, -1, 0, 1, 2],
           ylabel="cvR² difference (×10⁻³)")
    # bracket early vs all IPS
    p = stats.ttest_rel(early.loc[w.index], w["IPSall"]).pvalue
    yb = hi + 0.62
    ax.plot([0, 0, xs[-1], xs[-1]], [yb - 0.12, yb, yb, yb - 0.12], color="k", lw=0.6)
    ax.text(xs[-1] / 2, yb + 0.02, f"V1–V3 vs IPS {stars(p)}", ha="center",
            va="bottom", fontsize=6)
    for y, va, txt, col in ((hi - 0.2, "top", "Circle\nfits better", C_V1),
                            (lo + 0.1, "bottom", "Line\nfits better", C_IPS)):
        ax.text(-1.85, y, txt, color=col, fontsize=5.8, ha="left", va=va, linespacing=1.0)
    despine(ax)
    title(fig, "The circular code fades from V1 to IPS", 4.05, 4.06)
    letter(fig, "b", 3.55, 4.3)
    print("b: early vs IPS p =", p, "| all IPS p =",
          stats.ttest_1samp(w["IPSall"].dropna(), 0).pvalue)


# ------------------------------------------------------------------ c
def ends_profile():
    if ENDS.exists():
        return pd.read_csv(ENDS, sep="\t", dtype={"subject": str})
    rows = []
    for f in sorted(glob.glob(str(A3 / "sub-*/sub-*_desc-a3_rdm.tsv"))):
        r = pd.read_csv(f, sep="\t", dtype={"subject": str})
        r = r[(r.kind == "crossnobis") & (r.split == "all") & r.roi.isin(["V1", "IPS"])]
        for (sub, roi), g in r.groupby(["subject", "roi"]):
            both = pd.concat([g[["ori_i", "ori_j", "d"]],
                              g.rename(columns={"ori_i": "ori_j", "ori_j": "ori_i"})[
                                  ["ori_i", "ori_j", "d"]]])
            prof = both.groupby("ori_i").d.mean()                 # over partners & mappings
            prof = prof / prof.mean()
            for o, v in prof.items():
                rows.append(dict(subject=sub, roi=roi, orientation=o, d_rel=v))
    out = pd.DataFrame(rows)
    out.to_csv(ENDS, sep="\t", index=False)
    return out


def ends_panel(fig):
    e = ends_profile()
    ax = ax_in(fig, 0.55, 0.45, 2.7, 1.15)
    ax.axhline(1, color="0.7", lw=0.6, ls="--", zorder=0)
    for roi, col in (("V1", C_V1), ("IPS", C_IPS)):
        g = e[e.roi == roi].groupby("orientation").d_rel
        m, s = g.mean(), g.sem()
        ax.fill_between(m.index, m - s, m + s, color=col, alpha=0.2, lw=0)
        ax.plot(m.index, m.values, "-o", ms=2.2, lw=0.9, color=col)
        ax.text(178, m.iloc[-1] + (0.1 if roi == "IPS" else -0.12), roi, color=col,
                fontsize=6.5, ha="left", va="center")
    # ends index: ends vs the rest (90 deg excluded), IPS vs V1
    ends = {7.5, 172.5}
    idx = (e[e.orientation.isin(ends)].groupby(["subject", "roi"]).d_rel.mean()
           - e[~e.orientation.isin(ends | {90.0})].groupby(["subject", "roi"]).d_rel.mean()
           ).unstack().dropna()
    p = stats.wilcoxon(idx["IPS"] - idx["V1"]).pvalue
    for o in ends:
        ax.annotate("", xy=(o, 1.62), xytext=(o + (12 if o < 90 else -12), 1.82),
                    arrowprops=dict(arrowstyle="-|>", lw=0.5, color="0.3", mutation_scale=5))
    ax.text(45, 1.9, f"Ends apart in IPS {stars(p)}", ha="center", va="center",
            fontsize=6)
    ax.set(xlim=(0, 180), xticks=[0, 45, 90, 135, 180], ylim=(0.6, 2.15),
           xlabel="Orientation (deg)", ylabel="Distance to others (rel.)")
    despine(ax)
    title(fig, "IPS does not wrap: 7.5° and 172.5° are far apart", 0.5, 1.68)
    letter(fig, "c", 0.0, 1.92)
    print("c: ends index IPS - V1 wilcoxon p =", p, "n =", len(idx))


# ------------------------------------------------------------------ d
def ninety_panel(fig):
    ig = pd.read_csv(A3 / "index_group.tsv", sep="\t")
    ig = ig[ig.kind == "crossnobis"]
    rois = [("V1", "V1"), ("V2V3", "V2/V3"), ("IPS0", "IPS0"), ("IPS12", "IPS1–2"),
            ("IPS345", "IPS3–5")]
    ax = ax_in(fig, 4.35, 0.45, 2.8, 1.15)
    ax.axhline(1, color="0.7", lw=0.6, ls="--", zorder=0)
    for j, (r, _) in enumerate(rois):
        for k, mp in enumerate(["inverse_cdf", "cdf"]):
            row = ig[(ig.roi == r) & (ig.mapping == mp)].iloc[0]
            x = j + (k - 0.5) * 0.28
            ax.plot([x, x], [row.global_lo, row.global_hi], color=MAP_COL[mp], lw=1.0)
            ax.plot(x, row.global_ratio, "o", color=MAP_COL[mp], mec="k", mew=0.5, ms=4)
    v = pd.read_csv(A3 / "ips_vs_v1.tsv", sep="\t")
    p = v[(v["index"] == "GDI") & (v.roi == "IPS")].wilcoxon_p.iloc[0]
    ax.plot([0, 0, 4, 4], [3.35, 3.45, 3.45, 3.35], color="k", lw=0.6)
    ax.text(2, 3.47, f"IPS vs V1 {stars(p)}", ha="center", va="bottom", fontsize=6)
    ax.text(-0.35, 2.75, "Aligned", color=MAP_COL["inverse_cdf"], fontsize=6, va="center")
    ax.text(-0.35, 2.5, "Misaligned", color=MAP_COL["cdf"], fontsize=6, va="center")
    ax.text(4.45, 0.45, "Same under both mappings (a value code predicts ~100× apart)",
            fontsize=5.6, color="0.35", ha="right", va="bottom")
    ax.set_xticks(range(len(rois)), [l for _, l in rois], fontsize=6.3)
    ax.set(xlim=(-0.5, len(rois) - 0.5), ylim=(0.4, 3.75), yticks=[1, 2, 3],
           ylabel="90° to others / rest")
    despine(ax)
    title(fig, "90° stands apart: a category in orientation, not value", 4.35, 1.68)
    letter(fig, "d", 3.75, 1.92)


def main():
    fig = plt.figure(figsize=(W, H))
    flatmap(fig)
    circle_vs_line(fig)
    ends_panel(fig)
    ninety_panel(fig)
    fig.savefig(OUT, dpi=600)
    fig.savefig(str(OUT).replace(".pdf", ".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
