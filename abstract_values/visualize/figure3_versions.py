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
C_VAL = "#C44E52"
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
    """Inflated fsaverage renders from figure3_brain_render.py: lateral and medial views of
    each hemisphere around a posterior-dorsal view of both."""
    from matplotlib.colors import LinearSegmentedColormap
    reds = LinearSegmentedColormap.from_list("r", ["#FBE3C8", "#F2A06A", "#C8412F", "#6E0F12"])

    def put(view, x, y, w):
        im = plt.imread(REPO / f"notes/figures/fig3_brain_{view}.png")
        h = w * im.shape[0] / im.shape[1]
        ax = ax_in(fig, x, y - h / 2, w, h)
        im = im[..., :3] * im[..., 3:] + (1 - im[..., 3:])      # onto white, no alpha ringing
        ax.imshow(im, interpolation="antialiased")
        ax.set_axis_off()
        return ax

    put("left_lateral", 0.05, 3.42, 1.12)
    put("left_medial", 0.08, 2.55, 1.06)
    put("posterior", 1.22, 3.0, 1.08)
    put("right_lateral", 2.35, 3.42, 1.12)
    put("right_medial", 2.36, 2.55, 1.06)
    for txt, x in (("Left", 0.6), ("Right", 2.9)):
        fig.text(x / W, 3.98 / H, txt, fontsize=6.2, ha="center", color="0.35")
    fig.text(1.76 / W, 3.98 / H, "From above and behind", fontsize=6.2, ha="center",
             color="0.35")
    # outline key + colour bar
    kx = ax_in(fig, 2.45, 2.02, 1.1, 0.22)
    kx.set_axis_off()
    kx.set(xlim=(0, 1), ylim=(0, 1))
    for k, (lab, col) in enumerate((("V1", C_V1), ("IPS0–5", C_IPS))):
        kx.plot([0.02 + 0.5 * k, 0.14 + 0.5 * k], [0.5, 0.5], color=col, lw=1.3)
        kx.text(0.17 + 0.5 * k, 0.5, lab, color=col, fontsize=6, va="center")
    cax = ax_in(fig, 1.35, 2.13, 0.8, 0.05)
    sm = plt.cm.ScalarMappable(cmap=reds, norm=plt.Normalize(0.6, 3.2))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0.6, 3.2])
    cb.ax.tick_params(labelsize=5.8, length=2, pad=1)
    cb.outline.set_visible(False)
    fig.text(1.3 / W, 2.155 / H, "Tuning model, cvR² over null (%)", fontsize=5.8, ha="right", va="center",
             color="0.3")
    title(fig, "The stimulus is coded from V1 into IPS", 0.17, 4.06)
    letter(fig, "a", 0.0, 4.3)


# ------------------------------------------------------------------ b
def _bar(ax, x, y, theta, L, col, lw=0.9):
    t = np.deg2rad(theta)
    dx, dy = 0.5 * L * np.sin(t), 0.5 * L * np.cos(t)
    ax.plot([x - dx, x + dx], [y - dy, y + dy], color=col, lw=lw, solid_capstyle="round")


def ring_icon(ax):
    """Orientations on a closed ring: 0 and 180 deg meet."""
    ax.set_axis_off()
    ax.set(xlim=(-1.45, 1.45), ylim=(-1.45, 1.45), aspect="equal")
    a = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(a), np.sin(a), color=C_V1, lw=0.8, alpha=0.5, zorder=1)
    for th in np.arange(0, 180, 30):
        p = np.pi / 2 - np.deg2rad(2 * th)
        gabor_at(ax, np.cos(p), np.sin(p), th, 0.36, C_V1)


def line_icon(ax):
    """Orientations on an open line: 0 and 180 deg at opposite ends."""
    ax.set_axis_off()
    ax.set(xlim=(-0.5, 4.5), ylim=(-0.5, 0.5), aspect="equal")
    ax.plot([0, 4], [0, 0], color=C_IPS, lw=0.8, alpha=0.5, zorder=1)
    for k, th in enumerate(np.linspace(0, 180, 5)):
        gabor_at(ax, k, 0, th, 0.4, C_IPS)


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
    for y, va, txt, col in ((hi - 0.15, "top", "Circle\nfits better", C_V1),
                            (lo + 0.1, "bottom", "Line\nfits better", C_IPS)):
        ax.text(-1.85, y, txt, color=col, fontsize=5.8, ha="left", va=va, linespacing=1.0)
    ring_icon(ax_in(fig, 3.96, 3.05, 0.38, 0.38))
    line_icon(ax_in(fig, 3.93, 2.6, 0.48, 0.12))
    despine(ax)
    title(fig, "The circular code fades from V1 to IPS", 4.05, 4.06)
    letter(fig, "b", 3.55, 4.3)
    print("b: early vs IPS p =", p, "| all IPS p =",
          stats.ttest_1samp(w["IPSall"].dropna(), 0).pvalue)


# ------------------------------------------------------------------ c
MDS_CACHE = DATA / "fig3_mds.npz"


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




def group_mds():
    """Metric MDS of the group crossnobis RDM (each participant's RDM over 23 orientations,
    both sessions averaged, divided by its mean), on sqrt(distance)."""
    if MDS_CACHE.exists():
        z = np.load(MDS_CACHE)
        return z["oris"], {r: z[r] for r in ("V1", "IPS")}
    from sklearn.manifold import MDS
    out = {}
    for roi in ("V1", "IPS"):
        Rs = []
        for f in sorted(glob.glob(str(A3 / "sub-*/sub-*_desc-a3_rdm.tsv"))):
            r = pd.read_csv(f, sep="\t", dtype={"subject": str})
            r = r[(r.kind == "crossnobis") & (r.split == "all") & (r.roi == roi)]
            if r.empty:
                continue
            m = r.groupby(["ori_i", "ori_j"]).d.mean()
            oris = np.unique(np.r_[r.ori_i.unique(), r.ori_j.unique()])
            k = {o: i for i, o in enumerate(oris)}
            R = np.zeros((len(oris), len(oris)))
            for (a, b), v in m.items():
                R[k[a], k[b]] = R[k[b], k[a]] = v
            Rs.append(R / R[np.triu_indices(len(oris), 1)].mean())
        Rg = np.mean(Rs, 0)
        Y = MDS(n_components=2, dissimilarity="precomputed", random_state=0, n_init=8,
                normalized_stress="auto").fit_transform(np.sqrt(np.clip(Rg, 0, None)))
        out[roi] = Y
        print(roi, "n =", len(Rs))
    np.savez(MDS_CACHE, oris=oris, **out)
    return oris, out


def orient(Y, oris, roi):
    """Rotate/flip for display: V1 with 90 deg at the top and 45 deg on the left;
    IPS with the line from 7.5 to 172.5 deg running left to right, 90 deg up."""
    Y = Y - Y.mean(0)
    i0, i90, i45 = (np.argmin(np.abs(oris - o)) for o in (7.5, 90, 45))
    if roi == "IPS":
        v = Y[-1] - Y[0]
        a = -np.arctan2(v[1], v[0])
    else:
        v = Y[i90]
        a = np.pi / 2 - np.arctan2(v[1], v[0])
    Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    Y = Y @ Rm.T
    if roi == "V1" and Y[i45, 0] > 0:
        Y[:, 0] *= -1
    if roi == "IPS" and Y[i90, 1] < 0:
        Y[:, 1] *= -1
    return Y / np.abs(Y).max()


_GAB = {}


def _gabor_img(ori, n=128):
    """Grating glyph: ~2.5 cycles, soft Gaussian envelope, mid-grey surround, round aperture."""
    if ori not in _GAB:
        y, x = np.mgrid[1:-1:n * 1j, -1:1:n * 1j]
        t = np.deg2rad(ori)
        u = x * np.cos(t) - y * np.sin(t)          # PsychoPy: 0 deg = vertical bars
        env = np.exp(-(x ** 2 + y ** 2) / (2 * 0.42 ** 2))
        lum = 0.62 + 0.36 * env * np.cos(2 * np.pi * 1.25 * u)
        a = np.clip((1 - np.hypot(x, y)) / 0.05, 0, 1)
        _GAB[ori] = np.dstack([lum, lum, lum, a])
    return _GAB[ori]


def gabor_at(ax, x, y, ori, size, edge):
    ax.imshow(_gabor_img(ori), extent=(x - size, x + size, y - size, y + size), zorder=4,
              interpolation="antialiased")
    ax.add_patch(Circle((x, y), size, fc="none", ec=edge, lw=0.6, zorder=5))


def mds_panel(fig):
    oris, Ys = group_mds()
    e = ends_profile()
    ends = {7.5, 172.5}
    idx = (e[e.orientation.isin(ends)].groupby(["subject", "roi"]).d_rel.mean()
           - e[~e.orientation.isin(ends | {90.0})].groupby(["subject", "roi"]).d_rel.mean()
           ).unstack().dropna()
    p_ends = stats.wilcoxon(idx["IPS"] - idx["V1"]).pvalue
    v = pd.read_csv(A3 / "ips_vs_v1.tsv", sep="\t")
    p_90 = v[(v["index"] == "GDI") & (v.roi == "IPS")].wilcoxon_p.iloc[0]
    arrow = dict(arrowstyle="-|>", lw=0.5, color="0.3", mutation_scale=5, shrinkB=6)
    for k, (roi, col, lab) in enumerate((("V1", C_V1, "V1"), ("IPS", C_IPS, "IPS0–5"))):
        ax = ax_in(fig, 0.1 + k * 1.7, 0.05, 1.6, 1.38)
        ax.set_axis_off()
        Y = orient(Ys[roi], oris, roi)
        ax.plot(Y[:, 0], Y[:, 1], color=col, lw=0.8, alpha=0.5, zorder=2)
        ax.plot(Y[[-1, 0], 0], Y[[-1, 0], 1], color="0.3", lw=0.8, ls=(0, (2, 1.5)), zorder=2)
        for (x, y), o in zip(Y, oris):
            gabor_at(ax, x, y, o, 0.075, col)
        i0, i1, i90 = (int(np.argmin(np.abs(oris - o))) for o in (7.5, 172.5, 90))
        if roi == "V1":
            m = (Y[i0] + Y[i1]) / 2
            ax.annotate("Ends meet", xy=m, xytext=(m[0] + 0.05, m[1] - 0.33), fontsize=5.8,
                        ha="center", va="center", color="0.2", arrowprops=arrow)
            ax.text(Y[i90, 0], Y[i90, 1] + 0.16, "90°", fontsize=5.6, ha="center",
                    color="0.3")
        else:
            ax.text(Y[i0, 0] - 0.12, Y[i0, 1], "7.5°", fontsize=5.6, ha="right", color="0.3",
                    va="center")
            ax.text(Y[i1, 0] + 0.12, Y[i1, 1], "172.5°", fontsize=5.6, ha="left",
                    color="0.3", va="center")
            ax.text(Y[i0, 0] - 0.1, Y[i0, 1] + 0.3,
                    f"Ends far\napart {stars(p_ends)}", fontsize=5.8, ha="center",
                    va="center", color="0.2")
            ax.annotate(f"90° stands\nout {stars(p_90)}", xy=Y[i90],
                        xytext=(Y[i90, 0] + 0.62, Y[i90, 1] - 0.02), fontsize=5.8,
                        ha="left", va="center", color="0.2", arrowprops=arrow)
        ax.set(xlim=(-1.25, 1.25), ylim=(-1.15, 1.25), aspect="equal")
        ax.text(0.0, 1.0, lab, transform=ax.transAxes, color=col, fontsize=7, ha="left",
                va="top", **BOLD)
    title(fig, "Pattern geometry: a ring in V1, an open line in IPS", 0.17, 1.68)
    letter(fig, "c", 0.0, 1.92)
    print("c: ends p =", p_ends, "90 p =", p_90, "n =", len(idx))


# ------------------------------------------------------------------ d
def ninety_panel(fig):
    ig = pd.read_csv(A3 / "index_group.tsv", sep="\t")
    ig = ig[ig.kind == "crossnobis"]
    rois = [("V1", "V1"), ("V2V3", "V2/V3"), ("IPS0", "IPS0"), ("IPS12", "IPS1–2"),
            ("IPS345", "IPS3–5")]
    ax = ax_in(fig, 4.3, 0.45, 1.95, 1.15)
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
    ax.set_xticks(range(len(rois)), [l for _, l in rois], fontsize=5.8)
    ax.set(xlim=(-0.5, len(rois) - 0.5), ylim=(0.4, 3.75), yticks=[1, 2, 3],
           ylabel="90° to others / rest")
    despine(ax)
    # inset: Misaligned / Aligned ratio of how far 90 deg stands apart, vs a value code
    mt = pd.read_csv(A3 / "mapping_test.tsv", sep="\t")
    mt = mt[mt.kind == "crossnobis"]
    bx = ax_in(fig, 6.62, 0.45, 0.5, 1.15)
    bx.set_yscale("log")
    pred = mt.value_code_pred.iloc[0]
    bx.axhline(pred, color=C_VAL, lw=0.8, ls=(0, (3, 1.5)))
    bx.axhline(1, color="0.7", lw=0.6, ls="--", zorder=0)
    bx.text(1.55, pred / 1.4, "Graded\nvalue code", color=C_VAL, fontsize=5.6, ha="right",
            va="top", linespacing=1.0)
    for j, (r, lab) in enumerate((("V1", "V1"), ("IPS", "IPS"))):
        row = mt[mt.roi == r].iloc[0]
        col = C_V1 if r == "V1" else C_IPS
        bx.plot([j, j], [max(row.lo, 0.2), row.hi], color=col, lw=1.0)
        bx.plot(j, row.ratio_cdf_over_inv, "o", color=col, mec="k", mew=0.5, ms=4)
    bx.set_xticks([0, 1], ["V1", "IPS"], fontsize=5.8)
    bx.set_yticks([1, 10, 100], ["1", "10", "100"])
    bx.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    bx.set(xlim=(-0.6, 1.6), ylim=(0.2, 400), ylabel="Misaligned / Aligned")
    despine(bx)
    fig.text(6.87 / W, 1.62 / H, "Same under\nboth mappings", fontsize=6, ha="center",
             va="bottom", linespacing=1.0)
    title(fig, "90° (= 22 CHF) stands apart, more in IPS", 4.35, 1.68)
    letter(fig, "d", 3.75, 1.92)


def main():
    fig = plt.figure(figsize=(W, H))
    flatmap(fig)
    circle_vs_line(fig)
    mds_panel(fig)
    ninety_panel(fig)
    fig.savefig(OUT, dpi=600)
    fig.savefig(str(OUT).replace(".pdf", ".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
