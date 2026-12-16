"""Project status booklet: where abstract_values stands, as a few figure pages.

One page per claim, little text; written to prepare the paper. Every number on the pages is
either computed here from the cached tables or copied from the notes named in SOURCES.

    PYTHONPATH=. ~/mambaforge/envs/abstract_values/bin/python \
        -m abstract_values.visualize.figure_project_status
Writes notes/figures/project_status_2026-12.pdf.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "notes/data"
TALK = REPO / "talks/2026-10_update_ruff_bedi/data"
A3 = Path("/data/ds-abstractvalue/derivatives/followup_2026-10/a3_categorical_90")
LOWRANK = REPO / "analyses/followup_2026-10/lowrank_decoding/results"
OUT = REPO / "notes/figures/project_status_2026-12.pdf"
CACHE = DATA / "project_status_behaviour_cells.tsv"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Helvetica Neue", "TeX Gyre Heros", "Arial"],
    "font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "lines.linewidth": 1.2, "lines.markersize": 4,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
})

# Mapping names follow Bedi et al.: repo cdf = Misaligned, inverse_cdf = Aligned.
MAP_LABEL = {"cdf": "Misaligned", "inverse_cdf": "Aligned"}
MAP_COL = {"cdf": "#E76F51", "inverse_cdf": "#2A9D8F"}
C_V1, C_IPS = "#3B5BA5", "#8172B2"
GOOD, TENT, NULL = "#2E7D4F", "#D9A21B", "#9C9C9C"
PAGE = (7.5, 4.9)
BOLD = dict(fontfamily="Arial", fontweight="bold")   # Helvetica.ttc exposes no bold face to matplotlib


def despine(ax):
    for s in ("left", "bottom"):
        ax.spines[s].set_position(("outward", 4))


def letter(ax, s, x=-0.2):
    ax.text(x, 1.06, s, transform=ax.transAxes, fontsize=8, **BOLD,
            va="bottom", ha="right")


def header(fig, title, sub=None):
    fig.text(0.04, 0.955, title, fontsize=12, **BOLD, va="top")
    if sub:
        fig.text(0.04, 0.905, sub, fontsize=8, color="0.35", va="top")


def footer(fig, lines, y0=0.155):
    for i, l in enumerate(lines):
        fig.text(0.04, y0 - i * 0.037, "•  " + l, fontsize=7.5, va="top", color="0.15")


def mean_sem(ax, x, v, col, ms=5, zorder=4):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    ax.errorbar(x, v.mean(), yerr=stats.sem(v), fmt="o", color=col, ms=ms, mec="k",
                mew=0.6, lw=1.2, capsize=0, zorder=zorder)


def dots(ax, x, v, col, rng, w=0.12, alpha=0.35):
    v = np.asarray(v, float)
    ax.scatter(x + rng.uniform(-w, w, v.size), v, s=5, color=col, alpha=alpha, lw=0,
               zorder=2)


# ----------------------------------------------------------------------------- data
def behaviour_cells():
    """Per (subject, mapping, orientation): mean value, mean signed error, bid SD."""
    if CACHE.exists():
        return pd.read_csv(CACHE, sep="\t")
    from abstract_values.behavior.data import get_all_behavioral_data
    df = get_all_behavioral_data()
    df = df[df["event_type"] == "feedback"].copy()
    df["response"] = pd.to_numeric(df["response"], errors="coerce")
    df["error"] = df["response"] - df["value"]
    df = df.reset_index()
    cells = (df.groupby(["subject", "mapping", "orientation"])
               .agg(value=("value", "mean"), error=("error", "mean"),
                    bid_sd=("response", "std"), n=("response", "count"))
               .reset_index())
    cells.to_csv(CACHE, sep="\t", index=False)
    return cells


# ----------------------------------------------------------------------------- page 1
SCORE = [
    ("Behaviour", [
        (GOOD, "Valuation bias reverses between mappings, as in Bedi et al.",
         "Divergence +0.086 CHF/deg (paper +0.083)"),
        (GOOD, "Two efficient stages + a category boundary at vertical",
         "ΔELPD +270 (boundary), +265 (fitted cardinal prior)"),
        (GOOD, "Motor noise is a third, small, separable noise source",
         "ΔELPD +440; better for 29/35"),
    ]),
    ("Neural code", [
        (GOOD, "V1 and IPS both carry reliable tuning", "Split-half r ≈ .2"),
        (TENT, "V1 codes orientation on a circle; IPS1–2 lays it out as a line",
         "Wrapped vs unwrapped; crossnobis agrees"),
        (GOOD, "Tuning follows orientation rank (= value quantile), not fixed CHF",
         "All ROIs; IPS1–2 +2.5×10⁻³ cvR²"),
        (GOOD, "Vertical is special in an orientation, not a value, sense",
         "90° jump equal under both mappings"),
        (TENT, "IPS separates vertical from all orientations more than V1",
         "2.2× vs 1.4×; index defined post hoc"),
        (GOOD, "Left M1 codes the movement (slider travel), not the bid",
         "t = 5.7; right M1 and bid null"),
    ]),
    ("Value-specific links", [
        (TENT, "Coupling from V1 follows the mapping in force, strongest in IPS3–5",
         "But hV4 and LO show it too: not IPS-specific"),
        (GOOD, "Decoded value predicts the bid beyond the true value",
         "V1 +0.11, NPC +0.06 (n = 36); next trial ≤ 0"),
        (GOOD, "Low-rank noise model makes decoders accurate and calibrated",
         "V1 orientation r .43 to .61"),
    ]),
    ("Not supported", [
        (NULL, "Per-person split of perceptual vs value noise", "Not identified"),
        (NULL, "Cortical area of V1 / IPS / M1 predicts that stage's noise", "All |r| < .2"),
        (NULL, "90°-preferring V1 voxels couple more to IPS", "Slightly less"),
        (NULL, "Per-person λ or code strength tracks behaviour", "r ≈ 0"),
        (NULL, "Value code in vmPFC/OFC", "Low tSNR"),
    ]),
]


def page_overview(pdf):
    fig = plt.figure(figsize=(PAGE[0], 7.0))
    fig.text(0.04, 0.965, "Abstract values: where we stand", fontsize=14,
             **BOLD, va="top")
    fig.text(0.04, 0.932, "December 2026 · 36 participants (35 with IPS fMRI) · "
             "orientation-to-CHF learning, two mappings, BDM bids · 3T SNS lab",
             fontsize=8, color="0.35", va="top")
    story = ("People learn to read a value off a Gabor's orientation. Behaviour shows efficient "
             "coding at both the perceptual and the valuation stage.\nIn the brain, V1 holds "
             "orientation on a circle and IPS lays it out along the task's line. Tuning follows "
             "orientation rank, which in\nthis design is the value quantile. The most value-specific "
             "evidence is decoded value predicting the bid beyond the true value.")
    fig.text(0.04, 0.895, story, fontsize=8, va="top", linespacing=1.45)

    ax = fig.add_axes([0.04, 0.03, 0.92, 0.75])
    ax.axis("off")
    n = sum(len(r) + 1.4 for _, r in SCORE)
    ax.set_xlim(0, 1)
    ax.set_ylim(n, 0)
    y = 0.2
    for group, rows in SCORE:
        ax.text(0.0, y, group, fontsize=9, **BOLD, va="center")
        ax.plot([0, 1], [y + 0.5, y + 0.5], color="0.85", lw=0.6)
        y += 1.1
        for col, claim, num in rows:
            ax.scatter(0.012, y, s=38, color=col, lw=0)
            ax.text(0.035, y, claim, fontsize=7.5, va="center")
            ax.text(1.0, y, num, fontsize=7, va="center", ha="right", color="0.4")
            y += 1
        y += 0.3
    # key, drawn glyphs
    kx = 0.62
    for i, (col, lab) in enumerate([(GOOD, "Solid"), (TENT, "Tentative"),
                                    (NULL, "Not supported")]):
        ax.scatter(kx + i * 0.13, 0.2, s=38, color=col, lw=0)
        ax.text(kx + i * 0.13 + 0.015, 0.2, lab, fontsize=7.5, va="center")
    pdf.savefig(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------- page 2
def page_behaviour(pdf, cells):
    fig = plt.figure(figsize=PAGE)
    header(fig, "Behaviour: efficient coding at both stages, replicated within subject",
             "Same people, two mappings that differ only in where values are dense")
    gs = fig.add_gridspec(1, 4, left=0.07, right=0.98, bottom=0.34, top=0.80, wspace=0.55)
    axes = [fig.add_subplot(gs[i]) for i in range(4)]
    rng = np.random.default_rng(1)

    # a: the mappings
    ax = axes[0]
    m = cells.groupby(["mapping", "orientation"])["value"].mean().reset_index()
    for mp, g in m.groupby("mapping"):
        ax.plot(g.orientation, g.value, "-o", ms=2.2, color=MAP_COL[mp], lw=1)
    ax.text(25, 35, "Misaligned", color=MAP_COL["cdf"], fontsize=7)
    ax.text(100, 10, "Aligned", color=MAP_COL["inverse_cdf"], fontsize=7)
    ax.set(xlabel="Orientation (deg)", ylabel="Value (CHF)", xticks=[0, 90, 180],
           yticks=[2, 22, 42], title="Two mappings")
    letter(ax, "a")

    # b: bid SD per orientation
    ax = axes[1]
    s = cells.groupby(["mapping", "orientation"])["bid_sd"].agg(["mean", "sem"]).reset_index()
    for mp, g in s.groupby("mapping"):
        ax.fill_between(g.orientation, g["mean"] - g["sem"], g["mean"] + g["sem"],
                        color=MAP_COL[mp], alpha=0.25, lw=0)
        ax.plot(g.orientation, g["mean"], color=MAP_COL[mp], lw=1.1)
    ax.annotate("Vertical", xy=(90, s[s.orientation == 90]["mean"].min()),
                xytext=(118, 0.35), fontsize=7, ha="left",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k", shrinkB=3,
                                mutation_scale=6, connectionstyle="angle3,angleA=0,angleB=90"))
    ax.set(xlabel="Orientation (deg)", ylabel="Bid SD (CHF)", xticks=[0, 90, 180],
           ylim=(0, None), title="Bid noise")
    letter(ax, "b")

    # c: signed bias, 65-115 window shaded
    ax = axes[2]
    e = cells.groupby(["mapping", "orientation"])["error"].agg(["mean", "sem"]).reset_index()
    ax.axvspan(65, 115, color="0.93", lw=0, zorder=0)
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for mp, g in e.groupby("mapping"):
        ax.fill_between(g.orientation, g["mean"] - g["sem"], g["mean"] + g["sem"],
                        color=MAP_COL[mp], alpha=0.25, lw=0)
        ax.plot(g.orientation, g["mean"], color=MAP_COL[mp], lw=1.1)
    ax.set(xlabel="Orientation (deg)", ylabel="Bid − value (CHF)", xticks=[0, 90, 180],
           title="Valuation bias")
    ax.text(90, ax.get_ylim()[0], "Test\nwindow", ha="center", va="bottom", fontsize=6.5,
            color="0.4")
    letter(ax, "c")

    # d: paired slope in window
    ax = axes[3]
    w = cells[cells.orientation.between(65, 115)]
    sl = (w.groupby(["subject", "mapping"])
           .apply(lambda g: np.polyfit(g.orientation - 90, g.error, 1)[0])
           .unstack())
    sl = sl.dropna()
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, mp in enumerate(["inverse_cdf", "cdf"]):
        dots(ax, i, sl[mp], MAP_COL[mp], rng, alpha=0.5)
        mean_sem(ax, i, sl[mp], MAP_COL[mp])
    t, p = stats.ttest_rel(sl["inverse_cdf"], sl["cdf"])
    div = (sl["inverse_cdf"] - sl["cdf"]).mean()
    ax.set(xticks=[0, 1], xticklabels=["Aligned", "Misaligned"], xlim=(-0.6, 1.6),
           ylabel="Bias slope (CHF/deg)", title="Sign reversal")
    ax.text(0.5, 0.97, f"Difference {div:+.3f}\nt({len(sl) - 1}) = {t:.1f}", ha="center",
            va="top", transform=ax.transAxes, fontsize=6.5)
    letter(ax, "d")
    for a in axes:
        despine(a)
    footer(fig, [
        f"Bias slopes in 65–115° reverse sign between mappings (n = {len(sl)}); "
        "Bedi et al. report a divergence of +0.083.",
        "Bid noise dips at vertical under both mappings, even where 90° maps to a rare value.",
        "Best cognitive model: efficient coding in perception and valuation, a 90° / 22 CHF "
        "boundary, a cardinal prior and motor noise.",
    ])
    pdf.savefig(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------- page 3
ROIS_Q = [("BensonV1", "V1"), ("BensonV2", "V2"), ("BensonV3", "V3"), ("hV4", "hV4"),
          ("V3ab", "V3a/b"), ("IPS0", "IPS0"), ("IPS12", "IPS1–2"), ("IPS345", "IPS3–5")]


def page_geometry(pdf):
    fig = plt.figure(figsize=PAGE)
    header(fig, "From circle to line: V1 wraps orientation, IPS orders it",
           "And vertical stands apart, more so in IPS, identically under both mappings")
    gs = fig.add_gridspec(1, 3, left=0.08, right=0.98, bottom=0.34, top=0.80, wspace=0.45,
                          width_ratios=[1.5, 1.2, 1])
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    rng = np.random.default_rng(2)

    # a: wrapped minus unwrapped
    ax = axes[0]
    d = pd.read_csv(DATA / "quantile_models_per_subject.tsv", sep="\t", dtype={"subject": str})
    d = d[(~d.smoothed) & (d.selection == "All voxels")]
    d["wrap"] = (d["quantile_wrapped"] - d["quantile"]) * 10       # % -> x1e-3
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, (r, _) in enumerate(ROIS_Q):
        v = d.loc[d.roi == r, "wrap"].to_numpy()
        col = C_V1 if v.mean() > 0 else C_IPS
        dots(ax, i, v, col, rng, alpha=0.25)
        mean_sem(ax, i, v, col)
    ax.set_xticks(range(len(ROIS_Q)), [l for _, l in ROIS_Q])
    ax.tick_params(axis="x", labelrotation=40)
    for t in ax.get_xticklabels():
        t.set_ha("right")
        t.set_rotation_mode("anchor")
    ax.set(ylabel="cvR² difference (×10⁻³)", title="Circular minus ordered code",
           ylim=(-2.5, 2.5))
    ax.text(0.02, 0.97, "Circle fits better", transform=ax.transAxes, color=C_V1,
            fontsize=7, va="top")
    ax.text(0.98, 0.03, "Line fits better", transform=ax.transAxes, color=C_IPS,
            fontsize=7, ha="right")
    letter(ax, "a", x=-0.15)

    # b: distance of each orientation to all others (crossnobis)
    ax = axes[1]
    p = pd.read_csv(A3 / "profile_rowmean.tsv", sep="\t")
    p = p[p.kind == "crossnobis"]
    for roi, col, lab in [("V1", C_V1, "V1"), ("IPS", C_IPS, "IPS")]:
        g = p[p.roi == roi]
        ax.plot(g.ori_i, g.d_rel, "-o", ms=2.2, color=col, lw=1)
        ax.text(182, g.d_rel.iloc[-1], lab, color=col, fontsize=7, va="center")
    ax.axhline(1, color="0.7", lw=0.6, ls="--", zorder=0)
    ax.set(xlabel="Orientation (deg)", ylabel="Distance to all others (rel.)",
           xticks=[0, 45, 90, 135, 180], title="Pattern distinctiveness")
    letter(ax, "b")

    # c: global separation of 90 deg, per mapping
    ax = axes[2]
    ig = pd.read_csv(A3 / "index_group.tsv", sep="\t")
    ig = ig[ig.kind == "crossnobis"]
    for j, (roi, col) in enumerate([("V1", C_V1), ("IPS", C_IPS)]):
        for k, mp in enumerate(["cdf", "inverse_cdf"]):
            r = ig[(ig.roi == roi) & (ig.mapping == mp)].iloc[0]
            x = j + (k - 0.5) * 0.3
            ax.plot([x, x], [r.global_lo, r.global_hi], color=MAP_COL[mp], lw=1.2)
            ax.plot(x, r.global_ratio, "o", color=MAP_COL[mp], mec="k", mew=0.6, ms=5)
    ax.axhline(1, color="0.7", lw=0.6, ls="--", zorder=0)
    ax.set(xticks=[0, 1], xticklabels=["V1", "IPS"], xlim=(-0.6, 1.6), ylim=(0.8, 3),
           ylabel="90° vs others (ratio)", title="Vertical stands apart")
    for k, mp in enumerate(["cdf", "inverse_cdf"]):
        ax.plot(-0.45, 2.85 - k * 0.2, "o", color=MAP_COL[mp], mec="k", mew=0.6, ms=4)
        ax.text(-0.3, 2.85 - k * 0.2, MAP_LABEL[mp], color=MAP_COL[mp], fontsize=7,
                va="center")
    letter(ax, "c")
    for a in axes:
        despine(a)
    footer(fig, [
        "V1–V3 prefer a wrapped (circular) code; IPS1–2 prefers an ordered one, so 7.5° and "
        "172.5° become the extremes (n = 35, all voxels).",
        "Every IPS segment makes 90° distinct from all orientations, more than V1. A value "
        "category would differ ~100× between mappings; it does not.",
        "Reading: IPS inherits a privileged vertical from orientation coding and sharpens it "
        "into a category.",
    ])
    pdf.savefig(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------- page 4
ROIS_M = [("V1", "V1"), ("hV4", "hV4"), ("V3ab", "V3a/b"), ("IPS0", "IPS0"),
          ("IPS12", "IPS1–2"), ("IPS345", "IPS3–5")]
CORNERS = [("fixed1_0", "Position follows quantile", "#7FA7D9"),
           ("fixed0_1", "Width follows density", "#BDBDBD"),
           ("fixed1_1", "Both: quantile code", C_IPS)]


def page_quantile(pdf, cells):
    fig = plt.figure(figsize=PAGE)
    header(fig, "Tuning follows the value quantile, which here is orientation rank",
           "Fitted directly to the betas, compared on held-out runs, against a fixed-CHF value "
           "code")
    gs = fig.add_gridspec(1, 2, left=0.08, right=0.98, bottom=0.34, top=0.80, wspace=0.35,
                          width_ratios=[1, 2.6])
    axes = [fig.add_subplot(gs[i]) for i in range(2)]

    # a: confound
    ax = axes[0]
    for mp, g in cells.groupby("mapping"):
        g = g.groupby("orientation")["value"].mean().sort_index()
        q = (np.arange(len(g)) + 0.5) / len(g)     # mid-rank quantile; values monotone
        ax.plot(g.index, q, color=MAP_COL[mp], lw=2.4 if mp == "cdf" else 1.0,
                ls="-" if mp == "cdf" else (0, (3, 2)))
    ax.set(xlabel="Orientation (deg)", ylabel="Value quantile", xticks=[0, 90, 180],
           yticks=[0, 0.5, 1], title="The confound")
    ax.text(0.03, 0.97, "Misaligned and\nAligned overlap", transform=ax.transAxes,
            fontsize=7, va="top")
    ax.set_box_aspect(1)
    letter(ax, "a")

    # b: model comparison
    ax = axes[1]
    m = pd.read_csv(DATA / "mix_lambda_width.tsv", sep="\t")
    m = m[m.cond == "observed"]
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for k, (c, lab, col) in enumerate(CORNERS):
        for i, (r, _) in enumerate(ROIS_M):
            v = ((m.loc[m.roi == r, f"cvr2_{c}"] - m.loc[m.roi == r, "cvr2_fixed0_0"])
                 * 1e3).to_numpy()
            x = i + (k - 1) * 0.24
            ax.errorbar(x, v.mean(), yerr=stats.sem(v), fmt="o", color=col, ms=4.5,
                        mec="k", mew=0.5, lw=1.1, capsize=0)
        ax.plot(0.02 + k * 0.33, 1.02, "o", color=col, mec="k", mew=0.5, ms=4.5,
                transform=ax.transAxes, clip_on=False)
        ax.text(0.04 + k * 0.33, 1.02, lab, transform=ax.transAxes, fontsize=7,
                va="center")
    ax.set_xticks(range(len(ROIS_M)), [l for _, l in ROIS_M])
    ax.set(ylabel="cvR² gain over value code (×10⁻³)", ylim=(0, None))
    letter(ax, "b", x=-0.08)
    for a in axes:
        despine(a)
    footer(fig, [
        "Every ROI, V1 included, is best fit by a quantile code: preferred value keeps its "
        "quantile and width tracks value density (n = 35).",
        "On simulated betas at realistic noise the comparison picks the right code (quantile "
        "86%, value 61%); estimated λ itself does not recover.",
        "Because orientations are uniform and both mappings monotone, quantile = orientation "
        "rank. Only a design change can split them.",
    ])
    pdf.savefig(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------- page 5
def page_value_links(pdf):
    fig = plt.figure(figsize=PAGE)
    header(fig, "Value-specific links: decoded value predicts bids; routing follows the mapping",
           "Routing follows the mapping in IPS, but also in ventral visual control regions")
    gs = fig.add_gridspec(1, 3, left=0.08, right=0.98, bottom=0.34, top=0.80, wspace=0.5,
                          width_ratios=[1, 1.2, 1.1])
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    rng = np.random.default_rng(3)

    # a: coupling score along IPS, next to control target ROIs (per participant)
    ax = axes[0]
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    cf = DATA / "cf_control_targets.tsv"
    if cf.exists():
        cc = pd.read_csv(cf, sep="\t", dtype={"subject": str})
        order = [("IPS0", "IPS0", C_IPS), ("IPS12", "IPS1–2", C_IPS),
                 ("IPS345", "IPS3–5", C_IPS), ("hV4", "hV4", "0.55"), ("LO", "LO", "0.55"),
                 ("TO", "TO", "0.55")]
        order = [o for o in order if o[0] in set(cc.target)]
        for i, (t, _, col) in enumerate(order):
            v = cc.loc[cc.target == t, "score"].to_numpy() * 1e3
            dots(ax, i, v, col, rng, w=0.1, alpha=0.3)
            mean_sem(ax, i, v, col)
        ax.set_xticks(range(len(order)), [o[1] for o in order])
        ax.tick_params(axis="x", labelrotation=40)
        for t in ax.get_xticklabels():
            t.set_ha("right")
            t.set_rotation_mode("anchor")
        ax.axvspan(2.5, len(order) - 0.5, color="0.94", lw=0, zorder=0)
        ax.text(len(order) - 0.6, 0.06, "Control\ntargets", transform=ax.get_xaxis_transform(),
                ha="right", fontsize=6.5, color="0.4")
        ax.set(ylabel="Mapping-specific coupling (×10⁻³)")
        ax.set_title("V1 routing follows the mapping")
    else:
        c = pd.read_csv(DATA / "cf_scores_by_roi.tsv", sep="\t")
        c = c[(c.template == "bell") & (c.voxels == "all") & (c.lag == "Lag 0")]
        rois = ["IPS0", "IPS1–2", "IPS3–5"]
        c = c.set_index("roi").loc[rois]
        ax.errorbar(range(3), c["mean"] * 1e3, yerr=c["sem"] * 1e3, fmt="-o", color=C_IPS,
                    mec="k", mew=0.6, ms=5, lw=1.2, capsize=0)
        ax.set(xticks=range(3), xticklabels=rois, xlim=(-0.5, 2.5), ylim=(-2, 30),
               ylabel="Mapping-specific coupling (×10⁻³)", title="V1-to-IPS routing")
    letter(ax, "a")

    # b: decoded value predicts bid (low-rank decoders, 50 voxels, all 36)
    ax = axes[1]
    d = pd.read_csv(LOWRANK / "lowrank_decoded_predicts_bid_by_subject.tsv", sep="\t",
                    dtype={"subject": str})
    d = d[(d.noise == "lowrankcv") & (d.n_voxels == 50)]
    N_DEC = d.subject.nunique()
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    for i, (roi, lab, col) in enumerate([("BensonV1", "V1", C_V1), ("NPCr", "NPC", C_IPS)]):
        g = d[d.roi == roi]
        for k, (q, fc) in enumerate([("same_trial", col), ("next_trial", "0.6")]):
            x = i + (k - 0.5) * 0.36
            dots(ax, x, g[q], fc, rng, w=0.07)
            mean_sem(ax, x, g[q], fc)
    ax.set(xticks=[0, 1], xticklabels=["V1", "NPC"], xlim=(-0.6, 1.6),
           ylabel="Effect on bid (beyond true value)", title="Decoded value predicts bid")
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_, hi_ + 0.2 * (hi_ - lo_))
    ax.plot(0.05, 0.95, "o", color=C_V1, mec="k", mew=0.6, ms=4, transform=ax.transAxes)
    ax.text(0.09, 0.95, "Same trial", transform=ax.transAxes, va="center", fontsize=7)
    ax.plot(0.47, 0.95, "o", color="0.6", mec="k", mew=0.6, ms=4, transform=ax.transAxes)
    ax.text(0.51, 0.95, "Next trial (control)", transform=ax.transAxes, va="center",
            fontsize=7, color="0.4")
    letter(ax, "b")

    # c: low-rank decoding
    ax = axes[2]
    lr = pd.read_csv(LOWRANK / "lowrank_metrics_by_subject.tsv", sep="\t",
                     dtype={"subject": str})
    lr = lr[(lr.roi == "BensonV1") & (lr.quantity == "orientation") & (lr.n_voxels == 250)]
    w = lr.pivot(index="subject", columns="noise", values="r")
    ax.plot([0.2, 0.9], [0.2, 0.9], color="0.7", lw=0.6, ls="--", zorder=0)
    ax.scatter(w["spherical"], w["lowrankcv"], s=10, color=C_V1, alpha=0.7, lw=0)
    ax.set(xlabel="Standard noise model (r)", ylabel="Low-rank noise model (r)",
           xlim=(0.15, 0.9), ylim=(0.15, 0.9), xticks=[0.2, 0.5, 0.8], yticks=[0.2, 0.5, 0.8],
           title="Better decoders")
    ax.set_aspect("equal")
    ax.text(0.97, 0.05, f"{(w.lowrankcv > w.spherical).sum()}/{len(w)} better",
            transform=ax.transAxes, ha="right", fontsize=7)
    letter(ax, "c")
    for a in axes:
        despine(a)
    footer(fig, [
        "Target voxels couple to the V1 channel carrying their preferred value under the current "
        "mapping: rising along IPS, but as strong in hV4 and LO (n = 36).",
        "Trial-wise decoded value predicts the bid beyond the true value; the next trial's "
        f"decode does not (n = {N_DEC}, low-rank decoders, 50 voxels).",
        "Low-rank, tempered noise (V1 orientation, 250 voxels) gives accurate and calibrated "
        "posteriors, and strengthens the link in b.",
    ])
    pdf.savefig(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------- page 5b
A1T = Path("/data/ds-abstractvalue/derivatives/followup_2026-10/a1_motor_stage/tables")
ROIS_MOT = [("V1", "V1"), ("IPS12", "IPS1–2"), ("IPS345", "IPS3–5"), ("preSMA", "Pre-SMA"),
            ("M1rhand", "Right M1 hand"), ("M1lhand", "Left M1 hand")]
C_M1 = "#5D8C3F"


def page_motor(pdf):
    fig = plt.figure(figsize=PAGE)
    header(fig, "The motor stage: left M1 codes the movement, not the value",
           "Stimulus-epoch betas regressed on expected slider travel, the bid and RT "
           "(right hand, so left M1 is contralateral)")
    gs = fig.add_gridspec(1, 2, left=0.12, right=0.98, bottom=0.34, top=0.80, wspace=0.45)
    axes = [fig.add_subplot(gs[i]) for i in range(2)]
    g = pd.read_csv(A1T / "stats_group_effects.tsv", sep="\t")
    g = g[(g.analysis == "regression:main") & (g.epoch == "gabor")]
    for ax, term, title, lab in [
            (axes[0], "travel", "Movement: expected slider travel", "a"),
            (axes[1], "bid", "Value: the bid itself", "b")]:
        ax.axvline(0, color="0.7", lw=0.6, ls="--", zorder=0)
        for i, (r, name) in enumerate(ROIS_MOT):
            row = g[(g.roi == r) & (g.term == term)].iloc[0]
            col = C_M1 if r.startswith("M1") else (C_IPS if r.startswith("IPS") else
                                                  (C_V1 if r == "V1" else "0.5"))
            ax.plot([row.ci_lo, row.ci_hi], [i, i], color=col, lw=1.4)
            ax.plot(row["mean"], i, "o", color=col, mec="k", mew=0.6, ms=5)
            ax.text(1.0, i, f"p = {row.p:.3f}".replace("0.", ".") if row.p >= .001
                    else "p < .001", transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=6.5, color="k" if row.p < .05 else "0.6")
        ax.set_yticks(range(len(ROIS_MOT)), [n for _, n in ROIS_MOT])
        ax.set(xlabel="Effect on beta (per SD)", title=title, ylim=(-0.6, len(ROIS_MOT) - 0.4))
        lim = max(abs(np.array(ax.get_xlim())))
        ax.set_xlim(-lim, lim * 1.45)
        letter(ax, lab, x=-0.3)
        despine(ax)
    footer(fig, [
        "Left (contralateral) M1 hand area scales with how far the hand must move the slider; "
        "right M1 does not (difference t = 6.6, n = 35).",
        "No region's activity tracks the bid's extra noise beyond IPS and V1 (A6), so M1 adds "
        "an execution stage but no measurable value noise.",
        "Suggestion: report M1 as a movement-coding control, not as a third efficient-coding "
        "stage.",
    ])
    pdf.savefig(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------- page 6
PAPER = [
    ("Fig. 1", "Task, mappings, efficient-coding predictions", "Schematic + page 2a"),
    ("Fig. 2", "Behaviour: bias reversal, bid noise, model comparison", "Page 2"),
    ("Fig. 3", "V1 circle, IPS line; tuning follows quantile/rank", "Pages 3a–b, 4"),
    ("Fig. 4", "Vertical as an orientation category, sharpened in IPS", "Page 3c"),
    ("Fig. 5", "Mapping-specific V1-to-IPS routing; decoded value predicts bid", "Page 5"),
    ("Supp.", "Simulations, λ recovery, coupling controls, M1 movement code, nulls (A2, A5)",
     "Pages 5a, 6"),
]
DONE, RUN, OPEN = GOOD, TENT, None
TODO = [
    (DONE, "GLMsingle grid fix: old vs exact betas r = .997 (late in run .995); no rerun needed"),
    (DONE, "Decoded value vs bid with low-rank decoders, all 36 (page 5b)"),
    (DONE, "Coupling control targets (hV4, LO, TO, V3a/b): effect not IPS-specific (page 5a)"),
    (DONE, "M1 stage: codes movement, not value; report as a control (page 6)"),
    (RUN, "Cognitive models refitted on all 36 (6 fits on the cluster)"),
    (RUN, "sub-36 backfilled into every IPS / mix-λ / coupling / A3–A5 analysis"),
    (OPEN, "Then re-collect group tables (mix-λ, quantile, A3) at n = 36 and regenerate"),
    (OPEN, "Coupling: tighter gain control, reverse-direction power"),
    (OPEN, "Draw the Fig. 1 schematic (task, mappings, predictions)"),
]


def page_plan(pdf):
    fig = plt.figure(figsize=PAGE)
    header(fig, "Towards the paper", "A possible figure plan, and what to finish first")
    ax = fig.add_axes([0.04, 0.05, 0.92, 0.8])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(16, 0)
    ax.text(0, 0.3, "Figures", fontsize=9, **BOLD)
    for i, (f, what, src) in enumerate(PAPER):
        y = 1.4 + i
        ax.text(0.0, y, f, fontsize=8, **BOLD, color=C_IPS)
        ax.text(0.09, y, what, fontsize=8)
        ax.text(1.0, y, src, fontsize=7, color="0.45", ha="right")
    ax.text(0, 8.2, "Before writing", fontsize=9, **BOLD)
    for i, (st, t) in enumerate(TODO):
        y = 9.2 + i * 0.75
        if st is None:
            ax.plot(0.01, y, "s", ms=6, mfc="none", mec="0.3", mew=0.8)
        else:
            ax.plot(0.01, y, "s", ms=6, color=st, mec=st)
        ax.text(0.03, y, t, fontsize=8, va="center", color="0.45" if st == DONE else "k")
    for k, (st, lab) in enumerate([(DONE, "Done"), (RUN, "Running"), (OPEN, "Open")]):
        x = 0.62 + k * 0.13
        if st is None:
            ax.plot(x, 8.2, "s", ms=6, mfc="none", mec="0.3", mew=0.8)
        else:
            ax.plot(x, 8.2, "s", ms=6, color=st)
        ax.text(x + 0.02, 8.2, lab, fontsize=7.5, va="center")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    cells = behaviour_cells()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(OUT) as pdf:
        page_overview(pdf)
        page_behaviour(pdf, cells)
        page_geometry(pdf)
        page_quantile(pdf, cells)
        page_value_links(pdf)
        page_motor(pdf)
        page_plan(pdf)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
