"""Figure 4 prototype (2026-12-18): how V1 feeds IPS, and whether that link follows the mapping.

Top row: idea and method (schematic, from the task mappings and simulated profiles)
    a  One IPS voxel prefers 16 CHF: that value sits at a different orientation per mapping
    b  Method: trial-wise V1 orientation channels and the IPS voxel, both with the stimulus
       response removed; correlating them over trials gives the voxel's coupling profile
    c  Two ways the voxel could be wired: to a fixed orientation (same profile in both
       sessions) or to wherever its value sits (profile moves with the mapping)
Bottom row: data
    d  Coupling profile aligned to the orientation worth the voxel's value, under this session's
       mapping vs the other's (IPS0-5, cf_voxel_shift_aligned.tsv)
    e  Both components fitted at once: stable (fixed orientation) and moving (follows the
       mapping), all trials and strongly / weakly driven trials (cf_mixture_subjects.tsv)
    f  Mapping score per target region, IPS and visual controls (cf_control_targets.tsv)

    PYTHONPATH=. ~/mambaforge/bin/python -m abstract_values.visualize.figure4_versions
-> notes/figures/fig4_prototype.pdf (+ .png)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from scipy import stats

from abstract_values.visualize import figure_project_status as ps
from abstract_values.visualize import figure_extended_cogmodel as ec  # noqa: F401 (rcParams)
from abstract_values.visualize.figure2_versions import stars
from abstract_values.visualize.figure3_versions import gabor_at

REPO = ps.REPO
DATA = REPO / "notes/data"
OUT = REPO / "notes/figures/fig4_prototype.pdf"
BOLD = dict(fontfamily="Arial", fontweight="bold")
W, H = 7.25, 4.4
MAP_COL, MAP_LABEL = ps.MAP_COL, ps.MAP_LABEL
C_V1, C_IPS, C_CTRL = "#3B5BA5", "#8172B2", "0.55"
C_STABLE, C_MOVE = "#8172B2", "#5D8C3F"
VALUE = 16.0


def ax_in(fig, x, y, w, h, **kw):
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def letter(fig, s, x, y):
    fig.text(x / W, y / H, s, fontsize=8, va="top", ha="left", **BOLD)


def title(fig, s, x, y):
    fig.text(x / W, y / H, s, fontsize=6.8, va="bottom")


def despine(ax):
    for s in ("left", "bottom"):
        ax.spines[s].set_position(("outward", 3))


def mappings():
    from abstract_values.connective_fields.gates import load_mappings
    ori, maps = load_mappings()
    return np.asarray(ori, float), {k: np.asarray(v, float) for k, v in maps.items()}


def vm(x, mu, k=6.0):
    return np.exp(k * (np.cos(np.deg2rad(2 * (x - mu))) - 1))


# ------------------------------------------------------------------ a
def panel_a(fig, ori, maps, theta):
    ax = ax_in(fig, 0.45, 2.75, 1.45, 1.1)
    for mp in ("inverse_cdf", "cdf"):
        ax.plot(ori, maps[mp], color=MAP_COL[mp], lw=1.2)
        ax.plot([theta[mp]] * 2, [2, VALUE], color=MAP_COL[mp], lw=0.8, ls=":")
        ax.plot(theta[mp], VALUE, "o", color=MAP_COL[mp], ms=3.5, mec="k", mew=0.4, zorder=5)
    ax.axhline(VALUE, color="0.3", lw=0.7, zorder=0)
    ax.text(178, VALUE - 1.5, "IPS voxel\nprefers 16 CHF", fontsize=5.8, ha="right", va="top",
            color="0.25", linespacing=1.0)
    ax.text(4, 40, "Aligned", color=MAP_COL["inverse_cdf"], fontsize=6, va="top")
    ax.text(4, 35, "Misaligned", color=MAP_COL["cdf"], fontsize=6, va="top")
    for mp, dx, ha in (("inverse_cdf", -3, "right"), ("cdf", 3, "left")):
        ax.text(theta[mp] + dx, 4, f"{theta[mp]:.0f}°", color=MAP_COL[mp], fontsize=5.8,
                ha=ha, va="bottom")
    ax.set(xlim=(0, 180), ylim=(2, 42), xticks=[0, 90, 180], yticks=[2, 22, 42],
           xlabel="Orientation (deg)", ylabel="Value (CHF)")
    despine(ax)
    title(fig, "16 CHF sits at a different\norientation under each mapping", 0.17, 4.1)
    letter(fig, "a", 0.0, 4.38)


# ------------------------------------------------------------------ b
def panel_b(fig):
    rng = np.random.default_rng(4)
    n_tr, n_ch = 9, 16
    ch = np.linspace(0, 180, n_ch, endpoint=False)
    prof = vm(ch, 60, 4)
    ips = rng.normal(size=n_tr)
    v1 = 0.9 * ips[:, None] * prof[None] + 0.8 * rng.normal(size=(n_tr, n_ch))
    lim = np.abs(v1).max()
    # V1 matrix
    a1 = ax_in(fig, 2.35, 2.95, 0.95, 0.78)
    a1.imshow(v1, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto",
              extent=(0, 180, n_tr, 0))
    a1.set_xticks([0, 90, 180], ["0", "90", "180"], fontsize=5.6)
    a1.set_yticks([])
    a1.tick_params(length=2, pad=1)
    for s in a1.spines.values():
        s.set_visible(False)
    a1.set_xlabel("V1 orientation\nchannel (deg)", fontsize=5.8, labelpad=1, linespacing=1.0)
    a1.set_ylabel("Trials", fontsize=5.8, labelpad=1)
    a1.set_title("V1", fontsize=6.2, color=C_V1, pad=2)
    # IPS column
    a2 = ax_in(fig, 3.42, 2.95, 0.11, 0.78)
    a2.imshow(ips[:, None], cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    a2.set_axis_off()
    a2.set_title("IPS\nvoxel", fontsize=6.2, color=C_IPS, pad=2, linespacing=1.0)
    # arrow + profile
    a3 = ax_in(fig, 3.88, 2.95, 0.75, 0.6)
    cp = [stats.pearsonr(v1[:, j], ips)[0] for j in range(n_ch)]
    xx = np.linspace(0, 180, 181)
    a3.plot(xx, vm(xx, 60, 4) * max(cp), color="0.2", lw=1.1)
    a3.plot(ch, cp, "o", ms=1.8, color="0.45")
    a3.axhline(0, color="0.7", lw=0.5, ls="--")
    a3.set(xticks=[0, 90, 180], yticks=[], xlim=(0, 180))
    a3.tick_params(labelsize=5.6, length=2, pad=1)
    a3.spines["left"].set_visible(False)
    a3.set_title("Coupling profile", fontsize=6.2, pad=2)
    fig.patches.append(FancyArrowPatch((3.58 / W, 3.32 / H), (3.84 / W, 3.32 / H),
                                       transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=7, lw=0.7, color="0.3"))
    fig.text(3.71 / W, 3.4 / H, "Correlate\nover trials", fontsize=5.4, ha="center",
             va="bottom", color="0.3", linespacing=1.0)
    fig.text(2.3 / W, 2.45 / H, "Both with each stimulus's mean response removed: only\n"
             "trial-to-trial fluctuations that V1 and IPS share", fontsize=5.6, color="0.35",
             va="bottom", linespacing=1.05)
    title(fig, "Method: which V1 channels does an IPS voxel follow?", 2.3, 4.1)
    letter(fig, "b", 2.12, 4.38)


# ------------------------------------------------------------------ c
def panel_c(fig, theta):
    xx = np.linspace(0, 180, 361)
    for k, (lab, sub, moving) in enumerate((
            ("Fixed wiring", "Same profile in both sessions", False),
            ("Follows the mapping", "Peak moves with the mapping", True))):
        ax = ax_in(fig, 5.1 + k * 1.1, 2.95, 0.95, 0.72)
        for mp in ("inverse_cdf", "cdf"):
            mu = theta[mp] if moving else 0.5 * (theta["cdf"] + theta["inverse_cdf"])
            ax.plot(xx, vm(xx, mu), color=MAP_COL[mp], lw=1.1, zorder=3 if mp == "inverse_cdf" else 2,
                    ls="-" if (moving or mp == "cdf") else (0, (2.5, 2)))
        ax.set(xticks=[0, 90, 180], yticks=[], xlim=(0, 180), ylim=(0, 1.15))
        ax.tick_params(labelsize=5.6, length=2, pad=1)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("V1 channel (deg)", fontsize=5.8, labelpad=1)
        ax.set_title(lab, fontsize=6.4, pad=9, color=C_STABLE if not moving else C_MOVE,
                     **BOLD)
        ax.text(0.5, 1.03, sub, transform=ax.transAxes, fontsize=5.4, ha="center",
                va="bottom", color="0.35")
    title(fig, "Two ways IPS could be wired to V1", 5.1, 4.1)
    letter(fig, "c", 4.9, 4.38)


# ------------------------------------------------------------------ d
def panel_d(fig):
    al = pd.read_csv(DATA / "cf_voxel_shift_aligned.tsv", sep="\t", dtype={"subject": str})
    g = (al.groupby(["subject", "reference", "offset"]).cf.mean().reset_index())
    n = g.subject.nunique()
    ax = ax_in(fig, 0.45, 0.45, 1.75, 1.3)
    for ref, col, lab, y in (("current", C_MOVE, "Orientation worth its value\nunder this session's mapping", 0.97),
                             ("other", "0.55", "... under the other mapping", 0.8)):
        q = g[g.reference == ref].groupby("offset").cf.agg(["mean", "sem"])
        ax.fill_between(q.index, (q["mean"] - q["sem"]) * 1e3, (q["mean"] + q["sem"]) * 1e3,
                        color=col, alpha=0.25, lw=0)
        ax.plot(q.index, q["mean"] * 1e3, color=col, lw=1.2)
        ax.text(0.53, y, lab, color=col, fontsize=5.6, transform=ax.transAxes, va="top",
                linespacing=1.0)
    ax.axvline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    ax.axhline(0, color="0.85", lw=0.5, zorder=0)
    ax.set(xlabel="V1 channel relative to that orientation (deg)", xticks=[-90, -45, 0, 45, 90],
           ylabel="Coupling (×10⁻³)", xlim=(-90, 90), ylim=(-8, 19))
    despine(ax)
    title(fig, "IPS voxels couple most to the orientation\nworth their value now", 0.17, 1.95)
    letter(fig, "d", 0.0, 2.3)
    print("d: n =", n)


# ------------------------------------------------------------------ e
def panel_e(fig):
    m = pd.read_csv(DATA / "cf_mixture_subjects.tsv", sep="\t", dtype={"subject": str})
    m = m[(m.roi == "IPS0IPS12IPS345") & (m.lags == 0)]
    conds = (("none", "All\ntrials"), ("high", "Strongly\ndriven"), ("low", "Weakly\ndriven"))
    ax = ax_in(fig, 2.95, 0.45, 1.7, 1.3)
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    rng = np.random.default_rng(1)
    for i, (c, _) in enumerate(conds):
        for k, (col_name, col) in enumerate((("a", C_STABLE), ("b", C_MOVE))):
            v = m.loc[m.control == c, col_name].to_numpy() * 1e3
            x = i + (k - 0.5) * 0.32
            ps.dots(ax, x, v, col, rng, w=0.06, alpha=0.25)
            ps.mean_sem(ax, x, v, col, ms=4)
            p = stats.ttest_1samp(v, 0).pvalue
            ax.text(x, 1.0, stars(p) if p < .05 else "n.s.", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=5.8 if p < .05 else 5.2,
                    color="k" if p < .05 else "0.45")
    ax.set_xticks(range(len(conds)), [l for _, l in conds], fontsize=5.8)
    ax.set(ylabel="Weight (×10⁻³)", xlim=(-0.6, 2.6))
    ax.text(0.02, 0.13, "Fixed wiring", color=C_STABLE, fontsize=6, ha="left",
            transform=ax.transAxes, **BOLD)
    ax.text(0.02, 0.03, "Follows the mapping", color=C_MOVE, fontsize=6, ha="left",
            transform=ax.transAxes, **BOLD)
    despine(ax)
    title(fig, "Mostly fixed wiring; the moving part\nonly on strongly driven trials", 2.95, 1.95)
    letter(fig, "e", 2.62, 2.3)


# ------------------------------------------------------------------ f
def panel_f(fig):
    cc = pd.read_csv(DATA / "cf_control_targets.tsv", sep="\t", dtype={"subject": str})
    order = [("IPS0", "IPS0", C_IPS), ("IPS12", "IPS1–2", C_IPS), ("IPS345", "IPS3–5", C_IPS),
             ("V3ab", "V3a/b", C_CTRL), ("hV4", "hV4", C_CTRL), ("LO", "LO", C_CTRL),
             ("TO", "TO", C_CTRL)]
    ax = ax_in(fig, 5.25, 0.45, 1.9, 1.3)
    ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    ax.axvspan(2.5, len(order) - 0.5, color="0.95", lw=0, zorder=0)
    rng = np.random.default_rng(3)
    for i, (t, _, col) in enumerate(order):
        v = cc.loc[cc.target == t, "score"].to_numpy() * 1e3
        ps.dots(ax, i, v, col, rng, w=0.1, alpha=0.25)
        ps.mean_sem(ax, i, v, col, ms=4)
        p = stats.ttest_1samp(v, 0).pvalue
        if p < .05:
            ax.text(i, 1.0, stars(p), transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=6)
    ax.set_xticks(range(len(order)), [o[1] for o in order], fontsize=5.8)
    ax.tick_params(axis="x", labelrotation=35)
    for t in ax.get_xticklabels():
        t.set_ha("right")
        t.set_rotation_mode("anchor")
    ax.text(0.98, 0.04, "Visual controls", transform=ax.transAxes, ha="right", fontsize=5.8,
            color="0.4")
    ax.set(ylabel="Mapping score (×10⁻³)")
    despine(ax)
    title(fig, "Following the mapping is not\nspecific to IPS", 5.25, 1.95)
    letter(fig, "f", 4.95, 2.3)
    print("f: n =", cc.subject.nunique())


def main():
    ori, maps = mappings()
    theta = {mp: float(np.interp(VALUE, maps[mp], ori)) for mp in maps}
    fig = plt.figure(figsize=(W, H))
    panel_a(fig, ori, maps, theta)
    panel_b(fig)
    panel_c(fig, theta)
    panel_d(fig)
    panel_e(fig)
    panel_f(fig)
    fig.savefig(OUT, dpi=600)
    fig.savefig(str(OUT).replace(".pdf", ".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
