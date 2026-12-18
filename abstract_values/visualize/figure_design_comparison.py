#!/usr/bin/env python3
"""Which mapping pair can show value-code reorganisation without perceptual reorganisation?

Four designs (23 equally frequent orientations, two sessions each):
    current         the real Misaligned / Aligned mappings (both monotone, seam at vertical)
    sine folds      22 + 20 sin 2θ / 22 + 20 cos 2θ (cogmodels/design_mappings.py)
    rotated seam    Misaligned with its seam at vertical / Aligned with its seam at horizontal
    monotone+fold   Misaligned / 22 + 20 cos 2θ

Five codes, as in figure_folded_design.py (12 channels; voxels mix them):
    ring        fixed von Mises on 2θ (perception does not reorganise)
    task_ring   von Mises on a warped orientation axis that spends half the channels in
                proportion to |value step| between neighbouring orientations (perception
                sharpens where an orientation error costs money; seam included)
    ordered     fixed orientation-rank line, ends at vertical
    quantile    adaptive value code: Gaussian on the within-session value quantile
    fixed_val   fixed value code: Gaussian on the value quantile under the two sessions'
                value distributions pooled (the best code that does not change between
                sessions; with identical distributions it equals the adaptive code)

Sensitivity (n = 36, noise matched to IPS as in figure_folded_design.py): voxels follow the
null code, except a fraction f that follows the alternative; both model RDMs are fitted jointly
and the alternative's beta is tested one-sided. Reported: the smallest f detected with 80%
power. Pairs with identical predictions are marked.

    python -m abstract_values.visualize.figure_design_comparison
    -> notes/figures/design_comparison.pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from abstract_values.connective_fields.gates import load_mappings
from abstract_values.visualize import figure_folded_design as ff
from abstract_values.visualize.figure3_versions import gabor_at

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "notes/figures/design_comparison"
CACHE = REPO / "notes/data/design_comparison_power.npz"
BOLD = dict(fontweight="bold", family="Arial")
W, H = 7.25, 5.6
ORI = ff.ORI
N_CH = ff.N_CH
IU = ff.IU
RNG = np.random.default_rng(7)
CODES = ["ring", "task_ring", "ordered", "quantile", "fixed_val"]
LAB = {"ring": "Fixed ring", "task_ring": "Task-sharpened ring", "ordered": "Ordered orientation",
       "quantile": "Adaptive value (quantile)", "fixed_val": "Fixed value code"}
SHORT = {"ring": "Fixed\nring", "task_ring": "Task-\nsharpened", "ordered": "Ordered\norientation",
         "quantile": "Adaptive\nvalue", "fixed_val": "Fixed\nvalue"}
DES = ["current", "sine", "rotated", "monofold"]
DES_LAB = {"current": "Current", "sine": "Sine folds", "rotated": "Rotated seam",
           "monofold": "Monotone + fold"}
DES_COL = {"current": "0.55", "sine": "#6D597A", "rotated": "#1D7874", "monofold": "#D4A029"}
SES_COL = ("#E76F51", "#2A9D8F")
# (alternative added, null background, label)
CONTRASTS = [("quantile", "ordered", "Value, not\norientation"),
             ("quantile", "fixed_val", "Value code\nadapts"),
             ("task_ring", "ring", "Perception\nreorganises")]
FRACS = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0])


def designs():
    o, m = load_mappings()
    cdf, inv = (np.interp(ORI, o, m[k]) for k in ("cdf", "inverse_cdf"))
    t = np.deg2rad(ORI)
    fold0 = 22 + 20 * np.cos(2 * t)
    rot = np.empty_like(inv)                      # Aligned, lowest value at 90°, seam at 86°
    order = np.r_[np.arange(11, 23), np.arange(0, 11)]   # 90, 97.5, ..., 172.5, 7.5, ..., 82.5
    rot[order] = inv
    return {"current": [cdf, inv], "sine": [22 + 20 * np.sin(2 * t), fold0],
            "rotated": [cdf, rot], "monofold": [cdf, fold0]}


def warp(v):
    """Cumulative channel density on the orientation circle: half uniform, half ∝ |value step|."""
    step = np.abs(np.diff(np.r_[v, v[0]]))                   # k -> k+1, last wraps (seam)
    d = 0.5 * (step + np.roll(step, 1))
    p = 0.5 / len(v) + 0.5 * d / d.sum()
    return np.cumsum(p) - p / 2


def channels(code, v, pooled=None):
    if code == "fixed_val":
        q = np.array([np.mean(pooled < x) + 0.5 * np.mean(pooled == x) for x in np.round(v, 6)])
        c = np.linspace(0, 1, N_CH)
        return np.exp(-0.5 * ((q[:, None] - c) / 0.3) ** 2)
    if code == "task_ring":
        c = np.linspace(0, 1, N_CH, endpoint=False)
        return np.exp(np.cos(2 * np.pi * (warp(v)[:, None] - c)) - 1)
    return ff.channels(code, v)


def chan(code, maps, k):
    return channels(code, maps[k], pooled=np.round(np.concatenate(maps), 6))


def model_rdms(maps):
    return {c: np.concatenate([ff.sqdist(chan(c, maps, k)) for k in range(2)]) for c in CODES}


def simulate(maps, mix, fit, sigma, n_sub=36):
    """mix: {code: fraction of voxels}."""
    M = model_rdms(maps)
    X = np.column_stack([np.ones(len(M["ring"]))] + [stats.zscore(M[c]) for c in fit])
    out = []
    for _ in range(n_sub):
        amp = RNG.lognormal(0, 0.3)
        nv = {c: int(round(f * ff.N_VOX)) for c, f in mix.items()}
        Wt = {c: RNG.gamma(0.5, 1, (N_CH, n)) for c, n in nv.items()}
        d = []
        for k in range(2):
            S = np.hstack([chan(c, maps, k) @ Wt[c] for c in mix]) * amp / np.sqrt(N_CH)
            u1 = S + sigma * RNG.standard_normal(S.shape)
            u2 = S + sigma * RNG.standard_normal(S.shape)
            D = ((u1[:, None] - u1[None]) * (u2[:, None] - u2[None])).mean(-1)
            d.append(D[IU])
        out.append(np.linalg.lstsq(X, np.concatenate(d), rcond=None)[0][1:])
    return np.array(out)


def power_table(D, sigma, reps=80):
    """design x contrast x fraction power, and the smallest fraction with 80% power."""
    if CACHE.exists():
        z = np.load(CACHE)
        return z["power"], z["fmin"]
    P = np.full((len(DES), len(CONTRASTS), len(FRACS)), np.nan)
    for i, des in enumerate(DES):
        M = model_rdms(D[des])
        for j, (a, b, _) in enumerate(CONTRASTS):
            if np.corrcoef(M[a], M[b])[0, 1] > 0.999:
                continue                                      # identical predictions
            for k, f in enumerate(FRACS):
                mix = {b: 1 - f, a: f} if f < 1 else {a: 1.}
                hits = [stats.ttest_1samp(simulate(D[des], mix, [a, b], sigma)[:, 0], 0,
                                          alternative="greater").pvalue < .05
                        for _ in range(reps)]
                P[i, j, k] = np.mean(hits)
            print(des, j, np.round(P[i, j], 2))
    fmin = np.full(P.shape[:2], np.nan)
    for i in range(len(DES)):
        for j in range(len(CONTRASTS)):
            p = P[i, j]
            if np.isnan(p).all():
                continue
            fmin[i, j] = np.interp(0.8, np.maximum.accumulate(p) + np.arange(len(p)) * 1e-6,
                                   FRACS) if p.max() >= 0.8 else np.inf
    np.savez(CACHE, power=P, fmin=fmin)
    return P, fmin


def ax_in(fig, x, y, w, h, **kw):
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def letter(fig, s, x, y):
    fig.text(x / W, y / H, s, fontsize=8, va="top", ha="left", **BOLD)


def title(fig, s, x, y, **kw):
    fig.text(x / W, y / H, s, fontsize=6.8, va="bottom", **kw)


def main():
    D = designs()
    sigma = float(np.load(ff.CACHE)["sigma"])
    P, fmin = power_table(D, sigma)
    fig = plt.figure(figsize=(W, H))

    # a: the four designs
    letter(fig, "a", 0, 5.58)
    title(fig, "Four candidate mapping pairs (orientations always uniform)", 0.25, 5.45)
    for i, des in enumerate(DES):
        ax = ax_in(fig, 0.4 + i * 1.75, 4.4, 1.12, 0.85)
        mg = ax_in(fig, 0.4 + i * 1.75 + 1.17, 4.4, 0.3, 0.85, sharey=ax)
        yy = np.linspace(0, 46, 200)
        for k, v in enumerate(D[des]):
            ax.plot(ORI, v, "-o", ms=1.4, lw=0.9, color=SES_COL[k])
            dens = stats.norm.pdf(yy[:, None], v[None], 2.5).mean(1)
            mg.fill_betweenx(yy, 0, dens, color=SES_COL[k], alpha=0.25, lw=0)
            mg.plot(dens, yy, color=SES_COL[k], lw=0.8)
        mg.set_xlim(0, None)
        mg.axis("off")
        if i == 0:
            mg.text(0.5, 1.0, "Value\ndistribution", transform=mg.transAxes, fontsize=5.4,
                    color="0.35", ha="center", va="bottom")
        ax.set(xlim=(0, 180), ylim=(0, 46), xticks=[0, 90, 180], yticks=[2, 22, 42])
        ax.tick_params(labelsize=6)
        ax.set_xlabel("Orientation (°)", labelpad=1, fontsize=6.5)
        if i == 0:
            ax.set_ylabel("Value (CHF)", labelpad=1, fontsize=6.5)
        for s in ("left", "bottom"):
            ax.spines[s].set_position(("outward", 2))
        ax.set_title(DES_LAB[des], fontsize=6.8, color=DES_COL[des], pad=3, **BOLD)
    fig.text(0.4 / W, 3.98 / H, "Session 1", color=SES_COL[0], fontsize=6.2)
    fig.text(0.95 / W, 3.98 / H, "Session 2", color=SES_COL[1], fontsize=6.2)

    # b: what each code predicts in the rotated-seam design
    letter(fig, "b", 0, 3.82)
    title(fig, "Rotated seam: what each code predicts (RDMs over the 23 orientations)", 0.25, 3.7)
    s = 0.46
    for j, c in enumerate(CODES):
        for k in range(2):
            ax = ax_in(fig, 0.72 + j * 0.62, 2.95 - k * 0.52, s, s)
            F = chan(c, D["rotated"], k)
            Dm = 0.5 * ((F[:, None] - F[None]) ** 2).sum(-1) + 0.25 * (F[:, None] - F[None]).sum(-1) ** 2
            ax.imshow(Dm / Dm.max(), cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
            if k == 0:
                ax.set_title(SHORT[c], fontsize=5.8, pad=2)
            if j == 0:
                ax.text(-0.1, 0.5, f"Session {k + 1}", color=SES_COL[k], transform=ax.transAxes,
                        ha="right", va="center", fontsize=6)
    fig.text(0.72 / W, 2.27 / H, "Perception: only a task-sharpened ring changes.  Value: an "
             "adaptive code re-anchors at the new seam.", fontsize=5.6, color="0.35")

    # c: sensitivity
    letter(fig, "c", 4.0, 3.82)
    title(fig, "Smallest detectable share of voxels (80% power, n = 36)", 4.25, 3.7)
    ax = ax_in(fig, 4.45, 2.5, 2.7, 0.9)
    xs = np.arange(len(CONTRASTS))
    for i, des in enumerate(DES):
        x = xs + (i - 1.5) * 0.17
        for j in range(len(CONTRASTS)):
            f = fmin[i, j]
            if np.isnan(f):
                ax.plot(x[j], 94, "x", ms=3.5, mew=1, color=DES_COL[des], clip_on=False)
            elif np.isinf(f):
                ax.plot(x[j], 94, "^", ms=3, color=DES_COL[des], clip_on=False)
            else:
                ax.plot([x[j], x[j]], [0, 100 * f], lw=1.8, color=DES_COL[des],
                        solid_capstyle="butt")
    ax.set_xticks(xs, [c[2] for c in CONTRASTS], fontsize=6)
    ax.set(ylim=(0, 100), yticks=[0, 25, 50, 75, 100], xlim=(-0.5, 2.5))
    ax.set_ylabel("Voxels (%)", labelpad=1)
    ax.tick_params(axis="x", length=0)
    ax.spines["left"].set_position(("outward", 2))
    for i, des in enumerate(DES):
        fig.text((4.45 + i * 0.68) / W, 3.55 / H, DES_LAB[des], color=DES_COL[des], fontsize=5.8)
    fig.text(4.45 / W, 2.05 / H, "Lower = more sensitive.  × identical predictions;  triangle: never reached",
             fontsize=5.6, color="0.35")

    # d: model-RDM correlations per design
    letter(fig, "d", 0, 1.88)
    title(fig, "How alike are the codes' predictions? (correlation of model RDMs, both sessions)",
          0.25, 1.76)
    for i, des in enumerate(DES):
        M = model_rdms(D[des])
        R = np.corrcoef([M[c] for c in CODES])[1:, :-1]
        ax = ax_in(fig, 1.0 + i * 1.6, 0.45, 1.15, 1.15)
        low = np.tril(np.ones_like(R)).astype(bool)
        ax.imshow(np.where(low, R, np.nan), vmin=0, vmax=1, cmap="Greys")
        for a in range(4):
            for b in range(a + 1):
                ax.text(b, a, f"{R[a, b]:.2f}".replace("0.", ".").replace("1.00", "1"),
                        ha="center", va="center", fontsize=5.4,
                        color="w" if R[a, b] > .6 else "k")
        ax.set_xticks(range(4), [SHORT[c].replace("-\n", "-").replace("\n", " ") for c in CODES[:-1]], rotation=45,
                      ha="right", fontsize=5.2)
        ax.set_yticks(range(4), [SHORT[c].replace("-\n", "-").replace("\n", " ") for c in CODES[1:]] if i == 0 else [],
                      fontsize=5.2)
        ax.tick_params(length=0, pad=1)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(DES_LAB[des], fontsize=6.4, color=DES_COL[des], pad=2)

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    for des in DES:
        M = model_rdms(D[des])
        print(des, {f"{a}~{b}": round(np.corrcoef(M[a], M[b])[0, 1], 3) for a, b, _ in CONTRASTS})
    print(np.round(100 * fmin, 1))


if __name__ == "__main__":
    main()
