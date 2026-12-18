#!/usr/bin/env python3
"""Why a folded design: simulated neural codes under the current and a folded mapping pair.

Current design: two monotone mappings over 23 equally frequent orientations, so the value
quantile equals the orientation rank in both sessions; an ordered orientation code and an
efficient (quantile) value code predict the same pattern geometry. Folded design (the
mappings of cogmodels/design_mappings.py): fold45 = 22 + 20 sin 2θ, fold0 = 22 + 20 cos 2θ.
Value is non-monotone in orientation, two orientations share each value, and which ones do
differs between the sessions.

Codes (population of 12 tuned channels each; voxels are random positive mixtures):
    ring        von Mises on 2θ (V1-like)
    ordered     Gaussian on orientation rank, not wrapped (the IPS 'line')
    quantile    Gaussian on the value quantile within the session
    value       Gaussian on value in CHF

Simulation: per participant, 2 sessions x 23 orientations, crossnobis RDM from two
independent data halves, RDM regression on the ring, ordered and value model RDMs (both
sessions stacked), group t over 36 participants. Noise is set so that a pure ordered code in
the current design gives t ≈ 11 for its own regressor (IPS: t = 11.5).

    python -m abstract_values.visualize.figure_folded_design
    -> notes/figures/folded_design.pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from abstract_values.connective_fields.gates import load_mappings
from abstract_values.visualize import figure_extended_cogmodel as _ec  # noqa: F401  (rcParams)
from abstract_values.visualize.figure3_versions import gabor_at

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "notes/figures/folded_design"
CACHE = REPO / "notes/data/folded_design_sim.npz"
BOLD = dict(fontweight="bold", family="Arial")
W, H = 7.25, 4.25
ORI = np.arange(7.5, 180, 7.5)
N_SUB, N_VOX, N_CH = 36, 150, 12
C_CUR = {"cdf": "#E76F51", "inverse_cdf": "#2A9D8F"}
C_FOLD = {"fold45": "#6D597A", "fold0": "#D4A029"}
C_DES = {"current": "0.55", "folded": "#6D597A"}
CODES = ["ring", "ordered", "quantile", "value"]
LAB = {"ring": "Ring\n(orientation)", "ordered": "Ordered\norientation",
       "quantile": "Value\nquantile", "value": "Value\n(CHF)"}
FIT = ["ring", "ordered", "quantile"]
RNG = np.random.default_rng(1)
R_IPS = 0.245


def mappings():
    o, m = load_mappings()
    cur = {k: np.interp(ORI, o, v) for k, v in m.items()}
    t = np.deg2rad(ORI)
    fold = {"fold45": 22 + 20 * np.sin(2 * t), "fold0": 22 + 20 * np.cos(2 * t)}
    return {"current": cur, "folded": fold}


def quantile(v):
    return (stats.rankdata(np.round(v, 6)) - 0.5) / len(v)


def channels(code, v):
    """Condition x channel responses of one code in one session (value vector v)."""
    if code == "ring":
        c = np.linspace(0, 180, N_CH, endpoint=False)
        return np.exp(1.0 * (np.cos(np.deg2rad(2 * (ORI[:, None] - c))) - 1))
    if code == "ordered":                          # orientation rank, same axis as quantile
        x, c, s = quantile(ORI), np.linspace(0, 1, N_CH), 0.3
    elif code == "quantile":
        x, c, s = quantile(v), np.linspace(0, 1, N_CH), 0.3
    else:
        x, c, s = v, np.linspace(0, 44, N_CH), 10.
    return np.exp(-0.5 * ((x[:, None] - c) / s) ** 2)


IU = np.triu_indices(len(ORI), 1)


def sqdist(F):
    """Expected squared distance over voxels that mix the channels with iid Gamma(0.5, 1)
    weights: E[w w'] = 0.5 I + 0.25 11', so the mean response counts too."""
    dF = F[:, None] - F[None]
    d = 0.5 * (dF ** 2).sum(-1) + 0.25 * dF.sum(-1) ** 2
    return d[IU]


def model_rdms(maps):
    """code -> stacked (both sessions) model RDM vector."""
    return {c: np.concatenate([sqdist(channels(c, v)) for v in maps.values()]) for c in CODES}


def simulate(maps, gen_mix, sigma, n_sub=N_SUB, fit_r=None):
    """gen_mix: {code: fraction of voxels}. Returns participants x len(FIT) RDM-regression
    betas, or with ``fit_r`` the per-participant correlation of the RDM with that model."""
    M = model_rdms(maps)
    X = np.column_stack([np.ones(len(M["ring"]))] + [stats.zscore(M[c]) for c in FIT])
    betas = []
    for _ in range(n_sub):
        amp = RNG.lognormal(0, 0.3)
        nv = {c: int(round(f * N_VOX)) for c, f in gen_mix.items()}
        Wt = {c: RNG.gamma(0.5, 1, (N_CH, n)) for c, n in nv.items()}
        d = []
        for v in maps.values():
            S = np.hstack([channels(c, v) @ Wt[c] for c in gen_mix]) * amp
            S /= np.sqrt(N_CH)
            u1 = S + sigma * RNG.standard_normal(S.shape)
            u2 = S + sigma * RNG.standard_normal(S.shape)
            D = ((u1[:, None] - u1[None]) * (u2[:, None] - u2[None])).mean(-1)
            d.append(D[IU])
        d = np.concatenate(d)
        if fit_r:
            betas.append(np.corrcoef(d, M[fit_r])[0, 1])
            continue
        betas.append(np.linalg.lstsq(X, d, rcond=None)[0][1:])
    return np.array(betas)


def tval(b):
    return b.mean(0) / (b.std(0, ddof=1) / np.sqrt(len(b)))


def run_sims(maps):
    if CACHE.exists():
        z = np.load(CACHE)
        return z["sigma"].item(), z["tmat"], z["frac"], z["power"]
    # noise: a pure ordered code in the current design gives per-participant RDMs that
    # correlate with the ordered model as much as real IPS RDMs do with orientation-rank
    # distance (median r = R_IPS over 35 participants; a3 crossnobis, both sessions)
    lo, hi = 0.01, 3.
    for _ in range(14):
        s = np.sqrt(lo * hi)
        r = np.median(simulate(maps["current"], {"ordered": 1.}, s, n_sub=200, fit_r="ordered"))
        lo, hi = (s, hi) if r > R_IPS else (lo, s)
    sigma = np.sqrt(lo * hi)
    print(f"sigma = {sigma:.3f}")
    tmat = np.zeros((2, 3, 3))
    for i, des in enumerate(("current", "folded")):
        for j, g in enumerate(FIT):
            tmat[i, j] = np.median([tval(simulate(maps[des], {g: 1.}, sigma)) for _ in range(20)], 0)
    # folded design only: in the current design the quantile code has no unique prediction
    frac = np.array([0, .05, .1, .15, .2, .3, .4])
    power = np.zeros((2, len(frac)))
    for i, n in enumerate((18, 36)):
        for k, f in enumerate(frac):
            hit = []
            for _ in range(200):
                mix = {"ordered": 1 - f, "quantile": f} if f > 0 else {"ordered": 1.}
                b = simulate(maps["folded"], mix, sigma, n_sub=n)[:, 2]
                hit.append(stats.ttest_1samp(b, 0, alternative="greater").pvalue < .05)
            power[i, k] = np.mean(hit)
        print(n, np.round(power[i], 2))
    np.savez(CACHE, sigma=sigma, tmat=tmat, frac=frac, power=power)
    return sigma, tmat, frac, power


# ------------------------------------------------------------------ drawing helpers
def ax_in(fig, x, y, w, h, **kw):
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def letter(fig, s, x, y):
    fig.text(x / W, y / H, s, fontsize=8, va="top", ha="left", **BOLD)


def title(fig, s, x, y):
    fig.text(x / W, y / H, s, fontsize=6.8, va="bottom")


def despine(ax):
    for s in ("left", "bottom"):
        ax.spines[s].set_position(("outward", 3))


def mapping_panel(fig, x, maps, cols, labels, ttl, lab_xy, pairs=None):
    ax = ax_in(fig, x, 2.85, 1.45, 1.1)
    for k, v in maps.items():
        ax.plot(ORI, v, "-o", ms=1.8, lw=1, color=cols[k])
        ax.text(*lab_xy[k], labels[k], color=cols[k], fontsize=6.2, ha="left", va="center")
    if pairs:
        for k, (a, b), y in pairs:
            ax.annotate("", (a, y), (b, y), arrowprops=dict(arrowstyle="<->", lw=0.6,
                                                             color=cols[k], shrinkA=1, shrinkB=1))
    ax.set(xlim=(0, 180), ylim=(0, 46), xticks=[0, 45, 90, 135, 180], yticks=[2, 22, 42])
    ax.set_xlabel("Orientation (°)", labelpad=1)
    ax.set_ylabel("Value (CHF)", labelpad=1)
    despine(ax)
    for o in (0, 45, 90, 135):
        ia = ax.inset_axes([o / 180 - 0.045, -0.47, 0.09, 0.12], transform=ax.transAxes)
        ia.set_xlim(-1, 1); ia.set_ylim(-1, 1); ia.set_aspect("equal"); ia.axis("off")
        gabor_at(ia, 0, 0, o, 1, "0.5")
    title(fig, ttl, x - 0.35, 4.07)
    return ax


def corr_matrix(ax, R, ttl):
    R = R[1:, :-1]                                   # lower triangle without the diagonal
    low = np.tril(np.ones_like(R)).astype(bool)
    im = ax.imshow(np.where(low, R, np.nan), vmin=0, vmax=1, cmap="Greys")
    for i in range(len(R)):
        for j in range(i + 1):
            ax.text(j, i, f"{R[i, j]:.2f}".replace("0.", ".").replace("1.00", "1"),
                    ha="center", va="center", fontsize=5.6, color="w" if R[i, j] > .6 else "k")
    ax.set_xticks(range(len(R)), [LAB[c].replace("\n", " ") for c in CODES[:-1]],
                  rotation=40, ha="right", fontsize=5.6)
    ax.set_yticks(range(len(R)), [LAB[c].replace("\n", " ") for c in CODES[1:]], fontsize=5.6)
    ax.tick_params(length=0, pad=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(ttl, fontsize=6.4, pad=2)
    return im


def main():
    maps = mappings()
    sigma, tmat, frac, power = run_sims(maps)
    fig = plt.figure(figsize=(W, H))

    # a / b: the mappings
    letter(fig, "a", 0.0, 4.22)
    mapping_panel(fig, 0.5, maps["current"], C_CUR,
                  {"cdf": "Misaligned", "inverse_cdf": "Aligned"},
                  "Current: both mappings monotone", {"cdf": (95, 8), "inverse_cdf": (8, 30)})
    letter(fig, "b", 2.3, 4.22)
    mapping_panel(fig, 2.8, maps["folded"], C_FOLD,
                  {"fold45": "Peak at 45°", "fold0": "Peak at 0°"},
                  "Folded: two orientations share each value", {"fold45": (60, 44.5), "fold0": (4, 12)},
                  pairs=[("fold45", (22.5, 67.5), 36), ("fold0", (45, 135), 26)])

    # c: model similarity
    letter(fig, "c", 4.6, 4.22)
    title(fig, "How alike are the predicted pattern geometries?", 4.95, 4.07)
    for k, des in enumerate(("current", "folded")):
        M = model_rdms(maps[des])
        R = np.corrcoef([M[c] for c in CODES])
        ax = ax_in(fig, 5.3 + k * 0.95, 2.95, 0.8, 0.8)
        corr_matrix(ax, R, "Current" if des == "current" else "Folded")
        if k:
            ax.set_yticks([])
    fig.text(5.25 / W, 2.28 / H, "Correlation between model RDMs (both sessions)",
             fontsize=5.6, color="0.35")

    # d: model RDMs in the folded design
    letter(fig, "d", 0.0, 2.12)
    title(fig, "Folded: only a value code changes between sessions", 0.35, 2.0)
    s = 0.48
    for j, c in enumerate(["ring", "ordered", "quantile"]):
        for i, (k, v) in enumerate(maps["folded"].items()):
            ax = ax_in(fig, 0.75 + j * 0.62, 1.2 - i * 0.55, s, s)
            D = ((channels(c, v)[:, None] - channels(c, v)[None]) ** 2).sum(-1)
            ax.imshow(D / D.max(), cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_linewidth(0.4); sp.set_position(("outward", 0))
            if i == 0:
                ax.set_title(LAB[c], fontsize=5.8, pad=2)
            if j == 0:
                ax.text(-0.12, 0.5, "Peak 45°" if k == "fold45" else "Peak 0°", color=C_FOLD[k],
                        transform=ax.transAxes, ha="right", va="center", fontsize=6)
    fig.text(0.75 / W, 0.4 / H, "RDMs over the 23 orientations; dark = similar", fontsize=5.6,
             color="0.35")

    # e: recovery
    letter(fig, "e", 2.75, 2.12)
    title(fig, "Simulated data: which code generated them?", 3.1, 2.0)
    for k, des in enumerate(("current", "folded")):
        ax = ax_in(fig, 3.55 + k * 0.95, 0.62, 0.78, 0.78)
        T = tmat[k]
        ax.imshow(np.clip(T, 0, None), cmap="Greys", vmin=0, vmax=np.nanmax(tmat) * 1.05)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{abs(T[i, j]) if abs(T[i, j]) < .5 else T[i, j]:.0f}", ha="center", va="center", fontsize=5.6,
                        color="w" if T[i, j] > .55 * tmat.max() else "k")
        names = ["Ring", "Ordered", "Quantile"]
        ax.set_xticks(range(3), names, rotation=40, ha="right", fontsize=5.6)
        ax.set_yticks(range(3), names if k == 0 else [], fontsize=5.6)
        ax.tick_params(length=0, pad=1)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title("Current" if des == "current" else "Folded", fontsize=6.4, pad=2)
        if k == 0:
            ax.set_ylabel("Generating code", fontsize=6, labelpad=1)
    fig.text(3.55 / W, 0.12 / H, "Fitted model RDM (group t, n = 36)", fontsize=5.6, color="0.35")

    # f: power for a value component mixed into an ordered code
    letter(fig, "f", 5.35, 2.12)
    title(fig, "Folded: power to find quantile voxels", 5.7, 2.0)
    ax = ax_in(fig, 5.85, 0.45, 1.3, 1.25)
    for k, (n, col) in enumerate(((18, "#B7A8C4"), (36, C_FOLD["fold45"]))):
        ax.plot(frac * 100, power[k], "-o", ms=2, lw=1, color=col)
        ax.text(*((21, 0.6) if n == 18 else (1, 0.8)), f"n = {n}", color=col,
                fontsize=6.2, ha="left" if n == 18 else "left")
    ax.axhline(0.05, color="0.7", lw=0.6, ls="--", zorder=0)
    ax.text(40, 0.08, "Current design: no test\n(identical predictions)", fontsize=5.6,
            color="0.4", ha="right", va="bottom")
    ax.set(xlim=(0, 41), ylim=(0, 1.02), xticks=[0, 10, 20, 30, 40], yticks=[0, .5, 1])
    ax.set_xlabel("Quantile-tuned voxels (%)", labelpad=1)
    ax.set_ylabel("Power", labelpad=1)
    despine(ax)

    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print(f"sigma {sigma:.3f}\nt current\n{np.round(tmat[0], 1)}\nt folded\n{np.round(tmat[1], 1)}")
    print("power", np.round(power, 2))


if __name__ == "__main__":
    main()
