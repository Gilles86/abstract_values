"""Extended Data figure: the cognitive model (Bedi et al. efficient coding, two stages + category).

Panels
  a  model schematic
  b  posterior predictive check, signed bid error by orientation, both mappings
  c  same for bid SD
  d  model comparison ladder (PSIS-LOO, ELPD below the best model)
  e  fitted orientation prior (4 harmonics) vs Bedi et al.'s fixed prior
  f  perceptual noise in ORIENTATION space (deg) by orientation
  g  value noise in VALUE space (CHF) by orientation, per mapping

f and g matter because the fitted noises live in the efficient code's
representational space, not in stimulus units. A fixed representational noise
becomes orientation noise SD_rep / prior(theta): small at the cardinals, where the
fitted prior is dense. Value noise becomes sigma_rep / (40 p(v)) CHF, which is
proportional to the mapping's slope: large where a mapping is steep. Earlier
summaries (noise_motor_dissociation.tsv) reported 40 / (2 pi sqrt(kappa_r)) "CHF",
i.e. representational noise as if the prior were flat; with the fitted prior that
is no longer the orientation noise.

Inputs (all cached; nothing is refitted here):
  talks/2026-10_update_ruff_bedi/data/ppc_subject.tsv      PPC draws (n = 34 fits)
  talks/2026-10_update_ruff_bedi/data/loo_compare.tsv      PSIS-LOO of the ladder
  talks/2026-10_update_ruff_bedi/data/noise_motor_dissociation.tsv   noise per stage (n = 35)
  notes/data/efficient_coding_paradigm_n36.tsv             mappings
  /data/ds-abstractvalue/derivatives/cogmodels/efficient_coding_categorical_fourier4_..._trace.nc

    ~/mambaforge/envs/bauer/bin/python -m abstract_values.visualize.figure_extended_cogmodel
Writes notes/figures/extended_cogmodel.pdf.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TALK = REPO / "talks/2026-10_update_ruff_bedi/data"
TRACE = Path("/data/ds-abstractvalue/derivatives/cogmodels/"
             "efficient_coding_categorical_fourier4_grid161_trunc_hn_total-share_erf_trace.nc")
CACHE = REPO / "notes/data/extended_cogmodel_prior_curves.tsv"
NOISE_CACHE = REPO / "notes/data/extended_cogmodel_noise_curves.tsv"
OUT = REPO / "notes/figures/extended_cogmodel.pdf"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Helvetica Neue", "TeX Gyre Heros", "Arial"],
    "font.size": 7, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "lines.linewidth": 1.2, "lines.markersize": 4,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
BOLD = dict(fontfamily="Arial", fontweight="bold")   # Helvetica.ttc has no bold face here
MAP_COL = {"cdf": "#E76F51", "inverse_cdf": "#2A9D8F"}
MAP_LABEL = {"cdf": "Misaligned", "inverse_cdf": "Aligned"}
BEST = "Categorical, Fourier K=4"
C_SEQ = "0.35"
STAGE_COL = {"Perceptual": "#3B5BA5", "Value": "#8172B2", "Motor": "#5D8C3F"}
# code name -> plain label
LADDER = [("Sequential", "Two efficient stages\n(Bedi et al.)"),
          ("Categorical", "+ Category boundary\nat vertical"),
          ("Categorical, Fourier K=4", "+ Fitted orientation\nprior (4 harmonics)"),
          ("Categorical, Fourier K=8", "+ 8 harmonics")]


def letter(ax, s, x=-0.22, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, va="bottom", ha="right", **BOLD)


def despine(ax):
    for s in ("left", "bottom"):
        ax.spines[s].set_position(("outward", 3))


# ---------------------------------------------------------------- data
def ppc_group():
    d = pd.read_csv(TALK / "ppc_subject.tsv", sep="\t")
    d = d[d.model.isin([BEST, "Sequential"])]
    g = d.groupby(["model", "draw", "mapping", "orientation"])[["bias", "sd"]].mean().reset_index()
    return g


def prior_curves():
    if CACHE.exists():
        return pd.read_csv(CACHE, sep="\t")
    import arviz as az
    from abstract_values.cogmodels.plot_fourier_prior import THETA, PHI, prior_curves as pc
    post = az.from_netcdf(TRACE).posterior
    names = [f"{c}{k}" for k in (1, 2, 3, 4) for c in "ab"]
    grp = {n: post[f"prior_{n}_mu"].values.ravel() for n in names}
    cur = pc(grp)
    ref = 2 - np.abs(np.sin(PHI))
    ref = ref / ref.mean()
    out = pd.DataFrame({"orientation": THETA, "median": np.median(cur, 0),
                        "lo": np.percentile(cur, 2.5, 0), "hi": np.percentile(cur, 97.5, 0),
                        "paper": ref})
    out.to_csv(CACHE, sep="\t", index=False)
    return out


# ---------------------------------------------------------------- panels
def schematic(ax):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 20)
    ax.axis("off")
    boxes = [
        (0, "Gabor", "Orientation θ", "0.85", None),
        (14.5, "Perception", "Efficient code for\norientation, cardinal\nprior; Bayesian decoding",
         "#DCE3F2", "Perceptual noise"),
        (33, "Learned mapping", "Decoded orientation\nto value (CHF),\nthis session's curve",
         "0.92", None),
        (51.5, "Valuation", "Efficient code for value,\nadapted to this session's\nvalue distribution",
         "#E6E1F0", "Value noise"),
        (70, "Category", "Vertical (22 CHF) kept\non its own side of\nthe boundary", "0.92", None),
        (86.5, "Response", "Slider bid", "#E2EBDB", "Motor noise"),
    ]
    w = {0: 10.5, 86.5: 13.5}
    for x, title, body, fc, noise in boxes:
        bw = w.get(x, 15)
        ax.add_patch(FancyBboxPatch((x, 3.5), bw, 12, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fc, ec="none"))
        ax.text(x + bw / 2, 13.8, title, ha="center", va="center", fontsize=7.5, **BOLD)
        ax.text(x + bw / 2, 8.6, body, ha="center", va="center", fontsize=6.3,
                linespacing=1.25)
        if noise:
            ax.text(x + bw / 2, 1.2, "+ " + noise, ha="center", va="center", fontsize=6.3,
                    color=STAGE_COL[noise.split()[0]], fontstyle="italic")
    edges = [(10.5, 14.5), (29.5, 33), (48, 51.5), (66.5, 70), (85, 86.5)]
    for a, b in edges:
        ax.add_patch(FancyArrowPatch((a + 0.3, 9.5), (b - 0.3, 9.5), arrowstyle="-|>",
                                     mutation_scale=7, lw=0.8, color="k"))


def ppc_panel(ax, g, col, ylabel, title):
    obs = g[(g.model == BEST) & (g.draw == -1)]
    for mp in ["cdf", "inverse_cdf"]:
        sim = g[(g.model == BEST) & (g.draw >= 0) & (g.mapping == mp)]
        band = sim.groupby("orientation")[col].quantile([0.025, 0.975]).unstack()
        ax.fill_between(band.index, band[0.025], band[0.975], color=MAP_COL[mp], alpha=0.3,
                        lw=0, zorder=1)
        seq = (g[(g.model == "Sequential") & (g.draw >= 0) & (g.mapping == mp)]
               .groupby("orientation")[col].mean())
        ax.plot(seq.index, seq.values, color=MAP_COL[mp], lw=0.8, ls=(0, (2.5, 1.5)), zorder=2)
        o = obs[obs.mapping == mp].sort_values("orientation")
        ax.plot(o.orientation, o[col], "o", ms=2.6, color=MAP_COL[mp], mec="k", mew=0.3,
                zorder=3)
    ax.set(xlabel="Orientation (deg)", ylabel=ylabel, xticks=[0, 45, 90, 135, 180],
           xlim=(0, 180), title=title)


def ppc_key(ax):
    """Glyphs: observed dots, best-model band, two-stage model dashes; mapping colours."""
    x0, y0, dy = 0.60, 0.97, 0.075
    t = ax.transAxes
    ax.plot([x0 + 0.01], [y0], "o", ms=2.6, color="0.3", mec="k", mew=0.3, transform=t)
    ax.text(x0 + 0.05, y0, "Data", va="center", fontsize=6.5, transform=t)
    ax.add_patch(plt.Rectangle((x0, y0 - dy - 0.02), 0.035, 0.04, color="0.3", alpha=0.3,
                               transform=t, lw=0))
    ax.text(x0 + 0.05, y0 - dy, "Best model, 95% PPI", va="center", fontsize=6.5, transform=t)
    ax.plot([x0, x0 + 0.035], [y0 - 2 * dy] * 2, color="0.3", lw=0.8, ls=(0, (2.5, 1.5)),
            transform=t)
    ax.text(x0 + 0.05, y0 - 2 * dy, "Without category boundary\nor fitted prior",
            va="center", fontsize=6.5, transform=t, linespacing=1.1)


def ladder(ax):
    c = pd.read_csv(TALK / "loo_compare.tsv", sep="\t").set_index("model")
    for i, (m, lab) in enumerate(LADDER):
        r = c.loc[m]
        y = len(LADDER) - 1 - i
        ax.plot([-(r.elpd_diff - 2 * r.dse), -(r.elpd_diff + 2 * r.dse)], [y, y], color="k",
                lw=1.1)
        ax.plot(-r.elpd_diff, y, "o", color="#1B8A80" if m == BEST else "0.5", mec="k", mew=0.5,
                ms=5)
    ax.axvline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    ax.set_yticks(range(len(LADDER)), [l for _, l in LADDER][::-1], fontsize=6.3)
    ax.set(xlabel="ELPD vs best model", xlim=(-720, 60), ylim=(-0.5, len(LADDER) - 0.5),
           title="Model comparison")


def prior_panel(ax, pc):
    ax.fill_between(pc.orientation, pc.lo, pc.hi, color="#3B5BA5", alpha=0.25, lw=0)
    ax.plot(pc.orientation, pc["median"], color="#3B5BA5", lw=1.1)
    ax.plot(pc.orientation, pc.paper, color="0.45", lw=0.9, ls=(0, (2.5, 1.5)))
    ax.text(140, pc["median"].max() * 0.93, "Fitted", color="#3B5BA5", fontsize=6.8)
    ax.text(110, pc.paper.max() * 1.02 + 0.08, "Bedi et al.", color="0.45", fontsize=6.8)
    ax.set(xlabel="Orientation (deg)", ylabel="Prior density (rel.)", xticks=[0, 90, 180],
           xlim=(0, 180), ylim=(0, None), title="Orientation prior")


def noise_curves(n_draws=300, seed=0):
    """Per participant x orientation: perceptual SD (deg) and value SD (CHF) per mapping.

    perceptual: orientation_sd_from_kappa(kappa_r) / prior(theta), prior with mean 1
    value:      sigma_rep * 180 |G'(theta)| / 40   (= sigma_rep / (40 p_v(v)))
    Posterior median over draws, per participant.
    """
    if NOISE_CACHE.exists():
        return pd.read_csv(NOISE_CACHE, sep="\t")
    import arviz as az
    from bauer.efficient_coding import orientation_sd_from_kappa, orientation_to_value_np
    from abstract_values.cogmodels.plot_fourier_prior import THETA, prior_curves as pc
    post = az.from_netcdf(TRACE).posterior
    st = post.stack(s=("chain", "draw"))
    idx = np.random.default_rng(seed).choice(st.sizes["s"], n_draws, replace=False)
    names = [f"{c}{k}" for k in (1, 2, 3, 4) for c in "ab"]
    slope = {m: np.abs(np.gradient(orientation_to_value_np(THETA, m), THETA))
             for m in ("cdf", "inverse_cdf")}
    rows = []
    for j, sub in enumerate(post.subject.values):
        kap = st["kappa_r"].values[j, idx]
        sig = st["sigma_rep"].values[j, idx]
        cur = pc({n: st[f"prior_{n}"].values[j, idx] for n in names})       # (draw, theta)
        perc = np.median(orientation_sd_from_kappa(kap)[:, None] / cur, 0)
        d = {"subject": sub, "orientation": THETA, "perceptual_deg": perc,
             "perceptual_flat_deg": np.median(orientation_sd_from_kappa(kap))}
        for m in slope:
            d[f"value_chf_{m}"] = np.median(sig) * 180 * slope[m] / 40
        rows.append(pd.DataFrame(d))
    out = pd.concat(rows)
    out.to_csv(NOISE_CACHE, sep="\t", index=False)
    return out


def band(ax, x, y_by_sub, col, lw=1.1):
    med = y_by_sub.median(1)
    ax.fill_between(x, y_by_sub.quantile(0.25, 1), y_by_sub.quantile(0.75, 1), color=col,
                    alpha=0.25, lw=0)
    ax.plot(x, med, color=col, lw=lw)


def perceptual_noise_panel(ax, nc):
    w = nc.pivot(index="orientation", columns="subject", values="perceptual_deg")
    band(ax, w.index, w, STAGE_COL["Perceptual"])
    flat = nc.groupby("subject").perceptual_flat_deg.first().median()
    ax.axhline(flat, color="0.45", lw=0.9, ls=(0, (2.5, 1.5)))
    ax.text(178, flat * 1.08, "Flat prior", color="0.45", fontsize=6.5, ha="right",
            va="bottom")
    ax.set(xlabel="Orientation (deg)", ylabel="Noise SD (deg)", xticks=[0, 90, 180],
           xlim=(0, 180), ylim=(0, None), title="Perceptual noise")


def value_noise_panel(ax, nc):
    for m in ("cdf", "inverse_cdf"):
        w = nc.pivot(index="orientation", columns="subject", values=f"value_chf_{m}")
        band(ax, w.index, w, MAP_COL[m])
    ax.text(0.97, 0.97, "Aligned", color=MAP_COL["inverse_cdf"], fontsize=6.8, ha="right",
            va="top", transform=ax.transAxes)
    ax.text(0.97, 0.87, "Misaligned", color=MAP_COL["cdf"], fontsize=6.8, ha="right",
            va="top", transform=ax.transAxes)
    ax.set(xlabel="Orientation (deg)", ylabel="Noise SD (CHF)", xticks=[0, 90, 180],
           xlim=(0, 180), ylim=(0, None), title="Value noise")


def main():
    g = ppc_group()
    pc = prior_curves()
    fig = plt.figure(figsize=(7.25, 6.3))
    top = fig.add_axes([0.02, 0.82, 0.96, 0.16])
    schematic(top)
    letter(top, "a", x=0.0, y=0.92)

    gs = fig.add_gridspec(2, 4, left=0.085, right=0.985, bottom=0.075, top=0.765,
                          hspace=0.62, wspace=0.6, height_ratios=[1.05, 1])
    ab = fig.add_subplot(gs[0, :2])
    ac = fig.add_subplot(gs[0, 2:])
    ppc_panel(ab, g, "bias", "Bid − value (CHF)", "Valuation bias")
    ab.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
    ppc_panel(ac, g, "sd", "Bid SD (CHF)", "Bid noise")
    ac.set_ylim(0, 6.2)
    ac.set_yticks([0, 2, 4, 6])
    ppc_key(ac)
    ac.annotate("Model predicts\nmore noise than\nobserved", xy=(45, 2.75), xytext=(58, 4.6),
                fontsize=6.5, ha="left", va="center", color="k",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="k", mutation_scale=6,
                                shrinkB=2, connectionstyle="angle3,angleA=0,angleB=-60"))
    ab.text(0.98, 0.04, "Misaligned", color=MAP_COL["cdf"], transform=ab.transAxes,
            ha="right", fontsize=6.8)
    ab.text(0.98, 0.13, "Aligned", color=MAP_COL["inverse_cdf"], transform=ab.transAxes,
            ha="right", fontsize=6.8)
    letter(ab, "b", x=-0.12)
    letter(ac, "c", x=-0.12)

    ad, ae, af, ag = (fig.add_subplot(gs[1, i]) for i in range(4))
    ladder(ad)
    prior_panel(ae, pc)
    nc = noise_curves()
    perceptual_noise_panel(af, nc)
    value_noise_panel(ag, nc)
    for ax, l in zip([ad, ae, af, ag], "defg"):
        letter(ax, l, x=-0.62 if l == "d" else -0.3)
    for ax in [ab, ac, ad, ae, af, ag]:
        despine(ax)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
