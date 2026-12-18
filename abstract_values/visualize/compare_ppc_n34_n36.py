"""Same model, 34 vs 36 participants: posterior predictive bands for bid bias and bid SD.

Bands: 95% interval over PPC draws of the group mean (per draw, mean over participants) of
each mapping x orientation cell. Dots: observed group means (36 participants; the 34-fit
band is compared against the same 36-participant data, and its own data in grey).

    ~/mambaforge/bin/python -m abstract_values.visualize.compare_ppc_n34_n36 \
        [--label Categorical] -> notes/figures/ppc_n34_vs_n36.pdf
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from abstract_values.visualize import figure_extended_cogmodel as ec  # noqa: F401 rcParams
from abstract_values.visualize import figure_project_status as ps

REPO = ps.REPO
OLD = REPO / "talks/2026-10_update_ruff_bedi/data/ppc_subject.tsv"
OUT = REPO / "notes/figures/ppc_n34_vs_n36.pdf"
C34, C36 = "0.6", "#3B5BA5"


def group(d):
    """draw -> group mean per mapping x orientation; returns obs and band (2.5/97.5)."""
    g = d.groupby(["draw", "mapping", "orientation"])[["bias", "sd"]].mean().reset_index()
    obs = g[g.draw == -1].set_index(["mapping", "orientation"])
    sim = g[g.draw >= 0]
    lo = sim.groupby(["mapping", "orientation"])[["bias", "sd"]].quantile(0.025)
    hi = sim.groupby(["mapping", "orientation"])[["bias", "sd"]].quantile(0.975)
    return obs, lo, hi


def main(label, new_path, old_label):
    old = pd.read_csv(OLD, sep="\t")
    old = old[old.model == old_label]
    new = pd.read_csv(new_path, sep="\t")
    o34, lo34, hi34 = group(old)
    o36, lo36, hi36 = group(new)
    fig, axs = plt.subplots(2, 2, figsize=(7.25, 4.2), constrained_layout=True, sharex=True)
    for j, q in enumerate(("bias", "sd")):
        for i, mp in enumerate(("inverse_cdf", "cdf")):
            ax = axs[j, i]
            x = o36.loc[mp].index.values
            for lo, hi, c, lab in ((lo34, hi34, C34, "n = 34 fit"), (lo36, hi36, C36, "n = 36 fit")):
                ax.fill_between(x, lo.loc[mp][q], hi.loc[mp][q], color=c, alpha=0.3, lw=0,
                                label=lab)
            ax.plot(x, o36.loc[mp][q], "o-", ms=2.5, lw=0.7, color="k", label="Data (n = 36)")
            c34 = ((o36.loc[mp][q] >= lo34.loc[mp][q]) & (o36.loc[mp][q] <= hi34.loc[mp][q])).mean()
            c36 = ((o36.loc[mp][q] >= lo36.loc[mp][q]) & (o36.loc[mp][q] <= hi36.loc[mp][q])).mean()
            w34 = (hi34.loc[mp][q] - lo34.loc[mp][q]).mean()
            w36 = (hi36.loc[mp][q] - lo36.loc[mp][q]).mean()
            ax.text(0.02, 0.97, f"Coverage of n = 36 data: {c34:.0%} (n = 34 fit), "
                    f"{c36:.0%} (n = 36 fit)\nBand width {w34:.2f} to {w36:.2f} CHF",
                    transform=ax.transAxes, fontsize=5.8, va="top", color="0.3")
            if q == "bias":
                ax.axhline(0, color="0.7", lw=0.6, ls="--", zorder=0)
            ax.set(xticks=[0, 45, 90, 135, 180], title=f"{ps.MAP_LABEL[mp]}: "
                   + ("bid bias" if q == "bias" else "bid SD"),
                   ylabel="Bias (CHF)" if q == "bias" else "SD (CHF)")
            if j == 1:
                ax.set_xlabel("Orientation (deg)")
    axs[0, 0].legend(frameon=False, fontsize=6, loc="lower left")
    fig.suptitle(f"{label}: posterior predictive, 34- vs 36-participant fit", fontsize=8)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=170)
    print("wrote", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="Categorical")
    ap.add_argument("--old-label", default="Categorical")
    ap.add_argument("--new", default=str(REPO / "notes/data/ppc_n36_categorical.tsv"))
    a = ap.parse_args()
    main(a.label, a.new, a.old_label)
