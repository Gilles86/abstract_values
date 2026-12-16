"""Brain-map gallery for inspiration: the group maps behind the paper's story.

    a  Where orientation is coded      group cvR² gain of the orientation model over the null
    b  Which orientation               group preferred orientation (cyclic hue), faded in by how
                                       many participants' orientation model beats their null
    c  What value tuning follows       participant t of quantile vs fixed-CHF value tuning
                                       (blue = quantile = orientation rank wins)
    d  Which value                     group median preferred value (aPRF mode), faded in by
                                       how many participants' value model beats their null

All maps: smoothed fsaverage surfaces, posterior cortex, Benson/Wang ROI outlines. These are
display maps for inspiration, not tests: d's high-value patches (left V3a/IPS0, hand knob)
are not established, and b's radial structure tracks gaze in the right hemisphere.

    ~/mambaforge/envs/pycortex2/bin/python -m abstract_values.visualize.figure_brain_gallery
-> notes/figures/fig_brain_gallery.pdf (+ .png)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from abstract_values.utils.data import BIDS_FOLDER
from abstract_values.visualize import qc_flatmaps as qf

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "notes/data/brain_gallery_fsaverage.npz"
LAMBDA = REPO / "notes/data/lambda_brain_fsaverage.npz"
OUT = REPO / "notes/figures/fig_brain_gallery.pdf"
ROIS = ["V1", "V2", "V3", "V3a", "hV4", "LO", "TO1", "TO2", "IPS0", "IPS1", "IPS2", "IPS3"]
ORI_COL, VAL_COL = "#3B5BA5", "#C44E52"


def group_maps():
    if CACHE.exists():
        return dict(np.load(CACHE))
    from abstract_values.visualize.group_surface_maps import discover_subjects
    from abstract_values.visualize.qc_tuning_maps import (collect, preferred_orientation,
                                                          preferred_value)
    deriv = Path(BIDS_FOLDER) / "derivatives"
    d = collect(deriv, discover_subjects(deriv), smoothed=True)
    theta, ori_prev, _ = preferred_orientation(d)
    mode, val_prev = preferred_value(d)
    out = dict(ori_gain=np.nanmean(d["ori_gain"], 0), val_gain=np.nanmean(d["val_gain"], 0),
               theta=theta, ori_prev=ori_prev, mode=mode, val_prev=val_prev,
               n=np.array(len(d["subjects"])))
    np.savez_compressed(CACHE, **{k: np.asarray(v, np.float32) for k, v in out.items()})
    return out


def ramp(x, lo, hi):
    return np.clip((np.nan_to_num(x) - lo) / (hi - lo), 0, 1)


def soft_hsv():
    import matplotlib.colors as mc
    h = np.linspace(0, 1, 256, endpoint=False)
    rgb = mc.hsv_to_rgb(np.stack([h, np.full_like(h, 0.72), np.full_like(h, 0.92)], 1))
    return mc.ListedColormap(rgb)


def crop(ax):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_xlim(x0 + 0.20 * (x1 - x0), x0 + 0.80 * (x1 - x0))
    ax.set_ylim(y0 + 0.28 * (y1 - y0), y0 + 0.88 * (y1 - y0))


def head(fig, x, y, letter, title, sub, col="k"):
    fig.text(x, y, letter, fontsize=8, fontfamily="Arial", fontweight="bold")
    fig.text(x + 0.025, y, title, fontsize=8, color=col, fontfamily="Arial",
             fontweight="bold")
    fig.text(x + 0.025, y - 0.03, sub, fontsize=6.5, color="0.35")


def cbar(fig, rect, cmap, lo, hi, ticks, labels, note=None):
    cb = qf.colorbar(fig, rect, cmap, lo, hi, "", ticks=ticks, ticklabels=labels)
    cb.ax.tick_params(labelsize=6, length=2)
    cb.outline.set_visible(False)
    if note:
        fig.text(rect[0] + rect[2] / 2, rect[1] + 0.025, note, fontsize=6, ha="center",
                 color="0.3")


def main():
    g = group_maps()
    lam = np.load(LAMBDA)
    fig = plt.figure(figsize=(7.25, 5.6))
    W, H = 0.47, 0.40
    pos = {"a": (0.01, 0.53), "b": (0.52, 0.53), "c": (0.01, 0.07), "d": (0.52, 0.07)}

    # a -- orientation code strength
    reds = LinearSegmentedColormap.from_list("r", ["#FBE3C8", "#F2A06A", "#C8412F", "#6E0F12"])
    ax = fig.add_axes([*pos["a"], W, H])
    qf.draw_flat(ax, qf.blended(g["ori_gain"], ramp(g["ori_gain"], 0.003, 0.012), 0.006,
                                0.032, reds), rois=ROIS, labels=True)
    crop(ax)
    head(fig, 0.01, 0.955, "a", "Where orientation is coded",
         f"Group cvR² of the orientation model over the null (n = {int(g['n'])})")
    cbar(fig, [0.17, 0.545, 0.16, 0.010], reds, 0.006, 0.032, [0.006, 0.032],
         ["0.6%", "3.2%"])

    # b -- preferred orientation
    hsv = soft_hsv()
    ax = fig.add_axes([*pos["b"], W, H])
    qf.draw_flat(ax, qf.blended(g["theta"], ramp(g["ori_prev"], 0.35, 0.6) * ramp(g["ori_gain"], 0.003, 0.012), 0, 180, hsv),
                 rois=ROIS, labels=False)
    crop(ax)
    head(fig, 0.52, 0.955, "b", "Which orientation",
         "Group preferred orientation, faded by how many participants show tuning")
    kax = fig.add_axes([0.905, 0.575, 0.07, 0.07])
    for t in np.arange(0, 180, 22.5):
        r = np.deg2rad(t)
        kax.plot([-np.cos(r), np.cos(r)], [-np.sin(r), np.sin(r)], color=hsv(t / 180), lw=2.2,
                 solid_capstyle="round")
    kax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal")
    kax.axis("off")

    # c -- quantile vs fixed value
    div = LinearSegmentedColormap.from_list("q", ["#7a1f2b", VAL_COL, "#e8dcd0", ORI_COL,
                                                  "#1b2c57"])
    gate = np.load(REPO / "notes/data/value_gain_fsaverage.npz")["smoothed"]
    ax = fig.add_axes([*pos["c"], W, H])
    qf.draw_flat(ax, qf.blended(lam["smoothed_quantile_vs_value_t"], ramp(gate, 0.002, 0.012),
                                -4, 4, div), rois=ROIS, labels=False)
    crop(ax)
    head(fig, 0.01, 0.49, "c", "What value tuning follows",
         "Quantile (= orientation rank) vs fixed CHF value, t across participants")
    cbar(fig, [0.17, 0.085, 0.16, 0.010], div, -4, 4, [-4, 0, 4],
         ["Fixed value", "0", "Quantile"])

    # d -- preferred value
    turbo = LinearSegmentedColormap.from_list("v", ["#2A9D8F", "#B8D8BA", "#F4E3B5", "#E76F51",
                                                    "#8E2C1B"])
    ax = fig.add_axes([*pos["d"], W, H])
    qf.draw_flat(ax, qf.blended(g["mode"], ramp(g["val_prev"], 0.3, 0.6) * ramp(g["val_gain"], 0.002, 0.012), 10, 34, turbo),
                 rois=ROIS, labels=False)
    crop(ax)
    head(fig, 0.52, 0.49, "d", "Which value",
         "Group preferred value (CHF), faded by how many participants show tuning")
    cbar(fig, [0.68, 0.085, 0.16, 0.010], turbo, 10, 34, [10, 22, 34], ["10", "22", "34 CHF"])

    fig.savefig(OUT, dpi=300)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
