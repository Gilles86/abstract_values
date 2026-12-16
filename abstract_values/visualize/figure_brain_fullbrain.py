"""Whole brain: where is cortex sensitive to orientation, where to value?

Rows
  1  Orientation code   group mean cvR² gain of the orientation model over the null
  2  Value code         group mean cvR² gain of the value (aPRF) model over the null
  3  Value beyond orientation   participant t of (value gain - orientation gain):
                        red = value model predicts better, blue = orientation model does
Columns: full fsaverage flatmap, then inflated left/right hemispheres, lateral and medial.

Gains: each family's better model per vertex (orientation: von Mises bell/basis; value: aPRF
bell/weighted), against the participant's own null (aprf-null.cv), smoothed surfaces,
n = 35. Display maps, not corrected tests.

    PYTHONPATH=. ~/mambaforge/envs/pycortex2/bin/python -m abstract_values.visualize.figure_brain_fullbrain
-> notes/figures/fig_brain_fullbrain.pdf (+ .png)
"""
from __future__ import annotations

from pathlib import Path

import cortex
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from abstract_values.utils.data import BIDS_FOLDER
from abstract_values.visualize import qc_flatmaps as qf

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "notes/data/brain_fullbrain_fsaverage.npz"
OUT = REPO / "notes/figures/fig_brain_fullbrain.pdf"
ROIS = ["V1", "V2", "V3", "V3a", "hV4", "LO", "TO1", "TO2", "IPS0", "IPS1", "IPS2", "IPS3"]

REDS = LinearSegmentedColormap.from_list("r", ["#FBE3C8", "#F2A06A", "#C8412F", "#6E0F12"])
BLUES = LinearSegmentedColormap.from_list("b", ["#DCE6F5", "#8FB0DD", "#3B5BA5", "#14254F"])
DIV = LinearSegmentedColormap.from_list("d", ["#14254F", "#3B5BA5", "#C9D3E6", "#F1F1F1",
                                              "#F0C6C2", "#C44E52", "#6E0F12"])
VIEWS = [("left", "lateral"), ("left", "medial"), ("right", "lateral"), ("right", "medial")]


def group_maps():
    if CACHE.exists():
        return dict(np.load(CACHE))
    from abstract_values.visualize.group_surface_maps import discover_subjects
    from abstract_values.visualize.qc_tuning_maps import collect, tstat
    deriv = Path(BIDS_FOLDER) / "derivatives"
    d = collect(deriv, discover_subjects(deriv), smoothed=True)
    _, t = tstat(d["val_gain"] - d["ori_gain"])
    out = dict(ori=np.nanmean(d["ori_gain"], 0), val=np.nanmean(d["val_gain"], 0),
               t=t, n=np.array(len(d["subjects"])))
    np.savez_compressed(CACHE, **{k: np.asarray(v, np.float32) for k, v in out.items()})
    return out


def surf3d(ax, values, hemi, view, cmap, vmin, vmax, thr):
    from nilearn import plotting
    n_lh = cortex.db.get_surf("fsaverage", "inflated", "lh")[0].shape[0]
    pts, polys = cortex.db.get_surf("fsaverage", "inflated", hemi[0] + "h")
    curv = cortex.db.get_surfinfo("fsaverage", "curvature").data
    sl = slice(0, n_lh) if hemi == "left" else slice(n_lh, None)
    v = np.nan_to_num(values[sl]).astype(float)
    v[np.abs(v) < thr] = 0.0                          # 0 = transparent in nilearn
    bg = np.where(curv[sl] > 0, 0.55, 0.3)        # Greys: gyri light, sulci mid, as the flatmap
    plotting.plot_surf(
        (pts, polys), surf_map=v, bg_map=bg, hemi=hemi, view=view, cmap=cmap,
        vmin=vmin, vmax=vmax, threshold=thr * 0.999, bg_on_data=False, darkness=None,
        axes=ax, figure=ax.figure, colorbar=False, engine="matplotlib")
    ax.set_box_aspect(None, zoom=1.35)
    for c in ax.collections:                         # 330k triangles: raster, not vector
        c.set_rasterized(True)
    ax.set_axis_off()


def cbar(fig, rect, cmap, lo, hi, ticks, labels):
    cb = qf.colorbar(fig, rect, cmap, lo, hi, "", ticks=ticks, ticklabels=labels)
    cb.ax.tick_params(labelsize=6, length=2)
    cb.outline.set_visible(False)


def main():
    g = group_maps()
    rows = [
        ("Orientation code", "Group cvR² over the null", g["ori"], REDS, 0.003, 0.03,
         lambda x: np.clip((np.nan_to_num(x) - 0.003) / 0.009, 0, 1), 0.003,
         [0.003, 0.03], ["0.3%", "3%"]),
        ("Value code", "Group cvR² over the null", g["val"], REDS, 0.003, 0.03,
         lambda x: np.clip((np.nan_to_num(x) - 0.003) / 0.009, 0, 1), 0.003,
         [0.003, 0.03], ["0.3%", "3%"]),
        ("Value beyond orientation", "t across participants, value minus orientation gain",
         g["t"], DIV, -6, 6, lambda x: np.clip((np.abs(np.nan_to_num(x)) - 2) / 2, 0, 1), 2.0,
         [-6, -2, 2, 6], ["Orientation\nbetter", "−2", "2", "Value\nbetter"]),
    ]
    fig = plt.figure(figsize=(7.25, 6.4))
    rh = 0.31
    for i, (title, sub, vals, cmap, lo, hi, alpha, thr, ticks, labels) in enumerate(rows):
        y = 0.97 - (i + 1) * rh
        letter = "abc"[i]
        fig.text(0.01, y + rh - 0.02, letter, fontsize=8, fontfamily="Arial",
                 fontweight="bold")
        fig.text(0.035, y + rh - 0.02, title, fontsize=8, fontfamily="Arial",
                 fontweight="bold")
        fig.text(0.035, y + rh - 0.045, sub + f" (n = {int(g['n'])})", fontsize=6.5, color="0.35")
        ax = fig.add_axes([0.0, y + 0.03, 0.43, rh - 0.09])
        qf.draw_flat(ax, qf.blended(vals, alpha(vals), lo, hi, cmap), rois=ROIS,
                     labels=False)
        cbar(fig, [0.12, y + 0.02, 0.18, 0.008], cmap, lo, hi, ticks, labels)
        for j, (hemi, view) in enumerate(VIEWS):
            a3 = fig.add_axes([0.44 + j * 0.14, y + 0.01, 0.14, rh - 0.05],
                              projection="3d")
            surf3d(a3, vals, hemi, view, cmap, lo, hi, thr)
            if i == 0:
                fig.text(0.44 + j * 0.14 + 0.07, 0.975,
                         f"{hemi.capitalize()}, {view}", fontsize=6.5, ha="center",
                         color="0.35")
    fig.savefig(OUT, dpi=300)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print("wrote", OUT, "n =", int(g["n"]))


if __name__ == "__main__":
    main()
