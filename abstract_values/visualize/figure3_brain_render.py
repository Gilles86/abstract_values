"""Whole-brain renders for Fig. 3a: where orientation is coded, on inflated fsaverage.

Map: group cvR² of the orientation model over the null (notes/data/brain_gallery_fsaverage.npz,
'ori_gain', smoothed surfaces), colour 0.6-3.2 %, faded in from 0.3 to 1.2 %, on soft curvature.
V1 (Benson) and IPS0-5 (Wang) are outlined.

Views (one bundle, several cameras): posterior-dorsal (both hemispheres), left/right lateral,
left/right medial. Each is a cropped RGBA PNG in notes/figures/fig3_brain_<view>.png.

Same route as figure1_brain_render.py: cortex.webgl.make_static, injected JS sets the camera,
headless Chrome screenshots, supersampled 3x.

    PYTHONPATH=. ~/mambaforge/envs/pycortex2/bin/python -m abstract_values.visualize.figure3_brain_render
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import cortex
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import scipy.sparse as sp
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from abstract_values.visualize import figure1_brain_render as f1

REPO = Path(__file__).resolve().parents[2]
OUTDIR = REPO / "notes/figures"
SM = f1.SM
SUBJ = "fsaverage"
N = 163842
REDS = LinearSegmentedColormap.from_list("r", ["#FBE3C8", "#F2A06A", "#C8412F", "#6E0F12"])
VMIN, VMAX, A0, A1 = 0.006, 0.032, 0.003, 0.012
OUTLINE = {"V1": (["V1"], "#3B5BA5"), "IPS": (["IPS0", "IPS1", "IPS2", "IPS3", "IPS4", "IPS5"],
                                             "#8172B2")}
# name -> (camera, show left, show right)
VIEWS = {
    "posterior": (dict(azimuth=180, altitude=55, radius=300), True, True),
    "left_lateral": (dict(azimuth=90, altitude=90, radius=240), True, False),
    "right_lateral": (dict(azimuth=270, altitude=90, radius=240), False, True),
    "left_medial": (dict(azimuth=270, altitude=90, radius=240), True, False),
    "right_medial": (dict(azimuth=90, altitude=90, radius=240), False, True),
}


def label(name, hemi):
    h = "L" if hemi == "lh" else "R"
    g = nib.load(str(SM / f"desc-{name}_{h}_space-fsaverage_hemi-{hemi}.label.gii"))
    return np.asarray(g.darrays[0].data) > 0


def adjacency(hemi):
    _, faces = cortex.db.get_surf(SUBJ, "inflated", hemi)
    i = faces[:, [0, 1, 2, 1, 2, 0]].ravel()
    j = faces[:, [1, 2, 0, 0, 1, 2]].ravel()
    A = sp.coo_matrix((np.ones(i.size), (i, j)), shape=(N, N)).tocsr()
    A.data[:] = 1
    return A


def outlines(width=3):
    """Vertex -> outline index (0 none) for both hemispheres; a band `width` vertices wide
    just inside each region's border."""
    out = np.zeros(2 * N, int)
    for h, hemi in enumerate(("lh", "rh")):
        A = adjacency(hemi)
        for k, (rois, _) in enumerate(OUTLINE.values(), start=1):
            m = np.any([label(r, hemi) for r in rois], axis=0)
            # majority smoothing of the label for a clean line
            for _ in range(2):
                m = (A @ m.astype(float)) / np.asarray(A.sum(1)).ravel() > 0.5
            edge = m & ((A @ (~m).astype(float)) > 0)
            band = edge.copy()
            for _ in range(width - 1):
                band |= m & ((A @ band.astype(float)) > 0)
            out[h * N:(h + 1) * N][band] = k
    return out


def colours(ori, edge, show_left, show_right, which):
    curv = cortex.db.get_surfinfo(SUBJ, smooth=20).data
    base = (0.53 - 0.11 * np.tanh(curv / 0.04))[:, None] * np.ones(3)   # standard two-tone
    if which == "pretty":
        x = np.nan_to_num(ori)
        a = np.clip((x - A0) / (A1 - A0), 0, 1)[:, None]
        c = REDS(np.clip((x - VMIN) / (VMAX - VMIN), 0, 1))[:, :3]
        rgb = base * (1 - a) + c * a
        for k, (_, col) in enumerate(OUTLINE.values(), start=1):
            rgb[edge == k] = to_rgb(col)
    else:
        rgb = np.full((2 * N, 3), 0.5)
    u8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    return cortex.VertexRGB(u8[:, 0], u8[:, 1], u8[:, 2], SUBJ)


JS = """
<script>
(function () {
  var shots = %(shots)s;
  function post(name, url) { return fetch('/upload?name=' + name, {method: 'POST', body: url}); }
  function shoot(k) {
    if (k >= shots.length) { return; }
    var s = shots[k], p = 'surface.%(subj)s.';
    viewer.ui.set(p + 'left', s.left); viewer.ui.set(p + 'right', s.right);
    viewer.ui.set('camera.azimuth', s.azimuth);
    viewer.ui.set('camera.altitude', s.altitude);
    viewer.ui.set('camera.radius', s.radius);
    viewer.ui.set('camera.target', [0, 0, 0]);
    viewer.schedule();
    setTimeout(function () {
      viewer.schedule();
      setTimeout(function () {
        var url = viewer.getImage(%(w)s, %(h)s).toDataURL('image/png');
        post(s.name, url).then(function () { shoot(k + 1); });
      }, 1500);
    }, 1500);
  }
  function go() {
    if (typeof viewer === 'undefined' || !viewer.loaded) { return setTimeout(go, 200); }
    viewer.loaded.done(function () {
      var p = 'surface.%(subj)s.';
      viewer.ui.set(p + 'unfold', 0.5);
      viewer.ui.set(p + 'specularity', 0.0);
      try { viewer.renderer.setClearColor(0xffffff, 1); } catch (e) {}
      viewer.setData('pretty'); viewer.schedule();
      setTimeout(function () { shoot(0); }, 3000);
    });
  }
  window.addEventListener('load', go);
})();
</script>
"""


def crop_save(path_in, path_out, k):
    img = f1.downsample(plt.imread(path_in), k)
    alpha = img[..., 3]
    fg = alpha > 0.5
    img = img[..., :3] / np.maximum(alpha, 1e-6)[..., None]
    ys, xs = np.nonzero(fg)
    pad = 6
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, fg.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, fg.shape[1])
    plt.imsave(path_out, np.dstack([np.clip(img, 0, 1), alpha])[y0:y1, x0:x1])
    return x1 - x0, y1 - y0


def main(views):
    g = np.load(REPO / "notes/data/brain_gallery_fsaverage.npz")
    edge = outlines()
    tmp = Path(tempfile.mkdtemp(prefix="figure3_brain_"))
    bundle = tmp / "bundle"
    ds = cortex.Dataset(pretty=colours(g["ori_gain"], edge, True, True, "pretty"))
    cortex.webgl.make_static(str(bundle), ds, types=("inflated",), recache=False,
                             overlays_visible=(), labels_visible=(), title="Fig 3 brain")
    shots = [dict(name=v, left=VIEWS[v][1], right=VIEWS[v][2], **VIEWS[v][0]) for v in views]
    idx = bundle / "index.html"
    idx.write_text(idx.read_text() + JS % dict(
        subj=SUBJ, shots=json.dumps(shots), w=f1.SS * f1.WINDOW[0], h=f1.SS * f1.WINDOW[1]))
    srv, done = f1.serve(bundle, tmp, views)
    f1.render(f"http://127.0.0.1:{srv.server_address[1]}/index.html", done, timeout=600)
    srv.shutdown()
    for v in views:
        wh = crop_save(tmp / f"{v}.png", OUTDIR / f"fig3_brain_{v}.png", f1.SS)
        print("wrote", OUTDIR / f"fig3_brain_{v}.png", wh)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="+", default=list(VIEWS))
    main(ap.parse_args().views)
