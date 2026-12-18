"""Decoded-error coupling: does IPS's trial-wise value error follow V1's orientation error,
read through the mapping in force?

Per trial (cross-validated decoding, leave-one-run-out; spherical noise, 100 voxels, lambda 0.1):
  e_ori  = V1 decoded orientation (circular posterior mean) - true orientation   [deg]
  e_val  = target-region decoded value (posterior mean) - true value              [CHF]
Both are demeaned within each (session, orientation) cell, so stimulus-specific decoding
biases drop out and only trial-to-trial fluctuations remain (as in the coupling analysis).

If the target reads V1 through the current mapping f_m, then
  e_val ~ f_cur(theta + e_ori) - f_cur(theta)
and the same quantity under the other session's mapping is the control: both mappings are
monotone, so the two predictions correlate, and only the current one should win. Per
participant: e_val regressed on both predictions at once (z-scored); group t-tests on the
current weight, the other weight and their difference.

Inputs: derivatives/decoding/{gabor,value}/sub-*/func/*_nvoxels-100_noise-spherical_lambda-0.1_pars.tsv
(synced to derivatives/decoding_sync locally).

    PYTHONPATH=. ~/mambaforge/bin/python -m abstract_values.connective_fields.decoded_error_coupling
-> notes/data/decoded_error_coupling_{trials,subjects}.tsv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from abstract_values.connective_fields.gates import load_mappings

REPO = Path(__file__).resolve().parents[2]
DEC = Path("/data/ds-abstractvalue/derivatives/decoding_sync")
SPEC = "nvoxels-100_noise-spherical_lambda-0.1"
TARGETS = ["IPS0", "IPS12", "IPS345", "V3ab", "NPCr", "BensonV1"]   # V1 itself = positive control
KEY = ["session", "run", "trial_nr"]


def wrap(d):
    return (d + 90) % 180 - 90


def read_post(path):
    d = pd.read_csv(path, sep="\t")
    meta = [c for c in d.columns if not c.replace(".", "").replace("e-", "").lstrip("-")
            .replace("e", "").isdigit()]
    meta = [c for c in d.columns if c in KEY or c.startswith("true_")]
    grid = np.array([float(c) for c in d.columns if c not in meta])
    p = d[[c for c in d.columns if c not in meta]].to_numpy(float)
    p = p / p.sum(1, keepdims=True)
    return d[meta], grid, p


def subject_table(sub, ori, maps):
    g = DEC / "gabor" / f"sub-{sub}" / "func" / f"sub-{sub}_mask-BensonV1_{SPEC}_pars.tsv"
    if not g.exists():
        return None
    meta, grid, p = read_post(g)
    th = np.rad2deg(grid)
    z = (p * np.exp(2j * np.deg2rad(th))[None]).sum(1)
    out = meta[KEY].copy()
    out["orientation"] = np.round(np.rad2deg(meta["true_orientation_rad"]), 1)
    out["ori_hat"] = (np.rad2deg(np.angle(z)) / 2) % 180
    out["e_ori"] = wrap(out.ori_hat - out.orientation)
    for t in TARGETS:
        f = DEC / "value" / f"sub-{sub}" / "func" / f"sub-{sub}_mask-{t}_{SPEC}_pars.tsv"
        if not f.exists():
            continue
        m, vg, pv = read_post(f)
        m = m.assign(**{f"val_hat_{t}": pv @ vg, "value": m["true_value_chf"]})
        out = out.merge(m[KEY + ["value", f"val_hat_{t}"]].drop_duplicates(KEY), on=KEY,
                        how="left", suffixes=("", "_dup"))
        out = out.drop(columns=[c for c in out.columns if c.endswith("_dup")])
    if "value" not in out:
        return None
    # mapping per session: the one whose curve reproduces the shown values
    mp = {}
    for s, q in out.groupby("session"):
        err = {c: np.nanmean(np.abs(np.interp(q.orientation, ori, maps[c]) - q.value))
               for c in maps}
        mp[s] = min(err, key=err.get)
    out["mapping"] = out.session.map(mp)
    out["subject"] = sub
    return out


def predicted(theta, e, curve, ori):
    x = np.clip(theta + e, ori.min(), ori.max())
    return np.interp(x, ori, curve) - np.interp(theta, ori, curve)


def analyse(tr, ori, maps, max_err=None):
    rows = []
    other = {"cdf": "inverse_cdf", "inverse_cdf": "cdf"}
    for sub, d in tr.groupby("subject"):
        d = d.copy()
        cell = d.groupby(["session", "orientation"])
        d["e_ori_r"] = d.e_ori - cell.e_ori.transform("mean")
        if max_err is not None:
            d = d[d.e_ori_r.abs() <= max_err]
            cell = d.groupby(["session", "orientation"])
        th = d.orientation.to_numpy()
        e = d.e_ori_r.to_numpy()
        cur = np.array([predicted(t, x, maps[m], ori) for t, x, m in zip(th, e, d.mapping)])
        oth = np.array([predicted(t, x, maps[other[m]], ori)
                        for t, x, m in zip(th, e, d.mapping)])
        d["p_cur"], d["p_oth"] = cur, oth
        for c in ("p_cur", "p_oth"):
            d[c] = d[c] - d.groupby(["session", "orientation"])[c].transform("mean")
        for t in TARGETS:
            col = f"val_hat_{t}"
            if col not in d or d[col].isna().all():
                continue
            q = d.dropna(subset=[col])
            ev = q[col] - q.value
            ev = ev - ev.groupby([q.session, q.orientation]).transform("mean")
            X = np.column_stack([stats.zscore(q.p_cur), stats.zscore(q.p_oth)])
            y = stats.zscore(ev)
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            rows.append(dict(subject=sub, target=t, n=len(q), b_cur=b[0], b_oth=b[1],
                             r_cur=np.corrcoef(q.p_cur, ev)[0, 1],
                             r_oth=np.corrcoef(q.p_oth, ev)[0, 1],
                             r_pred=np.corrcoef(q.p_cur, q.p_oth)[0, 1],
                             r_ori=np.corrcoef(q.e_ori_r, ev)[0, 1]))
    return pd.DataFrame(rows)


def main(max_err):
    ori, maps = load_mappings()
    subs = sorted(p.name[4:] for p in (DEC / "gabor").glob("sub-*"))
    tabs = [t for s in subs if (t := subject_table(s, ori, maps)) is not None]
    tr = pd.concat(tabs, ignore_index=True)
    tr.to_csv(REPO / "notes/data/decoded_error_coupling_trials.tsv", sep="\t", index=False)
    res = analyse(tr, ori, maps, max_err)
    res.to_csv(REPO / "notes/data/decoded_error_coupling_subjects.tsv", sep="\t", index=False)
    print(f"n subjects = {tr.subject.nunique()}, trials = {len(tr)}, "
          f"V1 decoding |error| median {tr.e_ori.abs().median():.1f} deg")
    for t, g in res.groupby("target", sort=False):
        d = g.b_cur - g.b_oth
        print(f"{t:7s} n={len(g)}  current {g.b_cur.mean():+.3f} (p={stats.ttest_1samp(g.b_cur, 0).pvalue:.3f})"
              f"  other {g.b_oth.mean():+.3f} (p={stats.ttest_1samp(g.b_oth, 0).pvalue:.3f})"
              f"  cur-oth {d.mean():+.3f} (p={stats.ttest_1samp(d, 0).pvalue:.3f}, "
              f"wilcoxon {stats.wilcoxon(d).pvalue:.3f})"
              f"  | r(e_ori, e_val) {g.r_ori.mean():+.3f}  r(pred_cur, pred_oth) {g.r_pred.mean():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-err", type=float, default=None,
                    help="Drop trials whose V1 orientation error exceeds this (deg)")
    main(ap.parse_args().max_err)
