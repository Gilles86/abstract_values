"""Does IPS's decoded value predict the bid beyond what early visual cortex carries?

For each participant, partial correlation of a region's trial-wise decode with the bid,
controlling for the true value and for the OTHER regions' decodes of the same stimulus:

  visual   V1, V2, V3 orientation decodes, pushed through the session's mapping into CHF
  IPS      IPS0, IPS1-2, IPS3-5 value decodes (CHF)

Each IPS region is tested against all three visual decodes. As a benchmark for "just another
noisy read-out of the same percept", each visual region is tested against the other two. If IPS
only re-reads the perceptual estimate, its increment should be no larger than that benchmark.

Low-rank cross-validated noise model, 50 voxels. Writes results/beyond_visual_by_subject.tsv
and results/beyond_visual.tsv.

    PYTHONPATH=. ~/mambaforge/envs/bauer/bin/python \
        analyses/followup_2026-10/lowrank_decoding/beyond_visual.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from abstract_values.behavior.data import get_all_behavioral_data

RES = Path(__file__).resolve().parent / "results"
VIS = {"BensonV1": "V1", "BensonV2": "V2", "BensonV3": "V3"}
IPS = {"IPS0": "IPS0", "IPS12": "IPS1–2", "IPS345": "IPS3–5"}


def partial_r(x, y, Z):
    Z = np.c_[np.ones(len(x)), Z]
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    tr = pd.read_csv(RES / "lowrank_trials.tsv.gz", sep="\t", dtype={"subject": str,
                                                                      "n_voxels": str})
    tr = tr[(tr.noise == "lowrankcv") & (tr.n_voxels == "50")]
    tr["subject_n"] = tr.subject.map(lambda s: int("".join(c for c in s if c.isdigit())))

    b = get_all_behavioral_data()
    b = b[b.event_type == "feedback"].reset_index()
    b["bid"] = pd.to_numeric(b.response, errors="coerce")
    b = b[["subject", "session", "run", "trial_nr", "mapping", "orientation", "value", "bid"]]
    # The session's mapping, from its own (orientation, value) pairs; 0 deg -> 2, 180 -> 42 CHF.
    G = {mp: g.groupby("orientation").value.first() for mp, g in b.groupby("mapping")}
    G = {mp: (np.r_[0.0, g.index.to_numpy(float), 180.0], np.r_[2.0, g.to_numpy(float), 42.0])
         for mp, g in G.items()}
    key = ["subject_n", "session", "run", "trial_nr"]
    b = b.rename(columns={"subject": "subject_n"})

    cols = {}
    for roi, lab in VIS.items():
        d = tr[(tr.quantity == "orientation") & (tr.roi == roi)][key + ["post_mean"]]
        cols[lab] = d.rename(columns={"post_mean": lab})
    for roi, lab in IPS.items():
        d = tr[(tr.quantity == "value") & (tr.roi == roi)][key + ["post_mean"]]
        cols[lab] = d.rename(columns={"post_mean": lab})
    m = b
    for d in cols.values():
        m = m.merge(d, on=key)
    for lab in VIS.values():                       # decoded orientation -> CHF, own mapping
        m[lab] = [float(np.interp(t % 180.0, *G[mp])) for t, mp in zip(m[lab], m.mapping)]
    m = m.dropna(subset=["bid"])

    vis, ips = list(VIS.values()), list(IPS.values())
    rows = []
    for s, h in m.groupby("subject_n"):
        y, v = h.bid.to_numpy(float), h.value.to_numpy(float)[:, None]
        for r in vis + ips:
            others = [o for o in vis if o != r]
            rows.append(dict(subject=s, region=r, n_trials=len(h),
                             alone=partial_r(h[r].to_numpy(float), y, v),
                             beyond_visual=partial_r(h[r].to_numpy(float), y,
                                                     np.c_[v, h[others].to_numpy(float)])))
    per = pd.DataFrame(rows)
    per.to_csv(RES / "beyond_visual_by_subject.tsv", sep="\t", index=False, float_format="%.5g")

    out = []
    for r, g in per.groupby("region", sort=False):
        for c in ("alone", "beyond_visual"):
            x = g[c].dropna()
            t, p = stats.ttest_1samp(x, 0)
            out.append(dict(region=r, test=c, n=len(x), mean_r=x.mean(),
                            sem=x.std(ddof=1) / np.sqrt(len(x)), t=t, p=p))
    # IPS increment vs the visual benchmark (mean of V2/V3 increments), paired per subject
    w = per.pivot(index="subject", columns="region", values="beyond_visual")
    bench = w[["V2", "V3"]].mean(1)
    for r in ips:
        d = (w[r] - bench).dropna()
        t, p = stats.ttest_1samp(d, 0)
        out.append(dict(region=r, test="beyond_visual minus V2/V3 benchmark", n=len(d),
                        mean_r=d.mean(), sem=d.std(ddof=1) / np.sqrt(len(d)), t=t, p=p))
    out = pd.DataFrame(out)
    out.to_csv(RES / "beyond_visual.tsv", sep="\t", index=False, float_format="%.4g")
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
