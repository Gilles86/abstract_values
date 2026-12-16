"""Mapping score for the IPS targets next to control target ROIs (hV4, LO, TO, V3a/b).

Anatomical control for the V1 -> IPS mapping-specific coupling: the same primary spec
(inverted von Mises V1 channels, 24 basis functions, kappa 16, lag 0), with the target
voxels taken from visual areas that are not expected to carry the orientation -> value
mapping. Score per participant = observed - mean(label-shuffled), npc_from_v1 direction
(individual_differences.scores).

Run on the cluster (reads the per-subject score files):
    python -m abstract_values.connective_fields.collect_control_targets
    -> notes/data/cf_control_targets.tsv (one row per target x participant)
"""
import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

from abstract_values.connective_fields import individual_differences as idf

REPO = Path(__file__).resolve().parents[2]
TARGETS = ["IPS0", "IPS12", "IPS345", "hV4", "LO", "TO", "V3ab"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids-folder", default="/shares/zne.uzh/gdehol/ds-abstractvalue")
    idf.CF = Path(ap.parse_args().bids_folder) / "derivatives" / "connective_fields"
    rows = []
    for t in TARGETS:
        s = idf.scores(f"coupling_iem-k24-kappa16_target-{t}")
        rows.append(s.rename("score").reset_index().assign(target=t))
    d = pd.concat(rows, ignore_index=True)[["target", "subject", "score"]]
    out = REPO / "notes/data/cf_control_targets.tsv"
    d.to_csv(out, sep="\t", index=False)
    for t, g in d.groupby("target", sort=False):
        r = stats.ttest_1samp(g.score, 0)
        print(f"{t:7s} n={len(g)}  mean={g.score.mean() * 1e3:+.2f}e-3  "
              f"t={r.statistic:.2f}  p={r.pvalue:.2g}")
    print("wrote", out)


if __name__ == "__main__":
    main()
