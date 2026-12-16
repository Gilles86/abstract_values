#!/usr/bin/env python3
"""Collect voxel_shift.py outputs into small group tables (run where the derivatives are).

    python -m abstract_values.connective_fields.collect_voxel_shift [--bids-folder ...]
-> notes/data/cf_voxel_shift_subjects.tsv   one row per (target, subject): voxel means and
                                            the across-voxel replication of the score
   notes/data/cf_voxel_shift_aligned.tsv    aligned profiles, primary target
   notes/data/cf_voxel_shift_diffmap.tsv    observed vs predicted difference map, primary target
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from abstract_values.utils.data import BIDS_FOLDER

REPO = Path(__file__).resolve().parents[2]
TARGETS = ['IPS0IPS12IPS345', 'IPS0', 'IPS12', 'IPS345', 'hV4', 'LO']
PRIMARY = 'IPS0IPS12IPS345'


def main(bids_folder):
    root = Path(bids_folder) / 'derivatives' / 'connective_fields'
    rows, al, dm = [], [], []
    for t in TARGETS:
        for f in sorted((root / f'voxel_shift_lags-1_target-{t}').glob('sub-*/*_desc-voxels.tsv.gz')):
            v = pd.read_csv(f, sep='\t', dtype={'subject': str})
            far = v.theta_shift.abs() >= 15
            rows.append({
                'target': t, 'subject': v.subject.iloc[0], 'n_voxels': len(v),
                'r_split': v.r_split.mean(),
                'r_split_shifted': v.loc[far, 'r_split'].mean(),
                'r_split_unshifted': v.loc[~far, 'r_split'].mean(),
                's_odd': v.s_odd.mean(), 's_even': v.s_even.mean(), 's_full': v.s_full.mean(),
                'score_full': v.score_full.mean(),
                'score_replication': np.arctanh(np.corrcoef(v.s_odd, v.s_even)[0, 1]),
                'frac_both_positive': ((v.s_odd > 0) & (v.s_even > 0)).mean(),
                'frac_expected': (v.s_odd > 0).mean() * (v.s_even > 0).mean(),
            })
            if t == PRIMARY:
                al.append(pd.read_csv(f.with_name(f.name.replace('voxels.tsv.gz', 'aligned.tsv')),
                                      sep='\t', dtype={'subject': str}))
                dm.append(pd.read_csv(f.with_name(f.name.replace('voxels.tsv.gz', 'diffmap.tsv')),
                                      sep='\t', dtype={'subject': str}))
    out = REPO / 'notes' / 'data'
    pd.DataFrame(rows).to_csv(out / 'cf_voxel_shift_subjects.tsv', sep='\t', index=False)
    pd.concat(al).to_csv(out / 'cf_voxel_shift_aligned.tsv', sep='\t', index=False)
    pd.concat(dm).to_csv(out / 'cf_voxel_shift_diffmap.tsv', sep='\t', index=False)
    print(pd.DataFrame(rows).groupby('target').size())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bids-folder', default=str(BIDS_FOLDER))
    main(p.parse_args().bids_folder)
