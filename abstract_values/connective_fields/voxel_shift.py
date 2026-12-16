#!/usr/bin/env python3
"""Does the SAME parietal voxel couple to different V1 orientation populations per mapping?

Same pipeline as peaks.py (inverted von Mises V1 channels, 24 basis / kappa 16, 5-deg grid;
voxel-specific CF = CF minus the session's ROI-mean CF), with each session split into odd and
even runs. Residuals are computed within each half, so the halves share no trials and no
nuisance fit.

Per target voxel i, with Delta_h = CF_cdf,h - CF_inverse_cdf,h the change in its V1 coupling
profile between the two mappings, estimated in half h:

  r_split    corr(Delta_odd, Delta_even) over V1 orientation. Model-free: > 0 only if the
             voxel's coupling profile changes between the sessions, and that change
             replicates in independent data. If the profile were the same under both
             mappings the two halves would hold independent noise, so E[r_split] = 0.
  s_odd/even corr(Delta_h, Delta_pred), Delta_pred = the change the voxel's own value tuning
             predicts when read through the two mappings.
  s_full     the same on whole sessions.

Then: does the voxel-level score replicate (corr over voxels of s_odd and s_even), and is
the replicable part of the change the predicted one (corr(Delta_odd, Delta_pred) is computed
on data that never set Delta_even, and vice versa)?

Also for the figure, from whole sessions: profiles aligned to theta* (the orientation worth
the voxel's preferred value) under this session's and the other session's mapping, and the
observed vs predicted difference map by preferred value.

Output: derivatives/connective_fields/voxel_shift[_lags-N]_target-<roi>/sub-<S>/
  sub-<S>_desc-voxels.tsv.gz, _desc-aligned.tsv, _desc-diffmap.tsv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from abstract_values.connective_fields.gates import (
    colcorr, connective_field, demean_runs, get_paradigm, grid_fit, load_mappings, load_roi,
    predicted_cf, residualise)
from abstract_values.connective_fields.test_coupling import (
    IEM_GRID, fit_vonmises_weights, iem_channels)
from abstract_values.utils.data import Subject, BIDS_FOLDER

MIN_SHIFT = 15.
VALUE_BINS = np.arange(2, 44, 4.)


def wrap(d):
    return (d + 90) % 180 - 90


def spec_cf(y_v1, y_t, p, w, kappa, lags):
    cf = connective_field(residualise(y_t, p, lags),
                          iem_channels(residualise(y_v1, p, lags), w, kappa=kappa))
    return cf - cf.mean(1, keepdims=True)          # remove the ROI-wide profile


def main(subject, bids_folder=BIDS_FOLDER, target_roi='IPS0+IPS12+IPS345', lags=1,
         n_basis=24, kappa=16., selection='null'):
    bids_folder = Path(bids_folder)
    sub = Subject(subject, bids_folder=bids_folder)
    sessions = sorted(sub.get_sessions())
    par = get_paradigm(sub, sessions)
    betas = sub.get_single_trial_estimates(sessions, desc='gabor')
    y_t, sel = load_roi(sub, betas, target_roi, 'aprf.cv', bids_folder, False,
                        selection=selection)
    y_v1, _ = load_roi(sub, betas, 'BensonV1ecc075-375', 'vonmises.cv', bids_folder, False)
    y_t = y_t[:, sel]

    mode, fwhm, fit_r = grid_fit(demean_runs(y_t, par), par['value'].to_numpy(), 'value')
    w = fit_vonmises_weights(y_v1, par, n_basis, kappa)
    ori, maps = load_mappings()
    pred = {c: predicted_cf(mode, fwhm, IEM_GRID, ori, maps[c]) for c in maps}
    d_pred = pred['cdf'] - pred['inverse_cdf']
    theta = {c: np.interp(mode, maps[c], ori) for c in maps}

    cf = {}
    for s in sessions:
        ses = (par['session'] == s).to_numpy()
        p = par[ses].reset_index(drop=True)
        cond = p['condition'].iloc[0]
        cf[cond, 'full'] = spec_cf(y_v1[ses], y_t[ses], p, w, kappa, lags)
        runs = np.sort(p['run'].unique())
        for h, rr in (('odd', runs[0::2]), ('even', runs[1::2])):
            m = p['run'].isin(rr).to_numpy()
            cf[cond, h] = spec_cf(y_v1[ses][m], y_t[ses][m], p[m].reset_index(drop=True), w,
                                  kappa, lags)

    delta = {h: cf['cdf', h] - cf['inverse_cdf', h] for h in ('odd', 'even', 'full')}
    vox = pd.DataFrame({
        'voxel': np.arange(len(mode)), 'mode': mode, 'fwhm': fwhm, 'fit_r': fit_r,
        'theta_shift': wrap(theta['cdf'] - theta['inverse_cdf']),
        'r_split': colcorr(delta['odd'], delta['even']),
        's_odd': colcorr(delta['odd'], d_pred), 's_even': colcorr(delta['even'], d_pred),
        's_full': colcorr(delta['full'], d_pred),
        # the classic score per voxel: match to the mapping in force minus the other one
        'score_full': 0.5 * (colcorr(cf['cdf', 'full'], pred['cdf'])
                             - colcorr(cf['cdf', 'full'], pred['inverse_cdf'])
                             + colcorr(cf['inverse_cdf', 'full'], pred['inverse_cdf'])
                             - colcorr(cf['inverse_cdf', 'full'], pred['cdf'])),
    })

    shifted = np.abs(vox.theta_shift.to_numpy()) >= MIN_SHIFT
    aligned = []
    for cond in maps:
        other = 'cdf' if cond == 'inverse_cdf' else 'inverse_cdf'
        c = cf[cond, 'full']
        for ref, th in (('current', theta[cond]), ('other', theta[other])):
            off = np.round(wrap(IEM_GRID[:, None] - th[None, :]) / 5.) * 5. + 0.
            off[off == 90] = -90
            df = pd.DataFrame({'offset': off[:, shifted].ravel(), 'cf': c[:, shifted].ravel()})
            for o, g in df.groupby('offset'):
                aligned.append({'session_mapping': cond, 'reference': ref, 'offset': o,
                                'cf': g.cf.mean(), 'n': len(g)})

    vbin = np.clip(np.digitize(mode, VALUE_BINS[1:-1]), 0, len(VALUE_BINS) - 2)
    diff = []
    for b in np.unique(vbin):
        m = vbin == b
        for k, th in enumerate(IEM_GRID):
            diff.append({'value_bin': VALUE_BINS[b] + 2., 'orientation': th,
                         'observed': delta['full'][k, m].mean(),
                         'predicted': d_pred[k, m].mean(), 'n': int(m.sum())})

    dst = (bids_folder / 'derivatives' / 'connective_fields'
           / (f'voxel_shift{"" if lags == 0 else f"_lags-{lags}"}'
              f'_target-{target_roi.replace("+", "")}') / f'sub-{subject}')
    dst.mkdir(parents=True, exist_ok=True)
    vox.assign(subject=subject).to_csv(dst / f'sub-{subject}_desc-voxels.tsv.gz', sep='\t',
                                       index=False)
    pd.DataFrame(aligned).assign(subject=subject, n_shifted=int(shifted.sum())).to_csv(
        dst / f'sub-{subject}_desc-aligned.tsv', sep='\t', index=False)
    pd.DataFrame(diff).assign(subject=subject).to_csv(dst / f'sub-{subject}_desc-diffmap.tsv',
                                                      sep='\t', index=False)
    print(f'{len(vox)} voxels: r_split {vox.r_split.mean():+.4f}, s_odd {vox.s_odd.mean():+.4f}, '
          f's_even {vox.s_even.mean():+.4f}, corr(s_odd, s_even) '
          f'{np.corrcoef(vox.s_odd, vox.s_even)[0, 1]:+.3f}; saved to {dst}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('subject')
    p.add_argument('--bids-folder', default=str(BIDS_FOLDER))
    p.add_argument('--target-roi', default='IPS0+IPS12+IPS345')
    p.add_argument('--lags', type=int, default=1)
    p.add_argument('--n-basis', type=int, default=24)
    p.add_argument('--kappa', type=float, default=16.)
    p.add_argument('--selection', default='null', choices=['null', 'all', 'top50', 'top25'])
    a = p.parse_args()
    main(a.subject, a.bids_folder, a.target_roi, a.lags, a.n_basis, a.kappa, a.selection)
