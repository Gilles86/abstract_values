#!/usr/bin/env python3
"""Multivariate V1 -> target mapping per session, and how it transfers to the other session.

A PPI-like test that keeps all voxels. Per session: V1 trial-wise orientation-channel
responses (inverted von Mises encoding model, stimulus + neighbouring-trial responses
removed) predict the target region's residual patterns through a ridge regression
W_s (channels x target voxels). Learned on one session, W is then applied to the OTHER
session after warping its channel axis by lambda:

    phi_src(phi) = (1 - lambda) * phi + lambda * f_train^-1(f_test(phi))

lambda = 0 keeps the orientation axis (fixed wiring: a target voxel listens to the same V1
orientations in both sessions); lambda = 1 moves every weight to the orientation that carries
the same value under the test session's mapping (wiring follows the mapping). Same W, same
number of parameters; only the reading of the channel axis differs. Score: correlation of
predicted and observed residuals over test trials, averaged over target voxels. Within-session
leave-one-run-out prediction is the ceiling.

Output: derivatives/connective_fields/mvpd_warp_target-<roi>/sub-<S>_desc-warp.tsv

    python -m abstract_values.connective_fields.mvpd_warp 03 --target-roi IPS0+IPS12+IPS345
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from abstract_values.connective_fields.gates import (
    get_paradigm, load_mappings, load_roi, residualise)
from abstract_values.connective_fields.test_coupling import (
    IEM_GRID, fit_vonmises_weights, iem_channels)
from abstract_values.utils.data import Subject, BIDS_FOLDER

LAMBDAS = np.round(np.arange(-0.5, 1.51, 0.25), 2)
ALPHAS = [1., 10., 100., 1000., 10000.]


def zs(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-12)


def ridge(X, Y, alpha):
    return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ Y)


def colcorr_mean(a, b):
    a, b = zs(a), zs(b)
    return float(np.mean((a * b).mean(0)))


def warp_weights(W, ori, f_train, f_test, lam):
    """W (channels on IEM_GRID x voxels) read with the channel axis warped by lambda."""
    g = np.clip(IEM_GRID, ori.min(), ori.max())
    v = np.interp(g, ori, f_test)                   # value of each test-session channel
    src_full = np.interp(v, f_train, ori)           # train orientation with that value
    src = (1 - lam) * IEM_GRID + lam * src_full
    src = src % 180
    xp = np.r_[IEM_GRID, IEM_GRID[0] + 180]
    return np.stack([np.interp(src, xp, np.r_[W[:, j], W[0, j]]) for j in range(W.shape[1])], 1)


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
    w = fit_vonmises_weights(y_v1, par, n_basis, kappa)
    ori, maps = load_mappings()

    data = {}
    for s in sessions:
        ses = (par['session'] == s).to_numpy()
        p = par[ses].reset_index(drop=True)
        C = zs(iem_channels(residualise(y_v1[ses], p, lags), w, kappa=kappa))
        Y = zs(residualise(y_t[ses], p, lags))
        data[s] = dict(C=C, Y=Y, run=p['run'].to_numpy(), cond=p['condition'].iloc[0])

    rows = []
    # within-session leave-one-run-out: choose alpha, record the ceiling
    alpha = {}
    for s, d in data.items():
        best = None
        for a in ALPHAS:
            sc = []
            for r in np.unique(d['run']):
                tr, te = d['run'] != r, d['run'] == r
                W = ridge(d['C'][tr], d['Y'][tr], a)
                sc.append(colcorr_mean(d['C'][te] @ W, d['Y'][te]))
            m = float(np.mean(sc))
            if best is None or m > best[1]:
                best = (a, m)
        alpha[s] = best[0]
        rows.append(dict(train=d['cond'], test=d['cond'], kind='within', lam=np.nan,
                         alpha=best[0], score=best[1]))
    for s_tr, s_te in ((sessions[0], sessions[1]), (sessions[1], sessions[0])):
        A, B = data[s_tr], data[s_te]
        W = ridge(A['C'], A['Y'], alpha[s_tr])
        for lam in LAMBDAS:
            Wl = warp_weights(W, ori, maps[A['cond']], maps[B['cond']], lam)
            rows.append(dict(train=A['cond'], test=B['cond'], kind='cross', lam=lam,
                             alpha=alpha[s_tr], score=colcorr_mean(B['C'] @ Wl, B['Y'])))
    out = pd.DataFrame(rows).assign(subject=subject, n_target=y_t.shape[1],
                                    n_v1=y_v1.shape[1])
    dst = (bids_folder / 'derivatives' / 'connective_fields'
           / f'mvpd_warp_target-{target_roi.replace("+", "")}')
    dst.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst / f'sub-{subject}_desc-warp.tsv', sep='\t', index=False)
    cr = out[out.kind == 'cross'].groupby('lam').score.mean()
    print(out[out.kind == 'within'][['test', 'alpha', 'score']].to_string(index=False))
    print('cross-session score by lambda:\n' + cr.round(5).to_string())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('subject')
    p.add_argument('--bids-folder', default=str(BIDS_FOLDER))
    p.add_argument('--target-roi', default='IPS0+IPS12+IPS345')
    p.add_argument('--lags', type=int, default=1)
    p.add_argument('--selection', default='null', choices=['null', 'all', 'top50', 'top25'])
    a = p.parse_args()
    main(a.subject, a.bids_folder, a.target_roi, a.lags, selection=a.selection)
