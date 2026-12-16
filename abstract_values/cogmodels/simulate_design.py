"""Design simulation: would folded mappings identify the perceptual/value noise split?

Draws ONE joint posterior sample of the per-participant parameters (perceptual noise,
value noise, 4-harmonic orientation prior) from the best fit to the real data, and simulates
the same participants with the same trial counts per (mapping, orientation) under:

    current   the real mappings (cdf = Misaligned, inverse_cdf = Aligned)
    folded    fold45 and fold0 (design_mappings.py) in place of cdf and inverse_cdf

Both datasets use the same truth and the same generating model (two efficient stages,
orientation category boundary at the cardinals, 4-harmonic prior, fixed 1% lapse), so their
refits differ only in the design. Refit each with fit_efficient_coding.sh (MODEL=sequential
TRUNC=1 FOURIER=4 PARAM=total-share) and compare recovery with recovery_design.py.

    --n-copies K   repeat the cohort K times (new noise, same parameters) to ask how the
                   group-level precision scales with the number of participants.

    PYTHONPATH=. python -m abstract_values.cogmodels.simulate_design \\
        --trace <categorical_fourier4 trace> --paradigm-tsv notes/data/efficient_coding_paradigm_n36.tsv \\
        --out-dir <dir>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd

import abstract_values.cogmodels.design_mappings  # noqa: F401
from abstract_values.cogmodels.fit_efficient_coding import make_model
from abstract_values.cogmodels.ppc_efficient_coding import (load_paradigm,
                                                           posterior_subject_draws,
                                                           subset_paradigm_to_trace)

GRID = 161
FOLD = {"cdf": "fold45", "inverse_cdf": "fold0"}
PARAMS = ["kappa_r", "sigma_rep"] + [f"prior_{c}{k}" for k in range(1, 5) for c in "ab"]


def simulate(par, truth, seed):
    from bauer.efficient_coding import orientation_to_value_np
    par = par.copy()
    par["value"] = orientation_to_value_np(par.orientation.to_numpy(float),
                                           par.mapping.astype(str).to_numpy())
    model = make_model(par, "sequential", GRID, perceptual_prior="long_term",
                       cardinal_truncation=True, prior_fourier_order=4, value_kernel="cell",
                       lapse_rate=0.01)
    np.random.seed(seed)
    sim = model.simulate(par, truth, n_samples=1).reset_index()
    sim = sim.drop(columns=["response"]).rename(columns={"simulated_response": "response"})
    return sim[["subject", "orientation", "response", "mapping", "value"]]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trace", required=True)
    p.add_argument("--paradigm-tsv", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--n-copies", type=int, default=1)
    a = p.parse_args()

    idata = az.from_netcdf(a.trace)
    par = subset_paradigm_to_trace(load_paradigm(a.paradigm_tsv), idata)
    subjects = list(par.index.get_level_values("subject").unique())
    truth = next(posterior_subject_draws(idata, subjects, PARAMS, 1, seed=a.seed))

    # K copies of the cohort: subject ids s, 1000 + s, 2000 + s, ...
    pars, truths = [], []
    for k in range(a.n_copies):
        q = par.reset_index()
        q["subject"] = q.subject.astype(int) + 1000 * k
        pars.append(q.set_index(["subject", "trial"]))
        t = truth.copy()
        t.index = t.index.astype(int) + 1000 * k
        truths.append(t)
    par, truth = pd.concat(pars), pd.concat(truths)
    truth.index.name = "subject"

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"n{len(truth)}"
    truth.reset_index().to_csv(out / f"design_truth_{tag}.tsv", sep="\t", index=False)
    for design in ("current", "folded"):
        q = par.copy()
        if design == "folded":
            q["mapping"] = q.mapping.astype(str).map(FOLD)
        sim = simulate(q, truth, a.seed)
        f = out / f"design_{design}_{tag}.tsv"
        sim.to_csv(f, sep="\t", index=False)
        g = sim.assign(err=sim.response - sim.value).groupby("mapping")
        print(f"{design}: {len(sim)} trials, {sim.subject.nunique()} participants -> {f}")
        print(g.err.agg(["mean", "std"]).round(2).to_string())
    print(truth.describe().T[["min", "50%", "max"]].round(3))


if __name__ == "__main__":
    main()
