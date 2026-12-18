"""Posterior predictive draws (per subject x mapping x orientation bias and bid SD) from one
efficient-coding trace, in the format of talks/2026-10_update_ruff_bedi/data/ppc_subject.tsv
(draw = -1 is the observed data).

    ~/mambaforge/envs/bauer/bin/python -m abstract_values.cogmodels.ppc_from_trace \
        --trace .../efficient_coding_categorical_grid161_trunc_hn_total-share_erf_trace.nc \
        --paradigm notes/data/efficient_coding_paradigm_n36.tsv --model categorical \
        --label "Categorical (n = 36)" --out notes/data/ppc_n36_categorical.tsv
"""
from __future__ import annotations

import argparse

import arviz as az
import pandas as pd

from abstract_values.cogmodels.fit_efficient_coding import make_model
from abstract_values.cogmodels.ppc_efficient_coding import (
    load_paradigm, run_ppc, subset_paradigm_to_trace)


def per_subject(df):
    d = df.assign(bias=df["response"] - df["value"])
    g = d.groupby(["subject", "mapping", "orientation"])
    return pd.DataFrame({"bias": g["bias"].mean(), "sd": g["response"].std()}).reset_index()


def main(a):
    idata = az.from_netcdf(a.trace)
    par = subset_paradigm_to_trace(load_paradigm(a.paradigm), idata)
    params = ["kappa_r", "sigma_rep"] + [f"prior_{c}{k}" for k in range(1, a.fourier + 1)
                                         for c in "ab"]
    model = make_model(par, a.model, a.grid, lapse_rate=0.01, perceptual_prior="long_term",
                       prior_fourier_order=a.fourier,
                       cardinal_truncation=a.model == "categorical", value_kernel="cell")
    out = [per_subject(par.reset_index()).assign(model=a.label, draw=-1)]
    for i, sim in enumerate(run_ppc(model, par, idata, params, a.n)):
        out.append(per_subject(sim).assign(model=a.label, draw=i))
    pd.concat(out).to_csv(a.out, sep="\t", index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--paradigm", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fourier", type=int, default=0)
    ap.add_argument("--grid", type=int, default=161)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
