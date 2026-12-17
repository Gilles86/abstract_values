"""Fit the Bedi et al. (2026) efficient-coding models to the abstract-values study.

The three architectures from the paper, all implemented in ``bauer``:

    perception  EfficientPerceptionModel        efficient coding + Bayesian
                                                decoding in ORIENTATION space
                                                only; valuation is the veridical
                                                v = G(theta_hat).  1 parameter:
                                                kappa_r.
    valuation   EfficientValuationModel         perception veridical; efficient
                                                coding + decoding in VALUE space.
                                                1 parameter: sigma_rep.
    sequential  SequentialEfficientCodingModel  both stages, perceptual
                                                uncertainty marginalised into
                                                the value stage.  2 parameters:
                                                kappa_r, sigma_rep.

bauer's mapping tables are the same 25-point orientation->CHF lookups this study
presented (our 23 trained orientations are that table minus the 0 deg and 180 deg
endpoints), so the paradigm needs no rescaling -- just orientation, response,
mapping per trial.

Fits hierarchically across subjects so the per-subject parameters are shrunk
sensibly, then writes the per-subject posterior means to a TSV for correlating
against the neural measures.

Usage (cluster):
    python -m abstract_values.cogmodels.fit_efficient_coding --model sequential \
        --subjects 03 ... 28 --out-dir derivatives/cogmodels
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("perception", "valuation", "sequential", "categorical")


def write_paradigm_tsv(path, subjects=None):
    """Dump the trial table the fit needs.  Run this in an env that has the
    abstract_values stack; the fit itself then only needs bauer + pymc."""
    from abstract_values.behavior.data import get_all_behavioral_data

    df = get_all_behavioral_data()
    df = df[df["event_type"] == "feedback"].copy()
    df["response"] = pd.to_numeric(df["response"], errors="coerce")
    df = df.reset_index()
    if subjects is not None:
        df = df[df["subject"].isin({int(s) for s in subjects})]
    df = df.dropna(subset=["response", "orientation"])
    cols = ["subject", "orientation", "response", "mapping", "value"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(path, sep="\t", index=False)
    print(f"Wrote {path}  ({df['subject'].nunique()} subjects, {len(df)} trials)")
    return df[cols]


def get_paradigm(subjects=None, paradigm_tsv=None, condition=None):
    """Trial-level paradigm: orientation (deg), response (CHF), mapping."""
    if paradigm_tsv is not None:
        df = pd.read_csv(paradigm_tsv, sep="\t")
    else:
        from abstract_values.behavior.data import get_all_behavioral_data
        df = get_all_behavioral_data()
        df = df[df["event_type"] == "feedback"].copy()
        df["response"] = pd.to_numeric(df["response"], errors="coerce")
        df = df.reset_index()
    if subjects is not None:
        df = df[df["subject"].isin({int(s) for s in subjects})]
    if condition is not None:
        df = df[df["mapping"] == condition]
        if df.empty:
            raise SystemExit(f"No trials for mapping={condition!r}")
    df = df.dropna(subset=["response", "orientation"])

    p = df[["subject", "orientation", "response", "mapping"]].copy()
    p = p.set_index(["subject", p.groupby("subject").cumcount()])
    p.index.names = ["subject", "trial"]

    print(f"{p.index.get_level_values('subject').nunique()} subjects, {len(p)} trials")
    for m, n in p["mapping"].value_counts().items():
        print(f"  {m}: {n} trials")
    return p


def make_model(paradigm, model_name, grid_resolution, lapse_rate=0.01,
               perceptual_prior="long_term", fit_prior_weight=False,
               no_seam_crossing=False, prior_fourier_order=0,
               cardinal_truncation=False, fit_motor_noise=False,
               param="kappa-sigma", value_kernel="cell", cardinal_peak_width=0.0,
               fit_mapping_shrinkage=False, fit_mapping_offsets=False, fit_lapse=False,
               offset_group_mean=False, perceptual_tail=False, motor_tail=False,
               value_tail=False, noise_per_mapping=None, shrinkage_per_mapping=False,
               value_prior_uniform=False):
    if (shrinkage_per_mapping or value_prior_uniform) and model_name not in (
            "sequential", "categorical"):
        raise ValueError("--shrinkage-per-mapping / --value-prior-uniform need a two-stage "
                         f"model, not {model_name}")
    # Only bauer-vmix (BAUER=~/git/bauer-vmix in the job script) knows these two keywords;
    # pass them only when on, so the other fits run on the standard bauer unchanged.
    extra = {**({"mapping_shrinkage_per_mapping": True} if shrinkage_per_mapping else {}),
             **({"value_prior_uniform": True} if value_prior_uniform else {})}
    if noise_per_mapping and model_name not in ("sequential", "categorical"):
        raise ValueError(f"--noise-per-mapping needs a two-stage model, not {model_name}")
    if value_tail and model_name not in ("sequential", "categorical"):
        raise ValueError(f"--value-tail needs a two-stage model, not {model_name}")
    if param != "kappa-sigma" and model_name not in ("sequential", "categorical"):
        raise ValueError(f"--param {param} needs a two-stage model, not {model_name}")
    import abstract_values.cogmodels.design_mappings  # noqa: F401  registers fold45/fold0
    if model_name == "perception":
        from bauer.efficient_coding import EfficientPerceptionModel
        return EfficientPerceptionModel(paradigm, grid_resolution=grid_resolution,
                                        perceptual_prior=perceptual_prior,
                                        lapse_rate=lapse_rate,
                                        fit_prior_weight=fit_prior_weight,
                                        prior_fourier_order=prior_fourier_order,
                                        no_seam_crossing=no_seam_crossing,
                                        cardinal_truncation=cardinal_truncation,
                                        fit_motor_noise=fit_motor_noise,
                                        cardinal_peak_width=cardinal_peak_width,
                                        fit_mapping_shrinkage=fit_mapping_shrinkage,
                                        fit_mapping_offsets=fit_mapping_offsets,
                                        fit_lapse=fit_lapse,
                                        offset_group_mean=offset_group_mean,
                                        perceptual_tail=perceptual_tail,
                                        motor_tail=motor_tail)
    if model_name == "valuation":
        from bauer.efficient_coding import EfficientValuationModel
        return EfficientValuationModel(paradigm, grid_resolution=grid_resolution,
                                       lapse_rate=lapse_rate,
                                       value_kernel=value_kernel)
    if model_name in ("sequential", "categorical"):
        if model_name == "sequential":
            from bauer.efficient_coding import SequentialEfficientCodingModel as cls
        else:
            # Paper Fig. 6: hard three-category gate around the 90 deg cardinal.
            from bauer.efficient_coding import CategoricalSequentialModel as cls
        if param in ("total-share", "total-share-mix"):
            from abstract_values.cogmodels.reparam import with_total_share
            cls = with_total_share(cls, mixture=param == "total-share-mix")
        if noise_per_mapping:
            from abstract_values.cogmodels.noise_per_mapping import with_noise_per_mapping
            cls = with_noise_per_mapping(cls, noise_per_mapping)
        return cls(paradigm, grid_resolution=grid_resolution,
                   perceptual_prior=perceptual_prior,
                   lapse_rate=lapse_rate,
                   fit_prior_weight=fit_prior_weight,
                   prior_fourier_order=prior_fourier_order,
                   no_seam_crossing=no_seam_crossing,
                   cardinal_truncation=cardinal_truncation,
                   fit_motor_noise=fit_motor_noise,
                   value_kernel=value_kernel,
                   cardinal_peak_width=cardinal_peak_width,
                   fit_mapping_shrinkage=fit_mapping_shrinkage,
                   fit_mapping_offsets=fit_mapping_offsets,
                   fit_lapse=fit_lapse, offset_group_mean=offset_group_mean,
                   perceptual_tail=perceptual_tail, motor_tail=motor_tail,
                   value_tail=value_tail, **extra)
    raise ValueError(f"Unknown model: {model_name}")


def subject_parameters(idata, paradigm, model_name):
    """Per-subject posterior means of the model's free parameters."""
    import arviz as az

    subs = list(paradigm.index.get_level_values("subject").unique())
    post = idata.posterior
    rows = {}
    fourier = [f"prior_{c}{k}" for k in range(1, 9) for c in "ab"]
    for par in ("kappa_r", "sigma_rep", "total_noise", "perceptual_share",
                "share_high_prob",
                "sigma_motor", "prior_weight", "cardinal_peak", "mapping_shrinkage",
                "mapping_shrinkage_cdf", "mapping_shrinkage_inverse_cdf", "value_uniform",
                "lapse", "perceptual_tail", "motor_tail", "value_tail",
                "perceptual_log_ratio", "value_log_ratio", *fourier):
        cands = [v for v in post.data_vars if v == par or v.startswith(f"{par}_subject")]
        if not cands:
            continue
        v = post[cands[0]]
        arr = np.atleast_1d(v.mean(dim=("chain", "draw")).values).ravel()
        if arr.size == 1 and len(subs) == 1:
            rows[par] = pd.Series(arr, index=subs)
        elif arr.size == len(subs):
            rows[par] = pd.Series(arr, index=subs)
        else:
            print(f"  ! {cands[0]} has {arr.size} values for {len(subs)} subjects, skipping")
    out = pd.DataFrame(rows)
    out.index.name = "subject"
    out["model"] = model_name
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="sequential", choices=MODELS,
                   help="'categorical' is 'sequential' plus the paper's "
                        "cardinal category gate (no extra free parameters).")
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--condition", default=None, choices=["cdf", "inverse_cdf"],
                   help="Fit one mapping only. Bedi et al. is between-subject, "
                        "but this study is within-subject and their Table 4 shows "
                        "kappa_r/sigma_rep differ several-fold by condition, so a "
                        "single pooled value per subject describes neither session.")
    p.add_argument("--grid-resolution", type=int, default=101,
                   help="Paper uses 101 points over [2, 42] CHF. Below ~101 the\n                        likelihood is flat in kappa_r above ~20 and sigma_rep is\n                        biased low by 10-35%.")
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--tune", type=int, default=1000)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--target-accept", type=float, default=0.9)
    p.add_argument("--nuts-sampler", default="numpyro",
                   choices=["pymc", "numpyro", "nutpie"])
    p.add_argument("--chain-method", default="sequential",
                   choices=["sequential", "parallel", "vectorized"],
                   help="numpyro only. 'parallel'/'vectorized' hold every chain's "
                        "intermediates at once, multiplying peak memory by "
                        "--chains; the sequential model needs more than 192 GB "
                        "that way at grid 101.")
    p.add_argument("--paradigm-tsv", default=None,
                   help="Read the trial table from here instead of importing "
                        "the abstract_values stack (see --write-paradigm).")
    p.add_argument("--write-paradigm", default=None,
                   help="Only dump the trial table to this path and exit.")
    p.add_argument("--perceptual-prior", default="long_term",
                   choices=["long_term", "uniform"],
                   help="Orientation prior used for encoding/decoding. "
                        "'long_term' is the fixed 2-|sin| cardinal prior; "
                        "'uniform' is the short-term prior this experiment "
                        "actually imposed (orientations were sampled "
                        "uniformly). The paper fits both and finds uniform "
                        "better for the perception-only architecture.")
    p.add_argument("--fit-prior-weight", action="store_true",
                   help="Fit the peakedness of the orientation prior, "
                        "p(phi) ~ 1 - w|sin phi|. Nests uniform (w=0) and the "
                        "paper's long-term prior (w=0.5).")
    p.add_argument("--prior-fourier-order", type=int, default=0,
                   help="Fit the orientation prior as a circular Fourier "
                        "series, p(phi) ~ exp(sum_k a_k cos k phi + b_k sin k phi), "
                        "with K harmonics. k=1 is the horizontal-vs-vertical "
                        "asymmetry, k=2 the cardinal-vs-oblique term that "
                        "reproduces the paper's prior at a_2 ~ 0.31, k>=3 "
                        "refines further. Coefficients carry a 0.6/k shrinkage "
                        "prior, so higher harmonics must earn their amplitude. "
                        "Mutually exclusive with --fit-prior-weight.")
    p.add_argument("--cardinal-truncation", action="store_true",
                   help="Truncate orientation perception at the cardinals: the "
                        "percept, and the estimate summarising it, stay inside "
                        "the category the stimulus falls in (below 90, at 90, "
                        "above 90), bounded by 0/90/180 deg. Closes the 0/180 "
                        "boundary as a side effect. Complements --model "
                        "categorical, which gates the final VALUE distribution.")
    p.add_argument("--no-seam-crossing", action="store_true",
                   help="Forbid perceptual confusion across the 0/180 deg seam, "
                        "where G jumps from 42 CHF back to 2 CHF.")
    p.add_argument("--lapse-rate", type=float, default=0.01,
                   help="Probability of a uniformly random bid. Without it a "
                        "single far-off response can dominate the likelihood. "
                        "The paper fixes 0.01 for its primary comparisons.")
    p.add_argument("--fit-motor-noise", action="store_true",
                   help="Fit per-subject motor (response-execution) noise as a "
                        "Gaussian convolution on the response axis. Identified "
                        "by the 90 deg cardinal, where the category gate "
                        "switches the other noise sources off: 67% of bids "
                        "there land exactly on 22 CHF and none is more than "
                        "5 CHF away, i.e. local jitter rather than the uniform "
                        "lapse the model would otherwise blame. Pair it with a "
                        "lower --lapse-rate; at 0.01 the lapse alone already "
                        "over-predicts the spread at the cardinal.")
    p.add_argument("--group-sd-dist", default="halfnormal",
                   choices=["halfnormal", "halfcauchy"],
                   help="Prior on the group-level SDs. halfcauchy is bauer's "
                        "historical default and has an infinite-variance tail "
                        "that lets a weakly-identified subject parameter (here: "
                        "kappa_r) wander past the grid's resolution ceiling. "
                        "halfnormal regularises that, at the cost of mild "
                        "over-shrinkage. Always recorded in the output tag.")
    p.add_argument("--find-init", default=None,
                   choices=["mapjitter", "priorjitter"],
                   help="bauer's starting-point finder: dispersed per-chain "
                        "initvals around a MAP ('mapjitter') or prior "
                        "('priorjitter') centre, instead of the backend's "
                        "generic jitter. DDM/RDM models default to mapjitter; "
                        "these grid models never have. Recorded in the tag.")
    p.add_argument("--no-hierarchical", action="store_true",
                   help="Fit subjects independently. Required for a single "
                        "subject: with one subject the group SD is unidentified "
                        "and its HalfCauchy tail lets kappa_r run away.")
    p.add_argument("--param", default="kappa-sigma",
                   choices=["kappa-sigma", "total-share", "total-share-mix"],
                   help="Coordinates the two-stage models are sampled in. "
                        "'total-share' samples total bid noise (CHF) and the "
                        "perceptual share of it, with kappa_r / sigma_rep as "
                        "Deterministics -- removes their ridge (see "
                        "cogmodels/reparam.py). 'total-share-mix' gives the "
                        "share a two-component population (value-noise vs "
                        "perceptual-dominated subjects). Default keeps old "
                        "results reproducible.")
    p.add_argument("--value-kernel", default="cell", choices=["cell", "point"],
                   help="Value-noise kernel on the grid: 'cell' integrates the "
                        "Gaussian over each grid cell (erf); 'point' is the "
                        "pre-2026-10-15 point evaluation, which underflows once "
                        "sigma_rep < grid step and froze chains. Fits made with "
                        "'cell' get '_erf' in the tag; older tags are 'point'.")
    p.add_argument("--cardinal-peak", type=float, default=0.0,
                   help="Mix narrow peaks at 0/90 deg (this SD, orientation "
                        "degrees) into the perceptual prior with a free "
                        "per-subject weight; combines with --fit-prior-weight or "
                        "--prior-fourier-order. Needs a grid that resolves it "
                        "(step 180/N deg well below the width). Tag '_peak<w>'.")
    p.add_argument("--fit-mapping-shrinkage", action="store_true",
                   help="Free per-subject lambda: the internal mapping is "
                        "(1 - lambda) G + lambda * (the straight line from 2 CHF at 0 deg "
                        "to 42 CHF at 180 deg). Bias toward the line without extra noise. "
                        "Tag '_shrink'.")
    p.add_argument("--shrinkage-per-mapping", action="store_true",
                   help="With --fit-mapping-shrinkage: one lambda per mapping "
                        "(mapping_shrinkage_cdf / _inverse_cdf). Needs bauer-vmix. "
                        "Tag '_shrinkpm'.")
    p.add_argument("--value-prior-uniform", action="store_true",
                   help="Partial adaptation of the value code: free per-subject weight "
                        "w (value_uniform) on a uniform 2-42 CHF value prior, 1 - w on "
                        "the session's value distribution. Needs bauer-vmix. Tag '_vunif'.")
    p.add_argument("--noise-per-mapping", choices=["perceptual", "value"], default=None,
                   help="Swap test: one noise free per mapping (log SD ratio Aligned / "
                        "Misaligned per participant, hierarchical); see "
                        "cogmodels/noise_per_mapping.py. Tag '_pnoisemap' / '_vnoisemap'.")
    p.add_argument("--fit-mapping-offsets", action="store_true",
                   help="Free offset (CHF) per subject x mapping x stimulus orientation on "
                        "the internal mapping -- a learned look-up table with persistent "
                        "errors; non-centred, tau ~ HalfNormal(0.5). Tag '_offsets'.")
    p.add_argument("--offset-basis", default="cell", choices=["cell", "spline"],
                   help="With --fit-mapping-offsets: one offset per stimulus ('cell') or "
                        "a smooth cubic B-spline over orientation, knots every 22.5 deg "
                        "('spline', 11 coefficients per subject x mapping; tag "
                        "'_splineoffsets').")
    p.add_argument("--offset-group-mean", action="store_true",
                   help="With --fit-mapping-offsets: free population-mean offset curve per "
                        "mapping, subjects deviate around it (makes --fit-mapping-shrinkage "
                        "redundant). Tag '_offsetmean'.")
    p.add_argument("--fit-lapse", action="store_true",
                   help="Free per-subject lapse rate (replaces the fixed --lapse-rate). "
                        "Tag '_freelapse'.")
    p.add_argument("--perceptual-tail", action="store_true",
                   help="Heavy-tailed perceptual noise (per-subject tail weight; the "
                        "von Mises is the limit tail -> 0). Tag '_ptail'.")
    p.add_argument("--motor-tail", action="store_true",
                   help="With --fit-motor-noise: heavy-tailed (Student-t-like) motor "
                        "noise. Tag '_mtail'.")
    p.add_argument("--value-tail", action="store_true",
                   help="Two-stage models: heavy-tailed (variable-precision) noise on the "
                        "value representation (per-subject tail weight; Gaussian is the "
                        "limit tail -> 0). Tag '_vtail'.")
    p.add_argument("--covariates", default=None,
                   help="--param total-share only: TSV of z-scored subject-level "
                        "covariates (index 'subject'), regressed into the logit share "
                        "and the softplus^-1 total noise (cogmodels/reparam.py). "
                        "Tag '_cov-<cols>'.")
    p.add_argument("--covariate-cols", nargs="+", default=["v1_ori", "ips_val", "fd"])
    p.add_argument("--out-dir", default="derivatives/cogmodels")
    a = p.parse_args()

    if a.write_paradigm:
        write_paradigm_tsv(a.write_paradigm, a.subjects)
        return

    # NOTE: do NOT ask the sampler for log_likelihood. bauer attaches the
    # likelihood with pm.Potential, so model.observed_RVs is empty and pymc's
    # JAX path dies in _get_log_likelihood with "'NoneType' object is not
    # iterable" -- after sampling, so the whole fit is lost. Pointwise
    # log-likelihood for LOO is computed separately (see loo_efficient_coding).
    import arviz as az

    paradigm = get_paradigm(a.subjects, paradigm_tsv=a.paradigm_tsv,
                            condition=a.condition)
    model = make_model(paradigm, a.model, a.grid_resolution,
                       lapse_rate=a.lapse_rate,
                       perceptual_prior=a.perceptual_prior,
                       fit_prior_weight=a.fit_prior_weight,
                       prior_fourier_order=a.prior_fourier_order,
                       no_seam_crossing=a.no_seam_crossing,
                       cardinal_truncation=a.cardinal_truncation,
                       fit_motor_noise=a.fit_motor_noise,
                       param=a.param, value_kernel=a.value_kernel,
                       cardinal_peak_width=a.cardinal_peak,
                       fit_mapping_shrinkage=a.fit_mapping_shrinkage,
                       fit_mapping_offsets=(a.offset_basis if a.fit_mapping_offsets
                                            else False),
                       fit_lapse=a.fit_lapse, offset_group_mean=a.offset_group_mean,
                       perceptual_tail=a.perceptual_tail, motor_tail=a.motor_tail,
                       value_tail=a.value_tail, noise_per_mapping=a.noise_per_mapping,
                       shrinkage_per_mapping=a.shrinkage_per_mapping,
                       value_prior_uniform=a.value_prior_uniform)

    model.group_sd_dist = a.group_sd_dist
    if a.covariates:
        if not a.param.startswith("total-share"):
            raise SystemExit("--covariates needs --param total-share")
        cov = pd.read_csv(a.covariates, sep="\t", index_col="subject")[a.covariate_cols]
        model.covariates = cov
        print(f"Covariates on perceptual_share and total_noise: {a.covariate_cols} "
              f"({len(cov)} subjects in {a.covariates})")
    print(f"\nBuilding {a.model} model (grid={a.grid_resolution}, "
          f"hierarchical={not a.no_hierarchical}, lapse={a.lapse_rate}, "
          f"group_sd={a.group_sd_dist})…")
    model.build_estimation_model(hierarchical=not a.no_hierarchical)

    print(f"Sampling: {a.chains} chains x {a.draws} draws (tune {a.tune}), "
          f"sampler={a.nuts_sampler}")
    sampler_kwargs = ({"chain_method": a.chain_method}
                      if a.nuts_sampler == "numpyro" else {})
    idata = model.sample(draws=a.draws, tune=a.tune, chains=a.chains,
                         target_accept=a.target_accept,
                         **({"find_init": a.find_init} if a.find_init else {}),
                         nuts_sampler=a.nuts_sampler,
                         nuts_sampler_kwargs=sampler_kwargs)

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.model}" + (f"_{a.condition}" if a.condition else "")
    if a.perceptual_prior != "long_term":
        tag += f"_prior-{a.perceptual_prior}"
    if a.fit_prior_weight:
        tag += "_freeprior"
    if a.prior_fourier_order:
        tag += f"_fourier{a.prior_fourier_order}"
    # The grid is part of the model, not just its accuracy (it sets the kappa_r
    # ceiling), so a grid sweep must not overwrite the reference fit.
    if a.grid_resolution != 101:
        tag += f"_grid{a.grid_resolution}"
    if a.no_seam_crossing:
        tag += "_noseam"
    if a.cardinal_truncation:
        tag += "_trunc"
    tag += "_hn" if a.group_sd_dist == "halfnormal" else "_hc"
    if a.find_init:
        tag += f"_{a.find_init}"
    if a.fit_motor_noise:
        tag += "_motor"
    if a.lapse_rate != 0.01:
        tag += f"_lapse{a.lapse_rate:g}"
    if a.param != "kappa-sigma":
        tag += f"_{a.param}"
    if a.value_kernel == "cell" and a.model != "perception":
        tag += "_erf"
    if a.cardinal_peak > 0:
        tag += f"_peak{a.cardinal_peak:g}"
    if a.fit_mapping_shrinkage:
        tag += "_shrinkpm" if a.shrinkage_per_mapping else "_shrink"
    if a.value_prior_uniform:
        tag += "_vunif"
    if a.fit_mapping_offsets:
        tag += "_offsets" if a.offset_basis == "cell" else "_splineoffsets"
        if a.offset_group_mean:
            tag += "_offsetmean"
    if a.fit_lapse:
        tag += "_freelapse"
    if a.perceptual_tail:
        tag += "_ptail"
    if a.motor_tail:
        tag += "_mtail"
    if a.value_tail:
        tag += "_vtail"
    if a.noise_per_mapping:
        tag += "_" + a.noise_per_mapping[0] + "noisemap"
    if a.covariates:
        tag += "_cov-" + "-".join(c.replace("_", "") for c in a.covariate_cols)
    nc = out / f"efficient_coding_{tag}_trace.nc"
    # Stamp the options that change the posterior, so a later rebuild of the
    # model reads them back instead of today's defaults.
    idata.posterior.attrs.update(
        model=a.model, param=a.param, grid_resolution=a.grid_resolution,
        lapse_rate=a.lapse_rate, perceptual_prior=a.perceptual_prior,
        cardinal_truncation=int(a.cardinal_truncation),
        fit_motor_noise=int(a.fit_motor_noise), group_sd_dist=a.group_sd_dist,
        fit_prior_weight=int(a.fit_prior_weight),
        fit_mapping_shrinkage=int(a.fit_mapping_shrinkage),
        fit_mapping_offsets=(a.offset_basis if a.fit_mapping_offsets else ""),
        fit_lapse=int(a.fit_lapse), offset_group_mean=int(a.offset_group_mean),
        perceptual_tail=int(a.perceptual_tail), motor_tail=int(a.motor_tail),
        value_tail=int(a.value_tail), noise_per_mapping=a.noise_per_mapping or "",
        shrinkage_per_mapping=int(a.shrinkage_per_mapping),
        value_prior_uniform=int(a.value_prior_uniform),
        covariates=(a.covariates or ""), covariate_cols=",".join(a.covariate_cols))
    idata.to_netcdf(str(nc))
    print(f"\nWrote {nc}")
    if a.covariates:
        print(az.summary(idata, var_names=["perceptual_share_beta", "total_noise_beta",
                                           "perceptual_share_sd", "total_noise_sd"],
                         hdi_prob=0.95).to_string())

    summ = az.summary(idata, var_names=["~.*_untransformed", "~.*_offset$", "~mapping_offset_z"],
                      filter_vars="regex")
    print(summ.head(30).to_string())
    bad = summ[summ["r_hat"] > 1.01]
    print(f"\n{len(bad)} parameters with r_hat > 1.01"
          + (f":\n{bad.head(10).to_string()}" if len(bad) else ""))

    pars = subject_parameters(idata, paradigm, a.model)
    pars["condition"] = a.condition or "both"
    pars["perceptual_prior"] = a.perceptual_prior
    pars["lapse_rate"] = a.lapse_rate
    tsv = out / f"efficient_coding_{tag}_subject_params.tsv"
    pars.to_csv(tsv, sep="\t")
    print(f"Wrote {tsv}\n{pars.to_string()}")


if __name__ == "__main__":
    main()
