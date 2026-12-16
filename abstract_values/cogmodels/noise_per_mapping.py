"""Swap test: is the noise difference between mappings perceptual or valuational?

Every efficient-coding fit so far over-predicts bid SD under the Aligned mapping
at 45/135 deg (model ~3.5 CHF, data 2.4): the model carries one perceptual and
one value noise per participant across both mappings, so the steep part of the
Aligned mapping amplifies perceptual noise into bid noise that people do not
show. Two equally sized extensions free ONE of the two noises per mapping:

    perceptual   kappa_r differs between mappings, value noise shared
    value        sigma_rep differs between mappings, perceptual noise shared

Each adds one hierarchical per-participant parameter, the log ratio of the
noise SD under Aligned over Misaligned:

    d = log(SD_aligned / SD_misaligned),   SD_c = SD * exp(+-d / 2)

so the fitted base noise is the geometric mean of the two. LOO between the two
(and against the shared-noise model) says in which stage people adapt their
precision to the mapping. Same design as the number-vs-value swap test in
numerosity_transform (notes/hierarchical_fits.md, 2026-12-16).

Implementation: pseudo-subjects. The trial-distribution graph is computed for
S x C (participant, mapping) pseudo-subjects, each with its own noise, and each
trial gathers its own (participant, mapping) row. Everything else is the
participant's own parameter, copied to both rows. That doubles the cost of the
likelihood (each pseudo-subject still computes both mappings) but leaves the
bauer graph untouched.
"""
from __future__ import annotations

import numpy as np

STAGES = ("perceptual", "value")
# Prior on d: group mean ~ N(0, 0.5) -- a ratio of e^1 = 2.7 is 2 SD out -- and
# a half-normal(0.5) group SD.
LOG_RATIO_PRIOR = {"mu_intercept": 0.0, "sigma_intercept": 0.5,
                   "cauchy_sigma_intercept": 0.5, "transform": "identity"}
ALIGNED = "inverse_cdf"
NON_SUBJECT_INPUTS = ("orientation", "response", "subject_ix")


def ratio_name(stage):
    return f"{stage}_log_ratio"


class NoisePerMappingMixin:
    noise_stage = None          # 'perceptual' | 'value'
    _ps_active = False

    def get_free_parameters(self):
        pars = super().get_free_parameters()
        pars[ratio_name(self.noise_stage)] = LOG_RATIO_PRIOR
        return pars

    def _mapping_sign(self):
        """(C,) +1/2 for Aligned, -1/2 otherwise, in the graph's mapping order."""
        return np.array([0.5 if m == ALIGNED else -0.5 for m in self.value_on_ori_grid])

    def _n_subjects(self, model):
        n = super()._n_subjects(model)
        return n * len(self.value_on_ori_grid) if self._ps_active else n

    def get_model_inputs(self, parameters):
        import pymc as pm
        import pytensor.tensor as pt

        mi = super().get_model_inputs(parameters)
        mi[ratio_name(self.noise_stage)] = self.subjectwise(ratio_name(self.noise_stage))
        model = pm.Model.get_context()
        S = super()._n_subjects(model)
        C = len(self.value_on_ori_grid)
        ps_sub = np.repeat(np.arange(S), C)                # pseudo-subject -> participant
        ps_map = np.tile(np.arange(C), S)                  # pseudo-subject -> mapping
        sign = pt.as_tensor_variable(self._mapping_sign()[ps_map])
        d = mi.pop(ratio_name(self.noise_stage))[ps_sub]

        out = {k: (v if k in NON_SUBJECT_INPUTS else v[ps_sub]) for k, v in mi.items()}
        if self.noise_stage == "perceptual":
            # SD ~ kappa^-1/2, so SD * e^(s d) is kappa * e^(-2 s d). kappa_r arrives
            # saturated (k_sat tanh(raw / k_sat), reparam.py): undo that, shift, and
            # saturate once, so d = 0 reproduces the shared-noise model exactly.
            from bauer.efficient_coding import max_resolvable_kappa
            k_sat = 1.5 * max_resolvable_kappa(self.grid_resolution)
            frac = pt.clip(out["kappa_r"] / k_sat, 0.0, 1.0 - 1e-9)
            k = k_sat * pt.arctanh(frac) * pt.exp(-2.0 * sign * d)
            out["kappa_r"] = k_sat * pt.tanh(k / k_sat)
        else:
            out["sigma_rep"] = out["sigma_rep"] * pt.exp(sign * d)
        out["subject_ix"] = mi["subject_ix"] * C + model["mapping_ix"]
        return out

    def _compute_trial_distributions(self, model_inputs):
        self._ps_active = True
        try:
            return super()._compute_trial_distributions(model_inputs)
        finally:
            self._ps_active = False


def with_noise_per_mapping(model_cls, stage):
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, not {stage!r}")
    return type(f"{stage.capitalize()}NoisePerMapping{model_cls.__name__}",
                (NoisePerMappingMixin, model_cls), {"noise_stage": stage})
