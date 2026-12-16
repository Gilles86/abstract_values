"""Hypothetical orientation-to-value mappings for design simulations, registered in bauer.

Importing this module adds them to ``bauer.efficient_coding.MAPPING_VALUES`` (same 25-point
0-180 deg grid as the real mappings), so ``make_model`` and the fitting script accept them as
``mapping`` labels.

    fold45   22 + 20 sin(2 theta)   peak 42 CHF at 45 deg, trough 2 CHF at 135 deg;
                                    pairs theta with 90 - theta (same value)
    fold0    22 + 20 cos(2 theta)   peak 42 CHF at 0/180 deg, trough 2 CHF at 90 deg;
                                    pairs theta with 180 - theta

Both are folded (non-monotone) and circular, G(0) = G(180). Their value distributions are
identical (arcsine, dense at 2 and 42 CHF), but the orientations that share a value differ,
so a value code and an orientation code predict different neural similarity structure, and
value quantile is no longer a function of orientation rank. In fold0 the cardinals sit at
the extremes of G (slope 0, perceptual noise only pushes inward); in fold45 they sit on the
steepest parts.
"""
import numpy as np
from bauer import efficient_coding as ec

_theta = np.deg2rad(ec.MAPPING_ORIENTATIONS_DEG)
DESIGN_MAPPINGS = {
    "fold45": 22.0 + 20.0 * np.sin(2 * _theta),
    "fold0": 22.0 + 20.0 * np.cos(2 * _theta),
}
for _k, _v in DESIGN_MAPPINGS.items():
    ec.MAPPING_VALUES.setdefault(_k, _v)
