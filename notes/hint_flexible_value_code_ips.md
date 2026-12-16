# Brief for the writing agent: hinting at a flexible value code in IPS (2026-12-16)

Goal: let the Introduction and Discussion suggest that IPS may carry a value code that adapts to
the current mapping, without claiming more than the data show. Use only the numbers below.

## Evidence that points this way

1. **IPS tuning follows the current value distribution.**
   - Fitted directly to the brain responses and tested on held-out runs, a code in which each
     voxel's preferred value keeps its quantile across mappings beats a fixed-CHF value code.
     In IPS1–2 the gain is +2.5 × 10⁻³ cvR² (n = 35).
   - The λ profile puts IPS at 0.75–0.95. λ is the mixing weight between the two codes,
     0 = fixed value and 1 = quantile. That is at or beyond what a simulated quantile code
     recovers (0.4–0.7), and the bias of that estimate runs towards the fixed-value end.
   - Under a quantile code, tuning width tracks value density: units are narrower where values
     are dense.
2. **Routing from V1 follows the mapping in force.**
   - IPS voxels couple to the V1 channel that carries their preferred value under the current
     session's mapping.
   - The effect grows along IPS, in units of 10⁻³ (n = 36):

     | Region | Mapping-specific coupling | p |
     |---|---|---|
     | IPS0 | +6.0 | .16 |
     | IPS1–2 | +15.6 | |
     | IPS3–5 | +21.5 | |

   - This is the one neural effect that changes between the two mappings.
3. **IPS lays orientation out on the response scale.** In IPS1–2, an ordered code beats a
   circular one, and 7.5° and 172.5° end up farthest apart. Those are the two ends of the value
   scale (2 and 42 CHF) under both mappings. V1–V3 instead keep orientation on a circle.
4. **IPS activity carries information that reaches the bid.** On single trials, value decoded
   from parietal cortex (NPC) predicts the bid beyond the true value (+0.06, n = 36); the next
   trial's decode does not.

## Caveats that must stay in the text

- **Confound.** In this design, value quantile = orientation rank: orientations were equally
  frequent and both mappings are monotone. Points 1 and 3 are therefore also what a fixed
  orientation code with ordered read-out would produce, and V1 also prefers the quantile code
  over fixed value. Say "consistent with", never "shows".
- **Not specific to IPS.** The mapping-dependent coupling (point 2) is as strong in hV4 (+15.2)
  and LO (+14.8). It is mapping-dependent routing out of V1, not an IPS-only mechanism.
- **No shift between sessions.** Letting each voxel's preferred value shift freely between
  sessions does not improve the fit once voxels are selected fairly.
- **Vertical is not a value category.** Vertical stands out equally under both mappings, so its
  special status follows orientation, not value.
- **No individual differences.** Per-person code strength and λ do not track behaviour (r ≈ 0).

## Suggested wording

> Several observations are consistent with a value code in IPS that adapts to the mapping in
> force. Tuning in IPS followed the value distribution of the current session, with preferred
> values that kept their quantile when the mapping changed. The coupling of IPS to V1 tracked the
> mapping that was in force. And IPS laid orientation out along the ordered response scale. In
> this design, however, the value quantile coincides with orientation rank, and the
> mapping-specific coupling was also present in ventral visual cortex. These results therefore
> leave open whether IPS reorganises its code by value or reads an ordered value out of a fixed
> orientation code.

> A design in which orientation frequencies are non-uniform, so that value quantile and
> orientation rank come apart, would separate the two accounts.
