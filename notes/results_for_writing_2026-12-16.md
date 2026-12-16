# Abstract values: results for writing (state on 2026-12-16)

A brief for a writing agent. Every number below comes from an analysis that has been run. **Do not
add numbers that are not here.** Where a result is provisional, the text says so. Each result is
mapped to the panel that shows it.

## Figures

| File | What it is |
|---|---|
| `/Users/gdehol/git/abstract_values/notes/figures/project_status_2026-12.pdf` | 7-page status booklet. Page 1 scoreboard, page 2 behaviour, page 3 V1 circle vs IPS line, page 4 quantile code, page 5 value-specific links, page 6 motor stage, page 7 figure plan and to-do list |
| `/Users/gdehol/git/abstract_values/notes/figures/extended_cogmodel.pdf` | Extended Data figure on the cognitive model: a model, b–c PPC, d LOO, e orientation prior, f perceptual noise (deg) by orientation, g value noise (CHF) by orientation per mapping |

Scripts that make them:
- `/Users/gdehol/git/abstract_values/abstract_values/visualize/figure_project_status.py`
- `/Users/gdehol/git/abstract_values/abstract_values/visualize/figure_extended_cogmodel.py`

**Proposed paper figure plan** (booklet page 7):

| Figure | Content | Source |
|---|---|---|
| Fig. 1 | Task, mappings, efficient-coding predictions | Schematic still to draw, plus booklet 2a |
| Fig. 2 | Behaviour: bias reversal, bid noise, model comparison | Booklet page 2, plus Extended cogmodel |
| Fig. 3 | V1 circle, IPS line; tuning follows quantile/rank | Booklet pages 3a–b and 4 |
| Fig. 4 | Vertical as an orientation category, sharpened in IPS | Booklet page 3c |
| Fig. 5 | Mapping-specific V1-to-IPS routing; decoded value predicts bid | Booklet page 5 |
| Supplement | Simulations, λ recovery, coupling controls, M1 movement code, nulls | — |

## Study in one paragraph

Participants learned to read a monetary value (2–42 CHF) off a Gabor's orientation and reported it
as a BDM bid. In a BDM auction the true value is the rational bid, so bid − value is the error.

There are 36 participants (`sub-01`…`sub-36`); 35 have the IPS fMRI analyses. Scanning was at 3T,
SNS lab, UZH. Each participant did two sessions with two orientation-to-value mappings. Both
mappings are monotone in orientation and differ only in where values are dense:
- **Misaligned** (code name `cdf`)
- **Aligned** (code name `inverse_cdf`)

These names follow Bedi et al. (2026).

The 23 orientations are equally frequent. Under both mappings, vertical (90°) maps to 22 CHF.

## Behaviour (booklet page 2; Extended cogmodel b–c)

- **Valuation bias reverses between mappings, as Bedi et al. predict.** This is their preregistered
  efficient-coding-in-valuation test. The bias slopes in 65–115° diverge by +0.086 CHF/deg,
  t(35) = 7.1, n = 36. Bedi et al. report +0.083.
- **Bid noise dips at vertical under both mappings**, even under the mapping where 90° maps to a
  rare value.
- Trials confirmed on the slider's first frame are excluded (RT < 0.25 s). These are random marker
  positions, not bids.

## Cognitive model (Extended cogmodel a–g)

**Model** (panel a):
1. Efficient code for orientation under a cardinal prior, with Bayesian decoding (perceptual noise).
2. The learned mapping.
3. Efficient code for value, adapted to the session's value distribution (value noise).
4. A category boundary at vertical: the 90° / 22 CHF gate of Bedi et al.'s Fig. 6.
5. The slider bid (motor noise).

**How it was fitted:**
- Hierarchical Bayesian fit across participants (per-participant parameters with group
  distributions), NUTS (numpyro).
- Noise parameterised as total noise plus perceptual share; grid of 161.
- **Current numbers are from n = 34 fits.** Refits on all 36 are queued on the cluster.

**Model comparison** (PSIS-LOO, n = 34, panel d):

| Step | ELPD gain |
|---|---|
| Category boundary over the two-stage model (Sequential → Categorical) | +270 |
| Fitted orientation prior, 4 Fourier harmonics | +265 more |
| 8 harmonics | Nothing more |
| Motor noise | +440; better for 29/35 participants (booklet page 1) |

**Fitted orientation prior** (panel e): cardinal peaks at 0° and 90°, about twice as peaked as
Bedi et al.'s fixed prior.

**Noise in stimulus units** (panels f–g; best model, n = 34, medians across participants):

The model's noises live in the efficient code's representational space. In stimulus units they
depend on the orientation, and for value also on the mapping:

- **Perceptual noise is small at the cardinals and large at the obliques.** In orientation space
  it is SD_rep / prior(θ), so it is smallest where the fitted cardinal prior is dense.

  | Orientation | Perceptual noise SD |
  |---|---|
  | 90° | 1.0° |
  | 0° | 1.8° |
  | 45° / 135° | about 5.5° |
  | Same noise under a flat prior, for comparison | 2.4° |

- **Value noise in CHF is proportional to the mapping's slope**: σ_rep / (40 p(v)). It is large
  where a mapping is steep, because values are sparse there.

  | Mapping | 45° / 135° | 0° / 90° |
  |---|---|---|
  | Aligned | 4.1 CHF | 0.5 CHF |
  | Misaligned | 0.5 CHF | 3.4 CHF |

- **Correction:** the earlier "perceptual ≈ 0.6 / value ≈ 1.4 / motor ≈ 0.3 CHF" summary measured
  perceptual noise in representational units as if the prior were flat. With the fitted prior,
  that is no longer the orientation noise; do not use those numbers.
- **Motor noise:** about 0.3 CHF (motor-noise model, n = 35). It is not in the Extended Data
  figure.
- **This links to the misfit below:** under Aligned, both perceptual noise (large at the obliques)
  and value noise (steep mapping there) peak at 45°/135°, which is where the model over-predicts
  bid SD.

**Known misfit (must be reported honestly, panel c):**
- Under the Aligned mapping at 45° and 135°, the model predicts a bid SD of about 3.5 CHF; the
  observed SD is 2.4.
- The 95% posterior predictive interval covers only about half the orientation × mapping cells for
  bid SD and for bias.
- None of the 16 variants fitted fixes it: motor noise, heavy tails, mapping shrinkage,
  per-stimulus offsets.
- Interpretation: those orientations sit on the steep part of the Aligned mapping. The model turns
  perceptual noise into bid noise there; people's bids are steadier.

**Running now (do not report results):** a swap test that frees either perceptual or value noise
per mapping, compared by LOO, on n = 36. Its question is whether people sharpen precision where the
mapping is steep, and in which stage.

**Not identified:** the split of perceptual versus value noise per participant. Neither the model,
a model-free slope test, nor V1/IPS decoding identifies it. Do not interpret per-person noise
shares.

## Neural code

**Reliable tuning in V1 and IPS** (page 1): split-half r ≈ .2.

**V1 holds orientation on a circle; IPS1–2 lays it out as a line** (page 3a–b; tentative):
- V1–V3 prefer a wrapped (circular) code; IPS1–2 prefers an ordered one, so 7.5° and 172.5° become
  the extremes.
- n = 35, all voxels. Crossnobis representational geometry agrees.

**Tuning follows the value quantile, not a fixed CHF value** (page 4):
- This holds in every ROI, V1 included: the preferred value keeps its quantile across mappings, and
  tuning width tracks value density. IPS1–2: +2.5 × 10⁻³ cvR² over the fixed-CHF code. n = 35.
- On simulated betas at realistic noise, model comparison recovers the right code (quantile 86%,
  value 61%). The estimated mixing weight λ itself does not recover.
- **Essential caveat:** orientations are uniform and both mappings are monotone, so quantile =
  orientation rank in this design. The result cannot distinguish a value-quantile code from an
  orientation-rank code; only a different design can. Phrase it as "consistent with" a quantile
  code.

**Vertical is special in an orientation sense, not a value sense** (page 3c):
- The 90° jump is equal under both mappings. A value category would differ about 100-fold between
  mappings; it does not.
- IPS separates vertical from all other orientations more than V1 does: 2.2× vs 1.4×. This is
  tentative, because the index was defined post hoc.
- Reading: IPS inherits a privileged vertical from orientation coding and sharpens it into a
  category.

## Value-specific links (page 5)

**Decoded value predicts the bid beyond the true value** (5b; n = 36):

| ROI | Effect on bid |
|---|---|
| V1 | +0.11 |
| NPC | +0.06 |

- Low-rank decoders, 50 voxels.
- Control: the next trial's decode does not predict the bid (≤ 0).
- This is the most value-specific result.

**Low-rank, tempered noise model** (5c): makes decoders accurate and calibrated. V1 orientation
decoding (250 voxels) improves from r = .43 to .61, and the brain–bid link strengthens.

**Connective-field coupling from V1 follows the mapping in force** (5a; tentative):
- Target voxels couple to the V1 channel that carries their preferred value under the current
  mapping. The effect rises along IPS.
- Mapping score ×10⁻³, n = 36: IPS0 +6.0 (p = .16), IPS1–2 +15.6, IPS3–5 +21.5.
- **But it is not IPS-specific**: hV4 +15.2, LO +14.8, TO +8.4 (p = .05), V3a/b +8.5. Write it as
  mapping-dependent routing out of V1, not as an IPS-specific value mechanism.

## Motor stage (page 6)

- The left (contralateral) M1 hand area scales with expected slider travel: +0.149, t = 5.7.
- Right M1 is null; left minus right t = 6.6, n = 35.
- M1 does not code the bid. IPS1–2 does: +0.038, p = .001.
- Suggested framing: M1 is a movement-coding control, not a third efficient-coding stage. No region
  tracks the bid's extra noise beyond IPS and V1.

## Not supported (report as nulls, mostly supplement)

- Per-person split of perceptual vs value noise: not identified.
- Cortical area of V1/IPS/M1 predicting that stage's noise: all |r| < .2.
- 90°-preferring V1 voxels coupling more to IPS: slightly less, not more.
- Per-person λ or code strength tracking behaviour: r ≈ 0.
- A value code in vmPFC/OFC: not testable, tSNR too low.

## Checks done

GLMsingle design-grid fix: old vs exact betas correlate r = .997 (.995 late in the run) in the one
participant checked; no rerun.

## Still to do before numbers are final

1. Cognitive-model refits on all 36, then LOO and PPC: replaces the n = 34 numbers above.
2. Swap test (perceptual vs value noise per mapping): running.
3. Re-collect the n = 36 group tables (mix-λ, quantile models, vertical category) and regenerate
   the booklet. Some pages are at n = 35.
4. Coupling: a tighter gain control, and power for the reverse direction.
5. Draw the Fig. 1 schematic.

## Writing conventions

- Say Misaligned/Aligned, never `cdf`/`inverse_cdf`.
- Parietal ROIs are the Wang atlas IPS0, IPS1–2, IPS3–5. "NPC" survives only in the decoding
  result above.
- The site is the SNS lab, UZH (3T), not Spinoza.
- Bedi et al. (2026) is the behavioural paper this replicates and extends:
  `/Users/gdehol/git/abstract_values/notes/papers/bedi_et_al2026.pdf`.
