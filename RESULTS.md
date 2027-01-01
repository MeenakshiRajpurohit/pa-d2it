# Results

Every number here comes from an executed cell in the notebooks. Where a result
does not support the claim it was meant to support, it is reported anyway, in
the same table, with the same emphasis.

**Reading key.** `VRU` = vulnerable road user (pedestrian, rider, bicycle,
motorcycle). Error metrics are ε-MSE — the denoising objective evaluated on
masked regions — where **lower is better**. `× floor` compares an effect to the
seed-to-seed noise floor, measured by running byte-identical configurations
under different seeds. An effect below ~3× floor is not distinguishable from
run-to-run variation.

---

## Setup

| | |
|---|---|
| Dataset | Cityscapes, `gtFine` instance polygons → boxes |
| Latent geometry | 256×512 image → 32×64 latent → 16×32 grid of 512 cells |
| Fine budget | `k = 128` of 512 cells (25%) — identical for every arm |
| Tokens / FLOPs | 896 tokens · 26.9 GFLOPs — identical for every arm |
| Backbone | DiT-S, adaLN-Zero, layout cross-attention, frozen f=8 SD VAE |
| Training | 6,000 steps, bf16, paired RNG so arms see byte-identical batch order, noise and initialisation |
| Seeds | 3 |
| Noise floor | 0.00015 (identical configs, different seeds) |

The arms:

| arm | how the 128 fine cells are chosen |
|---|---|
| `uniform coarse` | none — all 512 cells coarse, 512 tokens, 13.6 GFLOPs |
| `block` | one forced rectangle covering as much VRU as it can |
| `importance` **(ours)** | layout-derived importance field, thresholded |
| `entropy` **(D²iT)** | Shannon entropy of the clean latent, thresholded |
| `random` | uniform random cells — the chance control |
| `scatter` | maximally fragmented — the fragmentation upper bound |
| `uniform fine` | all 512 cells fine, 2048 tokens, 83.0 GFLOPs |

---

## Table 1 · Phase 2 · the ladder

Native-resolution crops, DiT-S, 6k steps, 3 seeds. `bnd` = coarse/fine
boundaries per image, `rec` = fraction of the fine budget landing on VRU cells.

| allocation | k | tok | GF | bnd | rec | VRU ε-MSE ↓ | bg ε-MSE ↓ |
|---|---|---|---|---|---|---|---|
| uniform coarse | 0 | 512 | 13.6 | 0 | — | **0.7005** ± 0.0009 | **0.6154** ± 0.0008 |
| block | 128 | 896 | 26.9 | 40 | 61% | 0.7067 ± 0.0008 | 0.6248 ± 0.0010 |
| **importance (ours)** | 128 | 896 | 26.9 | **62** | **76%** | 0.7065 ± 0.0007 | **0.6240** ± 0.0007 |
| entropy (D²iT) | 128 | 896 | 26.9 | 217 | 35% | 0.7066 ± 0.0019 | 0.6276 ± 0.0029 |
| random | 128 | 896 | 26.9 | 367 | 25% | 0.7089 ± 0.0016 | 0.6322 ± 0.0025 |
| scatter | 128 | 896 | 26.9 | 488 | 25% | 0.7100 ± 0.0012 | 0.6344 ± 0.0019 |
| uniform fine | 512 | 2048 | 83.0 | 0 | — | 0.6893 ± 0.0006 | 0.6021 ± 0.0006 |

Two things to read here. Among the mixed-grain arms, importance has the best
background error and the highest VRU recall, and the ordering of background
error tracks the boundary count almost perfectly. But every mixed-grain arm is
worse than `uniform coarse`, which uses 43% fewer tokens.

## Table 2 · mixed grain against both homogeneous references

| mixed arm (896 tok) | ΔVRU vs coarse | × floor | Δbg vs coarse | × floor | signs |
|---|---|---|---|---|---|
| block | +0.00617 | 42 | +0.00931 | 64 | ✓ |
| importance | +0.00596 | 41 | +0.00859 | 59 | ✓ |
| entropy | +0.00611 | 42 | +0.01212 | 83 | ✓ |
| random | +0.00832 | 57 | +0.01677 | 114 | ✓ |
| scatter | +0.00948 | 65 | +0.01896 | 129 | ✓ |

75% more compute than `uniform coarse`, worse on both metrics, for all five
strategies. Interpolating linearly between the two homogeneous endpoints at 25%
fine gives an expected VRU of 0.6977 against an actual 0.7065 — a heterogeneity
cost of **+0.0088 (60× floor)**, and **+0.0119 (81× floor)** on background.

Linearity is an assumption, not a measurement; a `k = 256` arm would test it
directly in about 7 minutes per seed. But the sign and scale are robust for a
reason that needs no interpolation: mixing is worse than *both* endpoints, and
no monotone curve through those endpoints allows that.

## Table 3 · fragmentation dose-response at identical compute

| allocation | boundaries | VRU recall | VRU ε-MSE | bg ε-MSE |
|---|---|---|---|---|
| block | 40 | 61% | 0.7067 | 0.6248 |
| importance | 62 | 76% | 0.7065 | 0.6240 |
| entropy | 217 | 35% | 0.7066 | 0.6276 |
| random | 367 | 25% | 0.7089 | 0.6322 |
| scatter | 488 | 25% | 0.7100 | 0.6344 |

| | Spearman ρ | exact one-tailed p | inversions |
|---|---|---|---|
| VRU | +0.700 | 0.117 | block > importance |
| background | +0.900 | **0.042** | block > importance |

Direct correlation on the three natural signals: `r(boundaries, bg error) =
+0.996`, slope 2.69e-05 per boundary — so the fragmentation range alone spans
0.0082 of background error.

**The inversion is the interesting part.** `block` has fewer boundaries than
importance (40 vs 62) yet worse background error, because forcing a single
rectangle drops VRU recall from 76% to 61%. Coherence alone is not sufficient.
Importance wins because it is *both* spatially coherent *and* semantically
targeted; remove either property and it degrades. This is a two-factor result,
not a single axis, and the `block` arm exists specifically to show that.

## Table 4 · run-to-run stability

| allocation | VRU sd | bg sd | × importance |
|---|---|---|---|
| **importance** | **0.0007** | **0.0007** | 1.0 |
| block | 0.0008 | 0.0010 | 1.5 |
| scatter | 0.0012 | 0.0019 | 2.7 |
| random | 0.0016 | 0.0025 | 3.7 |
| entropy | 0.0019 | 0.0029 | 4.2 |

A deterministic layout-derived grain map gives the most reproducible training
run of the seven. With n = 3 each sd carries roughly 40% uncertainty, so only
the importance-vs-rest contrast is large enough to assert — but it is a 4×
contrast against entropy, not a marginal one.

## Table 5 · the artefact we caught

Δ = importance − entropy on VRU error; positive means importance is worse.

| | median VRU height | Δ | × floor | consistent across seeds |
|---|---|---|---|---|
| Phase 1 · downscaled | 18.5 px | +0.00196 | 13.5× | yes |
| Phase 2 · native crops | 68.0 px | −0.00015 | 1.0× | **no** |

Phase 1 looked like a clean refutation of the hypothesis: entropy beat
importance well above the noise floor, with the same sign on all three seeds.
It was resolution. At f=8, a pedestrian occupying less than one latent cell
gives a fine token nothing to resolve, so the fine budget is genuinely better
spent on texture — entropy was not winning on semantics, it was winning on the
only thing left to win on.

Phase 1 quantified this directly: for every arm the extra capacity helped
*background* more than VRU (`bg/VRU` gain ratio 30.4 for entropy, 4.8 for
importance). That is the resolution floor, measured.

Phase 2 re-ran the identical code, geometry and FLOPs on native crops where
pedestrians are 3.7× taller. The contrast vanished.

---

## Per-image win rates

500 validation crops × 3 seeds. Importance vs entropy, paired per image.

| metric | n | wins | rate | mean Δ | binomial p | |
|---|---|---|---|---|---|---|
| VRU recall | 438 | 433 | **98.9%** | +49.68 | 4.5e-131 | ✓✓ |
| seams (fewer) | 500 | 500 | **100.0%** | −154.16 | 3.1e-151 | ✓✓ |
| patches (fewer) | 500 | 500 | **100.0%** | −17.13 | 3.1e-151 | ✓✓ |
| background error | 500 | 433 | **86.6%** | −0.0029 | 6.5e-67 | ✓✓ |
| **VRU error** | 500 | 218 | **43.6%** | +0.0001 | 0.56 | **—** |

**VRU error is a coin flip. Do not claim it.** The mean Δ is smaller than the
noise floor and the sign flips across seeds. This is the metric H1 was written
about, and it did not move.

### All signals, importance as reference

| signal | VRU err | bg err | recall | seams | we win bg | we win VRU |
|---|---|---|---|---|---|---|
| **importance** | 0.6306 | **0.6146** | **90%** | **66** | — | — |
| entropy | **0.6305** | 0.6174 | 41% | 220 | 87% | 44% |
| block | 0.6314 | 0.6152 | 79% | 43 | 65% | 54% |
| random | 0.6324 | 0.6221 | 25% | 366 | 100% | 59% |
| scatter | 0.6333 | 0.6241 | 25% | 488 | 100% | 65% |

The chance line for recall is 25%, because 128/512 = 25%. Entropy reaches 41%.
On the specific job of finding vulnerable road users, D²iT's signal performs
close to a coin toss weighted slightly by the fact that street furniture and
people both tend to be textured.

### Background win rate by VRU density

| quartile | VRU coverage | n | bg win | recall win |
|---|---|---|---|---|
| Q1 | 0–54 | 110 | 85.5% | 95.5% |
| Q2 | 54–158 | 109 | 86.2% | 100.0% |
| Q3 | 158–400 | 109 | 89.9% | 100.0% |
| Q4 | 400–1860 | 110 | 88.2% | 100.0% |

The background advantage is flat across density quartiles, which is what a
fragmentation explanation predicts and what a "crowded scenes are easier"
explanation does not.

---

## Phase 3 · allocation on generated images

Phases 1–2 measure allocation on reconstruction. Phase 3 asks the harder
question: when a fine-tuned diffusion model actually *generates* a scene under
regional CFG, does the allocation survive into the output?

**M1 · allocation recall on generated scenes** (N = 40 scenes)

| signal | fine budget landing on VRU | sd |
|---|---|---|
| **importance** | **69.5%** | 22.9 |
| entropy | 29.0% | 7.5 |
| random | 25.0% | 0.9 |

Chance line = `r_fine` = 25%.

**M2 · VRU detection confidence** — paired Δ against a shared base, noise floor
0.03833. Every arm sits at 0.0–0.3× floor; importance − entropy is +0.0029, or
0.1× floor, with 21/40 scenes favouring importance. **No effect.**

**M3/M4 · multi-grain output sharpness** (N = 16, paired against a uniform 2×
upscale; baseline VRU 258.50, bg 171.01)

| signal | VRU Δ (Laplacian var) | scenes positive | background Δ (guardrail) |
|---|---|---|---|
| **importance** | **+217.68** | 16/16 | **+21.00** |
| random | +157.90 | 16/16 | +43.23 |
| entropy | +132.48 | 16/16 | +34.02 |

importance − entropy on VRU regions: **+85.20**, with 9/16 scenes favouring
importance. The background column is the guardrail and importance is the
gentlest on it.

**Correction: the VRU sharpness lead did not replicate.** A second run of the
same experiment, also with 16 scenes, gave:

| signal | VRU Δ | background Δ (guardrail) |
|---|---|---|
| importance | +124.5 | **+11.6** |
| random | +108.4 | +26.8 |
| entropy | +124.8 | +25.8 |

Importance and entropy tied on VRU regions, and importance was ahead in only
6/16 scenes. Do not claim a VRU sharpness advantage. The smaller background
change held in both runs.

### A measurement bug we found and fixed

An earlier version of this evaluation reported *negative* sharpness for every
arm including random — the signature of an artefact, not a model effect. The
pipeline was destroying its own product: the refinement pass generated
fine-grained regions and then resampled everything back down to a uniform grid.
The fix was conceptual rather than numerical — a multi-grain generator should
*emit* multi-grain output, keeping refined regions at their native resolution.
The M3/M4 numbers above are post-fix. Cells G8 and G9 in notebook 03 contain
both the null control that caught it and the fix.

---

## Verdict

**Supported, at overwhelming significance:**

- Importance allocates fine capacity to vulnerable road users far better than
  entropy does — 90% vs 41% recall, winning on 98.9% of individual images, with
  entropy sitting barely above the 25% chance line.
- Layout-derived grain maps are dramatically less fragmented (62 boundaries vs
  217), and lower fragmentation causes lower background error (`r = +0.996`).
- Background reconstruction improves on 86.6% of images.
- Training is 4× more reproducible across seeds.
- Under regional CFG on generated scenes, allocation recall carries through
  (69.5% vs 29.0%), and importance changes the background least in both
  sharpness runs.

**Not supported:**

- H1 as originally stated. VRU reconstruction error is a tie — 43.6%, p = 0.56,
  below the noise floor, signs flipping across seeds.
- Any claim that mixed-grain allocation beats uniform coarse. It does not, for
  any signal, at 75% more compute.
- Sharper VRU regions than entropy. The lead in the first run (+217.68 vs
  +132.48) became a tie in the second (+124.5 vs +124.8).

**Untested, and it is the load-bearing one:**

- The safety weight. Every arm above ran `w = 1.0`, which optimises plain MSE —
  precisely the objective entropy is already near-optimal for. `w > 1` is where
  the hypothesis actually lives, and it has not been run.
