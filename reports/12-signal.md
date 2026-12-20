# Four phrasings, one effective measurement

[Paper](../manuscript/signal-named.pdf) · [Anonymous draft](../manuscript/signal-review.pdf) · [Protocol](../docs/12-signal.md) · [Row-level results](evidence/four-views.json) · [Hindsight bound](evidence/span-check.json) · [Reproduce](../docs/followup-reproduction.md)

**Decision on 19 December 2026.** Stop tuning fixed per-view weights for this map. Even the best possible fixed weights on this sample fall short of the prespecified 5% state prediction gain. Modeling correlation did greatly improve the forecast of aggregate error. The live answer pilot did not improve factual recall.

## From a measurement to an answer

We fit a rank-128 map from Qwen2.5-1.5B block 11 to Qwen2.5-0.5B block 5 on 512 PopQA fit subjects. In development, 128 other subjects supplied view offsets and pooled covariance. We scored the remaining 384 against the actual student residual under wording five. The first four teacher phrasings supplied observations. These development data had already informed earlier site and correlation analyses. No original test or fusion data were used.

| Estimator | MSE | Forecast MSE | Observed / forecast | Relative improvement over stronger control |
| --- | ---: | ---: | ---: | ---: |
| Calibration-best single, view 4 | 0.129541 | 0.132012 | 0.981 | — |
| Corrected mean | 0.128635 | 0.130500 | 0.986 | — |
| Diagonal Kalman | 0.128634 | 0.033044 | 3.893 | 0.00041% [0.00029, 0.00054] |
| Whitened Kalman / GLS | 0.128429 | 0.130352 | 0.985 | 0.160% [0.079, 0.246] |
| Hindsight bound | 0.128355 | — | — | 0.2174% |
| Student wording 1 with calibration offset | 0.004323 | — | — | — |

Intervals are paired 95% percentiles from 10,000 subject draws with control reselection. The raw teacher mean scored 0.128544. The much smaller student-only loss highlights how strongly this metric rewards recovering the student's existing state. A correct reconstruction can reproduce an incorrect answer.

**Why the bound is useful.** Let G be the empirical Gram matrix of the four corrected errors, averaged over subjects and coordinates. For any fixed four weights summing to one, MSE is wᵀGw. The positive definite matrix gives an exact constrained minimum at weights proportional to G⁻¹1. On this sample the weights are approximately (0.064, 0.044, 0.324, 0.568). A least-squares solve using error differences agreed to 5.78 × 10⁻¹⁴. This is a post hoc bound using target states only for analysis. The patches never use these weights.

The mean residual correlation was 0.980, yielding **1.015 effective observations** for this mean-square criterion. In a post hoc decomposition, 55.75% of the mean's squared error fell outside the map's output subspace. Retaining just the 128 mapped directions gave 1.035 effective observations. Changing to matched student views still gave correlation 0.959. [Code for the sensitivity checks](../pk/signal_span.py).

## Greedy generation

The behavioral panel deliberately includes 16 canonical teacher hits with a student miss and 16 canonical student hits, selected from the evaluation slice. Wording five and FP32 CPU precision differ from the cached selection. The native student scored 15/32, all four matched patches 12/32, and a wrong-subject cyclic shift 8/32. Both filters repaired two answers and lost five. The change against the strongest control was −9.375 percentage points [−25, 0] in the stratified paired bootstrap. Native self-replacement passed 32/32. The diagonal filter and mean gave identical raw first lines on 32/32. GLS agreed on 30/32. The two differing outputs were both incorrect for Morocco and Utah.

This rejects the targeted effect **for this class of weights on this sample**. The panel is too small for a general behavioral conclusion. Subject-dependent or nonlinear translation, truly independent observations, a time-varying process, particle filtering and teacher-size scaling remain open.

Run `20261219T2025Z-signal-late` used 617 forward calls, 24,501 input tokens, 216.65 seconds of logged fit and evaluation stages, and peak RSS 2,367.9 MiB. Costs exclude prior BF16 caches, post hoc analyses and process startup. [Estimator and intervention code](../pk/signal_study.py).
