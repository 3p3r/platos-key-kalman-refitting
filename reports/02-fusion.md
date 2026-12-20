# PoC 2 · When does uncertainty weighting help?

[Study design](../docs/02-fusion.md) · [Numerical results](evidence/algebra.json) · [Reproduction](../docs/reproduce.md)

## Decision on combining observations of one fact

**Stop before language-model fusion.** Two prespecified entry routes were available.

| Source of observations | Required signal | Result |
| --- | --- | --- |
| [Randomized badge facts](03-transfer.md) | Successful reusable transfer at the subject site | No early paired success in the FP32 pilot. The GPU student failed the 85% true-text prerequisite at 53/64 and 32/64 with the permitted repair. |
| [Familiar PopQA facts](01-resolution.md#held-out-results) | At least 3 pp net recall gain over the strongest required control | −1.08 pp [−2.35, +0.10] on 1,023 held-out subjects. Native was strongest. |

No language observation qualified for calibration or filtering. The 512 synthetic and 1,014 natural fusion-test subjects remain sealed. There is no measured language accuracy, covariance coverage, reliability curve or teacher-token saving by number of views. The generated-array comparison below checks the estimators. The separate refitting experiment asks whether **different facts** improve a map as more anchors arrive.

The [five-wording diagnostic](01-resolution.md#five-wordings-of-the-same-subject) found a mean cross-view alignment residual correlation of 0.958. These were direct student → teacher mapping errors on 512 development subjects, with no privileged reference displacement. They are evidence that paraphrases share errors. They cannot calibrate a teacher → student filter or determine how much such a filter would help.

## Numerical check on known noise

The [fixture](../pk/fixtures.py) generates 12-dimensional Gaussian targets and four independent views with noise standard deviations 0.25, 0.5, 1 and 2. Calibration used 64 targets. Evaluation used 32 fresh targets. The metric is average squared coordinate error, so lower is better.

| Views acquired | Raw mean | Bias-corrected mean | Scalar precision | Coordinate precision | Static Kalman | Correlation-aware |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.06361 | 0.06428 | 0.06428 | 0.06428 | 0.06428 | 0.06428 |
| 2 | 0.06903 | 0.07096 | 0.05776 | 0.05777 | 0.05777 | 0.05762 |
| 4 | 0.31564 | 0.31873 | 0.06737 | 0.06769 | 0.06769 | 0.06816 |

The maximum relative discrepancy between the recursive and batch solutions was 2.41 × 10⁻¹⁶. Reversing the order gave 2.26 × 10⁻¹⁶. With equal variance the recursive solution matched the arithmetic mean to 1.82 × 10⁻¹⁶. All are below the 10⁻⁵ tolerance. The adaptive rule and cost-matched cosine rule both consumed 4.00 views on average. The four-view filter reduced error relative to unweighted averaging but still lost to the single cleanest raw view. The two-view result was better than either. Estimated noise and the number of observations both mattered in this fixture.

These are implementation checks on generated arrays. They provide no evidence of LLM accuracy, calibration on language, teacher tokens saved or speedup.

## Sequential map updates on actual model states

**The pilot did not meet either refitting threshold.** Fix the teacher and student bases at rank 32 using the first 128 PopQA fit subjects, teacher block 8 and student block 7. Fit the residual correction to the next 32 or 128 subjects, using three shuffled orders. Score the patched student by greedy exact match on the same 32 development subjects. The 32-subject prefixes include different subsets. The 128-subject prefixes have identical membership. Each subject is one observation, even when scored under three orders.

| Additional fit subjects | Recursive correct, three orders | Batch correct | Fresh rotation correct | Gain vs rotation, descriptive 95% interval |
| ---: | --- | --- | --- | ---: |
| 32 | 4, 5, 4 | 4, 5, 4 | 4, 4, 4 | +1.04 pp [0, +3.13] |
| 128 | 4, 4, 4 | 4, 4, 4 | 4, 4, 4 | 0 pp [0, 0] |

The unpatched student got 7/32 correct. After 128 additional facts, each method fixed one of 25 misses and broke four of seven correct answers. Across all six fits the maximum relative discrepancy between recursive and batch coefficients was 2.14 × 10⁻¹⁴. The difference in accuracy between these two methods was zero at both prefixes.

| Additional subjects | Recursive fit | Batch fit | Fresh rotation | Recursive time saved vs rotation |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 33.40 ms | 32.04 ms | 32.09 ms | −4.1% |
| 128 | 36.51 ms | 32.11 ms | 32.27 ms | −13.2% |

Times include the shared fit projection. These are averages from three orderings of a small, in-memory problem with the same initial basis cost. The sequential implementation updates one row at a time. The 418.3 s behavioral evaluation used 788 forward passes and 31,376 input tokens, with a 2,380 MiB peak. It reused byte-identical FP32 inputs, leaving 257 distinct student interventions out of 576 requested method-by-subject combinations. The fit times exclude that evaluation and model state extraction.

Neither a 3 pp gain nor a 25% fit-time saving within 1 pp was observed. The local fit set supports no 512-extra prefix. [Pilot metrics](evidence/cpu-v2/metrics.json) include individual orders and intervals. [Predictions](evidence/cpu-v2/predictions.parquet) retain every method's output. These are exploratory development estimates.

## Full refitting check on 512 development subjects

**Stop this variant.** Updating the map recursively yielded one extra correct answer over a fresh rotation at the largest prefix. It still lost 14 answers relative to leaving the student alone. The map fit took about 35% longer than the rotation at that prefix.

Teacher block 11 and student block 5 came from the fixed-width development screen. Only 640 of the available 4,096 fit subjects enter this experiment. The first 128 define two fixed 32-dimensional bases and the initial rotation. Three orders of the next 512 subjects use seeds 1729, 2718 and 31415. The shorter prefixes contain different subsets. Each method used the same inputs at each prefix. The recursive and batch corrections use unit prior precision and unit noise variance. The rotation competitor re-estimates its center, scale and rotation using the initial 128 plus the corresponding prefix in the fixed coordinates.

| Additional subjects | Recursive hits / 512 | Batch hits / 512 | Rotation hits / 512 | Recursive gain, pp, 95% interval | Wins / losses / ties |
| ---: | --- | --- | --- | ---: | ---: |
| 32 | 44, 47, 43 | 44, 47, 43 | 48, 48, 48 | −0.65 [−1.50, +0.13] | 4 / 10 / 498 |
| 128 | 48, 48, 46 | 48, 48, 46 | 50, 48, 49 | −0.33 [−1.24, +0.52] | 3 / 4 / 505 |
| 512 | 50, 50, 50 | 50, 50, 50 | 49, 49, 49 | +0.20 [−0.59, +1.17] | 3 / 2 / 507 |

Comparisons average the three orders within each subject before the 10,000 paired draws. At 512 updates the recursive and batch fits repaired 7/448 misses and damaged 21/64 correct answers. The rotation repaired 5 and damaged 20. The unpatched student scored 64/512. Across all nine fits the maximum coefficient discrepancy was 2.87 × 10⁻¹⁴. The recursive and batch methods generated identical first lines in 4,608/4,608 comparisons. Their accuracy difference was zero at all prefixes.

| Additional subjects | Recursive fit | Batch fit | Fresh rotation | Recursive saving vs rotation |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 20.73 ms | 20.27 ms | 20.31 ms | −2.08% |
| 128 | 22.08 ms | 20.27 ms | 20.31 ms | −8.75% |
| 512 | 27.46 ms | 20.29 ms | 20.35 ms | −34.97% |

These are mean FP64 fit times on the same host for the three orders in the final invocation. They include common projection work, exclude model extraction and decoding, and are sensitive to implementation overhead. The online solver updates one observation at a time. Behavioral scoring used 13,824 method-by-subject inputs, with 94.42 seconds summed across completed case timers. The [interrupted job logs](runtime.md) provide lower bounds for forward costs. The refit used development data and never selected on held-out accuracy.

No prefix achieved 3 pp more accuracy or a 25% time saving within 1 pp of the refitted rotation. There is no case here for a new confirmation cohort. See `refit-dev-4096-512-r128-fixed16` in the [GPU metrics](evidence/deezx/metrics.json) and [predictions](evidence/deezx/predictions.parquet). The identifier reflects the parent study. The correction itself is rank 32.
