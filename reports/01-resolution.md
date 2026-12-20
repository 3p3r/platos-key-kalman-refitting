# PoC 1 · Do aligned residuals predict factual mistakes?

[Study design](../docs/01-resolution.md) · [Split audit](evidence/splits.json) · [Runtime](runtime.md)

**Stop both tested branches.** On [1,023 held-out subjects](#held-out-results), the alignment residual changed miss-prediction AUROC by −0.00116. The chosen patch fixed 14 answers and broke 25. Both upper confidence endpoints rule out the planned minimum improvements for this comparison. Familiar-fact swaps remain underpowered. A size trend requires a third model. A [separate development analysis](#do-the-models-agree-on-which-subjects-are-similar) did find substantial local similarity.

## CPU wiring check

The rank-16 map used 32 fit subjects and teacher block 8 paired with student block 7. Student and teacher each answered 5 of the 32 fit questions correctly. The separate 32 development questions produced the following exact first-line answers under the fixed PopQA prefix.

| Native recall | Subjects |
| --- | ---: |
| Both correct | 7 |
| Teacher only | 3 |
| Student only | 0 |
| Neither | 22 |

The student answered 7/32 correctly and the teacher 10/32. Both models reproduced their clean logits exactly through identity interventions and hook removal on all 32 development subjects. The student baseline took 80.5 s and 262 forward passes over 10,306 tokens. The teacher baseline took 482.4 s and 287 passes over 11,336 tokens. Peak RSS was 2,370 and 6,382 MiB respectively. These costs include the integrity checks.

Only one disjoint pair met the familiar-swap matching criteria before the carrier check. At this size the 20-pair criterion cannot be evaluated. Only 7 correct student answers and 25 misses were available. Both fall below the 30 per class required for AUROC. Consequently no pilot AUROC is reported. On the fit data the largest residual component accounted for 26.3% of the energy, and the first eight accounted for 93.4% within rank 16. These values describe a small fitted space. The third checkpoint needed for an independent size comparison is outside scope.

## A concrete swap

For the single eligible pair the donor was Ohio and the carrier was the Emirate of Dubai. The unpatched student answered Dubai. Transplanting the student's own Ohio state at block 7 elicited Columbus. The mapped teacher state produced Accra, as did the wrong donor. Shuffling the fit correspondences gave Al Ain. All five noise draws preserved Dubai. This is one instance of the intended mechanism working inside the student. The sample is too small for an estimate of its frequency.

On same-subject replacements the student fell from 7 correct to 4, a net loss of 3/32. Four formerly correct answers broke, including Karachi, where the answer changed from Pakistan to Accra. The patch gained one answer that both models had missed. None of the three questions answered correctly only by the teacher was rescued.

## Matched controls

Four questions lacked a fit donor of the same relation with a disjoint answer. The full cohort counts include them. The comparison below uses the other 28 subjects for every method.

| Method | Exact answers | Misses rescued | Correct answers broken |
| --- | ---: | ---: | ---: |
| Native | 5/28 | 0 | 0 |
| Same-subject aligned | 1/28 | 0 | 4 |
| Shuffled map | 1/28 | 0 | 4 |
| Wrong donor | 1/28 | 0 | 4 |
| Norm-matched noise, mean of five | 4.4/28 | 0.2 | 0.8 |

The aligned map lost 14.29 percentage points against the strongest control. The descriptive 95% paired interval was [−28.57, −3.57] pp from 10,000 group draws. Against the native model there were 0 wins, 4 losses and 24 ties. None of the three teacher-only facts was recovered by any of the four other student wordings. The relation holdout had five evaluation subjects, below its minimum of 50.

![Development pilot miss rates by normalized residual and popularity](evidence/resolution-pilot.png)

[Full pilot metrics](evidence/cpu-v2/metrics.json) · [Per-subject predictions](evidence/cpu-v2/predictions.parquet)

## GPU development sample

Both models passed all 32 natural-question integrity checks in BF16 on deezx. With 256 fit subjects and rank 32 the fixed pair 8 → 7 reduced the number correct from 8 to 4 in the 32-subject engineering pilot.

| Development prefix | Both correct | Teacher only | Student only | Neither | Potential disjoint swaps with the 256-subject fit pool |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 7 | 3 | 1 | 21 | 1 |
| 128 | 13 | 4 | 5 | 106 | 3 |
| 512 | 52 | 21 | 12 | 427 | 19 |

There were fewer than 20 pairs at the first permissible check of 128, triggering the planned expansion to the development cap. The final count also depends on the availability of a third eligible wrong donor in the full fit pool and the native carrier check.

### Selection and the positive control

The complete fit pool provided 4,096 subjects, with 387/4,096 (9.45%) answered correctly by both models. The candidate grid used the standard rank-128 map. The table shows student exact answers out of 512 for **same-subject** patches. [Execution notes](runtime.md#development-reproducibility-correction) explain the rejected variable-width pass. The fixed-width rerun matched the selected intervention's generated answer line on every subject across selection and control scoring.

| Teacher block | Student 5 | Student 7 | Student 10 |
| --- | ---: | ---: | ---: |
| 6 | 59 | 58 | 60 |
| 8 | 58 | 56 | 57 |
| 11 | **60** | 56 | 60 |

The unpatched student had 64 correct. The shallower student block won the three-way tie. The chosen 11 → 5 rescued 6/448 misses, including 3/21 teacher-only facts, and broke 10/64 correct answers. Rewording alone rescued 4/21 teacher-only facts. All 512 had a valid wrong donor. Against the strongest of native, noise, wrong donors and shuffled mapping, the development gain was −0.78 pp [−2.34, +0.67]. On the separate error task, baseline AUROC was 0.93841 and augmented AUROC 0.93855, a gain of 0.00014 [−0.00179, +0.00209].

For the **different-subject** check all 19 candidate pairs passed the carrier requirement. Cross-model swap accuracy selected 11 → 7 on these same pairs. Within-student swaps at the corresponding student site scored 8/19, cross-model swaps 7/19, shuffled and wrong donors 2/19 each, and native and mean noise 0/19. Descriptive advantages over the strongest negative were +31.58 pp [+10.53, +52.63] and +26.32 pp [+5.26, +47.37] respectively. This result falls short of the 20-pair minimum despite the positive point estimates. No swap configuration entered confirmation.

The [frozen comparison](evidence/deezx/metrics.json) keeps 11 → 5 for recall, the fixed 30% pair for predicting errors, and the original 0.03 AUROC and 3 pp recall thresholds. The full-width map got 64/512 on development. It remains a diagnostic and a challenger for the independent routing bound.

## Held-out results

The only confirmation set opened contained 1,023 distinct subjects. The frozen direct-question run used BF16 and a rank-128 map from teacher block 11 to student block 5. The unpatched student answered 106 correctly and the teacher 142. They agreed on 82 correct answers, leaving 60 teacher-only, 24 student-only and 857 misses by both. Every question had a valid wrong donor. All methods use the same denominator.

| Intervention | Correct / 1,023 | Accuracy | Fixed / 917 | Broken / 106 | Fixed among teacher-only / 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native student | 106 | 10.36% | 0 | 0 | 0 |
| **Frozen patch** | **95** | **9.29%** | **14** | **25** | **4** |
| Matched noise, mean of five | 97.8 | 9.56% | 8.8 | 17 | 5 |
| Wrong donor | 56 | 5.47% | 10 | 60 | 5 |
| Shuffled fit | 63 | 6.16% | 10 | 53 | 6 |
| Jointly recalled anchors only | 98 | 9.58% | 19 | 27 | 7 |
| Count-matched unfiltered anchors | 79 | 7.72% | 12 | 39 | 2 |
| Rank 256 | 106 | 10.36% | 23 | 23 | 11 |
| Full width | 106 | 10.36% | 22 | 22 | 9 |

**Net effect −1.08 percentage points, 95% interval [−2.35, +0.10].** Each of 10,000 paired subject resamples compares the frozen patch to the best of native, noise, wrong donor and shuffled fit in that draw. Native was strongest overall. The 3 pp gain required to open the recall path to PoC 2 lies above the upper endpoint.

| Frozen patch compared with | Wins | Losses | Ties |
| --- | ---: | ---: | ---: |
| Native | 14 | 25 | 984 |
| Mean noise score | 33 | 39 | 951 |
| Wrong donor | 49 | 10 | 964 |
| Shuffled map | 44 | 12 | 967 |

Of the 60 teacher-only cases, 18 yielded a correct unpatched student answer under at least one of four other phrasings. Of the four patched successes, three were in those 18 and one was among the other 42. These comparisons use knowledge of the correct answer to identify successful phrasings. They measure accessible recall under multiple opportunities. They cannot establish that a previously absent fact was learned. Ten of the 14 total rescues occurred where the teacher also missed the direct answer.

The last four rows of the first table are sensitivity checks. Both 387-anchor fits used rank 128. The full and 256-dimensional maps traded equal numbers of fixes and losses. Neither was a new selection on test. Excluding subjects associated with director and screenwriter from the fit left 2,949 anchors. Among the 241 test questions for those relations, native and standard alignment each scored 1/241 and the exclusion map 0/241. The floor in direct recall limits this comparison.

For the replacement control we drew isotropic noise in the full student hidden space and matched the norm of the entire displacement from the native state. Replacing a state also removes its out-of-basis component. The noise control therefore explores directions outside the 128 fitted axes.

### Predicting student misses

This uses the opposite direction, student block 7 → teacher block 8. Both models of error used relation, log popularity, its missingness indicator, subject token count and the student's first-token entropy. Only the augmented model included normalized alignment error. We used five out-of-fold maps on 4,096 fit subjects (3,611 misses), fit-only standardization and L2 logistic regression. The held-out data had 917 misses and 106 correct answers, exceeding both class minima.

| Predictor | Held-out AUROC |
| --- | ---: |
| Baseline covariates | 0.92561 |
| Baseline plus alignment error | 0.92445 |
| Paired change, 95% interval | **−0.00116 [−0.00261, +0.00017]** |

The upper endpoint is below the required +0.03. Keep the simpler predictor. A large AUROC for the baseline is compatible with no independent value for the extra feature.

| Predicted risk quintile | Subjects | Baseline predicted / observed miss rate | Augmented predicted / observed miss rate |
| --- | ---: | ---: | ---: |
| Lowest | 205 | 55.51% / 56.59% | 55.64% / 57.56% |
| 2 | 205 | 93.71% / 94.15% | 93.75% / 93.66% |
| 3 | 205 | 98.58% / 98.54% | 98.60% / 98.05% |
| 4 | 204 | 99.35% / 99.51% | 99.36% / 99.51% |
| Highest | 204 | 99.64% / 99.51% | 99.66% / 99.51% |

Quintiles were sorted separately for each predictor. On fit data the leading 1, 8 and 32 residual directions accounted for 2.79%, 14.70% and 44.41% of error energy. The four fit-defined popularity quartiles contained 239, 250, 269 and 265 test subjects, with zero missing. Mean normalized errors were 0.494, 0.522, 0.517 and 0.563 respectively. Student miss rates were 86.19%, 90.40%, 95.91% and 85.66%.

![Held-out student miss rate against alignment error and popularity](evidence/resolution.png)

[Freeze, maps and estimates](evidence/deezx/metrics.json) · [Predictions](evidence/deezx/predictions.parquet) · [Inputs and hashes](evidence/deezx/manifest.json)

The identifiers `natural-test-4096-1023-r128-fixed16` and `residual-test-4096-1023-r128-fixed16` distinguish the two map directions. No map qualifies as a teaching signal. The 11 → 5 site is retained only for the prespecified [refitting](02-fusion.md) and [routing](04-routing.md) diagnostics.

## Do the models agree on which subjects are similar?

**Yes, on this sample.** For the same subject the two models shared 4.51 of their ten nearest neighbors on average. At least one neighbor matched for 509/512 subjects. Despite this agreement, the intervention study found no net gain.

We added this exploratory analysis after seeing the primary results. It applies [Huh et al., *The Platonic Representation Hypothesis*, Appendix A, Equation 11](https://arxiv.org/pdf/2405.07987#page=18) to cached PopQA development states. We fixed student block 7 and teacher block 8, taking the last subject token in the direct question. In each model separately, normalize each full vector to unit length, exclude the query itself and find the ten closest of 511 other subjects by cosine distance. Divide the number of shared neighbors by ten and average over 512 subjects. No mapping, answers, test states or layer search enter this calculation.

| Vector preprocessing | Shared neighbors | Observed overlap | Shuffle all subjects | Shuffle only within each relation |
| --- | ---: | ---: | ---: | ---: |
| L2 normalization | 2,310 / 5,120 | **45.12%** | 1.96% [1.52, 2.40] | 3.87% [3.20, 4.59] |
| Clip high coordinates, then normalize | 2,132 / 5,120 | **41.64%** | 1.96% [1.54, 2.38] | 4.02% [3.38, 4.69] |

The counts are directed neighbor slots. Each shuffle applies one consistent permutation to both ends of every teacher edge. Brackets are central 95% ranges across 1,000 random relabelings. They describe the shuffle distribution only. No relabeling reached the observed score. Random global matching predicts 10/511 or 1.96%. The within-relation control keeps the relation shared across corresponding subjects. The second row clips each model's entries above its pooled 95th percentile. A separate cosine-distance implementation reproduced every overlap count with no ties at the cutoff.

Of 2,310 shared neighbor slots, 576 connected subjects with the same relation and 107 connected subjects with the same final token string. Common training data, model family, spelling and prompt cues could still produce agreement. This adapts the paper's metric to a smaller text-only sample at a specific subject site. It cannot establish convergence as size increases. In particular, preserving the neighbors of an entity does not tell us whether changing its assigned fact induces the same displacement in both networks. In the [badge pilot](03-transfer.md#what-survived-projection) the 16 teacher directions that captured 70.76% of fit energy retained just 2.40% of the assignment contrast.

[Per-subject overlap and shuffled distributions](evidence/neighborhoods.json) · [Implementation](../pk/neighborhoods.py)

## Five wordings of the same subject

The development diagnostic uses the same 512 subjects and the [five templates](../pk/popqa.py). For each model, take a subject's five vectors, subtract their mean, average squared lengths and divide by total centered variance on the 4,096 direct-view fit examples. The table summarizes the resulting 512 normalized values. Both models saw exactly the same five questions per subject.

| Model and block | Mean | 25th percentile | Median | 75th percentile |
| --- | ---: | ---: | ---: | ---: |
| Student 7 | 3.12% | 1.50% | 2.35% | 3.58% |
| Teacher 8 | 3.64% | 1.41% | 2.59% | 4.73% |

Apply the same direct-view rank-128 student → teacher fit to every wording. Correlate the signed residuals across subjects and projected coordinates for each pair of wordings. Each cell below is a Pearson correlation. The same subject appears in both vectors by design.

| View | 1 | 2 | 3 | 4 | 5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 0.948 | 0.989 | 0.938 | 0.974 |
| 2 | 0.948 | 1 | 0.945 | 0.976 | 0.955 |
| 3 | 0.989 | 0.945 | 1 | 0.935 | 0.978 |
| 4 | 0.938 | 0.976 | 0.935 | 1 | 0.943 |
| 5 | 0.974 | 0.955 | 0.978 | 0.943 | 1 |

Mean off-diagonal correlation was **0.958**. Comparing residual lengths across subjects also gave a high mean of 0.945 (range 0.916–0.983). A substantial part of the alignment error survives changes of wording. The vectors can share systematic subject or template effects. These correlations are distinct from calibrated measurement errors relative to a known true fact. They warn against treating paraphrases as independent samples in a Kalman update. Neither these values nor the variances establish a size law.

[Exact values and both matrices](evidence/deezx/metrics.json) under `variance-4096-512` · [Computation](../pk/diagnostics.py)
