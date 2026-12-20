# PoC 3 · Can a new fact cross models?

[Protocol](../docs/03-transfer.md) · [Input controls and per-subject scores](evidence/cpu-v2-direct.json)

**No reusable transfer demonstrated.** Across the CPU pilots the early mapped interventions never solved both assignments of any of the 32 pairs. A late readout changed some forced choices, with gray still ranked first every time for the strongest raw patch. The [GPU replication](#gpu-replication-of-the-direct-text-prerequisite) failed even with the true text in the prompt. This limits the conclusion to the studied task, sites and runtimes.

## What the student can do with text

The initial FP32 CPU run used the first 32 development subjects. Each appeared twice, once with each of two possible badge colors. The neutral prompt contained gray badges in both worlds. The numbers below count correct choices between red and blue. The paired result counts the subjects answered correctly under **both** assignments.

| Evidence available | Correct choices out of 64 | Both assignments correct out of 32 |
| --- | ---: | ---: |
| Student, neutral | 32 | 0 |
| Student, true text | 56 | 25 |
| Teacher, neutral | 32 | 0 |
| Teacher, true text | 64 | 32 |

Both models reached the prespecified 85% direct-text minimum. The unchanged-state intervention and subsequent clean pass reproduced the original logits with a maximum absolute discrepancy of zero. We kept the zero-demonstration templates. The neutral student's answer can be the same in both worlds and still score 50%, which is why paired success matters.

## Does the student's own state carry the assignment?

Copy the informed student's own state into a second pass with the neutral prompt. At a subject site the vector was recorded before the question was appended. At a late readout site the model had already seen the question. These are different interventions.

| Student block and site | Correct choices | Both assignments | Unrestricted first token correct |
| --- | ---: | ---: | ---: |
| 5, final subject token | 33/64 | 1/32 | 0/64 |
| 7, final subject token | 32/64 | 0/32 | 0/64 |
| 10, final subject token | 32/64 | 0/32 | 0/64 |
| 5 + 7 + 10, full replacements | 32/64 | 0/32 | 0/64 |
| 5 + 7 + 10, one third of each displacement | 32/64 | 0/32 | 0/64 |
| 18, final question token | 56/64 | 26/32 | 0/64 |
| 22, final question token | 56/64 | 25/32 | 56/64 |

The best early intervention gained **1.56 percentage points** over neutral, below the 10-point development threshold. Even with no cross-model alignment error, the student seldom followed the new color from this token. The repeated gray text can compete with the patched state. This is evidence about the selected intervention, and it cannot rule out information at other tokens or a different neutral prompt.

The late readouts show why a binary choice alone is a weak usability test. At block 18 the correct color often outranked the other color, yet the model never emitted the target as its most likely first token. At block 22 it did so on 56 assignments. For these diagnostics the unrestricted column is a first-token measure. It is insufficient to claim exact completion accuracy.

**Run history.** The initial self-control job returned only generated text because the scorer had not received the two candidate strings. It was stopped before completion. All entries in this table come from the separate corrected `self-binary-d0` run. The pilot uses 32 independent subjects. It supports an engineering decision only.

## First teacher-to-student intervention

The first natural-fact rotation used 32 PopQA fit subjects regardless of recall, rank 16, teacher block 8, student block 7 and gain 1. The teacher saw each assignment. The student always read the same neutral rows. Neither model had the question when the subject vectors were captured.

| Intervention | World A | World B | Both | Correct first token | Mean signed change in log odds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neutral | 19/32 | 13/32 | 0/32 | 0/64 | 0 |
| Mapped informed state | 20/32 | 12/32 | 0/32 | 0/64 | −0.000067 |
| Mapped informed minus neutral | 19/32 | 13/32 | 0/32 | 0/64 | −0.000076 |

Each arm scored 32/64. All 32 subjects tied the neutral baseline in paired accuracy, giving an observed gain of 0 pp and a degenerate paired bootstrap interval of [0, 0] pp on these particular subjects. Every pair received a constant choice across the opposite assignments. The teacher solved both worlds for every pair, so that subset is identical. This is a wiring check. The rank, site and weak within-student control limit its interpretation. The full comparison still requires independent development subjects, in-domain anchors and the negative controls.

## What survived projection?

The [geometry diagnostic](../pk/geometry.py) measures the energy in each informed A minus informed B contrast. It sums squared lengths across the same 32 pairs before taking a ratio. The natural-fact PCA bases were learned from the separate 32 fit subjects. This was an exploratory analysis after seeing the pilot scores.

| At the selected blocks | Teacher 8 | Student 7 |
| --- | ---: | ---: |
| Fit energy captured by the 16 directions | 70.76% | 75.24% |
| Assignment contrast energy in those directions | 2.40% | 5.67% |
| Median contrast norm divided by neutral norm | 3.88% | 5.20% |
| Subjects with an exactly zero contrast | 0/32 | 0/32 |

Both models changed their vectors for every subject. The mapped teacher change had 1.26% of the energy of the student's own full change. The mean cosine between the two changes was 0.053. This comparison uses the informed student as a privileged diagnostic. In this sample, preserving variation across familiar entities preserved little of the variation induced by the randomized fact. A filter restricted to the retained basis cannot reconstruct a component outside that basis. This observation still leaves open whether a different fit distribution, rank or site would help.

The two-arm pilot took 37.3 seconds for 128 student passes and 4,092 input tokens. The peak process footprint was 2,379 MiB. Those costs exclude the separate baseline and state collection stages.

## Fitting on neutral badge records

With 32 background badge pairs, cycling through the first four wordings, the same rank-16 teacher and student bases retained 72.51% and 75.71% of their neutral fit energy. They retained only 3.30% and 7.50% of assignment contrast energy. The mean cosine of the mapped and true student contrasts was 0.040. The mean signed log-odds change was +0.000074 for the raw key and −0.000106 for the difference. Both methods scored exactly 32/64 with 0/32 correct pairs and 0/64 correct unrestricted first tokens. Their world A and B totals matched the corresponding rows of the natural-fit pilot. No new subjects were evaluated by this comparison.

[Metrics and map settings](evidence/cpu-v2/metrics.json) · [Per-subject predictions](evidence/cpu-v2/predictions.parquet)

## When the teacher has seen the question

The following cross-model interventions used the last token of the direct question. Each fit used 32 neutral synthetic examples, rank 16 and gain 1. The sites are one-based block outputs.

| Teacher → student | Method | World A | World B | Overall | Both worlds | Correct first token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 21 → 18 | Raw key | 21/32 | 11/32 | 32/64 | 0/32 | 0/64 |
| 21 → 18 | Difference | 17/32 | 13/32 | 30/64 | 0/32 | 1/64 |
| 25 → 22 | Raw key | 20/32 | 21/32 | 41/64 | 9/32 | 0/64 |
| 25 → 22 | Difference | 23/32 | 17/32 | 40/64 | 8/32 | 1/64 |

The strongest raw patch put `gray` or `Gray` first on **all 64** assignments. It only changed how the model ranked the two alternatives below that token. Huyole (pair 1283) illustrates the distinction. The binary answer followed blue in A and red in B, but the most likely word remained gray. For Zigolu (pair 1280), the binary answer stayed blue in both worlds.

The same neutral fit captured 7.02% of teacher assignment contrast energy at block 25. The mapped change had 19.51% of the energy of the student's own contrast at block 22, with mean cosine 0.067. A more visible change in a forced choice after reading the question cannot qualify a delayed-question subject intervention for weight editing.

### Controls on the best late patch

| Method at 25 → 22 | Correct choices | Both worlds correct |
| --- | ---: | ---: |
| Same subject, raw | 41/64 | 9/32 |
| Reverse assignment | 23/64 | 0/32 |
| Permuted subject pairs, colors balanced | 31/64 | 5/32 |
| Symbol-only change | 32/64 | 0/32 |
| Shuffled fit correspondence | 32/64 | 0/32 |
| Native | 32/64 | 0/32 |
| Matched noise, mean of five draws | 31.8/64 | 0.6/32 |

The gain over the strongest negative was +14.06 pp with a descriptive group-bootstrap interval of [+1.56, +21.88] pp. Against native there were 9 wins, 0 losses and 23 ties. The reverse-world comparison produced 18 binary flips, all in the expected direction. These are two directions for each of nine subjects.

The **paired success gain** over the permuted example control was +12.5 pp, with interval [−9.38, +34.38] pp and 9 wins, 5 losses and 18 ties. The lower endpoint fails the positive-benefit criterion. These same 32 pairs also selected the best late arm, so these intervals cannot support a confirmatory claim. The control rerun took 256.0 seconds. The primary question about reuse remains separate.

### Early negative controls on the natural-fact map

For both the raw and difference arms, native, permuted pairs, irrelevant symbol changes, opposite assignments and five-draw matched noise each averaged 32/64. The refitted map with shuffled training correspondences got 33/64. Both aligned arms therefore scored −1.56 pp relative to the strongest control, with a descriptive paired interval of [−4.69, 0] pp. Neither intervention had a paired success. The direct-control runs took 348.7 s for the raw key and 298.5 s for the difference.

### More natural anchors

The 256-anchor, rank-32 pilot used the same frozen 32 development pairs and 8 → 7 site. The raw key scored 32/64 and the difference 31/64. Neither answered both assignments correctly for any subject or produced the target as the most likely first token. The teacher subspace retained 4.64% of assignment contrast energy. The mean cosine with the informed student contrast was 0.066. Increasing the fit count and rank together did not yield a positive pilot result. These two changes cannot be attributed separately.

## GPU replication of the direct-text prerequisite

**The BF16 task failed its entry check.** This run used an RTX 3090, the same two model revisions, the same 32 pairs, 64 assignments and the same zero-demonstration prompts as the CPU pilot. Both checkpoints passed SHA-256 verification. On this runtime the student achieved 53/64 (82.81%) with true evidence, below the fixed 85% minimum. The only permitted prompt repair adds the two [prespecified demonstrations](../pk/worlds.py).

| Prompt | Student direct | Student both | Teacher direct | Teacher both | Neutral, each model |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero demonstrations | 53/64 | 23/32 | 64/64 | 32/32 | 32/64 |
| Two demonstrations | 32/64 | 16/32 | 41/64 | 16/32 | 32/64 |

Maximum identity discrepancy was zero across both models and both prompts. The repair failed. Under the protocol this stops synthetic transfer on the GPU run before the map grid or sealed test. It leaves task solvability as a confound. The CPU and GPU runs differ in arithmetic precision, hardware and runtime. The observed difference cannot be attributed to precision alone. No further demonstrations, cherry-picked subjects or lower threshold were tried.

The [zero-demonstration records](evidence/deezx-direct.json) and [two-demonstration records](evidence/deezx-direct-demo.json) include the exact first example in each condition, tokens and subject offsets under `models.S.example` and `models.M.example`. Encode the JSON strings as UTF-8, preserving each newline. Both models received the same string. The demonstration prefix is `DEMOS` in [the prompt generator](../pk/worlds.py).

## Did subtracting the neutral state help?

These paired checks reuse the same 32 FP32 development subjects with gain 1. Each subject contributes its mean correctness across the two assignments. Positive differences would favor subtraction. Intervals are descriptive, with 10,000 subject resamples.

| Anchors and site | Difference minus raw, pp | 95% interval, pp | Wins / losses / ties |
| --- | ---: | ---: | ---: |
| 32 natural, 8 → 7 | 0 | [0, 0] | 0 / 0 / 32 |
| 32 neutral records, 8 → 7 | 0 | [0, 0] | 0 / 0 / 32 |
| 256 natural, 8 → 7 | −1.56 | [−4.69, 0] | 0 / 1 / 31 |
| 32 neutral records, 21 → 18 after question | −3.13 | [−7.81, 0] | 0 / 2 / 30 |
| 32 neutral records, 25 → 22 after question | −1.56 | [−10.94, +9.38] | 5 / 6 / 21 |

The strongest late raw key achieved mean signed log odds +0.1066 and signed reversal +0.2133. The late difference gave +0.1033 and +0.2065. No comparison reached a 3 pp point advantage for subtraction. The full finalist comparison, including interpolation, remains unevaluated.

## Decision and scope

The CPU work is a 32-pair pilot under the local limit. The GPU branch stopped at the direct-text prerequisite. The CPU passed that particular check, so the GPU failure cannot establish that all variants would fail in FP32. The 256-pair development grid, its engineering stop and the sealed 512-pair transfer comparison were never reached. No site is eligible for model-state fusion or persistent writing.

| Task | Evidence |
| --- | --- |
| Direct badge color | Binary results and unrestricted first token above. No full-line greedy match or outside-choice generation estimate. |
| Reworded question | No eligible candidate. Reuse unmeasured. |
| Unchanged symbol | Irrelevant-symbol change was a negative control. Preservation on a symbol question remains unmeasured. |
| Code rule, bare prompt and text retrieval | No code ceiling or compositional score, bare-prompt result or matched retrieval-cost comparison. |

A new study should first verify that a student state captured before the question can reliably change the freely generated answer when copied back into the student. The current late readout does not establish that capability.
