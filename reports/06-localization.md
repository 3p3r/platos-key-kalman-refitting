# Where does changing a fact affect the answer?

[Design](../docs/06-localization.md) · [Decisions](../PLAN.md#decision-log) · [Numerical adapter check](07-analytic-lora.md)

**The student used the two color positions. The final name token alone never produced the right first word.** Copying the whole evidence region worked better than copying just the color words. The color change measured at the final name token also depended strongly on row order. These observations concern a small, synthetic, within-model pilot.

## What changed

We revisited the same 32 pairs in the [CPU transfer pilot](03-transfer.md) with Qwen2.5-0.5B in FP32. Each person had a red or blue badge, with opposite assignments in worlds A and B. The student received the same gray badges in both. We copied selected vectors from a separate informed pass of **that same student** before the question. This removes translation error as an explanation for the results. Neither the previous GPU task failure nor any of the frozen test decisions was reopened.

The two color positions always cover both people in row order. The patch never selects the correct row using the answer. We used one-based block outputs, no demonstrations, unit replacement gain and no decoding cache. Only the positive readout control had access to the question when its vector was saved.

![Correct choices and unrestricted first tokens across student interventions](evidence/site-comparison.png)

## Which positions were sufficient?

All counts use 64 assignments within 32 independent groups. Forced choice compares the log probabilities of the two allowed colors. “Both” counts groups where this choice was correct under both assignments. First token checks whether the highest-probability unrestricted token was the correct color. All unmarked interventions use block 7.

| Intervention | Forced choice / 64 | Both / 32 | First token / 64 |
| --- | ---: | ---: | ---: |
| Neutral text | 32 | 0 | 0 |
| True evidence in text | 56 | 25 | 56 |
| Final name token | 32 | 0 | 0 |
| Final name token, block 22 | 32 | 0 | 0 |
| Whole record line | 31 | 0 | 0 |
| Two “badge” tokens immediately after the colors | 32 | 2 | 1 |
| Evidence rows excluding the colors | 34 | 3 | 1 |
| **Two color tokens** | **49** | **22** | **49** |
| Only the 16 natural principal directions at the colors | 36 | 4 | 0 |
| Only the orthogonal remainder at the colors | 47 | 21 | 47 |
| Whole evidence region, excluding the record line | 55 | 24 | 55 |
| Question readout, block 22 | 56 | 25 | 56 |
| Symbol-only change at color positions | 32 | 0 | 0 |
| Norm-matched noise at both colors, mean of five | 32.2 | 0.2 | 1.2 |
| Opposite world's color states | 15 | 5 | 15 |

Against the strongest of neutral, symbol-only and mean noise in each of 10,000 paired draws, copying both color states gained **26.25 percentage points** in forced choice [12.19, 38.44] and **74.69 pp** in unrestricted first-token accuracy [60.94, 86.88]. These are descriptive intervals on development groups. Noise draws matched each position's change norm separately. Swapping the supplied world is a direction check. No nonliteral pre-question site met the rule for inclusion in the complete-line follow-up.

The original natural-fact basis was fit on 32 different PopQA subjects. Its top 16 student directions contained only **4.81%** of the squared difference between the two color assignments at the literal sites. At the final name position the corresponding number was **5.67%**. The projection and complement interventions split the change from neutral without renormalizing either part. The complement has 880 dimensions and a larger norm. This experiment cannot identify a minimal set of useful directions or attribute the difference solely to orientation.

The two following “badge” tokens changed substantially. The ratio of contrast norm to neutral norm pooled across cases was 0.440 at those positions versus 0.676 at the colors. Their low behavioral score shows why selecting a site using only the size of its change can be misleading.

## Does the direction follow the fact or the row?

We first oriented each cached contrast from blue to red for the queried subject. At the student's block 7 name position, the mean cosine between contrasts for different pairs was −0.013 overall, +0.432 within first-row queries and +0.492 within second-row queries. At teacher block 8, the corresponding values were −0.010, +0.421 and +0.431. That pattern motivated a controlled within-pair check.

We reversed the order of the evidence lines, keeping the two names, each person's color and symbol, the queried person and the question fixed. For each pair, compare the A-minus-B vector before and after line reversal. Multiplying both vectors by the same sign to orient them red-minus-blue gives the same cosine.

| Student position | Block | Median cosine after reversing rows | Negative / 32 |
| --- | ---: | ---: | ---: |
| Final name token | 5 | −0.833 | 32 |
| Final name token | 7 | −0.828 | 32 |
| Final name token | 10 | −0.678 | 32 |
| Final name token | 18 | −0.722 | 32 |
| Final name token | 22 | −0.754 | 32 |
| Last question token | 18 | +0.043 | 15 |
| Last question token | 22 | −0.036 | 17 |

The angle exceeded 90° at every measured pre-question depth for all 32 pairs. This is consistent with a strong order-dependent component. Other information could coexist with it. At the last question position the median was close to zero, which also falls short of stable alignment. Reversing the rows reduced direct-text forced-choice accuracy from 56/64 to 53/64. This layout variation is diagnostic only.

## Could one patch answer questions about both people?

For every assignment we captured both color states together and held them fixed. We then separately asked about the original name and its partner, using identical neutral evidence rows. We did the same for a patch containing the full evidence region. As a causal decoder, the student cannot see the later queried name when producing either of these earlier evidence representations. We verified that token IDs through the end of the rows were identical across the two names. Every newly generated token used the same original patch positions. We greedily decoded the entire first line, up to 12 tokens, and checked exact normalized color strings.

We added the full-region comparison after it scored 13/16 forced choices on the first eight groups versus 10/16 for the two colors. This positive control was exploratory. All 32 groups, including those eight, appear below.

| Evidence available to the student | First row / 64 | Second row / 64 | Correct lines / 128 | Both people right in a world / 64 | Both people right in both worlds / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neutral gray rows | 0 | 0 | 0 | 0 | 0 |
| Two color states | 64 | 30 | 94 | 30 | **9** |
| Whole evidence region | 64 | 46 | 110 | 46 | **18** |
| Original true text | 64 | 47 | 111 | 47 | **20** |

On the original name alone the two-color patch scored 49/64 complete lines. On the partner it scored 45/64. It produced the same color for both people in **34/64 worlds**. This also happened on 18/64 worlds with the full evidence region and 17/64 with true text. The original task already favors the first row. Always answering with the first row's color would score 64/128 and never get both people right.

The full region gained **12.50 pp [7.03, 17.97]** over the two color positions. It won on 14 groups, lost on zero and tied on 18 after averaging the four answers in each group. The two-color patch trailed true text by 13.28 pp [7.81, 19.53] in absolute deficit. The 128 answers represent only 32 independent groups. These are paired descriptive intervals on the same pilot. Similar totals for the full region and text cannot establish equivalence.

### Two examples

- **Hucove and Zihuta, group 1292.** Hucove was listed second. The two-color patch answered blue for Hucove and red for Zihuta in A. The answers switched in B. All four were correct.
- **Huhulu and Suyoba, group 1297.** Huhulu was listed first. The same intervention gave blue for both people in A and red for both in B. A check on Huhulu alone would have counted this as a perfect transfer. Copying the whole evidence region got all four answers right.

## What to carry forward

The two explicit color positions carry causal information. The rest of the evidence adds value when those positions are present, even though copying the remainder alone rarely puts the right word first. Copying a larger region also copies more of the original context. This finding cannot identify a unique storage location or a minimal representation. The fact-dependent change at the name token looks strongly sensitive to order and was insufficient in the tested single-token patches.

For [a gradient-free LoRA](07-analytic-lora.md) the unresolved question is how to elicit the right change from a subject when the answer words are **absent**. The two successful patches both operate at positions where the student was explicitly given the word gray. A query without those slots has no obvious place to apply the same intervention. The next useful control would remove the competing color words and require the *same* subject-derived intervention to work across prompts, reversed row order and a question about the other person. Keep that task separate from permanent edits and from the gated cross-model study.

## Integrity and cost

The 32 groups cover 16 original first-row queries and 16 second-row queries. Identity and hook removal gave zero maximum logit difference. The cached block 7 subject states matched fresh prefix passes bit for bit in the neutral and both informed conditions. The earlier final-name block 7 and post-question block 22 predictions and choice scores reproduced within tolerance. The export rechecked layouts for all 32 original orders and all 32 reversed orders. The previously stored comparisons used the original order. The reordered evidence required new student passes.

The run `20261219T0340Z-sites` used a single FP32 student on CPU. The profile required 1,472 forward calls over 46,290 tokens in 466.4 seconds of case scoring. Complete lines required 960 calls over 30,882 tokens in 317.2 seconds. The logged peak was 2,377 MiB RSS. Case scoring excludes loading. No additional teacher call, model edit, training, remote job or test access was needed. The companion geometry tables reuse the existing teacher cache.

[All responses and patch norms](evidence/site-records.json) · [Aggregated scores, controls, locations and costs](evidence/site-metrics.json) · [Reproduction instructions](../docs/reproduce.md#within-student-localization-follow-up)
