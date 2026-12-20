# Ten teacher answers in a gradient-free LoRA

[Open the 142-trial explorer](answer-lab.html) · [Replayable evidence](evidence/late-adapter.json) · [Reproduce or try a question](../docs/reproduce.md#ten-answer-adapter) · [First protocol](../docs/08-answer-adapter.md)

**We wrote ten answers from Qwen2.5-1.5B into a removable adapter for Qwen2.5-0.5B.** An independent loader reproduced all ten original answers. The adapter answered 20/20 reworded questions correctly and changed 30/42 unrelated answers. A second check for the subject reduced that last count to zero, then failed when a familiar name appeared as a distraction. Keep this as a demonstration. Do not use it as an always-on general knowledge update.

## What crossed between the models

The larger model supplied **text**. The smaller model supplied every feature used to fit the weights. We chose the first ten development rows where the earlier BF16 teacher matched a PopQA alias and the BF16 student missed, after inspecting the candidate list. There were 21 such cases among 512. This selects a favorable contrast. Gold aliases were used to select rows and evaluate completions. They did not supply replacement strings in the solve.

We used the whole teacher line, including multi-token names, as supervised data. No optimizer or backward pass ran. The student base file stayed unchanged. At inference, the always-on version takes only the normal prompt, the student and its saved adapter. It needs no teacher, fact store, prompt-specific hook or evidence passage. The two optional switches add inference logic. The original [pre-question transfer gate](05-persistence.md) remains closed. This branch explicitly fits behavior **after seeing the question**.

## 08 · Fresh generations

The CPU rerun used FP32. The native student now answered the Illinois question correctly, so we kept that success in the denominator. Every condition generated its own first line greedily, stopping at a newline, EOS or 12 tokens. The questions used the standard two unrelated examples unless otherwise stated.

| Question set | Original | Rotated labels | Always on | Boost check | Both checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original questions, included in fitting | 1/10 | 0/10 | 10/10 | 10/10 | 10/10 |
| Three fitting views, including original | 4/30 | 0/30 | 30/30 | 30/30 | 30/30 |
| Two withheld wordings | 4/20 | 0/20 | **20/20** | 20/20 | **20/20** |
| New questions without demonstrations | 1/10 | — | 10/10 | 9/10 | 9/10 |
| Bare name, agreement with original fact | 0/10 | 0/10 | 5/10 | 2/10 | 2/10 |
| Other subjects, same property | 1/10 | 0/10 | 0/10 | 0/10 | 1/10 |
| Other development subjects | 7/32 | 5/32 | 4/32 | 5/32 | 7/32 |
| First letter of edited subject | 9/10 | — | 9/10 | 9/10 | 9/10 |
| Unrelated target with edited distractor | 1/10 | — | 0/10 | 0/10 | 0/10 |

Four fitting rows were repeated wordings, leaving 26 unique prompts. All 20 withheld prompts were distinct and absent from the fit. They concerned the **same ten subjects** and used the same family of templates. The short questions were written after viewing early examples. A bare name has no unique correct completion. Dashes mean the comparison did not run.

The reworded advantage over the stronger control was **+80 percentage points**, with a descriptive paired 95% bootstrap interval of +50 to +100. Eight subjects improved over native, two tied and none lost. The interval resamples ten subjects with replacement, averaging both wordings first and reselecting the stronger control on each of 10,000 draws. Selection effects and dependence on this one adapter remain outside the interval. No confirmation set was opened.

To check that fitting actually conveyed the supplied association, we rotated complete teacher answers by one row and repeated the solve. That adapter generated the deliberately assigned wrong line on **30/30 fitting trials and 19/20 rewordings**. For example, it answered “singer-songwriter” for the author of One Piece. Good recall of a supplied answer can faithfully reproduce a mistake.

### How the adapter was calculated

The last MLP down projection in block 24 adds directly to the final residual. For each supervised position we recorded its input $x_i$ and the pre-normalization residual $h_i$. We used the final answer token boundary and all successive prediction positions, including the newline. In a teacher-forced pass each position could see only earlier tokens. The held-out evaluation used fresh free generation.

For the desired next token $t$, let $u_t$ be its output embedding multiplied elementwise by the final RMSNorm gain. We asked for the residual change

$$d_i = u_t\,\frac{(12 + \max_j l_j - l_t)\,\mathrm{RMS}_\epsilon(h_i)}{\|u_t\|^2}.$$

Here $l$ is the student's unedited logit vector at the position. This approximates a target boost while ignoring changes to normalization and competing tokens. We tested the resulting outputs directly. We projected the input keys away from the row span of 192 unrelated anchor positions from 32 fit subjects. Let $Z$ be the projected training rows, $C$ the scalar multipliers of the target directions in one column per token, and $B$ those directions as columns. We used

$$A=C^\top (ZZ^\top+\lambda I)^{-1} Z,\qquad W' x = W x + B A x.$$

The ridge penalty was 0.001 times the median squared projected key norm. The [solver](../pk/late_solve.py) uses a Cholesky solve. All positions receive the same [LoRA](https://arxiv.org/abs/2106.09685) contribution with unit scaling. Among 108 target positions there were 27 distinct target tokens, giving width 27, **155,520 FP32 parameters and 622,376 bytes** in the weight file. The ten answer strings themselves took only 122 UTF-8 bytes, excluding names and indexing. This is an expensive way to store ten strings.

The realized correction differed from the requested fit changes by 0.00959 in relative norm. Dense and factored actions agreed to 8.4 × 10⁻¹⁶ in FP64. A zero correction and removal left the sampled logits identical. Recomputing the solution from features, loading serialized factors in a separate process and attaching through [Hugging Face PEFT](https://huggingface.co/docs/peft/v0.17.0/en/developer_guides/checkpoint) 0.17.1 produced identical greedy token sequences for all ten canonical questions. We used the small local wrapper for the wider evaluation.

## 09 · Does an answer stay attached to the right question?

On the 42 other subjects, always-on answers changed 30 times, with four losses among eight initially correct and no gains. The advantage over the stronger of native and rotated controls was −9.52 pp [−19.05, −2.38]. Three sports questions switched to “Ice hockey.” The change rate includes wrong-to-wrong changes. The low denominator of correct originals makes even perfect observed preservation weak evidence.

On ten [other questions about the same names](../docs/09-trigger.md), four lines changed. Asked about the continent containing Orthez, the native student produced “Africa” and the adapter produced “France,” repeating its supplied country answer. We did not assign truth labels to this set. Only one new exact echo occurred across those ten and ten first-letter questions, below the two-echo threshold for the proposed additional fit. The spelling answers were unchanged. Both versions answered C for Province of Cremona, where we required P.

## 10 and 11 · When should the adapter stay off?

The [first switch](../docs/10-selective.md) uses the largest estimated boost among columns of $B$, before decoding. It activates above or at six logits, half the fitting margin. The rule is specific to this factorization and has no probability interpretation. It reduced normalized output changes from 30 to 10 on the 42 controls. Three formerly correct answers still broke. The unrelated sports question about Stavros Stathakis scored 14.68, higher than many correct triggers.

The [second switch](../docs/11-address.md) requires agreement between two signals. A block 7 detector must recognize one of the edited subjects somewhere in the prompt. At block 24 the boost for **that subject's first answer token** must reach six. This inference path uses an extra 39,680-byte detector. We fit it with the static Kalman update, also called recursive least squares, using 30 labeled subject positions and 32 negative anchors. It does not receive a subject index or a name string at inference. Its weights agreed with batch ridge to 1.04 × 10⁻¹⁵ in relative norm. Reversing the order changed them by 1.23 × 10⁻¹⁵.

| Policy | 42 unrelated prompts changed | Previously correct lost | 20 rewordings correct | Wrong echoes on 10 distractors |
| --- | ---: | ---: | ---: | ---: |
| Always on | 30 | 4/8 | 20 | 6 |
| Peak boost | 10 | 3/8 | 20 | 4 |
| First answer token boost alone | 10 | 3/8 | 20 | 4 |
| First token and literal name | 0 | 0/8 | 20 | 4 |
| First token and learned subject detector | **0** | **0/8** | **20** | **4** |

The extra subject check accounted for the improvement. **Literal name matching made identical decisions on all 142 trials.** This provides no evidence that a Kalman estimator outperformed a simpler lookup. Both checks together missed the short Bruce Cockburn question and still gave “France” for the continent prompt.

The ten distractors were a stronger test. We prefixed each same-property neighbor question with a request to ignore a particular edited name. For example, “Ignoring André Racicot, What sport does Stavros Stathakis play?” changed from “football” to “Ice hockey.” This broke the only correct original answer among these ten. A recognized mention is insufficient to identify the target of a question.

The serving rules choose one model before the first generated token and stick with it. We measured every score on a clean prompt and reused the corresponding complete greedy trace for each decision. We also checked eight live traces for the first switch and six for the subject detector. All matched token for token. Neither switch is included in a standard PEFT load.

## Cost and decision

The CPU pilot used one resident 0.5B student, two numerical threads and batch one. Logged study stages took 582.5 seconds in total, including loads, controls and diagnostic checks, with 1,932 calls, 73,431 input tokens across full-prefix passes, and peak RSS of 2,418 MiB. The shared extraction stage took 60.2 seconds and included both label orders and all anchors. The true-label factor calculation alone took 0.040 seconds on this run. These times exclude interpreter startup, offline reporting and a separate user-command smoke test. Historical teacher outputs came from the prior 512-subject development run, which recorded 103,916 teacher input tokens across 2,593 calls including scoring. Its ten selected teacher records accounted for 2,245 tokens. No new teacher run or remote job was needed.

**Keep the ten-fact cap.** The always-on adapter failed the preservation rule. The two-check diagnostic reused the development set and failed with distractors. No comparison with trained LoRA, text retrieval cost or matched distillation ran. We have a working supervised adapter and a way to measure its failure modes. Durable hidden-state translation, reliable knowledge acquisition across tasks and a training speedup remain open.

The next experiment should hold both mentioned names fixed while switching which one the question asks about. Compare the current trigger with a method that responds only to the requested subject and relation. Include unfamiliar aliases and an exact text-lookup baseline. Use fresh development subjects before investing in a larger write.
