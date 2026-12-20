# PoC 5 · Does a weight edit survive and save work?

[Plan](../PLAN.md) · [Shared protocol](protocol.md) · [Transfer](03-transfer.md) · [Fusion](02-fusion.md)

**Question.** Can we write an effective teacher-derived change into the student's weights without gradients, retain other answers and reach a target quality more cheaply than conventional distillation?

## Entry and scope

Require a **single subject block** that meets the transfer and reuse criteria in PoC 3. Use its frozen single-block finalist. A PoC 2 alternative at that block is eligible only if it independently passes those criteria on its own reserved groups. Prefer the lower development cost in teacher forward tokens among eligible methods, then higher development accuracy. If only a multi-block patch works, defer this single-block edit. Changing the weights is a learning operation even when no gradients are computed.

Generate fresh pairs and assignments by the [two-world protocol](03-transfer.md) using the four-syllable pool. Exclude every name used in earlier studies. Use exactly one random assignment per pair for editing. Keep the other assignment only for a separate counterfactual check on an isolated development copy. Never write both worlds to the same student. Keep the student's neutral prompt and one unqueried subject per pair. Write one fact per queried subject. No evaluation question or gold completion enters the activation-derived weight update.

| Workload | Scope |
| --- | --- |
| Development | 100 fresh facts for choosing settings, with the first 10 as the initial feasibility check |
| Confirmation | First confirm 100 facts on a fresh stream. In the deferred scale extension use three disjoint streams with nested prefixes of 10, 100, 1,000 and 10,000 facts each. No local stream goes past 100. |
| Preservation | Up to 512 confirmation and 256 development PopQA groups from the [reserved pool](protocol.md#real-facts), plus 512 untouched synthetic groups per stream and the unchanged attribute of edited subjects |

Use seed 1729 for the initial confirmation and 2718 and 31415 for later streams. Allocate names without replacement across streams before sampling any assignments. Use stage `edit-dev` for the separate development stream. The intended edits are known at write time. The tests measure generalization to new prompts about those facts and preservation of other knowledge. They are distinct from generalization of the map to unseen subjects. Freeze the editor before confirmation. Do not select an easy subset of edits by observing test success. Use the development preservation pool for all tuning and the separate confirmation pool for reporting.

## First ten facts

1. Start from a pristine copy of S. At the chosen block capture $a_i$, the input to the MLP down projection at the chosen subject token on the unchanged neutral prompt. Let $W_0$ be that projection, with shape $d_{\rm model}\times d_{\rm ff}$. Cache all features using the unedited model.
2. Derive $d_i$ from the selected intervention. For a replacement use the proposed post-block vector minus the unpatched residual. For a difference use the scaled mapped delta. Apply any frozen gain exactly once. At one block the down projection contributes additively to the residual. Verify on development that adding $d_i$ to its output at that position reproduces adding $d_i$ to the block output. A failed comparison invalidates this edit site.
3. Compute a low-dimensional update using the equations below. Apply it once to a copy of $W_0$. This affects every token using the projection. Measure both the error on the desired change and behavioral damage elsewhere.
4. Save a new standalone checkpoint. End the process. Reload with the ordinary model loader in a clean process, with the teacher, captured features, retrieval store, evidence, extra adapters and hooks absent. Evaluate neutral prompts from IDs alone. Compare the saved weight checksum and predictions with the in-memory edited model.
5. **Engineering stop.** If none of the ten edited predictions improves despite effective activation patches, inspect projection error, numeric precision and feature similarity. If more than 5 pp of initially correct development preservation answers break, try the predeclared regularization grid before scaling. If no setting passes, end this branch. Ten facts are a feasibility check only.

## Sequential update

Use an uncentered truncated SVD of down-projection inputs from the fit prompts to obtain $B\in\mathbb{R}^{d_{\rm ff}\times r}$ with $r=\min(256,\mathrm{rank})$. Use the root mean squared projected vector norm $c$ on these prompts to define $x_i=B^\top a_i/c$. Reject zero $c$. Keeping the transform linear lets us fold the result into a bias-free weight. Set

$$
W_{\rm edited}=W_0+A B^\top/c,\qquad A\in\mathbb{R}^{d_{\rm model}\times r}.
$$

The desired correction is $A x_i\approx d_i$. Use the same fit prompts to estimate $C_0=\frac{1}{n}\sum_j x_j x_j^\top$ on unrelated subjects. Start $A=0$, $P=(\lambda I+\gamma C_0)^{-1}$. The second term penalizes large changes on common feature directions. Start with $\lambda=0.1$, $\gamma=10$. Develop over $\lambda\in\{0.01,0.1,1\}$ and $\gamma\in\{0,10,100\}$.

For edit $i$, use noise variance $v_i=1$ as the baseline. For the uncertainty variant use the trace of calibrated fusion covariance divided by its calibration median, clipped to $[0.25,4]$. If variance is constant, omit that duplicate arm. If no valid uncertainty signal exists, use the unit baseline. Avoid inferring confidence from whether an evaluation answer is correct.

$$
k_i=\frac{P x_i}{v_i+x_i^\top P x_i},\qquad
A\leftarrow A+(d_i-Ax_i)k_i^\top,\qquad
P\leftarrow P-k_i x_i^\top P.
$$

Compute the gain from the old $P$. Maintain symmetry in FP64 and stop on nonfinite values or loss of positive definiteness. Keep a single $r\times r$ covariance shared across output rows. At each checkpoint materialize the correction from **the original weights**. Never add a cumulative correction to an already edited matrix.

With fixed inputs, zero process noise and no forgetting, the batch solution is

$$
A_{\rm batch}=\left(\sum_i d_i x_i^\top/v_i\right)
\left(\lambda I+\gamma C_0+\sum_i x_i x_i^\top/v_i\right)^{-1}.
$$

Solve by Cholesky. Require relative Frobenius difference below $10^{-5}$ in FP64 before model casting at 10 and 100 edits using denominator $\max(1,\|A_{\rm batch}\|_F)$. Repeat a reversed ordering of the same edits. Equivalent estimators do not constitute independent evidence for Kalman superiority. Measure the incremental cost of incorporating additional facts without refitting the entire history.

## Comparisons and budgets

Use identical fact IDs, checkpoints, evaluation prompts and precision. Report separately which arms consume ground-truth text, teacher-generated labels, soft logits, activations or external storage. Choose the development setting with highest held-out wording accuracy among those meeting preservation limits, then lower cost. Lock settings by 100 development edits.

| Comparator | Fair use |
| --- | --- |
| Unedited S | Native performance and existing errors |
| Online intervention and cached displacement | Verify the signal remains useful. Charge retrieval, storage, hooks and any live teacher work. |
| Text lookup | Supply the original two rows using the same exact subject lookup as for cached vectors. Report serialized bytes and extra prompt tokens. |
| Batch ridge, unit-noise sequential update and shuffled targets | Check the estimator, value of uncertainty and fact specificity. Shuffle within the same relation across subjects. |
| Existing closed-form editing | Adapt [Plato's Imprint](https://github.com/divergentlabsxyz/platos-imprint) with pinned code and the same subjects if compatible. Log all deviations, such as a single layer. Label a proxy explicitly. Without a matched run leave superiority to this method unresolved. |
| Conventional distillation | Train a [LoRA](https://arxiv.org/abs/2106.09685) student on the same teacher-informed direct query distribution. The student sees the neutral prompt. Match teacher probabilities over the two answers by KL at temperature 1. Separately compare cross-entropy on the teacher's greedy binary choice. |

For the LoRA comparisons start each prefix from S, apply rank 8 with scale parameter 16 and dropout 0 to MLP down projections, effective batch 8 via gradient accumulation with physical batch 1, AdamW with zero weight decay and learning rates $10^{-4}$ and $5\times10^{-4}$. Evaluate development checkpoints after 1, 3 and 10 passes. Merge adapters before clean reload. Use the same number of available teacher views as the chosen method and report a single-view cost reference. If several views are used, average their answer probabilities before supervising the student. Tune on development only. These are task-specific baselines. A negative result against them is informative. A win applies to these configurations only.

## Measure retention and cost

At each prefix measure unrestricted exact match, direct binary accuracy, accuracy on the unseen question wording, the code task where applicable, and the unchanged symbol. Evaluate the same first ten edits after every subsequent batch, then each earlier cohort. Include untouched synthetic subjects, the other member of each pair and the reserved natural set. Report the fraction of previously correct answers broken, as well as net accuracy. For unqueried partners with a hidden color, measure change from native behavior and unintended preference for the edited subject's color. Do not assume they should know an unseen assignment.

Count teacher and student inference, map fitting, failed attempts, calibration, vector extraction, matrix solves, training, checkpoint serialization and serving separately. Compare cold-start and repeated incremental wall time on identical hardware. Include cache construction once in cold-start cost, and report data volume, peak memory, bytes per fact, number of trainable parameters and GPU-seconds. Report realized timings and per-prefix method costs separately from research and tuning overhead. Do not extrapolate a speedup from the absence of gradients.

**Scale decisions.** The first 10 are diagnostic. At 100 and beyond require at least 10 pp gain on the held-out wording over the stronger of unedited and shuffled edits, with the shared interval rule. Preserve at least 98% of formerly correct natural answers, limit symbol accuracy loss to 3 pp and allow at most 5 pp loss on earlier cohorts since their first evaluation. Require at least 100 formerly correct natural examples before claiming preservation. Report undersized cohorts descriptively. Stop scaling an arm on a failed guardrail. If uncertain, report the last supported scale.

**Speed claim.** Require at least 25% lower measured total cold-start cost in GPU-seconds at the same edit count versus the cheapest qualifying distillation baseline, with the lower endpoint for held-out accuracy difference above −2 pp and all preservation guardrails met. Report CPU time and elapsed time too. When no baseline reaches target quality, report quality at matched cost and leave the speed ratio open. Compare each stream separately. Use paired subject intervals conditional on each edited model and show the full range across streams. Three streams cannot establish generality across model families.

**Deliverable.** A plot of acquisition, old-fact retention, preservation and total cost against edit count. Include the largest supported prefix, reload evidence, results for all controls, answer-only versus reusable knowledge findings and any failure that stopped scaling.
