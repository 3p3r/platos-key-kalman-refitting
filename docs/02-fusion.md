# PoC 2 · Can several observations beat one good one?

[Plan](../PLAN.md) · [Shared protocol](protocol.md) · [Transfer](03-transfer.md) · [Persistence](05-persistence.md)

**Primary question.** Do reliability estimates help us combine repeated observations of a *single* fact? A model can give a wrong answer deterministically. Its mistakes provide no independent samples until we define what varies. Our observations vary wording and, in the extension, donor identity.

## Choose one branch before opening its test set

1. Prefer the successful [PoC 3](03-transfer.md) subject intervention and the dedicated synthetic PoC 2 partition. Use the same map, depth, gain and question. Evaluate both assignments per pair. Collect the first four teacher wordings. Retain wording five as a robustness check. For multiple blocks estimate one state per block and keep the preselected total gain.
2. If synthetic transfer fails but the [PoC 1 rescue criterion](01-resolution.md#first-diagnostic) passes, use the PoC 2 PopQA split. Transfer the same subject into its native direct prompt using four donor views, with view five for the wording check. Use all subjects for the primary net accuracy and report rescues and breakage separately. This evaluates access to existing knowledge.
3. If neither route has a working signal, stop. Only in the deferred three-size extension add L to M, using a separate map per donor into the same S site. Collect five views per model for a 15-observation diagnostic including S. A student given the hidden fact in text is a privileged reference and cannot contribute to the deployed estimate. Disclose exactly which observations each arm receives.

## Specify the state and calibrate reliability

For the difference arm the state $x$ is the desired change in the student's projected coordinates for this fact. Each observation $z_j$ is the corresponding mapped teacher change before applying the fixed gain. For the replacement arm use the mapped state minus the unpatched student state instead. Use the same student prompt throughout. Represent changes in a common student basis from the fit partition. Preserve any component outside it by using exactly the same fixed residual policy for all methods. In the default reduced-rank replacement subtract the student's out-of-basis residual once at application time. In a delta intervention preserve it. Keep all uncertainty calculations in at most 128 dimensions.

Use calibration groups to estimate reliability. The synthetic reference $x^*$ is the student's own informed-minus-neutral change in view 1. For a natural recall experiment use the student's displacement to a correctly answered alternative view, the first successful view in order 2 through 5. Report the number of usable calibration groups and this selection bias. No such reference can be used during evaluation. If fewer than 64 groups are usable, pool variances across coordinates and label the result exploratory.

For each donor and view $j$, estimate the mean residual $b_j$ and diagonal sample variance $R_j$ of $z_j-x^*$ across calibration groups. Subtract $b_j$ from observations for **all** calibrated competitors. Also report the raw uncorrected mean. For each coordinate shrink its variance 20% toward the pooled variance for that coordinate and floor it at $10^{-6}$ times the mean pooled variance plus $10^{-12}$. Average the two synthetic worlds within each group when computing moment contributions. Report the cross-view residual correlation matrix and reliability versus actual answer success. Never treat a different wording as an independent fact.

## Start with simple estimators

Keep observations, site, gain and evaluation queries identical. Compare on the same groups and the same view order.

| Estimator | Rule |
| --- | --- |
| One view | Best fixed donor and wording on development, plus the original view 1 |
| Arithmetic mean | Average observations with equal weights |
| Scalar reliability | Average with weights inverse to the trace of each $R_j$ |
| Coordinate reliability | Batch precision-weighted average per coordinate |
| Static Kalman filter | Recursive precision update below |
| Correlation-aware estimate | If errors correlate, use the calibration covariance across views in a generalized least-squares average |

With $x_t=x_{t-1}$ and $z_t=x_t+v_t$, set process noise $Q=0$ and observation matrix $H=I$. Write $y_j=z_j-b_j$. Initialize $\hat x_1=y_1,\ P_1=R_1$ under a diffuse prior. For subsequent observations apply

$$
K_j=P_{j-1}(P_{j-1}+R_j)^{-1},\quad
\hat x_j=\hat x_{j-1}+K_j(y_j-\hat x_{j-1}),\quad
P_j=(I-K_j)P_{j-1}.
$$

Use elementwise divisions for diagonal covariance. Reset state per fact and world. Reconstruct the student displacement once and apply the frozen gain. For generalized least squares, pool the per-coordinate standardized residual correlations across calibration groups to estimate a view correlation matrix $C$. Shrink it 20% toward identity. For each coordinate use covariance $V_{ij}=C_{ij}\sqrt{R_{i}R_{j}}$ for that coordinate and weights proportional to $V^{-1}\mathbf{1}$ normalized to sum to one. Solve the linear system without an explicit inverse.

### What can actually count as a Kalman benefit?

Under these assumptions the recursive estimate equals the batch precision-weighted answer. See [the CMU notes on sequential models and recursive least squares](https://www.cs.cmu.edu/~epxing/Class/10708-19/notes/lecture-10/). An accuracy difference between these two equivalent implementations is a diagnostic failure. Before interpreting results, require relative L2 error below $10^{-5}$ in FP64 on development examples using denominator $\max(1,\|\hat x_{\rm batch}\|_2)$. Reverse observation order and require the same agreement. Equal variances should recover the mean.

A practical gain might come from **stopping early**. After each new observation, check the ratio $\mathrm{tr}(P_j)/\mathrm{tr}(P_1)$ and the normalized innovation $\sum_k(y_{jk}-\hat x_{j-1,k})^2/(P_{j-1,k}+R_{j,k})$ divided by rank. Stop after at least two views when the trace ratio is at most 0.5 and innovation is at most 1. Otherwise continue to four. Use the calibration trace to freeze the view order, lowest first, breaking ties by view index. Compare with always using 1, 2 and 4 views and with a rule that stops on raw vector agreement at the same development cost. Obtain that rule's cosine threshold by scanning 0 to 1 in 0.05 steps, closest mean view count first. Estimate actual skipped teacher passes by running the chosen policy without precomputing skipped views. Count both informed and neutral passes. Check empirical error coverage before calling the reported covariance calibrated.

## Decisions

- Pilot 64 development groups with 1, 2 and 4 views. If all fusion methods gain less than 2 pp versus the best single view and save no compute at matched accuracy, stop scaling fusion. If bias dominates, show whether calibration alone explains the gain.
- Freeze the most effective estimator on development. To advance a **reliability** claim require at least 3 pp over the strongest of the single view, calibrated mean and scalar reliability baselines under the shared rules. Report the equivalent batch result alongside the recursive result.
- For an **efficiency** claim require at least 25% fewer teacher forward tokens than the fixed four-view estimator, a paired accuracy difference with lower endpoint above −1 pp, and no competing fixed or agreement policy that uses fewer or equal teacher tokens while achieving accuracy within 1 pp of the adaptive policy or higher. Report actual elapsed time separately. A cached replay establishes potential savings only.
- If correlated measurements make the filter overconfident, retain the best empirical baseline. Forward its outputs to PoC 5 if eligible. Record the method even when it is the unfiltered single observation.

## Separate check of the original idea of refitting the map

To test sequential alignment across **different** facts, predict projected student states from projected donor states in fixed 32-dimensional fit bases. Center using the first 128 fit subjects. Start from a rotation fitted to those subjects. Fit a linear residual correction to later fit pairs in chunks of 32, 128 and 512 additional subjects when available. Use recursive least squares with identity prior precision and unit observation variance, then compare with a batch ridge correction with the same prior and data, and a fresh Procrustes fit at each prefix. Use the [PoC 5 update equations](05-persistence.md#sequential-update) with donor coordinates as inputs and residual student coordinates as targets. Repeat in three shuffled orders. The corrected map need not remain orthogonal.

Require agreement with batch ridge, and measure development swap or rescue accuracy and total refit time. Advance this variant only for at least 3 pp gain over refitted rotation or at least 25% lower refit time within 1 pp accuracy. Keep this exploratory until a fresh evaluation cohort is allocated. Arbitrary fact ordering provides no evidence of temporal drift.

**Deliverable.** Plot accuracy, calibration error and teacher tokens versus views. Include the batch equivalence error, observed cross-view correlations, strongest simple baseline, acquisition cost and branch decision.
