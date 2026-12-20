# PoC 1 · Does model size predict recoverable representation error?

[Plan](../PLAN.md) · [Shared protocol](protocol.md) · [Next experiment](03-transfer.md)

**Question.** After alignment, are deviations from a common reference larger for smaller models, and do those deviations predict actual mistakes? Model size alone is a poor uncertainty estimate until this is measured.

## First diagnostic

1. Run the shared integrity checks with M → S. Use all fit subjects for the default rotation, regardless of answer correctness. This allows a working pilot even if joint recall is sparse. Separately fit the original shared-recall variant using only fit facts both models answer correctly when at least 64 such subjects exist. Match the all-facts comparison in count and rank. Report the coverage of both.
2. Start with 32 subjects for hook and scoring integrity. Use at least 128 development subjects before checking the 20-pair minimum. On development subjects measure native direct retrieval for each model. Mark groups as both correct, donor only, student only or both wrong. For rescue, select layers by development gain in overall exact match with same-subject patching and keep that choice separate from the different-subject swap. Within the donor-only group, mark a miss as recoverable under rewording if any of the other four student views succeeds. Use separate denominators. A miss under all five views is still only an observed miss.
3. In cyclic hash order skip subjects already used in a pair. For each remaining both-correct donor subject, choose the first different both-correct student subject of the same relation in cyclic hash order with a disjoint answer set. Use each carrier once at most. Use the common direct question form, replacing its subject span with the carrier name. Check the unpatched carrier answers its own fact. Score whether inserting the donor state produces the donor answer. Compare the student's own donor-subject state, cross-model rotation and all shared controls. Cluster by disjoint donor–carrier pair, using each subject in only one pair. For wrong-donor controls choose a third example from fit of the same relation with a different answer. If the carrier check fails discard the pair for all methods and count it.
4. With fewer than 20 eligible development pairs, expand development to its cap. If still short, report the familiar-fact swap as underpowered. Use the [synthetic positive controls](03-transfer.md) to validate the harness independently. Do not quietly change the natural cohort.
5. On the donor-only cohort patch a **same-subject** donor representation into the student's failed query. Count rescued misses. Also patch the initially correct cases and count broken answers. Report net accuracy on the entire evaluation set. To open the PoC 2 recall alternative, require at least a 3 pp gain in overall exact match over the strongest of native and negative controls under the shared rules. Distinguish rescue from the different-subject swap.

For the familiar-fact pilot seek a within-student swap advantage of at least 10 pp over the strongest negative control. If this fails, check template consistency, subject offsets, prefixes, patch timing and other layers before interpreting the map. Allow one corrected development pass. If that also fails, archive the failed prerequisite and move to the independent synthetic controls. If self-swaps work and the best rotation after the development grid adds less than 5 pp over controls, stop expanding this version of the familiar-fact map. Leave the synthetic study open.

## Predicting errors

Use the direct view and fixed 30% depth across all models for this diagnostic. Use common subjects and the same projected rank. Fit S → M initially. In the deferred three-size study only, fit S → L and M → L on identical anchors. Evaluate everyone in L's coordinate system for the scale comparison. The larger reference might also be wrong. Repeat the scale comparison with distances between examples in each model as a sensitivity check.

For a subject $i$, let $z_i$ be its centered, projected reference vector and $\hat z_i$ the complete aligned prediction in the same projected coordinates. Define

$$
e_i = \frac{\lVert z_i-\hat z_i\rVert_2^2}
{n_{\rm fit}^{-1}\sum_{j\in{\rm fit}}\lVert z_j\rVert_2^2}.
$$

Use fixed fit normalization. Do not interpret smaller raw norms in a narrower model as evidence. For each model also measure variance across the five views around its own subject mean, normalized by that model's fit variance. Report residual energy in the top 1, 8 and 32 residual covariance directions estimated on fit data, residual correlations across views, and changes by fit-defined quartiles of `log(1+s_pop)`. Tabulate missing popularity separately. For the distance check correlate pairwise cosine distances on identical held-out subject pairs with L's distances.

**Primary comparison.** Predict an S direct-answer miss on all subjects. Use M as the reference for this primary comparison, even if L becomes available. Fit an L2-regularized logistic model on fit groups with penalty coefficient 1 on standardized numeric features. Use relation indicators, log popularity, missingness, subject token count and S's first-answer-token entropy. Compare with the same model plus $e_i$. Train these predictors using out-of-fold residuals from five subject folds of fit data, with maps refitted on the other folds. Use a full fit map for calibration, development and test. Standardize from fit only. Report AUROC gain and calibration by risk quintile. Require at least 30 misses and 30 correct predictions for AUROC.

**Decisions.** Use the [shared rules](protocol.md#decision-rules-and-records) with a minimum 0.03 AUROC gain. Report the mean paired difference $e_S-e_M$ against L separately, seeking a positive lower confidence endpoint and at least a 10% reduction relative to mean $e_S$. If both succeed, test the residual and size as separate reliability features on calibration data in PoC 2. Without L, label the size question unmeasured and use the AUROC criterion alone. If only the first succeeds, use the residual as a candidate reliability feature. If only the second succeeds, record a size association without predictive utility. If neither succeeds, retire size as a reliability prior. None of these results proves Gaussian noise.

**Deliverable.** One table of counts, swap, rescue and collateral errors, one plot of residual versus observed error by size and popularity, and a paired AUROC comparison. Store the usable layers and map IDs for the following studies.
