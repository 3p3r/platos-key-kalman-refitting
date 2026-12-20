# PoC 4 · Do competing maps justify a particle filter?

[Plan](../PLAN.md) · [Shared protocol](protocol.md) · [Resolution](01-resolution.md)

**Question.** Is the best translation predictable from context, and can tracking uncertainty about that choice beat a fixed translator? “Mercury” motivates the question because an element, a planet and a deity require different interpretations. A relation experiment alone cannot establish disambiguation of word senses.

This is an independent, low-priority branch. Start with the saved PopQA states. Make the cheapest upper-bound comparison before implementing a particle filter.

## Stage A · Give the selection rule the answer

1. Use the same-subject PopQA direct question for every arm. Use S native output as a no-patch competitor. Choose the M → S layer pair on development as in PoC 1. Evaluate the entire cohort, reporting rescue and damage separately. Use only the dedicated PoC 4 test subjects for final results.
2. Fit the global map and four specialist maps for the four most common fit relations with at least 128 distinct fit subjects each. Break ties by property ID. Use all eligible maps if fewer than four qualify. If fewer than two qualify, stop as insufficient data. The original candidate domains were geography, science, history, mathematics and general knowledge. Use observed relation labels for this first trial because their memberships and counts can be audited.
3. Fit one shared 32-dimensional PCA basis per model on the complete fit pool. Within these bases refit means, rotation and scale for each specialist. Compare with both the rank-matched global map and the strongest global configuration from PoC 1. Fit the same number of random specialists on relation-shuffled groups of equal sizes. Repeat those random partitions five times to estimate how much apparent diversity comes from simply having choices.
4. For each development question, cache the prediction under each map. Calculate the **oracle** score as the fraction answered by at least one candidate, including no intervention. The oracle sees the gold answer only in the evaluator. Compute the same score for the random specialists and for the global map plus no intervention alone. Record which errors different maps correct.
5. **Stop before routing** if the development oracle adds less than 5 pp over the stronger of no patch and the best global policy, or if the specialized oracle adds less than 2 pp above the larger of the mean random oracle and the global-plus-no-patch oracle. This bound applies to choosing one of these fixed outputs. It does not bound arbitrary new mixtures.

## Stage B · Try exact routing first

Train a bag-of-words multinomial naive Bayes classifier using only fit questions. Replace the subject with a fixed marker, strip constant prompt examples, case fold and split on non-word boundaries. Map the four specialist relations to their own labels and all others to the global label. Use empirical class frequencies and add-one smoothing with a single unknown-token bucket. No gold answer, future word or test relation ID is available to the deployed router.

Divide the remaining question tokens into three successive, nearly equal parts, placing any extra tokens in earlier parts. Keep the subject meaning fixed within each question. After each part $c_t$ update exact label probabilities with

$$
p_t(k) \propto p_{t-1}(k) \prod_{w\in c_t} p(w\mid k).
$$

Operate in log space and normalize. Start from the fit prior for every new question. An empty part leaves probabilities unchanged. Use the highest probability map at the end and fall back to global when the maximum is below 0.6. Compare with one fixed map, no patch, the same classifier on the complete question at once and a privileged selector that receives the true relation. The exact sequential and complete-question classifiers should agree. Prefix accuracy indicates when the choice becomes possible. A fixed small set of maps is cheap to enumerate exactly.

**Decision.** Require at least 3 pp net gain over both the best fixed policy and no patch under the shared rules. Inspect mistakes on initially correct subjects. When true labels help but inferred labels do not, the limiting issue is observing the regime. More particles cannot recover missing cues.

## Stage C · Only if exact inference becomes expensive

Require Stage B to pass its accuracy decision first. Use a particle approximation only when there is a concrete larger state space, for example many local maps with a changing latent sense across a stream. Require measured exact routing overhead above 10% of total inference time before investing. For a small fixed bank, stop at Stage B even if specialist routing works.

- As a controlled approximation check, use the same labels and likelihood as Stage B. Each particle holds a map index with a weight. Draw 32, 128 and 512 particles from the fit prior. Keep the index fixed within a question. Update weights from each new part, normalize and use systematic resampling only when $1/\sum_i w_i^2$ falls below half the particle count. Reset between independent questions.
- Compare approximate posterior probabilities to the exact posterior after every part using total variation distance. Use the same 0.6 decision and rerun across all three seeds. Track collapsed particle diversity, chosen-map disagreement, latency and memory. A lost label may never reappear under this static model.
- For a later changing-context experiment, first define and observe a real sequence with labeled transitions and fit its transition probabilities on fit sequences. Use an exact finite-state filter as the reference where possible. Never infer transitions from unrelated facts in arbitrary dataset order.
- Require at least 25% lower routing cost at mean total variation below 0.05 and a paired accuracy difference whose lower endpoint exceeds −1 pp against exact routing. Require at least 5% lower end-to-end median latency over the same 100 or more queries after identical warmup. Otherwise retain exact inference.

**Deliverable.** Report global and specialist accuracy, oracle headroom, random-bank headroom, routing overhead, prefix performance and a decision to stop, retain exact routing or investigate approximation. Record “particle filter unnecessary” as a successful early decision when applicable.
