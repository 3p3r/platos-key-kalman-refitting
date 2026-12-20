# PoC 3 · Can the student use a new fact?

[Plan](../PLAN.md) · [Shared protocol](protocol.md) · [Fusion](02-fusion.md) · [Persistence](05-persistence.md)

**Primary question.** When we reverse a randomly assigned fact in the teacher's context and hold the student input fixed, does the student's answer follow the new value? The teacher initially learns the assignment in context. Success demonstrates temporary information transfer. It leaves open whether facts stored only in teacher weights behave the same way.

## Construct two worlds

Generate fictitious subject pairs from a seeded permutation of all three-syllable strings from the Cartesian product of `ba, de, fi, go, hu, ka, le, mi, no, pa, ri, su, ta, ve, zi, lu, co, na, se, yo`. Capitalize the first letter. Exclude real-data subject matches and fixed demonstration names. Use a distinct four-syllable pool for the scale study. Group names by token counts across both tokenizers in their actual templates. Pair distinct names of matching counts without replacement. Shuffle row order and which row is queried independently per group. Use the same order, queried name and formatting for both worlds. Assign one red and one blue badge at random in A. Swap the colors in B. Both values occur equally often in both worlds. Independently assign circle and square symbols once per pair. Leave these fixed in B.

| Partition | Independent pairs | Use |
| --- | ---: | --- |
| Fit | 1,024 | Paired background anchors for the synthetic map |
| Calibration | 256 | Reliability estimates for PoC 2 and variance of controls |
| Development | 256 | First 32 for the pilot, remaining 224 for selection |
| PoC 3 test | 512 | Frozen transfer and delta comparison |
| PoC 2 test | 512 | Frozen fusion comparison on new pairs |

Generate a single subject list under stage `worlds` and allocate in table order. Keep at most one queried subject per pair. Verify every group has two legal assignments and identical student token IDs across assignments. Verify equal-length contexts and identical subject token positions for informed and neutral conditions **within** a view and model. Use `gray` as the neutral color, falling back to `green` then `white` if needed for matching token counts. Reject incompatible fixtures before any model scoring. Restore the requested counts with fresh names. If the pool runs out, use four syllables with a disjoint prefix for this corpus and log the change.

### Example of the first view

Teacher in A, with the final occurrence of Veloria marked in metadata as the state to extract. The names below are illustrative.

```text
Veloria has a red badge and a circle symbol.
Meridia has a blue badge and a square symbol.
Record for Veloria
```

In B, swap `red` and `blue`. In the neutral teacher condition replace both with `gray`. The student sees the neutral version in both worlds. This matches prompt length and structure, and makes the neutral color a competing answer. Also report a secondary control where the student sees only `Record for Veloria`. No field, sequence length, cache path, batch order or mask may convey the world to the student.

Capture the post-block state on the last token of the final subject mention **before adding the question**. Append one of the following exact suffixes only after saving that vector. Keep the donor vector fixed across questions.

| Task | Suffix | Score |
| --- | --- | --- |
| Direct | `\nBadge color:` | red or blue |
| Held-out wording | `\nWhat color is this person's badge?\nAnswer:` | red or blue |
| Unchanged attribute | `\nSymbol:` | circle or square |
| New rule | `\nRed means {a}. Blue means {b}. Output the code for this badge.\nCode:` | the corresponding code |

Randomly assign codes 3 and 7 to the colors for each pair, fixed across A and B. The teacher never sees the rule in the subject experiment. The shape task measures collateral effects. The code task tests whether the student can use the binding in a new computation. Report it only if the direct-text control solves it.

Use five row wordings for repeated observations. Substitute each for both rows. Keep the final record line identical. The student always gets wording 1 in the primary transfer experiment. The fifth wording gives a separate wording check. Validation and test use the same frozen templates.

1. `{name} has a {color} badge and a {shape} symbol.`
2. `The badge for {name} is {color} and the symbol is {shape}.`
3. `{name} wears a {color} badge with a {shape} symbol.`
4. `For {name}, the badge is {color} and the symbol is {shape}.`
5. `{name}'s badge color is {color} and the symbol is {shape}.`

## Make sure the task works

Score both models with the original evidence in text. Also score the neutral student and a self intervention in which the student's own informed state replaces its neutral state. Evaluate all preassigned groups, including teacher mistakes. Report the subset where the teacher solved both worlds as a secondary diagnostic only.

On the 32-pair pilot require each direct-text model to reach 85% direct binary accuracy, and the deterministic neutral student to score exactly 50% averaged across the two worlds. If direct text is weak, try two fixed solved demonstrations using distinct names and opposite answers as a common prefix. Freeze this choice using the pilot alone and record the exact bytes. If it still fails, stop and mark the task unreadable for that pair. A neutral score different from 50% indicates a scoring or leakage bug.

If the best within-student subject patch adds less than 10 pp over neutral on development, check the multi-block and late positive controls before judging cross-model transfer. A working late control with a failed subject patch locates a limitation of that site.

## Compare representations

Fit the shared protocol rotation first on natural facts and apply it unchanged to the pilot. Also fit a synthetic rotation on **neutral** fit prompts with paired background subjects, one view per pair cycling through the first four wordings. No test assignment or target response enters the fit. Select the map family on development. The in-domain result must be labeled separately from a map that generalizes directly from natural facts. The same fit data, site grid and scale search apply to every arm.

Let $u$ denote the student's native state, $h^+$ the teacher state with evidence, $h^0$ the neutral teacher state and $T$ the linear part of the map. For one example compute

$$
d=T(h^+-h^0),\qquad u'=u+\alpha d .
$$

The subtraction removes any constant map offset. It may also include changes from seeing color words or changes to other subjects. The following arms test that directly.

| Arm | Intervention | What it tests |
| --- | --- | --- |
| Raw key | Replace $u$ with $\mu_S+T(h^+-\mu_D)$ | Original style of transfer |
| Interpolated key | Add $\alpha(\mu_S+T(h^+-\mu_D)-u)$ | Whether the gain comes from gentler replacement |
| **Informed minus neutral** | Add $\alpha d$ | Increment attributable to evidence |
| Reverse world | Use the correct subject's state from the opposite world | Prediction should follow the other color |
| Irrelevant change | Change only the symbol assignment and transfer that difference from an otherwise neutral teacher | Sensitivity to unrelated evidence |
| Permuted pairs | Independently shuffle donor groups, balancing their color assignments relative to the recipients | Whether example identity matters |
| Noise and map controls | Apply [shared controls](protocol.md#prerequisites-and-controls) to each main arm | Generic perturbation and alignment effects |

Use $\alpha\in\{0.5,1,2\}$, with the smallest gain winning ties. For the pilot use one block pair, wording 1 and $\alpha=1$. Develop on the nine subject pairs from the shared protocol. Include one multi-block option by adding the three corresponding depth-matched changes at 20%, 30% and 40%, each with gain $\alpha/3$ and its own map. For a parallel replacement control use the interpolated arm at gain $\alpha/3$ per site. Always update the current live student residual. Cache donor states from untouched passes.

Separately assess a late intervention at 75% and 90% depth on both sides at the last token of the direct question. Fit matching neutral readout maps and use only the direct question for that comparison. The teacher now sees the question. This diagnostic cannot win the primary subject-transfer decision.

## Scoring and stopping

- For each pair score the two allowed strings prefixed with a space by summed conditional log probability. Require identical token counts within each candidate set. Break ties by fixed lexical order. Record unrestricted greedy exact match and how often an answer outside the two choices is generated. A binary result alone supports only a forced-choice claim.
- **Primary score** is mean direct binary accuracy across the two worlds per subject. Also report the fraction correct in **both** worlds, average log odds in favor of the assigned answer, the A-to-B signed change in red-versus-blue log odds and per-world counts. A constant response scores 50% and zero paired successes.
- Select one subject intervention by development accuracy and freeze it. Separately freeze the best single-block candidate even if the overall winner uses multiple blocks. Rank by direct accuracy, breaking ties by lower measured teacher cost, fewer blocks, shallower layers and smaller gain. Record direct and held-out wording accuracy, preservation and teacher cost for each finalist. Judge the single-block candidate against the same transfer and reuse criteria before allowing PoC 5. Compare against neutral, shuffled examples, irrelevant changes, shuffled maps and norm-matched noise. Treat the reverse world as a directional check. An effective patch should flip in the expected direction when the supplied evidence reverses. Report exact binomial counts but use the shared paired intervals for decisions.
- **Transfer advances** with at least 60% direct accuracy and a gain of at least 5 pp over the strongest negative control under the shared interval rule. Additionally require a positive paired-success gain over shuffled pairs with lower endpoint above zero. For a reusable representation require at least 5 pp over controls on the held-out wording and at most 3 pp degradation on the unchanged attribute relative to the unpatched student. Report any code-rule result separately with its text ceiling.
- **The difference itself earns preference** only if it beats the better raw or interpolated key by at least 3 pp under the shared rule. Compare the best frozen development configuration of each. Preserve the winner even if subtraction fails.
- **Engineering stop.** After the full development grid, if subject or multi-block interventions improve by less than 5 pp over the strongest negative despite working self controls, pause that route. If only direct readout succeeds, retain an answer-steering result. If both self controls fail, record an inconclusive intervention design. Never run a filter to compensate for a broken control.

**Deliverable.** A method-by-task table, the paired A/B outcomes, one pair where the response follows the world and one failure if available, and the site, scale, fit data, map ID and transfer type eligible for the next study. Before pursuing an external-memory product, measure retrieval of the exact short text against a stored vector at equal retrieval accuracy, including storage, latency and prompt tokens.
