# Shared experimental protocol

[Research plan](../PLAN.md) · [1 Resolution](01-resolution.md) · [3 Transfer](03-transfer.md) · [2 Fusion](02-fusion.md) · [5 Persistence](05-persistence.md) · [4 Routing](04-routing.md)

This is the proposed v1 specification. Paths below describe future outputs. No commands, checkpoints or datasets are installed by this document.

## Compute and models

Use Python, PyTorch, Hugging Face Transformers and Datasets, NumPy, SciPy and a table format such as Parquet. Lock a compatible environment at implementation time. Save the Python, package, device, driver and library versions, precision settings and exact model, tokenizer and dataset commit IDs. Load weights and tokenizer from the same revision. Check these dimensions against the pinned configs.

| Role | Base checkpoint and source | Blocks | Hidden width | MLP intermediate width |
| --- | --- | ---: | ---: | ---: |
| S, first student | [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/raw/main/config.json) | 24 | 896 | 4,864 |
| M, first donor | [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/raw/main/config.json) | 28 | 1,536 | 8,960 |
| L, deferred reference only | [Qwen/Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B/raw/main/config.json) | 28 | 3,584 | 18,944 |

Begin with M → S. Follow [the resource and delegation rules](../AGENTS.md). Only S and M are in the current execution scope. L documents the original hypothesis for a future change of scope. Run one model at a time, cache only the selected vectors and unload the donor before student evaluation. Start at batch size 1 with at most 256 input tokens. Reject and count excess lengths. Keep batch size 1 locally. Use BF16 on supported devices and FP32 otherwise. Fit maps and compute scores in at least FP32. Disable training behavior, sampling and KV caching during activation experiments. Use fresh full forward passes during generation. No chat template, added special tokens or quantization in the primary run.

Estimate weight memory as parameter count times bytes per parameter plus separate runtime headroom. Record measured peak allocation and wall time on the first 32 cases. Report the three-size comparison as deferred. Keep the two-model error prediction as the local endpoint. No paid compute is assumed. Avoid a dense covariance over all entries of a translation or weight matrix.

### Local pilot limits

Measure one fixture, then eight, then a maximum of 32 groups at a time. Use 32 fit groups and rank at most 16 for the initial wiring check. Advance to 256 fit groups in serial chunks and rank at most 32 for the first pilot. Stop after 32 development groups to review costs and controls. Use one block pair, wording 1, gain 1 and no test data. The larger minima in the individual studies apply only to subsequent stages. For sustained work use only SSH hosts confirmed idle under [AGENTS.md](../AGENTS.md#optional-remote-machines). Wait on a busy host. Check capacity again before launching a job. A partial pilot cannot decide a full-study hypothesis.

## Data boundaries

Use master seed `1729`. Default to replicate `0`, group `all` for a whole-partition operation and the decimal subject or pair ID for a group-specific operation. Derive stable sub-seeds from the first eight bytes of SHA-256 of the UTF-8 string `1729|stage|group|replicate`, interpreted unsigned big-endian. Use NumPy PCG64 for permutations and perturbations. Freeze the dataset manifests before selecting layers. Replicate seeds `2718` and `31415` repeat randomizations on the same subjects. They do not increase sample size.

| Partition | Allowed use |
| --- | --- |
| Fit | Fit means, projections, maps, regression weights and empirical priors. |
| Calibration | Estimate uncertainty, thresholds for reliability and other nuisance parameters. |
| Development | Choose sites, scale, hyperparameters, comparison methods and stop cheaply. Includes the pilot. |
| Test | One evaluation of each frozen comparison. Never select configurations here. |

Keep all records, aliases, relations and paraphrases for one subject in a single partition. For generated pairs, the entire pair with both assignments is one group. Reserve separate test groups for adaptive downstream decisions as specified below. Fit, calibration and development data may be reused. Never discard a failure because a method performed poorly on it.

### Real facts

Use the complete English [PopQA snapshot](https://huggingface.co/datasets/akariasai/PopQA) as a research corpus. Create our own splits and label results as internal evaluations. Retain `id, subj_id, subj, prop_id, prop, obj_id, obj, question, possible_answers, s_pop`. Parse serialized answer lists as JSON. Accept the object label and listed nonempty aliases. Normalize by Unicode NFKC, case folding, trimming punctuation at both ends and collapsing whitespace. Preserve articles and internal punctuation.

1. Deduplicate exact facts. Group by subject ID, merging identical normalized subject names. Resolve each group ID to its minimum numeric subject ID. Remove rows whose canonical question lacks exactly one literal subject span or whose answer is empty. Log counts and reasons.
2. Assign groups using the hash above with stage `popqa`, replicate `0`, modulo 100. Use 0–49 for fit, 50–59 for calibration, 60–69 for development, 70–79 for PoC 1 test, 80–89 for the PoC 2 recall alternative, 90–99 for PoC 4 test. Use one representative row per group for primary estimates, the lowest hash of its row ID under stage `row`. Use the remaining rows only for secondary diagnostics. Remove collisions with fixed examples below.
3. Order groups within each split by the hash with stage `order`, breaking ties by group ID. Start with 256 fit and 32 development subjects. Expand to at most 4,096 fit, 512 calibration, 512 development and 1,024 test per assigned study. Report the actual counts. Use those caps only in the full protocol after a separate pilot decision. Never fill shortages from another partition.
4. Before truncating the ordered fit pool, reserve its last 512 groups for PoC 5 confirmation preservation and the preceding 256 for development preservation. If fewer than 1,024 fit groups exist, use the last 20% and preceding 10% respectively, rounding down. Exclude both reserves from every fitting operation, including PCA, template review and relation selection.
5. For a secondary domain check, reserve all facts of the two most frequent fit relations by fit count, ties by property ID. Refit a separate map excluding these relations and all subjects that occur in them. Score only those relations on the appropriate test groups. This tests generalization across relations. Report insufficient coverage if fewer than 50 subjects remain.

Where templates show `\n`, render one newline. Use the literal prefix below followed by one newline and the query. Filter out subjects France and Hamlet from the corpus. Use the same prefix for both models.

```text
Q: What is the capital of France?
A: Paris
Q: Who wrote Hamlet?
A: William Shakespeare
```

The direct prompt is `Q: {question}\nA:`. For four further views substitute `{question}` with `Regarding {subj}, what is the {prop}?`, `What is the {prop} of {subj}?`, `For {subj}, give the {prop}.` and `Name the {prop} associated with {subj}.`. Preserve the original subject string. Review one fit example per property for meaning and freeze any repairs before screening. Use consistent prompt forms across all methods. Keep view five for evaluation in the fusion study.

Greedily generate up to 12 new tokens, stopping at newline or EOS. Apply the same normalization to the entire first line and require exact alias equality. Log raw completions. Also score the canonical answer's mean conditional log probability per token, with its leading space, using teacher forcing in a **separate scoring pass**. Tokenize the complete string, check the prefix boundary and flag invalid spans. Never use gold continuations in the pass that produces a transferred state.

## Alignment and intervention

Use column vectors. A site is a **one-based block output** after the residual addition, before the next block or final normalization. Find the last token overlapping the marked subject span from the tokenizer's character offsets, independently for each model. Verify the decoded span. Count positions relative to the unpadded prompt. Recompute absolute positions if batching. Never assume the same token number across models. For a late readout experiment select the last prompt token instead.

Start with block 8 in M and block 7 in S. Then try all nine pairs at depth fractions 0.20, 0.30 and 0.40, multiplied by each model's block count and rounded to the nearest integer with halves up. Include the initial pair only once. Choose the highest development **answer accuracy** for the task and break ties by shallower student then donor block. Never select on cosine similarity alone. A fitted map belongs to a specific donor, student, block pair and site type.

Given paired fit states, subtract each model's own fit mean. Let $X$ be centered donor columns, $Y$ centered student columns. Default to the first $r=\min(128,n_{\rm fit}-1,\mathrm{rank}(X),\mathrm{rank}(Y))$ principal directions separately, $B_D,B_S$. Use numerical rank with relative singular value tolerance $10^{-6}$. For the small pilot cap at 32. Record rank and explained variance. With $D=B_D^\top X$ and $S=B_S^\top Y$, compute the thin SVD and scale

$$
SD^\top=U\Sigma V^\top,\qquad R=UV^\top,\qquad s=\lVert S\rVert_F/\lVert D\rVert_F.
$$

Define $T=s B_S R B_D^\top$. The full-state replacement is $\mu_S + T(h_D-\mu_D)$. A change vector transforms as $T(h_D^+-h_D^0)$ without adding either mean. Reject zero spread. For a full-width comparison use identity bases and a rectangular thin SVD. Report the full-width result as a diagnostic when the fit count exceeds the larger hidden width, and a 256-component comparison when the rank permits. Use the same centered fit examples for all competing maps in a comparison.

Apply an intervention once per selected block to a copy of the student's current residual at the marked position. When generating with the full prefix, reapply at the same original position on each forward pass. Leave all other positions intact. Remove hooks between conditions. Log pre- and post-intervention norms. A raw replacement and an additive change have distinct labels.

### Prerequisites and controls

- **Integrity.** On 32 development examples, saved token positions must decode to the intended span. Writing back the exact same tensor must preserve all top predictions and match unpatched logits within the variability of two identical clean passes, allowing FP32 absolute tolerance $10^{-5}$. Check that removing the hook restores clean output. A failed check invalidates the run.
- **Positive controls.** For familiar facts, use a within-student swap with a different subject. For synthetic facts, give the student the true evidence in text, then try the student's own informed state at the proposed site. The direct text condition establishes task solvability. The self intervention establishes whether the site can transmit useful information.
- **Negative controls.** Include no change, a randomly permuted fit correspondence refitted by the same algorithm, a different donor example with the same relation, and a random perturbation. For the last control draw an isotropic Gaussian in the same output subspace and rescale to exactly the norm of the method's displacement from the native state. Use five draws per example and average the outcomes. Pair the randomness across methods. When a control cannot be constructed, record the reason and compare on common support.
- **No leakage.** Compute paired activations and nuisance estimates on their allowed partitions only. A held-out teacher may see its own evidence, but the student may receive it only through the declared intervention or a labeled text control. Report any method using target labels, paired informed student states or answer-based routing as privileged.

## Decision rules and records

All thresholds are proposed minimum useful effects for triage. They are independent of published success rates. “pp” means percentage points of absolute difference. Use development results to stop cheaply or freeze one candidate per primary question. No pilot supports a positive research claim.

For the frozen test comparison, aggregate replicates, wordings and assignments **within** their independent group first. Compare on identical groups. Compute paired 95% percentile intervals from 10,000 bootstrap draws of groups with replacement using stage `bootstrap`. Stream one draw at a time, retaining only the aggregate statistics for each draw. For a comparison against several required controls, calculate the candidate score minus the maximum control score inside each bootstrap draw. For an error or cost comparison, reverse the sign so larger is better. Report all individual controls too. Report method means, counts, exclusions, paired wins and losses, effect size and interval. Treat extra sites, seeds, model pairs and slices as exploratory.

Unless a protocol specifies a different rule, use the following decisions for a required benefit with minimum $m$.

| Outcome | Rule | Action |
| --- | --- | --- |
| Advance | Point gain at least $m$, lower endpoint above zero, all prerequisites pass | Continue this branch. |
| Stop | Upper endpoint below $m$ or a stated engineering stop fires | Archive evidence and stop this branch. |
| Inconclusive | Neither rule applies, or fewer than 100 independent groups for a primary claim | Do not scale on this evidence. Reserve fresh subjects for a separately logged follow-up. |
| Invalid | Broken check, leakage, missing mandatory control or failed task prerequisite | Fix the cause on development data. Report the run as invalid. |

Check validity and sample size before applying effect thresholds. With fewer than 100 groups, only explicit development or engineering decisions are allowed. Use fixed minimum scores and maximum damage levels as additional point-estimate guardrails unless a study requires an interval for them. Require all listed primary criteria. Track negative results and do not tune after opening test scores. Tests on the same examples from different methods are paired. Exploratory results and sequential edit streams require their own caveats. A null result is restricted to the models, intervention, sample and uncertainty reported.

### Planned files and handoff

| Future path | Contents |
| --- | --- |
| `configs/<study>.yaml` | Protocol version, resolved models, revisions, split hashes, seeds, sites, candidate grid, metric, controls, thresholds and limits |
| `data/manifests/<hash>.jsonl` | Stable group and row IDs, partition, templates, generation seeds, alias set, exclusions and reason codes |
| `cache/<hash>/` | Activations keyed by revision, tokenizer, exact prompt bytes, site, precision, evidence condition and source code version |
| `runs/<id>/manifest.json` | UTC start, git revision and working diff hash, frozen configuration, hardware, environment, command and input hashes |
| `runs/<id>/predictions.parquet` | Group, item, split, world, view, model pair, method, site, seed, target, raw prediction, candidate scores, correctness, displacement norm and timing |
| `runs/<id>/metrics.json` | Counts, estimates, intervals, controls, peak memory, wall time, forward and backward passes, processed tokens, bytes stored and decision |
| `reports/<id>.md` | Primary question, frozen design, controls table, observed failures, examples, limitations and next decision |

Use `<UTC timestamp>-<study>-<short config hash>` as the run ID. Keep bulk caches, raw data, model weights and generated checkpoints out of version control. Keep manifests sufficient to reproduce them. In the first implementation session add ignore rules before fetching assets. Make a failed run resumable by group and retain the failure record. Only reuse a cache when all keys match. Add the conclusion to [the decision log](../PLAN.md#decision-log).
