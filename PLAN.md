# Research plan · Can a small model acquire a teacher's facts cheaply?

**Protocol v1 · 18 December 2026 · All five decisions recorded**

Start with the [review guide](README.md#what-to-review) and [decision log](#decision-log). The design below preserves the original thresholds and the paths conditional on earlier successes. Only PoC 1 advanced to a frozen confirmation set.

## The decision we want to make

Should we invest in estimating representation changes from several noisy observations, then writing those estimates into a smaller model? The practical target is a student that works after the teacher, prompt evidence and activation hooks are gone. Measure the cost of getting there against distillation. A successful inference experiment is also useful on its own if the cached signal beats simply storing the fact as text on a stated metric.

Our starting intuition was that a 9B model might represent a lower resolution version of what a much larger model knows. The first experiments use much smaller open checkpoints with accessible activations. Results on these checkpoints cannot establish a scaling law or predict what a 1.7T model does.

| Possible explanation for a wrong answer | What would distinguish it |
| --- | --- |
| Coordinate systems differ | A rotation fitted to other subjects restores functional swaps. |
| The student sometimes fails to retrieve an association | A paraphrase or a better subject representation rescues a miss. |
| Measurements fluctuate around a useful signal | Independently phrased observations improve held-out answers when fused. |
| Models make correlated or systematic mistakes | Average error persists as observations accumulate. |
| The student lacks a particular binding | A randomly assigned fact supplied only to the teacher changes the student's answer when we reverse it. |
| One mapping works poorly across contexts | Several mappings have measurable headroom and observable context predicts which one helps. |

A hidden state here means a contextual vector inside a specific transformer block. A retrieval “key” means the state used to cue a fact. It is different from a row of the input embedding table or an attention key tensor. A chunk means one factual association (subject, relation, object). Several phrasings of that association are repeated measurements. Different facts can calibrate a shared map or update shared weights, but averaging their states would conflate their meanings.

## What motivated the experiments

- [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) motivates looking for shared geometry. The experiment here requires a behavioral change when one model uses another's representation.
- [Stanford Hazy Research, Plato's Key, 25 November 2026](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) aligned early to middle subject states with a centered orthogonal map and one scale. A donor state for France replaced the state for Germany, prompting the recipient to produce Paris. Across 20 pairs of 12 base models, median transfer was 41%, versus 55% for a within-model swap. The main evaluation required both models to recall each fact. A separate intervention recovered 267 of 1,463 misses that passed indirect recall checks. The authors also report 99% median retention for chained maps and 74% for 256 principal components. These are reference results under their protocol.
- [Fung and Omidvar, Appendix F](https://arxiv.org/pdf/2612.12233) found little change with a name alone in one bilingual comparison. [Catalan, Table 1](https://arxiv.org/pdf/2612.18595) found some answer signal even in a recipient that never saw the relevant training examples. Both findings motivate controlling exactly which facts each side sees.
- [Wang's exploratory noise comparison](https://sciscape.io/p/a24f7d0412792cc08d83509d2445cd1f352604ea64177c67077347e53a2936de) reported 14.9% recovery with random perturbations of similar magnitude versus 20.4% with the swap in two small Qwen models. A [related report on fictional subjects](https://sciscape.io/p/4fe2cc59fd39884814e0810408771a846df21565bedf2a00e050e01fd363fbb0) obtained the newly edited answer on 8 of 96 directional trials. These small studies motivate strong controls and changes of assignment.
- [Plato's Imprint](https://github.com/divergentlabsxyz/platos-imprint) reports that a closed-form weight edit from Mistral-7B to Qwen2.5-7B recovered 39 of 100 misses and preserved 95% on its both-correct check. Low answer rank alone cannot prove that a fact was missing. Its approach and [ROME](https://arxiv.org/abs/2202.05262) and [MEMIT](https://arxiv.org/abs/2210.07229) give precedents for testing persistent edits. These are external results. We have not replicated them.

## Working budget

Follow [AGENTS.md](AGENTS.md) for workloads and delegation. Use the local PC for coordination, fixtures and bounded small-model pilots. Check each optional SSH host for existing work before using it. If busy or uncertain, wait. Never interrupt a job whose ownership is uncertain. The user reports GPU and unified memory on `deezx`. Confirm its shared budget and check `deezg` independently. Both start with the same 0.5B and 1.5B models. The original 7B size comparison is deferred beyond the current small-model scope. Large sample counts below are protocol ceilings, never an instruction to launch a grid.

## Order of work

Read the [shared protocol](docs/protocol.md) before any individual protocol. Each row is a decision. Record failures and end that branch when its stopping rule fires. Budgets are rough engineering days after the shared harness exists, assuming working local inference. Measure runtime separately.

| Order | Study | First inexpensive decision | Budget |
| --- | --- | --- | --- |
| 0 | [Shared setup](docs/protocol.md) | Can we intervene at a known position and recover a positive control? | One initial session for the smallest diagnostic |
| 1 | [PoC 1 · Resolution](docs/01-resolution.md) | Does deviation predict mistakes beyond easy confounds? | 1–2 days |
| 2 | [PoC 3 · Transfer](docs/03-transfer.md) | Can reversing a teacher-only assignment reverse a student's answer? Compare full state and difference immediately. | 2–4 days |
| 3 | [PoC 2 · Fusion](docs/02-fusion.md) | Does a second observation help, and does calibrated uncertainty beat averaging? | 2–3 days |
| 4 | [PoC 5 · Persistence](docs/05-persistence.md) | Can ten useful changes survive a clean reload without damaging unrelated answers? | 1–2 weeks for initial comparison |
| Side branch | [PoC 4 · Routing](docs/04-routing.md) | Even knowing the answer, can choosing among maps improve enough? | 1–2 days for the upper bound |

**Priority if time is short.** Run the setup, the first PoC 1 diagnostic and the two-world PoC 3 pilot. Defer the third checkpoint, complex filters and weight edits. The central idea is to subtract the teacher's state without the fact from its state with the fact and ask whether the difference is usable.

### How outcomes change the plan

- If swaps fail even within one model, debug the intervention. If within-model transfer works but alignment fails, diagnose the map before interpreting a cross-model failure.
- If size predicts little, drop the broad resolution claim. The controlled information experiment can still work.
- If only familiar facts transfer, restrict fusion to recall rescue. Label the result accordingly. Pause the new knowledge and persistence claims.
- If a single observation works and fusion adds little, use the single observation in PoC 5. If averaging wins, use averaging. A positive Kalman result is optional.
- If only a late answer-position intervention works, report answer steering. Require success on the delayed question and a compatible edit site before attempting the planned subject edit.
- If a stored vector works but weight edits cause interference, report the storage and inference tradeoff against text retrieval. Do not describe cached vectors as learning in the student's weights.
- Only claim faster distillation from a matched quality and cost comparison in PoC 5. No claim about accelerating pretraining follows from these experiments.

## First work session when implementation begins

1. Read [AGENTS.md](AGENTS.md), this log and [the shared protocol](docs/protocol.md). Check the working tree and available compute. Record constraints, package versions and immutable asset revisions before extracting data.
2. Implement the deterministic split, tokenizer span finder, block hook, greedy scorer and per-example record writer for the smallest pair. Start with the development fixtures. Defer the filters.
3. Start with one fixture, then eight, then 32. On those fixtures, demonstrate a clean pass, an identity patch, a within-model intervention and a deliberately wrong donor. Save one fully decoded example with tokens, indices, predictions and scores.
4. Fit a small map, produce the first PoC 1 development table, then run the paired synthetic pilot with a single teacher and one wording. Keep evaluation subjects sealed.
5. Write the decision, artifact locations, resource usage, blocker if any and next exact action below. A failed prerequisite is a valid session outcome.

## Decision log

| Date | Scope | Status | Evidence | Next action |
| --- | --- | --- | --- | --- |
| 2026-12-18 | Protocol v1 | Planned | Literature and discussion only | Begin the first work session when implementation is requested |
| 2026-12-18 | Pilot setup | Started by user goal | PopQA and both Qwen checkpoints pinned in [the fetcher](pk/fetch.py). Independent data manifests generated. | Validate the direct-text task before interpreting patches. |
| 2026-12-18 | CPU fixtures | Integrity pass | Original eight-subject run saved under `runs/pilot`. Superseded by `runs/cpu-v2` with suffix-free vectors. No test subjects scored. | Use one precision and run ID per actual comparison. |
| 2026-12-18 | cpu-v2, PoC 3 direct task | Continue | [32 pairs, 64 assignments](reports/evidence/cpu-v2-direct.json). S scored 56/64 and M 64/64. Neutral accuracy was 50% each. Maximum identity error was zero. Development feasibility only. | Keep the zero-demonstration prompts. Check the site with within-student patches before interpreting cross-model transfer. |
| 2026-12-18 | cpu-v2, PoC 3 self controls | Early site weak | [32 pairs](reports/03-transfer.md). Best early result 33/64 against 32/64 neutral. Late subject-independent readout 56/64 after the question. | Run the cross-model pilot. Interpret a failure in light of the weak self control. |
| 2026-12-18 | cpu-v2, v1, PoC 3 cross-model wiring check | No gain on pilot | [32 pairs](reports/03-transfer.md). Raw and delta both 0 pp [0, 0] against neutral. No subject followed the switch in both worlds. | Review development controls and the separate readout before deciding on fusion or persistence. |
| 2026-12-18 | Protocol v1, PopQA phrasing review | Frozen before alternate-view scoring | Inspected one fit question for each of 16 properties. Use who for person-valued relations in views 2 and 3. Repair the four inverse-capital phrasings to ask for the place whose capital is the subject. [Exact templates](pk/popqa.py). | Keep direct wording unchanged. Test groups remain sealed. |
| 2026-12-18 | cpu-v2, v1, PoC 1 native checks | Insufficient AUROC support | [32 development subjects](reports/01-resolution.md). Student 7/32, teacher 10/32. Both identity errors zero. One eligible swap, B=7 shared hits. | Collect negative controls. Expand only on an idle remote host. |
| 2026-12-18 | cpu-v2, v1, PoC 3 geometry | Exploratory | [32 paired subjects](reports/03-transfer.md). Natural rank-16 teacher basis captured 70.76% of fit energy and 2.40% of assignment contrast energy. No behavioral gate assessed. | Compare projection using neutral in-domain prompts. |
| 2026-12-18 | v1, PoC 2 and 5 solver checks | Numerical checks passed | [Generated matrices](reports/evidence/algebra.json). All relative equivalence errors below 5 × 10⁻¹⁶. No model was edited. | Respect behavioral entry criteria before training, editing or fusing model states. |
| 2026-12-18 | cpu-v2, v1, PoC 1 pilot | No pilot rescue | [28 with controls](reports/01-resolution.md). −14.29 pp [−28.57, −3.57] against strongest control, native. Full cohort 4/32 patched versus 7/32 unpatched. | Keep recall rescue closed pending the frozen study. |
| 2026-12-18 | cpu-v2, v1, PoC 3 synthetic fit | No early gain. Late diagnostic only | [32 subjects](reports/03-transfer.md). Raw and difference tied neutral at subject site. Late 25 → 22 raw +14.06 pp [+1.56, +21.88] over strongest negative but paired gain +12.5 pp [−9.38, +34.38] over shuffled examples. Every top token was gray. | No eligible single-block edit. Evaluate more subjects on the remote host when available. |
| 2026-12-18 | cpu-v2, v1, PoC 2 fixed-depth refit | No pilot advantage | [32 subjects and three orders](reports/02-fusion.md). Recursive gain over fresh rotation +1.04 pp [0, +3.13] after 32 additional subjects and 0 pp [0, 0] after 128. Recursive fits slower in both cases. | Evaluate the prespecified larger prefix at the selected development site when possible. |
| 2026-12-18 | deezx, v1, BF16 PoC 3 | Task prerequisite failed | [32 subjects](reports/03-transfer.md). Student direct 53/64 without demonstrations, 32/64 with the allowed repair. Neutral 32/64. The 85% requirement is a pilot guardrail. | Stop synthetic transfer for this run. No synthetic test, fusion or weight edits. |
| 2026-12-18 | deezx, v1, PoC 1 expansion | Proceed with natural study | [Coverage](reports/01-resolution.md). 3 possible pairs at 128 and 19 at 512 with 256 anchors. Natural identity checks passed. | Use all 4,096 fit subjects, all 512 development groups and repeat coverage with the full fit pool. |
| 2026-12-18 | v1, PoC 5 entry | Stop before editing | [No eligible single subject block](reports/05-persistence.md). CPU early pilot ≤32/64 on 32 pairs. BF16 direct task failed. No checkpoint or speed comparison. | Preserve all edit and preservation sets. Reopen only after a qualified reusable binding. |
| 2026-12-18 | deezx, v1, development correction | Invalid variable-width GPU comparison | Selection and rescue gave 30 different generated lines for the same block 11 → 10 intervention on 512 subjects. 62 and 60 exact answers respectively. No test outcome accessed. | Rerun the same development grid with native-row padding to fixed width 16. Require identical lines before sealing. Retain the invalid run separately. |
| 2026-12-18 | deezx, v1, fixed16, PoC 1 | Frozen before test | [512 development subjects](reports/01-resolution.md). Reproduced 512/512 selected lines. Block 11 → 5 gave −0.78 pp [−2.34, +0.67] over strongest control. Swap underpowered at 19 pairs. | Evaluate 1,023 sealed subjects once. Include full width, the strongest diagnostic, in each routing oracle alongside ranks 32 and 128. |
| 2026-12-18 | deezx, v1, fixed16, PoC 4 | Stop at Stage A | [512 development subjects](reports/04-routing.md). Oracle advantage +2.34 pp [0.98, 3.13] over the best fixed policy. −0.16 pp [−0.47, 0] against the stronger comparison oracle. | Retain native answers. No exact or particle routing. Keep routing test closed. |
| 2026-12-18 | deezx, v1, fixed16, PoC 1 confirmation | Stop residual and rescue | [1,023 held-out subjects](reports/01-resolution.md#held-out-results). AUROC change −0.00116 [−0.00261, +0.00017] vs covariates. Recall −1.08 pp [−2.35, +0.10] vs strongest control, native. Both upper bounds below minimum. | Keep native answers. Size association unmeasured. Preserve this test as consumed. |
| 2026-12-18 | v1, PoC 2 fusion | Both entry paths closed | [Early synthetic transfers](reports/03-transfer.md) lacked paired success on the CPU pilot and failed the direct-text prerequisite on GPU. The [PopQA alternative](reports/01-resolution.md#held-out-results) broke 25 answers and gained 14. | No language fusion or adaptive cost claim. Preserve both fusion tests. Evaluate the separate map refitting check on development. |
| 2026-12-19 UTC | deezx cached development, post hoc PoC 1 diagnostic | Scope fixed after reading confirmation | User highlighted [Huh et al., Appendix A](https://arxiv.org/pdf/2405.07987#page=18). Compare top-10 neighborhood overlap on 512 cached development subjects at the fixed 30% sites S7 and M8. Use L2 normalization, with upper clipping at each model's pooled 95th percentile as a sensitivity check. Relabel teacher subjects globally and within relation, 1,000 times each. | Describe shared geometry only. No site search, test reuse, changes to decisions or model runs for this check. |
| 2026-12-19 UTC | deezx cached development, PoC 1 follow-up | Shared neighborhoods observed | [512 subjects](reports/01-resolution.md#do-the-models-agree-on-which-subjects-are-similar). 45.12% overlap vs 3.87% after relabeling within relation [3.20, 4.59] across the central 95% of draws. Clipped overlap 41.64%. | Keep this descriptive finding separate from the frozen causal comparison. |
| 2026-12-19 UTC | deezx, v1, fixed16, PoC 2 refit | Stop sequential refitting | [512 development subjects](reports/02-fusion.md#full-refitting-check-on-512-development-subjects). After 512 additional anchors, +0.20 pp [−0.59, +1.17] over fresh rotation. Mean fit 27.46 vs 20.35 ms. Batch ridge agreed on all answers. Native 64/512 vs recursive 50/512. | No prefix met the improvement or fit-time requirement. Leave confirmation unallocated. |
| 2026-12-19 UTC | deezx, v1, PoC 1 wording diagnostic | Highly correlated residuals | [Five wordings, 512 development subjects](reports/01-resolution.md#five-wordings-of-the-same-subject). Mean residual correlation 0.958. Normalized within-subject variance 3.12% in S and 3.64% in M. Descriptive only. | Do not assume five independent measurements. Keep all behavioral gates unchanged. |
| 2026-12-19 UTC | Follow-up, location of the fact change | Exploratory design fixed before new model passes | [Localization protocol](docs/06-localization.md). The first 32 existing CPU pilot pairs showed order-dependent contrast directions in the cached data. | Compare specific token positions, test a reversed row order, and check LoRA algebra separately. Preserve the v1 gates. |
| 2026-12-19 UTC | Follow-up, development addition | Exploratory comparison after 8 pairs | Copying the whole evidence region at block 7 gave 13/16 binary hits versus 10/16 for the two color positions. | Include the entire evidence region in the later paired-name first-line check as a positive control. Label it exploratory. No test set involved. |
| 2026-12-19 UTC | Adapter arithmetic, generated data | Serialization passed, large target residual | [LoRA factors](reports/07-analytic-lora.md). The student-shaped fixture matched the reference within 3 × 10⁻⁷ after reload. Its relative target error was 0.984. | As an exploratory sensitivity check compare exact interpolation with the unchanged ridge solve and measure the induced changes on unrelated vectors. |
| 2026-12-19 UTC | 20261219T0340Z-sites, within-student FP32 | Evidence positions helped. Single-name patch failed. | [32 development pairs](reports/06-localization.md). Two color states gained 26.25 pp [12.19, 38.44] in forced choice over the strongest negative, mean noise. Whole rows gained 12.50 pp [7.03, 17.97] in exact lines over color-only. All four answers correct for 18 vs 9 pairs, with 20 for text. | Require a tested trigger with the evidence words absent. No teacher transfer, model edit or test opening. |
| 2026-12-19 UTC | Analytical LoRA sensitivity | Exact interpolation possible on the fixture | [Ten independent generated triggers](reports/07-analytic-lora.md#can-we-force-the-ten-changes-to-fit). Relative target residual 6.15 × 10⁻¹⁶. Unrelated row RMS change 68.9% of requested target magnitude, vs 0.87% regularized. | Numerical check only. No preservation or training-speed conclusion. |

## Supervised answer adapter decision log

Run `20261219T0403Z-late`, 19 December UTC. All four stages used the same ten selected development subjects. No v1 test or preservation pool was accessed. [Report and evidence](reports/08-answer-adapter.md). Each follow-up design was written before its own new measurements. The combined log below was added after the stages.

| Stage | Decision and observations | Consequence |
| --- | --- | --- |
| [08 · Supervised write](docs/08-answer-adapter.md) | Use complete verified teacher answers for a new late-site demonstration. The saved adapter matched 20/20 rewordings, +80 pp [50, 100] over the stronger control, native. The shifted assignment control reproduced its wrong label on 19/20. Clean PEFT reload matched all ten original lines. | Four of eight previously correct controls broke. Stop before scaling. No reopening of PoC 5. |
| [09 · Specificity](docs/09-trigger.md) | After eight early examples, add short questions, spelling and a second property. The always-on adapter matched 10/10 short answers. One new literal echo on 20 unrelated same-name questions. | The two-echo repair trigger did not fire. No extra fit on those prompts. |
| [10 · Estimated boost](docs/10-selective.md) | After seven of ten same-property answers changed, fix a six-logit activation threshold. Changes fell from 30/42 to 10/42 across controls. Three of eight previously correct answers broke. | Check subject identity separately. Keep the threshold. |
| [11 · Subject check](docs/11-address.md) | Following the three sports failures, add a block 7 recursive subject detector. 20/20 rewordings and 0/42 changes. Literal matching made identical decisions. Four distractor echoes in ten, losing the one native hit. | No filter advantage. Keep the standalone pilot as a demonstration only. Check target selection with aliases and two mentioned subjects on fresh development data. |

For each future entry include the run ID, protocol version, number of independent subjects, primary estimate and interval, strongest control, decision and link to the report. If a design choice changes, state why, which data informed it and what fresh evaluation split remains. Never silently overwrite a previous conclusion.

### 19 December 2026 · Follow-up paper decisions

These are separate development checks. No sealed PoC 2 fusion, routing or other test groups were opened. The parent studies' decisions stand. [Replay instructions](docs/followup-reproduction.md) and [paper files](manuscript/README.md#follow-up-manuscripts) accompany the results.

| Stage and run | Outcome | Decision |
| --- | --- | --- |
| [12 v1](docs/12-signal.md) · 20261219T2025Z-signal-late | 512 fit, 128 development calibration, 384 evaluation. GLS reduced MSE 0.160% [0.079, 0.246] over the stronger of corrected mean and calibration-best view. A post hoc bound found 0.2174% maximum gain for any fixed unit-sum scalar weights. Filters scored 12/32 vs 15/32 native, −9.375 pp [−25, 0]. | [Stop fixed weighting](reports/12-signal.md). The uncertainty forecast improved. Neither preset effect was achieved. The enriched behavioral pilot is exploratory. |
| [13 v1](docs/13-book.md) · 20261219T2019Z-book-late and 20261219T2034Z-guide-late | Eight invented countries, initial 16/16 vs 0/16 native and rotated, gain +100 pp with degenerate [100, 100] subject interval. Final 14/14 active. Two withdrawn questions failed to return to native, and 3/8 unrelated lines changed. Exact lookup with supplied keys abstained on withdrawal. | [Controlled write, correction and numerical removal passed](reports/13-book.md). General restoration and locality failed. No unrestricted extraction or speedup claim. |
| [14 v1](docs/14-preservation.md) · same book run | After the Halvune failure, protect ten previously evaluated prompts. Native paths rose from 5/10 to 10/10. On two new withdrawn and four fresh unrelated prompts both adapters matched 3/6. | [Finite-list protection only](reports/13-book.md#the-counterexample). The listed inputs were fitted. No population interval on one withdrawal. No secure erasure claim. |
