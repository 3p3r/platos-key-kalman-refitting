# Plato’s Key and Kalman refitting

Can a small language model use a fact supplied by a larger one, and can we make that fact stick at a lower cost than distillation?

## Three manuscript drafts

| Paper | What to review | Evidence |
| --- | --- | --- |
| [When Perfect Recall Lies](manuscript/named.pdf) | The learned gate and a literal subject check made identical decisions. Both echoed four ignored subjects. | [Adapter pilot](reports/08-answer-adapter.md) |
| [Four Phrasings, One Effective Measurement](manuscript/signal-named.pdf) | Even the hindsight optimum over fixed unit-sum scalar weights saved only 0.2174% in state prediction. Both filters scored 12/32 against 15/32 native. | [Signal results](reports/12-signal.md) |
| [What Remains After a Fact Is Removed?](manuscript/book-named.pdf) | A controlled chapter compiled to a LoRA. Deleting a fact matched refitting but failed to restore prior outputs. | [Document results](reports/13-book.md) |

[Anonymous PDFs and source archives](manuscript/README.md#follow-up-manuscripts) · [Reproduce the new studies](docs/followup-reproduction.md) · [Try the controlled guide compiler](docs/followup-reproduction.md#a-document-to-a-lora)

## New supervised experiment

**A 608 KiB adapter reproduced ten teacher answers without gradient steps.** On two new wordings per subject, Qwen2.5-0.5B improved from 4/20 to 20/20. The always-on adapter also changed 30/42 unrelated answers. A subject check kept those 42 answers unchanged but failed on four distractors. Literal name matching gave the same decisions as the learned detector. This selected development pilot used teacher text as labels. No speedup was measured.

[Explore all 142 trials](reports/answer-lab.html) · [Read the study](reports/08-answer-adapter.md) · [Try the adapter](docs/reproduce.md#ten-answer-adapter)

**Short paper draft** · [When Perfect Recall Lies](manuscript/named.pdf) · [Anonymous version](manuscript/review.pdf) · [Source, evidence checks and venue notes](manuscript/README.md)

## Original five studies

**Decision on 18 December 2026 — keep the unpatched student.** Transferring hidden states from Qwen2.5-1.5B to Qwen2.5-0.5B cost 11 net correct answers on 1,023 held-out PopQA subjects. The controlled pilot found no reusable new fact at the tested subject position. The evidence supports neither a persistent edit nor a distillation speedup.

## What to review

Start with the [held-out results](reports/01-resolution.md#held-out-results) and [the two-world example](reports/03-transfer.md#when-the-teacher-has-seen-the-question). These distinguish recalling a familiar fact, changing the ranking of two possible answers and making a newly supplied fact usable.

**Shared geometry is visible.** Using [Huh et al.'s neighborhood metric](https://arxiv.org/pdf/2405.07987#page=18), the models agreed on 45.12% of each subject's ten nearest neighbors versus 3.87% after shuffling within relation. This [post hoc development check](reports/01-resolution.md#do-the-models-agree-on-which-subjects-are-similar) shows why the distinction matters. Shared neighborhoods alone were insufficient to justify editing a model.

| Report | What happened | Decision |
| --- | --- | --- |
| [1 · Resolution](reports/01-resolution.md) | Adding alignment error changed miss-prediction AUROC by −0.00116. The frozen patch fixed 14 answers and broke 25. | Stop both branches. A size trend remains unmeasured. |
| [3 · Transfer](reports/03-transfer.md) | Early patches solved both assignments for 0/32 pairs. A late patch did so for 9/32, with gray ranked first on all 64 trials. The GPU student failed the direct-text check twice. | No reusable transfer. The synthetic test remains sealed. |
| [2 · Fusion and refitting](reports/02-fusion.md) | At 512 updates recursive refitting scored 50/512 versus 49/512 for rotation, and fit 35% slower. Both language fusion prerequisites failed. | Stop refitting. No measured teacher-token saving. |
| [5 · Persistence](reports/05-persistence.md) | The numerical editor matched batch regression on ten generated targets. Zero model edits qualified. | No reload, retention or training-speed result. |
| [4 · Routing](reports/04-routing.md) | Even with the answer available, an oracle chose correctly on 76/512 versus 64/512 for the best fixed output. Random banks averaged 76.8. | Stop before exact routing or a particle filter. |

Only PoC 1 reached a frozen test comparison. In the other studies the reports identify the development result or failed prerequisite that ended the branch. A missing measurement is distinct from a measured zero.

The [five-wording check](reports/01-resolution.md#five-wordings-of-the-same-subject) matters for the Kalman idea. Alignment errors across different phrasings of the same subjects had mean correlation **0.958**. An independence assumption would risk overstating how much information the extra wordings provide.

## Where the evidence lives

- [Decision log and research plan](PLAN.md#decision-log) and [shared protocol](docs/protocol.md) give the sequence, hypotheses and minimum effects.
- [Execution notes](reports/runtime.md) explain the CPU pilot, GPU replication, rejected variable-width scoring and its correction before confirmation.
- [Split audit](reports/evidence/splits.json), [CPU metrics](reports/evidence/cpu-v2/metrics.json), [GPU metrics](reports/evidence/deezx/metrics.json) and [solver checks](reports/evidence/algebra.json) give the underlying counts, estimates and intervals.
- [Reproduction instructions](docs/reproduce.md) cover the commands, Parquet schema and model-free replay with `python -m pk.audit`. Follow [AGENTS.md](AGENTS.md) before starting any compute.

## Follow-up studies

- [Where the fact change appears](reports/06-localization.md) revisits the same 32 development pairs within the FP32 student. Copying both literal color positions recovered the correct first word in 49/64 assignments. The subject's final token alone recovered none. When asked about both people under both assignments, the two-token patch got all four answers right on 9/32 pairs. Copying the full evidence region reached 18/32 and original text reached 20/32.
- [Solving LoRA factors directly](reports/07-analytic-lora.md) shows how to convert the regularized update into two factors without gradient training. On synthetic vectors at the student layer dimensions, a rank-10 adapter reproduced the numerical solve after serialization. No Qwen weights were edited. The unresolved step is finding a reliable subject trigger and a change that gives the right answer on a new question.

See [the follow-up protocol](docs/06-localization.md) and [reproduction steps](docs/reproduce.md#within-student-localization-follow-up). The two follow-ups are exploratory and leave the five original study decisions unchanged.
