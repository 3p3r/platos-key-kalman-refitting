# What remains after a fact is removed?

[Paper](../manuscript/book-named.pdf) · [Anonymous draft](../manuscript/book-review.pdf) · [Controlled guide](../docs/field-guide.txt) · [Compiler](../pk/compile_guide.py) · [Run instructions](../docs/followup-reproduction.md) · [All outputs](evidence/chapter.json)

**Decision on 19 December 2026.** We demonstrated a working analytic compiler for eight controlled fictional facts. Updating one answer and withdrawing another left all seven active entries retrievable on both tested wordings. Removing an entry from the fit did not restore the base model's answers for that entry. A finite list of exact preservation constraints worked on that list and failed to generalize reliably.

## What worked

A strict [parser](../pk/chapter.py) reads eight assertions from the fictional field guide, ignores two prose sentences and applies two explicit revisions. It catches conflicting changes. It ignores two semantic paraphrases in the parser tests. General textbook extraction remains unproven. The guide supplies the labels. The frozen Qwen2.5-0.5B supplies all features. No optimizer, gradient, training of an adapter generator, external teacher or inference-time document was needed. This is supervised fitting to known strings.

The [block solver](../pk/book_solve.py) removes a subject's rows by a Schur complement, appends only newly measured rows and emits updated factors. The projection and penalty stay fixed through the three main editions. For each of eight separate withdrawals, the factor error versus recomputation was below 3 × 10⁻¹⁴. On the final edition, the error after a fresh solve in original document order was 3.08 × 10⁻¹³. The final rebuild and an independent PEFT reload exactly matched all 26 generated token sequences. [Standalone compiler replay](evidence/compiler.json) reproduced all three saved weight hashes in a separate process.

| Endpoint | Result |
| --- | --- |
| Initial recall on two withheld wordings per fact | 16/16, from 0/16 native |
| Cyclic wrong-label adapter | 16/16 assigned wrong answers, 0/16 intended |
| Vorneth correction, Drevalis to Ulmaret | 2/2 after correction and after withdrawal |
| Unaffected six subjects | 12/12 throughout the three editions |
| Final seven active facts | 14/14 |
| Halvune withdrawal, old answer Ostrevik | 0/2 old answers, 0/2 native lines restored |
| Other PopQA prompts | 3/8 changed in every main edition |
| Subject-keyed dictionary baseline | All supplied values retrieved, missing entry absent |

All eight subjects improved over both controls. The conditional subject bootstrap is degenerate at +100 percentage points. It cannot quantify generalization beyond these invented names. A keyed table is simpler if the subject is given to the lookup system.

## The counterexample

The two withdrawn prompts both produced **Norevyn**, the capital of Lethivar. With Vorneth present as an irrelevant name, the student gave Vorneth's new capital, **Ulmaret**. Deleting a training record is different from restoring prior outputs. Agreement with an independent rebuild rules out a faulty downdate as the explanation for these observed outputs.

[Study 14](../docs/14-preservation.md) is a post hoc response to this failure. We put the two tested Halvune prompts and eight unrelated prompts on an explicit protection list. For their native greedy sequences, we protected all 53 final down-projection inputs along the generated trajectories. We [projected the remaining training keys](../pk/book_protect.py) off the enlarged span. At that last positionwise layer, a zero change at each native prefix preserves the same greedy token in exact arithmetic. Induction covers the finite trajectory. The maximum absolute residual contribution on these stored keys after FP32 serialization was 8.99 × 10⁻⁸ or smaller when evaluated in double precision.

| Endpoint | Unprotected | Protected |
| --- | ---: | ---: |
| Exact matches on listed paths | 5/10 | 10/10 |
| Hits on active questions | 14/14 | 14/14 |
| Native matches on two new Halvune wordings | 0/2 | 1/2 |
| Native matches on four new unrelated prompts | 3/4 | 2/4 |
| Corrected answer on two new Vorneth questions | 2/2 | 2/2 |

Coverage on unlisted preservation probes remained **3/6**. This is a counterexample to automatic general restoration. Restoring an original hallucination measures fidelity, and can still leave a false answer. Neither operation securely erases data from logs, old adapters, cached features or the base model.

## Resources and review

Run `20261219T2019Z-book-late` used 1,061 calls, 43,644 input tokens, 422.07 seconds and 2,405.4 MiB peak RSS across completed stages. The [main protocol](../docs/13-book.md) used cached anchors from study 08. The separate `20261219T2034Z-guide-late` compiler pass used 54 calls, 22.86 seconds and 2,384.2 MiB peak RSS. These totals exclude interpreter startup, previous anchor collection and the aborted PEFT import before the isolated package path was supplied. No matched training-time comparison ran.

The ignored local compiler folder contains `compiled/initial`, `compiled/change-1` and `compiled/final`. These are alternatives. Attaching only the final adapter takes 553,256 weight bytes. The optional protected version lives separately in the study run under `protected`. No weights are bundled with the manuscript.
