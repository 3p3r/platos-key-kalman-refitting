# PoC 5 · Can a transferred fact survive a reload?

[Entry criteria](../docs/05-persistence.md) · [Transfer evidence](03-transfer.md) · [Numerical results](evidence/algebra.json)

This decision covers the original pre-question edit. A [later supervised answer adapter](08-answer-adapter.md) uses explicit teacher labels and a different site. Its results leave this decision unchanged.

## Editor arithmetic

The [numerical fixture](../pk/fixtures.py) formed an uncentered rank-16 basis from 128 generated feature rows of width 24. It applied ten generated width-12 displacements to a small matrix, with unit noise and the planned regularization parameters λ = 0.1 and γ = 10. The sequential solution differed from the batch ridge solution by 4.45 × 10⁻¹⁶ in relative Frobenius norm. Reversed order differed by 4.29 × 10⁻¹⁶. Both passed the 10⁻⁵ tolerance.

The relative residual against the **requested displacements** was 0.586. Agreement between two solvers therefore did not imply exact realization of the targets. Regularization, feature overlap and compression can all matter. No Qwen weights were involved in this check.

## What the transfer gate requires

To qualify, one subject block needs at least 60% direct accuracy, a 5 pp gain against the strongest negative, a positive lower bound on paired-success gain against shuffled pairs, a 5 pp gain on the held-out wording and no more than 3 pp unchanged-symbol damage. The shared uncertainty rules apply. A late patch after seeing the question cannot supply that evidence. The CPU wiring check produced no correct paired reversals at the subject block. It supplies no candidate for a weight edit.

## Decision and limits

**Stop before the first model edit.** The [BF16 replication](03-transfer.md#gpu-replication-of-the-direct-text-prerequisite) failed its 85% task prerequisite both with and without demonstrations. In the FP32 pilot the best early student self-patch gained only 1.56 pp over neutral. Teacher-to-student early patches scored at most 32/64 and had zero paired successes. Even the best late raw readout left gray first for 64/64 assignments. It also had the question in its input. No single subject block passed direct transfer and reuse. A recall rescue on PopQA, even if successful, cannot establish a new reusable binding for this edit.

| Endpoint or control | Evidence available |
| --- | --- |
| Unedited and activation-only student | Direct question and self controls in the transfer pilot. No qualified displacement to compare on fresh edit subjects. |
| Sequential and batch solver, reversed order | Ten generated matrix targets only. No model facts written. |
| Subject edit, shuffle, checkpoint and reload | Zero attempted Qwen edits. No edited checkpoint, checksum comparison or clean reload. |
| Prompt generalization and preservation | No eligible prefix. Retention, partner spillover and collateral damage are unmeasured. |
| Retrieval, prior editor and LoRA baselines | No matched quality or cost comparison. Cold-start GPU time and speed ratio are undefined. |

There is no supported edit count to plot. Drawing a zero retention or cost curve would turn missing measurements into observations. The ten-edit and 100-edit streams remain unused. The numerical result is compatible with a working solver and an ineffective teaching signal. It says nothing about whether another editor could work.
