# Can an adapter estimate when to stay off?

Exploratory extension after observing seven changed answers among ten same-property neighbors in [the adapter pilot](08-answer-adapter.md). Freeze this rule before collecting its scores. It is an alternative serving policy. The base adapter and its training labels are unchanged. No original study gate is reopened.

At the prompt end let `x` be the input to the last block's MLP down projection and `h` the final residual of the original model before RMSNorm. Take the largest component of

$$s = B^\top (B A x)/\sqrt{\mathrm{mean}(h^2)+\epsilon}.$$

Here the columns of B are the unscaled token directions used in the direct solve, including newline. This score approximates the largest upward logit change among the adapter's targets, ignoring the change in residual normalization. It only has this interpretation for this factorization. **Enable for the entire line when the maximum reaches 6**, half the 12-logit training margin. Otherwise keep the original answer. This gate does not consult the true answer, the decoded continuation, the subject identity or an external fact table. It is a heuristic, not a calibrated probability. Standard always-on LoRA loaders do not implement this additional decision.

Use only the original ten-edit adapter. Evaluate fit prompts, two rewordings, bare names, ten neighbors, 32 locality questions and [all three trigger probes](09-trigger.md). Collect the score on the unmodified prompt. As the last MLP feeds only the output normalization and head, selecting a branch for a whole line permits an exact replay of the matching original free generation. Verify direct live decoding for both branches against saved tokens. Report the number enabled and exact behavior, including previously correct losses and unintended changes. Do not tune the threshold against these outcomes. Keep the small, previously inspected sample descriptive. No proof of safety, efficiency or generalization.
