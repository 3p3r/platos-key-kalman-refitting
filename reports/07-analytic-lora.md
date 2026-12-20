# Can we write a LoRA without gradient training?

**Follow-up.** The [ten-answer study](08-answer-adapter.md) subsequently attached a real supervised adapter. This page records the earlier numerical test.

**Yes for constructing the factors. Factual transfer to Qwen is still unproven.** We implemented a direct solve, serialized the factors, reloaded them and checked the resulting changes on new input rows. No optimizer, backpropagation or fine-tuning was used. The test uses generated vectors. No Qwen adapter was installed.

## What the algebra buys

For a frozen linear layer with input column $x$, ordinary [LoRA](https://arxiv.org/abs/2106.09685) computes $Wx+(\alpha/r)BAx$. Set $\alpha=r$ and the extra output is simply $BAx$. A pair of matrices can be obtained directly from a regularized linear system. The solve still fits parameters to data.

For one nonzero trigger $x$ and one desired change $y$, the simplest illustration is rank one. Choose $A=x^\top/(x^\top x)$ and $B=y$. Then $BAx=y$ exactly. On any other prompt with feature $z$, the same adapter adds $y(x^\top z)/(x^\top x)$. A paraphrase that produces an orthogonal feature gets no benefit. An unrelated question producing the same feature gets the full edit. This is why the location of the trigger matters even with an exact solve.

In the [existing editor](../pk/editing.py), each training row is a student MLP down-projection input $x_i^\top$. For the chosen block the desired change $y_i$ must be expressed in the **student's** residual coordinates. Let $X$ and $Y$ stack these rows. Use $Q$ for the fixed input projection including its scale, $F=XQ$, $D$ for diagonal observation precisions and $C_0$ for the second moment of projected preservation features. With $\lambda=0.1$ and $\gamma=10$, the solution is

$$
P=F^\top D F+\lambda I+\gamma C_0,\qquad
\Delta W=Y^\top D F P^{-1}Q^\top .
$$

For $n$ observations up to the projection width, take $B=Y^\top$ and $A=DF\,\mathrm{solve}(P,Q^\top)$. This gives width $n$, which bounds the matrix rank. For more observations use $B=\mathrm{solve}(P,F^\top DY)^\top$ and $A=Q^\top$. This caps the factor width at the projection width. Both paths use a Cholesky solve and avoid materializing the dense update. A ten-row example at the student layer dimensions produces $A$ of shape $10\times 4864$ and $B$ of shape $896\times 10$. That is 57,600 FP32 values, or 225 KiB before metadata.

## What was checked

Each row uses freshly generated evaluation inputs separate from the target inputs. The first two cases compare the implied update against the recursive dense editor. In the third case the reference applies the projected batch solution directly. The saved arrays use fixture keys in a temporary safetensors file with unit LoRA scaling. The test checks numerical serialization and forward computation. Compatibility with an adapter loader and model behavior require a separate experiment.

| Fixture | Rows / factor width | Forward error after FP32 reload | Relative error against requested changes |
| --- | ---: | ---: | ---: |
| Original numerical editor | 10 / 10 | 1.18 × 10⁻⁷ | 0.586 |
| Unequal observation variances | 24 / 8 | 9.78 × 10⁻⁸ | 0.887 |
| Student layer dimensions, generated vectors | 10 / 10 | 2.97 × 10⁻⁷ | 0.984 |

Forward error compares factored and reference **outputs on 32 new rows**. The last column compares the solution to **the requested changes on the input rows used in the solve**. Both use a Frobenius norm divided by the norm of the reference. Errors near zero in the first comparison show the factors are faithful to the solver. The large residuals in the second comparison illustrate how strongly the projection and preservation penalty can constrain arbitrary targets. None of these numbers estimates language accuracy.

### Can we force the ten changes to fit?

As a sensitivity check after the 0.984 residual, we removed the prior on the same student-shaped random fixture. The ten projected keys were linearly independent. Setting $A=\mathrm{solve}(FF^\top,F)Q^\top$ and $B=Y^\top$ fit the requested changes within **6.15 × 10⁻¹⁶**. The tradeoff appeared on the 32 unrelated inputs. Their root-mean-square output change was **68.9%** of the requested target magnitude under exact interpolation versus **0.87%** under the original regularization. This is a measure of vector spillover on random inputs. A change of that size has no direct translation into a number of lost facts.

[Solver](../pk/adapter_factors.py) · [Reproducible check](../pk/adapter_check.py) · [Exact measurements](evidence/adapter-check.json)

The reusable interface takes arrays of background activations, trigger activations and desired changes. All three must correspond to the same fixed student layer. For a row matrix of new activations, the following computes just the additional output.

```python
from pk.editing import project
from pk.adapter_factors import solve

projection = project(background_inputs, rank=32)
A, B = solve(projection, trigger_inputs, target_changes)
delta = (new_inputs @ A.T) @ B.T
```

The background and trigger matrices have the same feature width. Each trigger needs one output-width change vector in the same row order. Here the factor width is `A.shape[0]`. An ordinary LoRA implementation must use that width for both rank and alpha to reproduce this calculation.

## What a teacher would need to supply

For a concrete new fact we need two things.

1. **A reliable trigger.** The smaller model should produce similar input features for paraphrases of the same subject and distinct features for unrelated subjects. Two conflicting requests at exactly the same input cannot be implemented by a fixed linear update. During editing, write only one assignment for a subject.
2. **A usable change.** Establish that applying $y_i$ in the smaller model causes the desired answer on more than one question without damaging other attributes. No factorization can rescue an ineffective activation target.

Two paths are worth separating. A teacher can provide a verified fact as text. Feed the small model the same subject with and without that evidence, then test its own internal difference. This avoids estimating a cross-model rotation. Alternatively, a teacher can supply an activation change through a validated translator. The [cross-model pilot](03-transfer.md) did not validate that translator. Copying explicit color words from the student into itself is a useful localization control, but a future query with no such words would need a different trigger.

Before writing real weights, require the [single-site transfer and reuse gate](../docs/05-persistence.md#entry-and-scope). If it passes, fit the two factors, attach only to that layer, save and reload without the teacher, and compare against no edit, shuffled targets, text retrieval and trained LoRA. Check new wording, unrelated answers, the partner name and previous edits. This remains an open experiment. No claim about permanent learning or training cost follows from the numerical fixture.
